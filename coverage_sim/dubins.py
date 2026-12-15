"""Forward-only Dubins paths with collision-checked sampling."""

import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry

from .errors import SimulationError
from .models import Point2D


_TWO_PI = 2.0 * math.pi
_MATH_TOLERANCE = 1e-12


@dataclass(frozen=True)
class Pose2D:
    point: Point2D
    heading_rad: float


@dataclass(frozen=True)
class DubinsPath:
    points: Tuple[Point2D, ...]
    length_m: float
    word: str
    segment_lengths_m: Tuple[float, float, float] = (0.0, 0.0, 0.0)


def shortest_dubins_path(
    start: Pose2D,
    goal: Pose2D,
    radius_m: float,
    sample_step_m: float,
) -> DubinsPath:
    """Return the shortest analytic forward-only Dubins path."""
    _validate_inputs(start, goal, radius_m, sample_step_m)
    if _poses_identical(start, goal):
        return DubinsPath((start.point,), 0.0, "LSL", (0.0, 0.0, 0.0))

    return _sample_candidate_path(
        start,
        goal,
        radius_m,
        sample_step_m,
        min(_candidate_specs(start, goal, radius_m)),
    )


def collision_checked_dubins(
    start: Pose2D,
    goal: Pose2D,
    radius_m: float,
    sample_step_m: float,
    navigable: BaseGeometry,
) -> Optional[DubinsPath]:
    """Return the geometric shortest path only when fully collision free."""
    path = shortest_dubins_path(start, goal, radius_m, sample_step_m)
    return path if _path_is_covered(path, navigable) else None


def shortest_collision_free_dubins(
    start: Pose2D,
    goal: Pose2D,
    radius_m: float,
    sample_step_m: float,
    navigable: BaseGeometry,
    *,
    deadline_check: Optional[Callable[[], None]] = None,
) -> Optional[DubinsPath]:
    """Return the shortest collision-free path among all analytic Dubins words."""
    _validate_inputs(start, goal, radius_m, sample_step_m)
    _run_deadline_check(deadline_check)
    if _poses_identical(start, goal):
        candidates = (DubinsPath((start.point,), 0.0, "LSL", (0.0, 0.0, 0.0)),)
    else:
        candidates = sorted(_candidate_specs(start, goal, radius_m))
    for candidate in candidates:
        _run_deadline_check(deadline_check)
        path = (
            candidate
            if isinstance(candidate, DubinsPath)
            else _sample_candidate_path(
                start,
                goal,
                radius_m,
                sample_step_m,
                candidate,
                deadline_check=deadline_check,
            )
        )
        _run_deadline_check(deadline_check)
        if _path_is_covered(path, navigable):
            _run_deadline_check(deadline_check)
            return path
    return None


def _path_is_covered(path: DubinsPath, navigable: BaseGeometry) -> bool:
    coordinates = [(point.x, point.y) for point in path.points]
    if not coordinates:
        return True
    geometry = Point(coordinates[0]) if len(coordinates) == 1 else LineString(coordinates)
    # A LineString is the union of every sampled chord, including its endpoints.
    return bool(navigable.covers(geometry))


def _candidate_specs(
    start: Pose2D,
    goal: Pose2D,
    radius_m: float,
):

    delta_x_m = goal.point.x - start.point.x
    delta_y_m = goal.point.y - start.point.y
    euclidean_distance_m = math.hypot(delta_x_m, delta_y_m)
    if not math.isfinite(euclidean_distance_m):
        raise SimulationError(
            "DUBINS_INFEASIBLE",
            "Dubins endpoint distance is not representable",
        )
    dx = delta_x_m / radius_m
    dy = delta_y_m / radius_m
    distance = math.hypot(dx, dy)
    bearing = math.atan2(dy, dx)
    alpha = _mod2pi(start.heading_rad - bearing)
    beta = _mod2pi(goal.heading_rad - bearing)

    candidates = []
    for word, solver in _SOLVERS:
        parameters = solver(alpha, beta, distance)
        if parameters is None:
            continue
        normalized_length = sum(parameters)
        analytic_length_m = normalized_length * radius_m
        rounding_tolerance_m = 16.0 * max(
            math.ulp(euclidean_distance_m),
            math.ulp(analytic_length_m),
        )
        if (
            math.isfinite(analytic_length_m)
            and analytic_length_m > 0.0
            and analytic_length_m + rounding_tolerance_m >= euclidean_distance_m
        ):
            candidates.append((analytic_length_m, word, parameters))

    if not candidates:
        raise SimulationError(
            "DUBINS_INFEASIBLE",
            "No forward-only Dubins word has valid analytic parameters",
        )

    return tuple(candidates)


def _sample_candidate_path(
    start: Pose2D,
    goal: Pose2D,
    radius_m: float,
    sample_step_m: float,
    candidate,
    *,
    deadline_check: Optional[Callable[[], None]] = None,
) -> DubinsPath:
    length_m, word, parameters = candidate
    points = _sample_path(
        start,
        word,
        parameters,
        radius_m,
        sample_step_m,
        deadline_check=deadline_check,
    )
    if _distance(points[-1], goal.point) > 1e-6:
        raise SimulationError(
            "DUBINS_INFEASIBLE",
            "Analytic Dubins endpoint does not match the requested goal",
            {"word": word, "endpoint_error_m": _distance(points[-1], goal.point)},
        )
    points = (start.point,) + points[1:-1] + (goal.point,)
    return DubinsPath(
        points,
        length_m,
        word,
        tuple(parameter * radius_m for parameter in parameters),
    )


def _validate_inputs(
    start: Pose2D,
    goal: Pose2D,
    radius_m: float,
    sample_step_m: float,
) -> None:
    values = (
        start.point.x,
        start.point.y,
        start.heading_rad,
        goal.point.x,
        goal.point.y,
        goal.heading_rad,
        radius_m,
        sample_step_m,
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Dubins inputs must be finite")
    if radius_m <= 0.0:
        raise ValueError("Dubins radius must be positive")
    if sample_step_m <= 0.0:
        raise ValueError("Dubins sample step must be positive")


def _poses_identical(start: Pose2D, goal: Pose2D) -> bool:
    return (
        start.point == goal.point
        and _angle_distance(start.heading_rad, goal.heading_rad) == 0.0
    )


def _lsl(alpha: float, beta: float, distance: float) -> Optional[Tuple[float, float, float]]:
    delta_sin = math.sin(alpha) - math.sin(beta)
    straight = math.hypot(
        distance + delta_sin,
        math.cos(beta) - math.cos(alpha),
    )
    tangent = math.atan2(
        math.cos(beta) - math.cos(alpha),
        distance + delta_sin,
    )
    return _mod2pi(-alpha + tangent), straight, _mod2pi(beta - tangent)


def _rsr(alpha: float, beta: float, distance: float) -> Optional[Tuple[float, float, float]]:
    delta_sin = -math.sin(alpha) + math.sin(beta)
    straight = math.hypot(
        distance + delta_sin,
        math.cos(alpha) - math.cos(beta),
    )
    tangent = math.atan2(
        math.cos(alpha) - math.cos(beta),
        distance + delta_sin,
    )
    return _mod2pi(alpha - tangent), straight, _mod2pi(-beta + tangent)


def _lsr(alpha: float, beta: float, distance: float) -> Optional[Tuple[float, float, float]]:
    half_heading_delta = (alpha - beta) / 2.0
    straight_squared = (
        distance * distance
        - 4.0 * math.sin(half_heading_delta) ** 2
        + 2.0 * distance * (math.sin(alpha) + math.sin(beta))
    )
    straight = _safe_sqrt(straight_squared)
    if straight is None:
        return None
    tangent = (
        math.atan2(
            -math.cos(alpha) - math.cos(beta),
            distance + math.sin(alpha) + math.sin(beta),
        )
        - math.atan2(-2.0, straight)
    )
    return _mod2pi(-alpha + tangent), straight, _mod2pi(-beta + tangent)


def _rsl(alpha: float, beta: float, distance: float) -> Optional[Tuple[float, float, float]]:
    half_heading_delta = (alpha - beta) / 2.0
    straight_squared = (
        distance * distance
        - 4.0 * math.sin(half_heading_delta) ** 2
        - 2.0 * distance * (math.sin(alpha) + math.sin(beta))
    )
    straight = _safe_sqrt(straight_squared)
    if straight is None:
        return None
    tangent = (
        math.atan2(
            math.cos(alpha) + math.cos(beta),
            distance - math.sin(alpha) - math.sin(beta),
        )
        - math.atan2(2.0, straight)
    )
    return _mod2pi(alpha - tangent), straight, _mod2pi(beta - tangent)


def _rlr(alpha: float, beta: float, distance: float) -> Optional[Tuple[float, float, float]]:
    cosine = (
        6.0
        - distance * distance
        + 2.0 * math.cos(alpha - beta)
        + 2.0 * distance * (math.sin(alpha) - math.sin(beta))
    ) / 8.0
    middle = _three_turn_middle(cosine)
    if middle is None:
        return None
    first = _mod2pi(
        alpha
        - math.atan2(
            math.cos(alpha) - math.cos(beta),
            distance - math.sin(alpha) + math.sin(beta),
        )
        + middle / 2.0
    )
    return first, middle, _mod2pi(alpha - beta - first + middle)


def _lrl(alpha: float, beta: float, distance: float) -> Optional[Tuple[float, float, float]]:
    cosine = (
        6.0
        - distance * distance
        + 2.0 * math.cos(alpha - beta)
        + 2.0 * distance * (-math.sin(alpha) + math.sin(beta))
    ) / 8.0
    middle = _three_turn_middle(cosine)
    if middle is None:
        return None
    first = _mod2pi(
        -alpha
        - math.atan2(
            math.cos(alpha) - math.cos(beta),
            distance + math.sin(alpha) - math.sin(beta),
        )
        + middle / 2.0
    )
    return first, middle, _mod2pi(beta - alpha - first + middle)


_Solver = Callable[[float, float, float], Optional[Tuple[float, float, float]]]
_SOLVERS: Tuple[Tuple[str, _Solver], ...] = (
    ("LSL", _lsl),
    ("RSR", _rsr),
    ("LSR", _lsr),
    ("RSL", _rsl),
    ("LRL", _lrl),
    ("RLR", _rlr),
)


def _sample_path(
    start: Pose2D,
    word: str,
    parameters: Tuple[float, float, float],
    radius_m: float,
    sample_step_m: float,
    *,
    deadline_check: Optional[Callable[[], None]] = None,
) -> Tuple[Point2D, ...]:
    points: List[Point2D] = [start.point]
    x = start.point.x
    y = start.point.y
    heading = start.heading_rad
    for segment, normalized_length in zip(word, parameters):
        segment_length_m = normalized_length * radius_m
        sample_count = max(1, int(math.ceil(segment_length_m / sample_step_m)))
        segment_x, segment_y, segment_heading = x, y, heading
        for index in range(1, sample_count + 1):
            if index == 1 or index % 64 == 0 or index == sample_count:
                _run_deadline_check(deadline_check)
            partial = normalized_length * index / sample_count
            x, y, heading = _advance(
                segment_x,
                segment_y,
                segment_heading,
                segment,
                partial,
                radius_m,
            )
            point = Point2D(x, y)
            if _points_are_numerically_distinct(points[-1], point):
                points.append(point)
            elif len(points) > 1:
                points[-1] = point
    return tuple(points)


def _run_deadline_check(deadline_check: Optional[Callable[[], None]]) -> None:
    if deadline_check is not None:
        deadline_check()


def _points_are_numerically_distinct(first: Point2D, second: Point2D) -> bool:
    coordinate_ulp = max(
        math.ulp(first.x),
        math.ulp(first.y),
        math.ulp(second.x),
        math.ulp(second.y),
    )
    return _distance(first, second) > 16.0 * coordinate_ulp


def _advance(
    x: float,
    y: float,
    heading: float,
    segment: str,
    normalized_length: float,
    radius_m: float,
) -> Tuple[float, float, float]:
    if segment == "S":
        distance_m = normalized_length * radius_m
        return (
            x + distance_m * math.cos(heading),
            y + distance_m * math.sin(heading),
            heading,
        )
    if segment == "L":
        center_x = x - radius_m * math.sin(heading)
        center_y = y + radius_m * math.cos(heading)
        next_heading = heading + normalized_length
        return (
            center_x + radius_m * math.sin(next_heading),
            center_y - radius_m * math.cos(next_heading),
            next_heading,
        )
    center_x = x + radius_m * math.sin(heading)
    center_y = y - radius_m * math.cos(heading)
    next_heading = heading - normalized_length
    return (
        center_x - radius_m * math.sin(next_heading),
        center_y + radius_m * math.cos(next_heading),
        next_heading,
    )


def _safe_sqrt(value: float) -> Optional[float]:
    if value < -_MATH_TOLERANCE:
        return None
    return math.sqrt(max(0.0, value))


def _three_turn_middle(cosine: float) -> Optional[float]:
    if cosine < -1.0 - _MATH_TOLERANCE or cosine > 1.0 + _MATH_TOLERANCE:
        return None
    return _mod2pi(_TWO_PI - math.acos(min(1.0, max(-1.0, cosine))))


def _mod2pi(angle: float) -> float:
    return angle % _TWO_PI


def _angle_distance(first: float, second: float) -> float:
    return abs((first - second + math.pi) % _TWO_PI - math.pi)


def _distance(first: Point2D, second: Point2D) -> float:
    return math.hypot(first.x - second.x, first.y - second.y)
