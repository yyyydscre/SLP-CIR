"""Bounded deterministic forward-only Hybrid A* connectors."""

import heapq
import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from shapely.geometry import LineString, Point

from .dubins import Pose2D, collision_checked_dubins
from .errors import SimulationError
from .geometry import FreeSpaceModel
from .models import Point2D, VehicleSpec
from .planning_cost import evaluate_path_cost


_EPSILON = 1e-12
_TWO_PI = 2.0 * math.pi
_DEADLINE_ERROR_CODES = {
    "INITIAL_PLAN_DEADLINE_EXHAUSTED",
    "LOCAL_REPLAN_DEADLINE_EXHAUSTED",
}


@dataclass(frozen=True)
class HybridConnectorConfig:
    spatial_step_m: float
    heading_bins: int = 24
    primitive_length_m: float = 2.0
    sample_step_m: float = 0.5
    goal_tolerance_m: float = 2.0
    dubins_trigger_m: float = 18.0
    max_expansions: int = 50000
    timeout_s: float = 1.0
    use_dubins_shot: bool = True
    steering_change_penalty: float = 0.25
    ranking_current_mps: Optional[Point2D] = None
    deadline_monotonic_s: Optional[float] = None
    deadline_error_code: Optional[str] = None


@dataclass(frozen=True)
class ConnectorResult:
    points: Tuple[Point2D, ...]
    length_m: float
    duration_s: float
    propulsion_energy_wh: float
    heading_change_rad: float
    expansions: int
    used_dubins: bool


@dataclass(frozen=True)
class _Node:
    point: Point2D
    heading_rad: float
    g_cost: float
    last_primitive: Optional[str]
    parent: Optional["_Node"]
    segment_points: Tuple[Point2D, ...]


def plan_hybrid_connector(
    start: Pose2D,
    goal: Pose2D,
    vehicle: VehicleSpec,
    free_space: FreeSpaceModel,
    current_mps: Point2D,
    config: HybridConnectorConfig,
) -> ConnectorResult:
    """Search straight/left/right forward primitives and fail closed on bounds."""
    _validate_inputs(start, goal, vehicle, free_space, current_mps, config)
    _check_deadline(config, 0)
    if not _point_is_navigable(start.point, free_space) or not _point_is_navigable(
        goal.point, free_space
    ):
        raise SimulationError(
            "HYBRID_INFEASIBLE", "Connector endpoint is outside navigable free space"
    )

    straight_line_distance = _distance(start.point, goal.point)
    if (
        start.point == goal.point
        and _normalize_angle(start.heading_rad) == _normalize_angle(goal.heading_rad)
    ):
        return ConnectorResult((start.point,), 0.0, 0.0, 0.0, 0.0, 0, False)

    started_at = time.monotonic()
    start_node = _Node(
        start.point, _normalize_angle(start.heading_rad), 0.0, None, None, ()
    )
    start_key = _search_key(start_node, config)
    best_costs: Dict[Tuple[int, int, int, int], float] = {start_key: 0.0}
    serial = 0
    row, col, heading_bin, steering_rank = start_key
    ranking_current = _ranking_current(current_mps, config)
    frontier: List[Tuple[float, float, int, int, int, int, int, _Node]] = [
        (
            _heuristic_cost(start.point, goal.point, vehicle, ranking_current),
            0.0,
            row,
            col,
            heading_bin,
            steering_rank,
            serial,
            start_node,
        )
    ]
    expansions = 0

    while frontier:
        now_monotonic_s = time.monotonic()
        _check_deadline(config, expansions, now_monotonic_s)
        elapsed_s = now_monotonic_s - started_at
        if elapsed_s >= config.timeout_s:
            _raise_budget("timeout", expansions, elapsed_s)
        if expansions >= config.max_expansions:
            _raise_budget("expansion", expansions)

        _, current_g, _, _, _, _, _, node = heapq.heappop(frontier)
        if current_g > best_costs.get(_search_key(node, config), math.inf) + _EPSILON:
            continue
        expansions += 1

        if not config.use_dubins_shot:
            terminal = _lattice_goal_terminal(
                node, goal, start.heading_rad, vehicle, free_space, current_mps, config, expansions
            )
            if terminal is not None:
                return terminal

        if (
            config.use_dubins_shot
            and _distance(node.point, goal.point) <= config.dubins_trigger_m
        ):
            shot = collision_checked_dubins(
                Pose2D(node.point, node.heading_rad),
                goal,
                vehicle.min_turn_radius_m,
                config.sample_step_m,
                free_space.navigable,
            )
            if shot is not None:
                points = _reconstruct_points(node) + tuple(shot.points[1:])
                points = (start.point,) + points[1:-1] + (goal.point,)
                if not _polyline_is_navigable(points, free_space):
                    continue
                metrics = _path_metrics(points, start.heading_rad, vehicle, current_mps)
                if metrics is not None:
                    return ConnectorResult(
                        points,
                        metrics[0],
                        metrics[1],
                        metrics[2],
                        metrics[3],
                        expansions,
                        True,
                    )

        for primitive in ("S", "L", "R"):
            segment = _sample_primitive(
                node.point,
                node.heading_rad,
                primitive,
                vehicle.min_turn_radius_m,
                config.primitive_length_m,
                config.sample_step_m,
            )
            if not _segment_is_navigable(node.point, segment, free_space):
                continue
            endpoint = segment[-1]
            next_heading = _advance_heading(
                node.heading_rad,
                primitive,
                vehicle.min_turn_radius_m,
                config.primitive_length_m,
            )
            transition_cost = _transition_cost(
                node,
                primitive,
                segment,
                vehicle,
                current_mps,
                config,
            )
            if transition_cost is None:
                continue
            next_g = node.g_cost + transition_cost
            next_node = _Node(
                endpoint,
                next_heading,
                next_g,
                primitive,
                node,
                segment,
            )
            next_key = _search_key(next_node, config)
            if next_g + _EPSILON >= best_costs.get(next_key, math.inf):
                continue
            best_costs[next_key] = next_g
            serial += 1
            next_row, next_col, next_heading_bin, next_steering_rank = next_key
            priority = next_g + _heuristic_cost(
                endpoint, goal.point, vehicle, ranking_current
            )
            heapq.heappush(
                frontier,
                (
                    priority,
                    next_g,
                    next_row,
                    next_col,
                    next_heading_bin,
                    next_steering_rank,
                    serial,
                    next_node,
                ),
            )

    raise SimulationError("HYBRID_INFEASIBLE", "No forward-only connector is feasible")


def _validate_inputs(
    start: Pose2D,
    goal: Pose2D,
    vehicle: VehicleSpec,
    free_space: FreeSpaceModel,
    current_mps: Point2D,
    config: HybridConnectorConfig,
) -> None:
    numeric_values = (
        start.point.x,
        start.point.y,
        start.heading_rad,
        goal.point.x,
        goal.point.y,
        goal.heading_rad,
        vehicle.start.x,
        vehicle.start.y,
        vehicle.recovery.x,
        vehicle.recovery.y,
        vehicle.speed_mps,
        vehicle.sonar_swath_m,
        vehicle.min_turn_radius_m,
        vehicle.initial_energy_wh,
        vehicle.distance_energy_wh_per_m,
        vehicle.turn_energy_wh_per_rad,
        vehicle.sonar_power_w,
        vehicle.transmit_power_w,
        vehicle.reserve_energy_wh,
        current_mps.x,
        current_mps.y,
        config.spatial_step_m,
        config.primitive_length_m,
        config.sample_step_m,
        config.goal_tolerance_m,
        config.dubins_trigger_m,
        config.timeout_s,
        config.steering_change_penalty,
    )
    if not all(math.isfinite(value) for value in numeric_values):
        raise ValueError("Hybrid connector inputs must be finite")
    if not isinstance(config.heading_bins, int) or isinstance(config.heading_bins, bool):
        raise ValueError("Hybrid connector heading bins must be an integer")
    if not isinstance(config.max_expansions, int) or isinstance(config.max_expansions, bool):
        raise ValueError("Hybrid connector expansion budget must be an integer")
    if config.spatial_step_m <= 0.0 or config.primitive_length_m <= 0.0:
        raise ValueError("Hybrid connector spatial and primitive steps must be positive")
    if config.sample_step_m <= 0.0 or config.goal_tolerance_m < 0.0:
        raise ValueError("Hybrid connector sample step must be positive and tolerance nonnegative")
    if config.dubins_trigger_m < 0.0 or config.timeout_s <= 0.0:
        raise ValueError("Hybrid connector trigger must be nonnegative and timeout positive")
    if config.heading_bins < 3 or config.max_expansions <= 0:
        raise ValueError("Hybrid connector heading bins and expansion budget are too small")
    if not isinstance(config.use_dubins_shot, bool):
        raise ValueError("Hybrid connector use_dubins_shot must be a boolean")
    if config.steering_change_penalty < 0.0:
        raise ValueError("Hybrid connector steering change penalty must be nonnegative")
    if config.ranking_current_mps is not None:
        if not all(
            math.isfinite(value)
            for value in (
                config.ranking_current_mps.x,
                config.ranking_current_mps.y,
            )
        ):
            raise ValueError("Hybrid connector ranking current must be finite")
    if (config.deadline_monotonic_s is None) != (
        config.deadline_error_code is None
    ):
        raise ValueError(
            "Hybrid connector deadline and deadline error code must be set together"
        )
    if config.deadline_monotonic_s is not None:
        if not math.isfinite(config.deadline_monotonic_s):
            raise ValueError("Hybrid connector deadline must be finite")
        if config.deadline_error_code not in _DEADLINE_ERROR_CODES:
            raise ValueError("Hybrid connector deadline error code is invalid")
    if vehicle.speed_mps <= 0.0 or vehicle.min_turn_radius_m <= 0.0:
        raise ValueError("Vehicle speed and minimum turn radius must be positive")
    if vehicle.distance_energy_wh_per_m < 0.0 or vehicle.turn_energy_wh_per_rad < 0.0:
        raise ValueError("Vehicle energy coefficients must be nonnegative")
    if free_space.navigable.is_empty:
        raise ValueError("Hybrid connector navigable geometry must not be empty")


def _state_key(point: Point2D, heading_rad: float, config: HybridConnectorConfig) -> Tuple[int, int, int]:
    row = int(math.floor(point.y / config.spatial_step_m + 0.5))
    col = int(math.floor(point.x / config.spatial_step_m + 0.5))
    bin_width = _TWO_PI / config.heading_bins
    heading_bin = int(math.floor(_normalize_angle(heading_rad) / bin_width + 0.5)) % config.heading_bins
    return row, col, heading_bin


def _search_key(
    node: _Node, config: HybridConnectorConfig
) -> Tuple[int, int, int, int]:
    return _state_key(node.point, node.heading_rad, config) + (
        _steering_rank(node.last_primitive),
    )


def _steering_rank(primitive: Optional[str]) -> int:
    return {"R": 0, "S": 1, "L": 2, None: 3}[primitive]


def _steering_value(primitive: str) -> int:
    return {"R": -1, "S": 0, "L": 1}[primitive]


def _ranking_current(
    current_mps: Point2D, config: HybridConnectorConfig
) -> Point2D:
    return (
        current_mps
        if config.ranking_current_mps is None
        else config.ranking_current_mps
    )


def _transition_cost(
    node: _Node,
    primitive: str,
    segment: Tuple[Point2D, ...],
    vehicle: VehicleSpec,
    current_mps: Point2D,
    config: HybridConnectorConfig,
) -> Optional[float]:
    points = (node.point,) + segment
    try:
        evaluate_path_cost(
            points,
            vehicle,
            current_mps,
            0.0,
            initial_heading_rad=node.heading_rad,
        )
        ranking_cost = evaluate_path_cost(
            points,
            vehicle,
            _ranking_current(current_mps, config),
            0.0,
            initial_heading_rad=node.heading_rad,
        )
    except SimulationError:
        return None
    steering_penalty = 0.0
    if node.last_primitive is not None:
        steering_penalty = config.steering_change_penalty * abs(
            _steering_value(primitive)
            - _steering_value(node.last_primitive)
        )
    result = ranking_cost.duration_s + ranking_cost.total_energy_wh + steering_penalty
    if not math.isfinite(result) or result < 0.0:
        return None
    return result


def _heuristic_cost(
    point: Point2D,
    goal: Point2D,
    vehicle: VehicleSpec,
    current_mps: Point2D,
) -> float:
    delta_x = goal.x - point.x
    delta_y = goal.y - point.y
    distance_m = math.hypot(delta_x, delta_y)
    if distance_m == 0.0:
        return 0.0
    goal_unit_x = delta_x / distance_m
    goal_unit_y = delta_y / distance_m
    current_norm = math.hypot(current_mps.x, current_mps.y)
    current_along_goal = (
        current_mps.x * goal_unit_x + current_mps.y * goal_unit_y
    )
    # Bound goal-axis progress over every possible unit heading.
    maximum_goal_progress_mps = vehicle.speed_mps + 0.5 * (
        current_along_goal + current_norm
    )
    optimistic_duration_s = distance_m / maximum_goal_progress_mps
    optimistic_energy_wh = (
        optimistic_duration_s
        * vehicle.distance_energy_wh_per_m
        * vehicle.speed_mps
    )
    return optimistic_duration_s + optimistic_energy_wh


def _sample_primitive(
    point: Point2D,
    heading_rad: float,
    primitive: str,
    radius_m: float,
    length_m: float,
    sample_step_m: float,
) -> Tuple[Point2D, ...]:
    sample_count = max(1, int(math.ceil(length_m / sample_step_m)))
    points = []
    for index in range(1, sample_count + 1):
        partial_length = length_m * index / sample_count
        if primitive == "S":
            next_point = Point2D(
                point.x + partial_length * math.cos(heading_rad),
                point.y + partial_length * math.sin(heading_rad),
            )
        else:
            signed_angle = partial_length / radius_m if primitive == "L" else -partial_length / radius_m
            center_x = point.x - radius_m * math.sin(heading_rad) if primitive == "L" else point.x + radius_m * math.sin(heading_rad)
            center_y = point.y + radius_m * math.cos(heading_rad) if primitive == "L" else point.y - radius_m * math.cos(heading_rad)
            next_heading = heading_rad + signed_angle
            if primitive == "L":
                next_point = Point2D(
                    center_x + radius_m * math.sin(next_heading),
                    center_y - radius_m * math.cos(next_heading),
                )
            else:
                next_point = Point2D(
                    center_x - radius_m * math.sin(next_heading),
                    center_y + radius_m * math.cos(next_heading),
                )
        points.append(next_point)
    return tuple(points)


def _advance_heading(
    heading_rad: float,
    primitive: str,
    radius_m: float,
    length_m: float,
) -> float:
    if primitive == "L":
        return _normalize_angle(heading_rad + length_m / radius_m)
    if primitive == "R":
        return _normalize_angle(heading_rad - length_m / radius_m)
    return _normalize_angle(heading_rad)


def _segment_is_navigable(
    start: Point2D, segment: Tuple[Point2D, ...], free_space: FreeSpaceModel
) -> bool:
    previous = start
    for point in segment:
        if not _point_is_navigable(point, free_space):
            return False
        if not free_space.navigable.covers(
            LineString(((previous.x, previous.y), (point.x, point.y)))
        ):
            return False
        previous = point
    return True


def _point_is_navigable(point: Point2D, free_space: FreeSpaceModel) -> bool:
    return bool(free_space.navigable.covers(Point(point.x, point.y)))


def _polyline_is_navigable(
    points: Tuple[Point2D, ...], free_space: FreeSpaceModel
) -> bool:
    return all(
        _segment_is_navigable(first, (second,), free_space)
        for first, second in zip(points, points[1:])
    )


def _reconstruct_points(node: _Node) -> Tuple[Point2D, ...]:
    segments: List[Tuple[Point2D, ...]] = []
    current: Optional[_Node] = node
    while current is not None and current.parent is not None:
        segments.append(current.segment_points)
        current = current.parent
    if current is None:
        raise RuntimeError("Hybrid connector node chain is incomplete")
    points: List[Point2D] = [current.point]
    for segment in reversed(segments):
        points.extend(segment)
    return tuple(points)


def _path_metrics(
    points: Tuple[Point2D, ...],
    start_heading_rad: float,
    vehicle: VehicleSpec,
    current_mps: Point2D,
) -> Optional[Tuple[float, float, float, float]]:
    try:
        cost = evaluate_path_cost(
            points,
            vehicle,
            current_mps,
            0.0,
            initial_heading_rad=_normalize_angle(start_heading_rad),
        )
    except SimulationError:
        return None
    return (
        cost.distance_m,
        cost.duration_s,
        cost.distance_energy_wh,
        cost.heading_change_rad,
    )


def _lattice_goal_terminal(
    node: _Node,
    goal: Pose2D,
    start_heading_rad: float,
    vehicle: VehicleSpec,
    free_space: FreeSpaceModel,
    current_mps: Point2D,
    config: HybridConnectorConfig,
    expansions: int,
) -> Optional[ConnectorResult]:
    """Accept one bounded forward lattice primitive, never a Dubins shot."""
    distance = _distance(node.point, goal.point)
    if distance <= _EPSILON or distance > max(config.goal_tolerance_m, config.spatial_step_m):
        return None
    straight = _straight_goal_terminal(
        node, goal, start_heading_rad, vehicle, free_space, current_mps, config, expansions
    )
    if straight is not None:
        return straight
    return _arc_goal_terminal(
        node, goal, start_heading_rad, vehicle, free_space, current_mps, config, expansions
    )


def _straight_goal_terminal(
    node: _Node,
    goal: Pose2D,
    start_heading_rad: float,
    vehicle: VehicleSpec,
    free_space: FreeSpaceModel,
    current_mps: Point2D,
    config: HybridConnectorConfig,
    expansions: int,
) -> Optional[ConnectorResult]:
    distance = _distance(node.point, goal.point)
    heading = math.atan2(goal.point.y - node.point.y, goal.point.x - node.point.x)
    heading_tolerance = min(
        math.pi / config.heading_bins,
        math.asin(min(1.0, config.sample_step_m / max(2.0 * vehicle.min_turn_radius_m, _EPSILON))),
    )
    lateral_offset = abs(math.sin(heading - node.heading_rad) * distance)
    if (
        math.cos(heading - node.heading_rad) <= 0.0
        or lateral_offset > config.spatial_step_m / 2.0
        or _angle_distance(heading, node.heading_rad) > heading_tolerance
        or _state_key(goal.point, heading, config)[2]
        != _state_key(goal.point, goal.heading_rad, config)[2]
    ):
        return None
    chord = _sample_straight(node.point, goal.point, config.sample_step_m)
    if not _segment_is_navigable(node.point, chord, free_space):
        return None
    points = _reconstruct_points(node) + chord
    if not _terminal_turn_is_feasible(points, vehicle):
        return None
    metrics = _path_metrics(points, start_heading_rad, vehicle, current_mps)
    if metrics is None:
        return None
    return ConnectorResult(
        points,
        metrics[0],
        metrics[1],
        metrics[2],
        metrics[3],
        expansions,
        False,
    )


def _arc_goal_terminal(
    node: _Node,
    goal: Pose2D,
    start_heading_rad: float,
    vehicle: VehicleSpec,
    free_space: FreeSpaceModel,
    current_mps: Point2D,
    config: HybridConnectorConfig,
    expansions: int,
) -> Optional[ConnectorResult]:
    """Solve one exact constant-curvature forward primitive in local coordinates."""
    dx_world = goal.point.x - node.point.x
    dy_world = goal.point.y - node.point.y
    cos_heading = math.cos(node.heading_rad)
    sin_heading = math.sin(node.heading_rad)
    local_x = cos_heading * dx_world + sin_heading * dy_world
    local_y = -sin_heading * dx_world + cos_heading * dy_world
    turn = _normalize_angle(goal.heading_rad - node.heading_rad)
    if turn <= _EPSILON:
        return None
    primitive = "L"
    if local_y < 0.0:
        primitive = "R"
        turn = _normalize_angle(node.heading_rad - goal.heading_rad)
    denominator = 2.0 * abs(local_y)
    if denominator <= _EPSILON:
        return None
    radius = (local_x * local_x + local_y * local_y) / denominator
    if not math.isfinite(radius) or radius + 1e-9 < vehicle.min_turn_radius_m:
        return None
    expected_x = radius * math.sin(turn)
    expected_y = radius * (1.0 - math.cos(turn))
    if primitive == "R":
        expected_y = -expected_y
    endpoint_tolerance = max(1e-8, config.sample_step_m * 1e-6)
    if (
        abs(local_x - expected_x) > endpoint_tolerance
        or abs(local_y - expected_y) > endpoint_tolerance
        or _angle_distance(
            goal.heading_rad,
            node.heading_rad + (turn if primitive == "L" else -turn),
        )
        > math.pi / config.heading_bins
    ):
        return None
    arc = _sample_primitive(
        node.point,
        node.heading_rad,
        primitive,
        radius,
        radius * turn,
        config.sample_step_m,
    )
    if not arc or not _segment_is_navigable(node.point, arc, free_space):
        return None
    points = _reconstruct_points(node) + arc[:-1] + (goal.point,)
    if not _terminal_turn_is_feasible(points, vehicle):
        return None
    metrics = _path_metrics(points, start_heading_rad, vehicle, current_mps)
    if metrics is None:
        return None
    return ConnectorResult(
        points,
        metrics[0],
        metrics[1],
        metrics[2],
        metrics[3],
        expansions,
        False,
    )


def _sample_straight(start: Point2D, goal: Point2D, sample_step_m: float) -> Tuple[Point2D, ...]:
    distance = _distance(start, goal)
    count = max(1, int(math.ceil(distance / sample_step_m)))
    return tuple(
        Point2D(
            start.x + (goal.x - start.x) * index / count,
            start.y + (goal.y - start.y) * index / count,
        )
        for index in range(1, count + 1)
    )


def _terminal_turn_is_feasible(points: Tuple[Point2D, ...], vehicle: VehicleSpec) -> bool:
    if len(points) < 3:
        return True
    first, middle, last = points[-3:]
    side_a = _distance(first, middle)
    side_b = _distance(middle, last)
    side_c = _distance(first, last)
    doubled_area = abs(
        (middle.x - first.x) * (last.y - first.y)
        - (middle.y - first.y) * (last.x - first.x)
    )
    if min(side_a, side_b, side_c) <= _EPSILON or doubled_area <= _EPSILON:
        return True
    radius = side_a * side_b * side_c / (2.0 * doubled_area)
    return radius + 0.05 >= vehicle.min_turn_radius_m


def _angle_distance(first: float, second: float) -> float:
    return abs((first - second + math.pi) % _TWO_PI - math.pi)


def _raise_budget(kind: str, expansions: int, elapsed_s: Optional[float] = None) -> None:
    details = {"budget": kind, "expansions": expansions}
    if elapsed_s is not None:
        details["elapsed_s"] = elapsed_s
    raise SimulationError(
        "HYBRID_TIMEOUT" if kind == "timeout" else "HYBRID_BUDGET_EXHAUSTED",
        f"Hybrid connector {kind} budget exhausted",
        details,
    )


def _check_deadline(
    config: HybridConnectorConfig,
    expansions: int,
    now_monotonic_s: Optional[float] = None,
) -> None:
    if config.deadline_monotonic_s is None:
        return
    now_s = time.monotonic() if now_monotonic_s is None else now_monotonic_s
    if now_s < config.deadline_monotonic_s:
        return
    raise SimulationError(
        config.deadline_error_code,
        "Whole planning deadline exhausted",
        {
            "deadline_monotonic_s": config.deadline_monotonic_s,
            "observed_monotonic_s": now_s,
            "expansions": expansions,
        },
    )


def _normalize_angle(angle_rad: float) -> float:
    return angle_rad % _TWO_PI


def _distance(first: Point2D, second: Point2D) -> float:
    return math.hypot(first.x - second.x, first.y - second.y)
