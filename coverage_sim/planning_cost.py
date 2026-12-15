"""Current-aware path cost integration and motion feasibility gates."""

import math
from dataclasses import dataclass, replace
from typing import Optional, Sequence, Tuple

from shapely.geometry import LineString, Point

from .errors import SimulationError
from .geometry import FreeSpaceModel, validate_polyline
from .models import Point2D, Scenario, VehicleSpec


_EPSILON = 1e-12
_TWO_PI = 2.0 * math.pi


def _no_deadline_check() -> None:
    pass


@dataclass(frozen=True)
class PathCost:
    distance_m: float
    duration_s: float
    distance_energy_wh: float
    turn_energy_wh: float
    sonar_energy_wh: float
    total_energy_wh: float
    heading_change_rad: float
    recovery_distance_m: float = 0.0
    recovery_duration_s: float = 0.0
    recovery_energy_wh: float = 0.0
    mission_duration_s: Optional[float] = None
    mission_total_energy_wh: Optional[float] = None

    def __post_init__(self) -> None:
        if self.mission_duration_s is None:
            object.__setattr__(self, "mission_duration_s", self.duration_s)
        if self.mission_total_energy_wh is None:
            object.__setattr__(
                self, "mission_total_energy_wh", self.total_energy_wh
            )


def current_at(scenario: Scenario, now_s: float) -> Point2D:
    """Return base current plus all current pulses active at ``now_s``."""
    _require_finite_number(now_s, "now_s")
    base = scenario.environment.base_current_mps
    _require_finite_point(base, "scenario base current")
    current_x = base.x
    current_y = base.y
    for event in scenario.events:
        if event.kind != "current_pulse":
            continue
        _require_finite_number(event.start_s, "current pulse start")
        _require_finite_number(event.end_s, "current pulse end")
        _require_finite_point(event.current_mps, "current pulse vector")
        if event.start_s <= now_s < event.end_s:
            current_x += event.current_mps.x
            current_y += event.current_mps.y
    _require_finite_number(current_x, "summed current x")
    _require_finite_number(current_y, "summed current y")
    return Point2D(current_x, current_y)


def evaluate_path_cost(
    points: Sequence[Point2D],
    vehicle: VehicleSpec,
    current_mps: Point2D,
    coverage_distance_m: float,
    *,
    initial_heading_rad: Optional[float] = None,
    deadline_check=None,
) -> PathCost:
    """Integrate route duration and energy over each nonzero sampled chord."""
    check_deadline = _validated_deadline_check(deadline_check)
    check_deadline()
    path = _validated_points(points, "path", check_deadline)
    _validate_vehicle(vehicle)
    _require_finite_point(current_mps, "current")
    _require_finite_number(coverage_distance_m, "coverage_distance_m")
    if coverage_distance_m < 0.0:
        raise ValueError("coverage_distance_m must be nonnegative")
    if initial_heading_rad is not None:
        _require_finite_number(initial_heading_rad, "initial_heading_rad")

    distance_m = 0.0
    duration_s = 0.0
    distance_energy_wh = 0.0
    heading_change_rad = 0.0
    previous_heading = initial_heading_rad
    for first, second in zip(path, path[1:]):
        check_deadline()
        segment_distance = _distance(first, second)
        if segment_distance == 0.0:
            continue
        unit_x = (second.x - first.x) / segment_distance
        unit_y = (second.y - first.y) / segment_distance
        ground_speed = vehicle.speed_mps + current_mps.x * unit_x + current_mps.y * unit_y
        if not math.isfinite(ground_speed) or ground_speed <= _EPSILON:
            raise SimulationError(
                "CURRENT_INFEASIBLE",
                "Along-track ground progress is non-positive",
                {"ground_speed_mps": ground_speed},
            )
        segment_heading = math.atan2(unit_y, unit_x)
        if previous_heading is not None:
            heading_change_rad += abs(_angle_difference(segment_heading, previous_heading))
        previous_heading = segment_heading
        distance_m += segment_distance
        duration_s += segment_distance / ground_speed
        distance_energy_wh += (
            segment_distance
            * vehicle.distance_energy_wh_per_m
            * vehicle.speed_mps
            / ground_speed
        )
        check_deadline()

    if coverage_distance_m > distance_m + _EPSILON:
        raise ValueError("coverage_distance_m cannot exceed sampled path distance")
    if distance_m <= _EPSILON:
        coverage_time_s = 0.0
    else:
        coverage_time_s = duration_s * coverage_distance_m / distance_m
    turn_energy_wh = heading_change_rad * vehicle.turn_energy_wh_per_rad
    sonar_energy_wh = vehicle.sonar_power_w * coverage_time_s / 3600.0
    total_energy_wh = distance_energy_wh + turn_energy_wh + sonar_energy_wh
    values = (
        distance_m,
        duration_s,
        distance_energy_wh,
        turn_energy_wh,
        sonar_energy_wh,
        total_energy_wh,
        heading_change_rad,
    )
    if not all(math.isfinite(value) for value in values):
        raise SimulationError("COST_INFEASIBLE", "Path cost is not finite")
    return PathCost(
        distance_m,
        duration_s,
        distance_energy_wh,
        turn_energy_wh,
        sonar_energy_wh,
        total_energy_wh,
        heading_change_rad,
    )


def validate_motion_path(
    points: Sequence[Point2D],
    vehicle: VehicleSpec,
    free_space: FreeSpaceModel,
    available_energy_wh: float,
    *,
    current_mps: Point2D = Point2D(0.0, 0.0),
    coverage_distance_m: float = 0.0,
    recovery_points: Sequence[Point2D] = (),
    additional_reserve_wh: float = 0.0,
    turn_radius_tolerance_m: float = 0.05,
    deadline_check=None,
    require_recovery: bool = True,
) -> PathCost:
    """Validate route geometry, curvature, and the selected mission terminal."""
    check_deadline = _validated_deadline_check(deadline_check)
    check_deadline()
    path = _validated_points(points, "path", check_deadline)
    recovery = _validated_points(recovery_points, "recovery path", check_deadline)
    _validate_vehicle(vehicle)
    _require_finite_number(available_energy_wh, "available_energy_wh")
    _require_finite_number(additional_reserve_wh, "additional_reserve_wh")
    _require_finite_number(turn_radius_tolerance_m, "turn_radius_tolerance_m")
    if type(require_recovery) is not bool:
        raise ValueError("require_recovery must be a bool")
    if available_energy_wh < 0.0:
        raise ValueError("available_energy_wh must be nonnegative")
    if additional_reserve_wh < 0.0:
        raise ValueError("additional_reserve_wh must be nonnegative")
    if turn_radius_tolerance_m < 0.0:
        raise ValueError("turn_radius_tolerance_m must be nonnegative")
    if free_space.navigable.is_empty:
        raise ValueError("navigable geometry must not be empty")

    check_deadline()
    _validate_navigable(path, free_space, "route", check_deadline)
    complete_recovery = (
        _recovery_path(path, recovery, vehicle.recovery)
        if require_recovery
        else ()
    )
    if require_recovery:
        _validate_navigable(
            complete_recovery, free_space, "recovery", check_deadline
        )
    _validate_turn_radius(
        _full_motion_polyline(path, complete_recovery),
        vehicle,
        turn_radius_tolerance_m,
        check_deadline,
    )
    check_deadline()
    mission_cost = evaluate_mission_cost(
        path,
        vehicle,
        current_mps,
        coverage_distance_m,
        recovery_points=complete_recovery,
        deadline_check=check_deadline,
        require_recovery=require_recovery,
    )
    check_deadline()
    required_energy_wh = (
        mission_cost.mission_total_energy_wh
        + vehicle.reserve_energy_wh
        + additional_reserve_wh
    )
    if not math.isfinite(required_energy_wh):
        raise SimulationError("ENERGY_INFEASIBLE", "Required energy is not finite")
    if required_energy_wh > available_energy_wh:
        raise SimulationError(
            "ENERGY_INFEASIBLE",
            "Route energy plus recovery and reserve exceeds available energy",
            {
                "available_energy_wh": available_energy_wh,
                "required_energy_wh": required_energy_wh,
                "route_energy_wh": mission_cost.total_energy_wh,
                "recovery_energy_wh": mission_cost.recovery_energy_wh,
                "reserve_energy_wh": vehicle.reserve_energy_wh,
                "additional_reserve_wh": additional_reserve_wh,
            },
        )
    return mission_cost


def evaluate_mission_cost(
    points: Sequence[Point2D],
    vehicle: VehicleSpec,
    current_mps: Point2D,
    coverage_distance_m: float,
    *,
    recovery_points: Sequence[Point2D] = (),
    deadline_check=None,
    require_recovery: bool = True,
) -> PathCost:
    """Store route-only diagnostics and route-plus-recovery objective totals."""
    check_deadline = _validated_deadline_check(deadline_check)
    check_deadline()
    path = _validated_points(points, "path", check_deadline)
    recovery = _validated_points(recovery_points, "recovery path", check_deadline)
    if type(require_recovery) is not bool:
        raise ValueError("require_recovery must be a bool")
    route_cost = evaluate_path_cost(
        path,
        vehicle,
        current_mps,
        coverage_distance_m,
        deadline_check=check_deadline,
    )
    if not require_recovery:
        return route_cost
    complete_recovery = _recovery_path(path, recovery, vehicle.recovery)
    recovery_cost = evaluate_path_cost(
        complete_recovery,
        vehicle,
        current_mps,
        0.0,
        initial_heading_rad=_last_nonzero_heading(path),
        deadline_check=check_deadline,
    )
    check_deadline()
    return replace(
        route_cost,
        recovery_distance_m=recovery_cost.distance_m,
        recovery_duration_s=recovery_cost.duration_s,
        recovery_energy_wh=recovery_cost.total_energy_wh,
        mission_duration_s=route_cost.duration_s + recovery_cost.duration_s,
        mission_total_energy_wh=(
            route_cost.total_energy_wh + recovery_cost.total_energy_wh
        ),
    )


def _validated_points(
    points: Sequence[Point2D],
    label: str,
    deadline_check=_no_deadline_check,
) -> Tuple[Point2D, ...]:
    try:
        path = tuple(points)
    except TypeError as error:
        raise ValueError(f"{label} must be a sequence of Point2D values") from error
    for point in path:
        deadline_check()
        _require_finite_point(point, label)
        deadline_check()
    return path


def _validate_vehicle(vehicle: VehicleSpec) -> None:
    values = (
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
    )
    for value in values:
        _require_finite_number(value, "vehicle field")
    if (
        vehicle.speed_mps <= 0.0
        or vehicle.sonar_swath_m <= 0.0
        or vehicle.min_turn_radius_m <= 0.0
    ):
        raise ValueError("vehicle speed, sonar swath, and minimum turn radius must be positive")
    if (
        vehicle.initial_energy_wh < 0.0
        or vehicle.distance_energy_wh_per_m < 0.0
        or vehicle.turn_energy_wh_per_rad < 0.0
        or vehicle.sonar_power_w < 0.0
        or vehicle.transmit_power_w < 0.0
        or vehicle.reserve_energy_wh < 0.0
    ):
        raise ValueError("vehicle energy fields must be nonnegative")


def _validate_navigable(
    points: Tuple[Point2D, ...],
    free_space: FreeSpaceModel,
    label: str,
    deadline_check=_no_deadline_check,
) -> None:
    if validate_polyline(points, free_space.navigable, deadline_check=deadline_check):
        return
    # Preserve the detailed sample/chord failure reason on rejection.
    for point in points:
        deadline_check()
        if not free_space.navigable.covers(Point(point.x, point.y)):
            raise SimulationError(
                "MOTION_GEOMETRY_INFEASIBLE", f"{label} sample is outside navigable free space"
            )
        deadline_check()
    for first, second in zip(points, points[1:]):
        deadline_check()
        if not free_space.navigable.covers(LineString(((first.x, first.y), (second.x, second.y)))):
            raise SimulationError(
                "MOTION_GEOMETRY_INFEASIBLE", f"{label} chord leaves navigable free space"
            )
        deadline_check()


def _recovery_path(
    path: Tuple[Point2D, ...], recovery: Tuple[Point2D, ...], target: Point2D
) -> Tuple[Point2D, ...]:
    if recovery:
        if path and recovery[0] != path[-1]:
            recovery = (path[-1],) + recovery
        if recovery[-1] != target:
            recovery = recovery + (target,)
        return recovery
    if not path:
        return ()
    if path[-1] == target:
        return (path[-1],)
    return (path[-1], target)


def _full_motion_polyline(
    path: Tuple[Point2D, ...], recovery: Tuple[Point2D, ...]
) -> Tuple[Point2D, ...]:
    if not path:
        return recovery
    if not recovery:
        return path
    if path[-1] == recovery[0]:
        return path + recovery[1:]
    return path + recovery


def _validate_turn_radius(
    points: Tuple[Point2D, ...],
    vehicle: VehicleSpec,
    tolerance_m: float,
    deadline_check=_no_deadline_check,
) -> None:
    minimum_radius_m = vehicle.min_turn_radius_m - tolerance_m
    for first, second, third in zip(points, points[1:], points[2:]):
        deadline_check()
        radius_m = _circumradius(first, second, third)
        if radius_m is not None and radius_m + _EPSILON < minimum_radius_m:
            raise SimulationError(
                "TURN_RADIUS_INFEASIBLE",
                "Sampled path turn radius is below the vehicle minimum",
                {"radius_m": radius_m, "minimum_radius_m": minimum_radius_m},
            )
        deadline_check()


def _validated_deadline_check(deadline_check):
    if deadline_check is None:
        return _no_deadline_check
    if not callable(deadline_check):
        raise ValueError("deadline_check must be callable")
    return deadline_check


def _circumradius(first: Point2D, second: Point2D, third: Point2D) -> Optional[float]:
    first_length = _distance(first, second)
    second_length = _distance(second, third)
    chord_length = _distance(first, third)
    doubled_area = abs(
        (second.x - first.x) * (third.y - first.y)
        - (second.y - first.y) * (third.x - first.x)
    )
    if first_length == 0.0 or second_length == 0.0:
        return None
    if doubled_area == 0.0:
        direction_dot = (
            (second.x - first.x) * (third.x - second.x)
            + (second.y - first.y) * (third.y - second.y)
        )
        return 0.0 if direction_dot < 0.0 else None
    return first_length * second_length * chord_length / (2.0 * doubled_area)


def _last_nonzero_heading(points: Tuple[Point2D, ...]) -> Optional[float]:
    for first, second in zip(reversed(points[:-1]), reversed(points[1:])):
        distance_m = _distance(first, second)
        if distance_m != 0.0:
            return math.atan2(second.y - first.y, second.x - first.x)
    return None


def _require_finite_point(point: Point2D, label: str) -> None:
    try:
        _require_finite_number(point.x, f"{label}.x")
        _require_finite_number(point.y, f"{label}.y")
    except AttributeError as error:
        raise ValueError(f"{label} must contain Point2D values") from error


def _require_finite_number(value: float, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be finite")


def _angle_difference(first: float, second: float) -> float:
    return (first - second + math.pi) % _TWO_PI - math.pi


def _distance(first: Point2D, second: Point2D) -> float:
    return math.hypot(first.x - second.x, first.y - second.y)
