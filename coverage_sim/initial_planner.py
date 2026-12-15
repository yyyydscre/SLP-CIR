"""Initial heterogeneous coverage sweep planning."""

import math
import time
from dataclasses import dataclass, replace
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
from shapely.geometry import LineString, Point, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from .coverage_cells import (
    Segment2D,
    SweepCell,
    build_cell_variants,
    decompose_sweep_cells,
    fit_sweep_cells_to_motion_domain,
    generate_sweep_segments,
)
from .coverage_closure import (
    CoverageClosureConfig,
    CoverageClosureRequest,
    close_coverage,
    coverage_footprint,
    coverage_ratio,
)
from .ara_star import LatticeConnectorResult
from .dubins import Pose2D, shortest_collision_free_dubins
from .errors import SimulationError
from .geometry import (
    CellIndex,
    FreeSpaceModel,
    GridGeometry,
    astar_grid,
    validate_polyline,
)
from .hierarchical_planner import (
    HierarchicalPlanRequest,
    HierarchicalPlannerConfig,
    HierarchicalRouteCandidate,
    plan_hierarchical_route,
    order_cell_variants,
)
from .hybrid_connector import HybridConnectorConfig, plan_hybrid_connector
from .models import Point2D, Scenario, VehicleSpec
from .partition import PartitionResult
from .planning_authority import planning_authority, vehicle_motion_signature_without_id
from .planning_cost import current_at, evaluate_path_cost, validate_motion_path
from .lattice_connector import connect_initial
from .state_lattice import LazyForwardLattice


_HIERARCHICAL_SWEEP_ANGLES = tuple(range(0, 180, 15))
_TERMINAL_CLEANUP_OPTIMIZATION_BUDGET_S = 2.0


@dataclass(frozen=True)
class RoutePlan:
    vehicle_id: str
    assigned_cells: Tuple[CellIndex, ...]
    waypoints: Tuple[Point2D, ...]
    sweep_angle_deg: int
    lane_spacing_m: float
    distance_m: float
    transit_distance_m: float
    turn_count: int
    estimated_energy_wh: float
    planner_name: str = "multi-angle-grid"
    assigned_coverage_ratio: float = 1.0
    heading_change_rad: float = 0.0
    connector_expansions: int = 0
    cell_order: Tuple[Tuple[str, int], ...] = ()
    estimated_duration_s: float = 0.0
    route_energy_wh: float = 0.0
    recovery_duration_s: float = 0.0
    recovery_energy_wh: float = 0.0
    raw_coverage_cell_count: int = 0
    cleanup_coverage_cell_count: int = 0
    coverage_closure_rounds: int = 0
    residual_area_m2: float = 0.0
    lattice_cache_hits: int = 0
    lattice_cache_misses: int = 0
    first_incumbent_latency_s: float = 0.0
    final_planning_latency_s: float = 0.0
    recovery_waypoints: Tuple[Point2D, ...] = ()
    coverage_cells: Tuple[SweepCell, ...] = ()


@dataclass(frozen=True)
class _InitialRecoveryPath:
    points: Tuple[Point2D, ...]
    length_m: float
    new_expansions: int = 0


def smooth_with_turn_radius(
    points: Sequence[Point2D],
    radius_m: float,
    sample_step_m: float,
) -> Tuple[Point2D, ...]:
    clean = _deduplicate(points)
    if len(clean) < 3 or radius_m <= 0:
        return clean
    result: List[Point2D] = [clean[0]]
    for index in range(1, len(clean) - 1):
        fillet = _fillet_points(
            clean[index - 1],
            clean[index],
            clean[index + 1],
            radius_m,
            sample_step_m,
        )
        if fillet is None:
            result.append(clean[index])
            continue
        for point in fillet:
            if _distance(result[-1], point) > 1e-8:
                result.append(point)
    if _distance(result[-1], clean[-1]) > 1e-8:
        result.append(clean[-1])
    return _deduplicate(result)


def polyline_min_turn_radius(points: Sequence[Point2D]) -> float:
    clean = _deduplicate(points)
    minimum = math.inf
    for first, middle, last in zip(clean, clean[1:], clean[2:]):
        side_a = _distance(first, middle)
        side_b = _distance(middle, last)
        side_c = _distance(first, last)
        cross = abs(
            (middle.x - first.x) * (last.y - first.y)
            - (middle.y - first.y) * (last.x - first.x)
        )
        if min(side_a, side_b, side_c) <= 1e-9 or cross <= 1e-8:
            continue
        radius = side_a * side_b * side_c / (2.0 * cross)
        minimum = min(minimum, radius)
    return minimum


def plan_initial_routes(
    scenario: Scenario,
    free_space: FreeSpaceModel,
    grid: GridGeometry,
    partition: PartitionResult,
) -> Mapping[str, RoutePlan]:
    deadline_monotonic_s = (
        time.monotonic() + scenario.coverage_planner.initial_plan_budget_s
    )
    _check_initial_deadline(deadline_monotonic_s)
    method = scenario.coverage_planner.method
    if _uses_lattice_planner(scenario):
        return _plan_lattice_routes(
            scenario,
            free_space,
            grid,
            partition,
            angles=tuple(range(0, 180, 15)),
            planner_name=method,
            deadline_monotonic_s=deadline_monotonic_s,
        )
    if method in {
        "multi-angle-hybrid",
        "hierarchical-hybrid",
        "fixed-sweep-hybrid",
    }:
        return _plan_hierarchical_routes(
            scenario,
            free_space,
            grid,
            partition,
            angles=(0,) if method == "fixed-sweep-hybrid" else _HIERARCHICAL_SWEEP_ANGLES,
            planner_name=method,
            deadline_monotonic_s=deadline_monotonic_s,
        )
    if method == "fixed-sweep-grid":
        return _plan_grid_routes(
            scenario,
            free_space,
            grid,
            partition,
            angles=(0,),
            planner_name=method,
            deadline_monotonic_s=deadline_monotonic_s,
        )
    if method != "multi-angle-grid":
        raise SimulationError(
            "INITIAL_PLANNER_UNAVAILABLE",
            "Unsupported initial coverage planner",
            {"method": method},
        )
    return _plan_grid_routes(
        scenario,
        free_space,
        grid,
        partition,
        angles=tuple(range(0, 180, 15)),
        planner_name=method,
        deadline_monotonic_s=deadline_monotonic_s,
    )


def _uses_lattice_planner(scenario: Scenario) -> bool:
    return scenario.coverage_planner.method in {
        "coverage-closure-lattice",
        "coverage-closure-incremental",
        "coverage-closure-ara-replan",
    }


def _initial_angle_budget_s(
    assigned_area_m2: float,
    connector_timeout_s: float,
) -> float:
    base_budget_s = max(8.0, min(45.0, 4.5 * connector_timeout_s))
    area_scale = max(1.0, assigned_area_m2 / 8_000.0)
    return min(180.0, base_budget_s * area_scale)


def _plan_lattice_routes(
    scenario: Scenario,
    free_space: FreeSpaceModel,
    grid: GridGeometry,
    partition: PartitionResult,
    *,
    angles: Sequence[int],
    planner_name: str,
    deadline_monotonic_s: float,
) -> Mapping[str, RoutePlan]:
    """Plan coverage-closed routes using one ARA* lattice per motion authority."""
    if tuple(angles) != tuple(range(0, 180, 15)):
        raise ValueError("lattice initial planning requires twelve 15-degree sweep angles")
    if scenario.coverage_planner.heading_bins != 24:
        raise ValueError("lattice initial planning requires exactly 24 heading bins")
    started = time.monotonic()
    current = current_at(scenario, 0.0)
    lattices = {}
    routes = {}
    for vehicle in tuple(sorted(scenario.vehicles, key=lambda item: item.id)):
        _check_initial_deadline(deadline_monotonic_s)
        authority = planning_authority(scenario, grid, vehicle, 0, 0)
        lattice_key = (
            authority.normalized_geometry_hash,
            authority.grid_fingerprint,
            vehicle_motion_signature_without_id(vehicle),
        )
        lattice = lattices.get(lattice_key)
        if lattice is None:
            lattice = LazyForwardLattice(
                authority, vehicle, free_space, grid, heading_bins=24, sample_step_m=0.5
            )
            lattices[lattice_key] = lattice
        assigned_cells = partition.cells_by_vehicle[vehicle.id]
        assigned_area = _cells_to_area(grid, assigned_cells).intersection(
            free_space.navigable
        )
        lane_spacing_m = vehicle.sonar_swath_m * (1.0 - scenario.environment.lane_overlap_fraction)
        cache = _InitialLatticeConnectorCache(
            lattice,
            current,
            deadline_monotonic_s,
            scenario.coverage_planner.connector_timeout_s,
        )
        drafts = []
        candidate_failures = []
        for angle_deg in angles:
            _check_initial_deadline(deadline_monotonic_s)
            # A geometrically bad sweep angle must not consume the whole
            # fleet-level offline budget. Keep a valid incumbent angle while
            # bounding each exploratory closure attempt independently.
            angle_deadline = min(
                deadline_monotonic_s,
                time.monotonic()
                + _initial_angle_budget_s(
                    assigned_area.area,
                    scenario.coverage_planner.connector_timeout_s,
                ),
            )
            try:
                draft = _prepare_lattice_angle(
                    vehicle, assigned_area, angle_deg, lane_spacing_m,
                    free_space, grid, current, lattice, angle_deadline,
                    scenario.coverage_planner.exact_cell_limit,
                    scenario.coverage_planner.beam_width,
                )
            except SimulationError as error:
                if (
                    error.code
                    in {"COVERAGE_CLOSURE_STALLED", "INITIAL_PLAN_DEADLINE_EXHAUSTED"}
                    and time.monotonic() < deadline_monotonic_s
                ):
                    candidate_failures.append(
                        {
                            "angle_deg": angle_deg,
                            "stage": "coverage_closure",
                            "code": error.code,
                            "details": error.details,
                        }
                    )
                    continue
                raise
            if draft is not None:
                drafts.append(draft)
            else:
                candidate_failures.append(
                    {
                        "angle_deg": angle_deg,
                        "stage": "cell_order",
                        "code": "NO_FEASIBLE_ORDER",
                    }
                )
        route = None
        for draft in sorted(
            drafts,
            key=lambda item: (
                item.estimated_duration_s,
                item.angle_deg,
                tuple((variant.cell_id, variant.orientation) for variant in item.ordered),
            ),
        ):
            _check_initial_deadline(deadline_monotonic_s)
            assembly_diagnostics = []
            route = _assemble_lattice_angle(
                vehicle=vehicle,
                assigned_cells=assigned_cells,
                draft=draft,
                free_space=free_space,
                current_mps=current,
                cache=cache,
                planner_name=planner_name,
                diagnostics=assembly_diagnostics,
            )
            if route is None:
                candidate_failures.append(
                    {
                        "angle_deg": draft.angle_deg,
                        "stage": "route_assembly",
                        "code": "NO_FEASIBLE_ROUTE_OR_RECOVERY",
                        "details": tuple(assembly_diagnostics),
                    }
                )
                exact_draft = _reorder_lattice_draft_with_certified_connectors(
                    draft,
                    vehicle,
                    current,
                    cache,
                    deadline_monotonic_s,
                    scenario.coverage_planner.exact_cell_limit,
                    scenario.coverage_planner.beam_width,
                )
                if exact_draft is not None:
                    exact_diagnostics = []
                    route = _assemble_lattice_angle(
                        vehicle=vehicle,
                        assigned_cells=assigned_cells,
                        draft=exact_draft,
                        free_space=free_space,
                        current_mps=current,
                        cache=cache,
                        planner_name=planner_name,
                        diagnostics=exact_diagnostics,
                    )
                    if route is not None:
                        draft = exact_draft
                    else:
                        candidate_failures.append(
                            {
                                "angle_deg": draft.angle_deg,
                                "stage": "exact_route_assembly",
                                "code": "NO_FEASIBLE_ROUTE_OR_RECOVERY",
                                "details": tuple(exact_diagnostics),
                            }
                        )
            if route is not None:
                try:
                    route = _certify_lattice_assigned_cells(
                        route,
                        vehicle,
                        free_space,
                        grid,
                        current,
                        cache,
                        deadline_monotonic_s,
                    )
                except SimulationError as error:
                    if _is_initial_resource_exhaustion(error):
                        raise
                    candidate_failures.append(
                        {
                            "angle_deg": draft.angle_deg,
                            "stage": "assigned_cell_certification",
                            "code": error.code,
                            "details": error.details,
                        }
                    )
                    route = None
                if route is not None:
                    break
        if route is None:
            raise SimulationError(
                "INITIAL_ROUTE_INFEASIBLE",
                "No sweep angle passes the lattice initial-route hard gates",
                {
                    "vehicle_id": vehicle.id,
                    "attempted_angles": tuple(angles),
                    "prepared_draft_count": len(drafts),
                    "candidate_failures": tuple(candidate_failures),
                },
            )
        routes[vehicle.id] = route
    elapsed = max(0.0, time.monotonic() - started)
    return {
        vehicle_id: replace(
            route,
            lattice_cache_hits=lattices[_lattice_key_for_route(route, scenario, grid)].geometry_cache_statistics[0],
            lattice_cache_misses=lattices[_lattice_key_for_route(route, scenario, grid)].geometry_cache_statistics[1],
            final_planning_latency_s=elapsed,
        )
        for vehicle_id, route in routes.items()
    }


def _lattice_key_for_route(route, scenario, grid):
    vehicle = next(item for item in scenario.vehicles if item.id == route.vehicle_id)
    authority = planning_authority(scenario, grid, vehicle, 0, 0)
    return (
        authority.normalized_geometry_hash,
        authority.grid_fingerprint,
        vehicle_motion_signature_without_id(vehicle),
    )


@dataclass
class _InitialLatticeConnectorCache:
    lattice: LazyForwardLattice
    current_mps: Point2D
    deadline_monotonic_s: float
    connector_timeout_s: float = 1.0
    values: Dict[Tuple[Pose2D, Pose2D], object] = None
    hits: int = 0
    misses: int = 0

    def __post_init__(self) -> None:
        self.values = {} if self.values is None else self.values

    def get(self, start: Pose2D, goal: Pose2D):
        key = (start, goal)
        if key in self.values:
            self.hits += 1
            return self.values[key]
        self.misses += 1
        connector_deadline_s = min(
            self.deadline_monotonic_s,
            time.monotonic() + self.connector_timeout_s,
        )
        try:
            result = connect_initial(
                self.lattice, start, goal, self.current_mps,
                deadline_monotonic_s=connector_deadline_s,
            )
        except SimulationError as error:
            if error.code not in {
                "INITIAL_CONNECTOR_INFEASIBLE",
                "INITIAL_PLAN_DEADLINE_EXHAUSTED",
            }:
                raise
            if time.monotonic() >= self.deadline_monotonic_s:
                raise
            result = self._hybrid_fallback(start, goal)
        if (
            result is None
            or not result.points
            or result.points[0] != start.point
            or result.points[-1] != goal.point
        ):
            result = self._hybrid_fallback(start, goal)
        if result is None or not result.points or result.points[0] != start.point or result.points[-1] != goal.point:
            self.values[key] = None
            return None
        self.values[key] = result
        return result

    def _hybrid_fallback(self, start: Pose2D, goal: Pose2D):
        required = ("vehicle", "free_space", "grid", "heading_bins")
        if any(not hasattr(self.lattice, name) for name in required):
            return None
        started = time.perf_counter()
        try:
            result = plan_hybrid_connector(
                start,
                goal,
                self.lattice.vehicle,
                self.lattice.free_space,
                self.current_mps,
                HybridConnectorConfig(
                    spatial_step_m=self.lattice.grid.resolution_m,
                    heading_bins=self.lattice.heading_bins,
                    max_expansions=50000,
                    timeout_s=min(30.0, 3.0 * self.connector_timeout_s),
                    use_dubins_shot=True,
                    ranking_current_mps=self.current_mps,
                    deadline_monotonic_s=self.deadline_monotonic_s,
                    deadline_error_code="INITIAL_PLAN_DEADLINE_EXHAUSTED",
                ),
            )
        except SimulationError as error:
            if error.code == "INITIAL_PLAN_DEADLINE_EXHAUSTED":
                raise
            return None
        elapsed = time.perf_counter() - started
        return LatticeConnectorResult(
            points=result.points,
            length_m=result.length_m,
            duration_s=result.duration_s,
            propulsion_energy_wh=result.propulsion_energy_wh,
            heading_change_rad=result.heading_change_rad,
            passes=(),
            workspace_type="hybrid-fallback",
            workspace_id="initial-hybrid-fallback",
            cache_hit=False,
            reused_expansions=0,
            new_expansions=result.expansions,
            first_incumbent_latency_s=elapsed,
            final_latency_s=elapsed,
        )


@dataclass(frozen=True)
class _LatticeAngleDraft:
    angle_deg: int
    lane_spacing_m: float
    closure: object
    ordered: tuple
    estimated_duration_s: float


def _prepare_lattice_angle(
    vehicle: VehicleSpec,
    assigned_area: BaseGeometry,
    angle_deg: int,
    lane_spacing_m: float,
    free_space: FreeSpaceModel,
    grid: GridGeometry,
    current_mps: Point2D,
    lattice: LazyForwardLattice,
    deadline_monotonic_s: float,
    exact_cell_limit: int,
    beam_width: int,
) -> _LatticeAngleDraft:
    try:
        closure = _close_lattice_coverage(
            vehicle=vehicle,
            assigned_area=assigned_area,
            angle_deg=angle_deg,
            lane_spacing_m=lane_spacing_m,
            free_space=free_space,
            grid=grid,
            deadline_monotonic_s=deadline_monotonic_s,
        )
    except SimulationError as error:
        if error.code == "COVERAGE_CLOSURE_STALLED" and time.monotonic() < deadline_monotonic_s:
            return None
        raise
    if closure.coverage_ratio < 0.995 or not closure.cells:
        return None

    def transition_cost(pose: Pose2D, variant) -> float:
        _check_initial_deadline(deadline_monotonic_s)
        return _estimate_lattice_variant_duration(
            lattice,
            pose,
            variant,
            vehicle,
            current_mps,
        )

    def terminal_cost(pose: Pose2D) -> float:
        _check_initial_deadline(deadline_monotonic_s)
        goal_heading = pose.heading_rad if pose.point == vehicle.recovery else math.atan2(
            vehicle.recovery.y - pose.point.y, vehicle.recovery.x - pose.point.x
        )
        return _estimate_lattice_connection_duration(
            lattice,
            pose,
            Pose2D(vehicle.recovery, goal_heading),
            vehicle,
            current_mps,
        )

    try:
        ordered = order_cell_variants(
            closure.cells, Pose2D(vehicle.start, 0.0), transition_cost,
            exact_cell_limit=exact_cell_limit,
            beam_width=beam_width,
            terminal_cost=terminal_cost,
        )
    except SimulationError as error:
        if error.code == "INITIAL_PLAN_DEADLINE_EXHAUSTED":
            raise
        return None
    except ValueError:
        return None
    return _LatticeAngleDraft(
        angle_deg=angle_deg,
        lane_spacing_m=lane_spacing_m,
        closure=closure,
        ordered=ordered,
        estimated_duration_s=_estimate_ordered_lattice_duration(
            lattice,
            Pose2D(vehicle.start, 0.0),
            ordered,
            vehicle,
            current_mps,
        ),
    )


def _assemble_lattice_angle(
    *,
    vehicle: VehicleSpec,
    assigned_cells: Tuple[CellIndex, ...],
    draft: _LatticeAngleDraft,
    free_space: FreeSpaceModel,
    current_mps: Point2D,
    cache: _InitialLatticeConnectorCache,
    planner_name: str,
    diagnostics=None,
) -> RoutePlan:
    if diagnostics is None:
        diagnostics = []
    closure = draft.closure
    ordered = draft.ordered
    route = [vehicle.start]
    pose = Pose2D(vehicle.start, 0.0)
    transit_distance_m = 0.0
    coverage_distance_m = 0.0
    expansions = 0
    first_latency = math.inf
    for variant in ordered:
        for segment_index, (segment_start, segment_end) in enumerate(
            zip(variant.points[::2], variant.points[1::2])
        ):
            heading = math.atan2(segment_end.y - segment_start.y, segment_end.x - segment_start.x)
            connector = cache.get(pose, Pose2D(segment_start, heading))
            if connector is None:
                diagnostics.append(
                    {
                        "reason": "coverage_connector_unavailable",
                        "cell_id": variant.cell_id,
                        "segment_index": segment_index,
                        "from": (pose.point.x, pose.point.y),
                        "to": (segment_start.x, segment_start.y),
                    }
                )
                return None
            route.extend(connector.points[1:])
            route.append(segment_end)
            transit_distance_m += connector.length_m
            coverage_distance_m += _distance(segment_start, segment_end)
            expansions += connector.new_expansions
            first_latency = min(first_latency, connector.first_incumbent_latency_s)
            pose = Pose2D(segment_end, heading)
    recovery_heading = pose.heading_rad if pose.point == vehicle.recovery else math.atan2(
        vehicle.recovery.y - pose.point.y, vehicle.recovery.x - pose.point.x
    )
    recovery = cache.get(pose, Pose2D(vehicle.recovery, recovery_heading))
    if recovery is None:
        diagnostics.append(
            {
                "reason": "recovery_connector_unavailable",
                "from": (pose.point.x, pose.point.y),
                "to": (vehicle.recovery.x, vehicle.recovery.y),
            }
        )
        return None
    try:
        cost = validate_motion_path(
            route, vehicle, free_space, vehicle.initial_energy_wh,
            current_mps=current_mps, coverage_distance_m=coverage_distance_m,
            recovery_points=recovery.points,
        )
    except (SimulationError, ValueError) as error:
        diagnostics.append(
            {
                "reason": "motion_validation_failed",
                "code": getattr(error, "code", type(error).__name__),
                "details": getattr(error, "details", {}),
            }
        )
        return None
    if cost.mission_total_energy_wh + vehicle.reserve_energy_wh > vehicle.initial_energy_wh + 1e-9:
        diagnostics.append(
            {
                "reason": "energy_reserve_infeasible",
                "mission_total_energy_wh": cost.mission_total_energy_wh,
                "reserve_energy_wh": vehicle.reserve_energy_wh,
                "initial_energy_wh": vehicle.initial_energy_wh,
            }
        )
        return None
    return RoutePlan(
        vehicle.id,
        assigned_cells,
        tuple(route),
        draft.angle_deg,
        draft.lane_spacing_m,
        cost.distance_m, transit_distance_m,
        sum(angle > math.radians(5.0) for angle in _turn_angles(route)),
        cost.mission_total_energy_wh, planner_name=planner_name,
        assigned_coverage_ratio=closure.coverage_ratio,
        heading_change_rad=cost.heading_change_rad,
        connector_expansions=expansions + recovery.new_expansions,
        cell_order=tuple((item.cell_id, item.orientation) for item in ordered),
        estimated_duration_s=cost.mission_duration_s,
        route_energy_wh=cost.total_energy_wh,
        recovery_duration_s=cost.recovery_duration_s,
        recovery_energy_wh=cost.recovery_energy_wh,
        raw_coverage_cell_count=closure.raw_cell_count,
        cleanup_coverage_cell_count=closure.cleanup_cell_count,
        coverage_closure_rounds=len(closure.rounds) - 1,
        residual_area_m2=closure.residual.area,
        lattice_cache_hits=cache.hits,
        lattice_cache_misses=cache.misses,
        first_incumbent_latency_s=0.0 if first_latency == math.inf else first_latency,
        recovery_waypoints=recovery.points,
        coverage_cells=closure.cells,
    )


def _reorder_lattice_draft_with_certified_connectors(
    draft: _LatticeAngleDraft,
    vehicle: VehicleSpec,
    current_mps: Point2D,
    cache: _InitialLatticeConnectorCache,
    deadline_monotonic_s: float,
    exact_cell_limit: int,
    beam_width: int,
):
    """Retry a rejected heuristic order using physically certified transitions."""

    def transition_cost(pose, variant):
        _check_initial_deadline(deadline_monotonic_s)
        return _certified_lattice_variant_duration(
            cache, pose, variant, vehicle, current_mps
        )

    def terminal_cost(pose):
        _check_initial_deadline(deadline_monotonic_s)
        goal_heading = (
            pose.heading_rad
            if pose.point == vehicle.recovery
            else math.atan2(
                vehicle.recovery.y - pose.point.y,
                vehicle.recovery.x - pose.point.x,
            )
        )
        connector = cache.get(
            pose, Pose2D(vehicle.recovery, goal_heading)
        )
        return math.inf if connector is None else connector.duration_s

    try:
        ordered = order_cell_variants(
            draft.closure.cells,
            Pose2D(vehicle.start, 0.0),
            transition_cost,
            exact_cell_limit=exact_cell_limit,
            beam_width=beam_width,
            terminal_cost=terminal_cost,
        )
    except (SimulationError, ValueError):
        return None
    duration_s = 0.0
    pose = Pose2D(vehicle.start, 0.0)
    for variant in ordered:
        value = _certified_lattice_variant_duration(
            cache, pose, variant, vehicle, current_mps
        )
        if not math.isfinite(value):
            return None
        duration_s += value
        pose = Pose2D(variant.points[-1], variant.end_heading_rad)
    terminal_s = terminal_cost(pose)
    if not math.isfinite(terminal_s):
        return None
    return replace(
        draft,
        ordered=ordered,
        estimated_duration_s=duration_s + terminal_s,
    )


def _certified_lattice_variant_duration(
    cache,
    pose,
    variant,
    vehicle,
    current_mps,
):
    total = 0.0
    current_pose = pose
    for segment_start, segment_end in zip(
        variant.points[::2], variant.points[1::2]
    ):
        heading = math.atan2(
            segment_end.y - segment_start.y,
            segment_end.x - segment_start.x,
        )
        connector = cache.get(
            current_pose, Pose2D(segment_start, heading)
        )
        if connector is None:
            return math.inf
        segment_cost = evaluate_path_cost(
            (segment_start, segment_end),
            vehicle,
            current_mps,
            _distance(segment_start, segment_end),
        )
        total += connector.duration_s + segment_cost.duration_s
        current_pose = Pose2D(segment_end, heading)
    return total


def _close_lattice_coverage(
    *,
    vehicle: VehicleSpec,
    assigned_area: BaseGeometry,
    angle_deg: int,
    lane_spacing_m: float,
    free_space: FreeSpaceModel,
    grid: GridGeometry,
    deadline_monotonic_s: float,
):
    # Keep sweep endpoints far enough inside the motion domain to permit a
    # forward-only turn.  Continuous closure is measured over water reachable
    # by the sonar from that domain; the paper's full free-grid metric is
    # certified separately by _certify_lattice_assigned_cells.
    centerline_clearance_m = (
        vehicle.min_turn_radius_m + grid.resolution_m / 2.0
    )
    centerline_domain = free_space.navigable.buffer(-centerline_clearance_m)
    if centerline_domain.is_empty:
        centerline_domain = free_space.navigable
    sensor_reachable_area = assigned_area.intersection(
        centerline_domain.buffer(vehicle.sonar_swath_m / 2.0)
    )
    if sensor_reachable_area.is_empty:
        sensor_reachable_area = assigned_area
    raw_cells = decompose_sweep_cells(
        sensor_reachable_area,
        angle_deg,
        lane_spacing_m,
        balance_edges=True,
    )
    cells = fit_sweep_cells_to_motion_domain(
        raw_cells,
        centerline_domain,
        vehicle.sonar_swath_m,
        free_space.navigable,
    )
    return close_coverage(
        CoverageClosureRequest(
            assigned_navigable=sensor_reachable_area,
            initial_cells=cells,
            motion_domain=centerline_domain,
            sweep_angle_deg=angle_deg,
            lane_spacing_m=lane_spacing_m,
            sonar_swath_m=vehicle.sonar_swath_m,
            grid_cell_area_m2=grid.resolution_m**2,
            deadline_monotonic_s=deadline_monotonic_s,
            config=CoverageClosureConfig(target_ratio=0.995),
        )
    )


def _certify_lattice_assigned_cells(
    route: RoutePlan,
    vehicle: VehicleSpec,
    free_space: FreeSpaceModel,
    grid: GridGeometry,
    current_mps: Point2D,
    cache: _InitialLatticeConnectorCache,
    deadline_monotonic_s: float,
) -> RoutePlan:
    """Close the paper's grid-cell metric and re-certify recovery physics."""
    augmented = _augment_assigned_cell_coverage(
        route,
        vehicle,
        free_space,
        grid,
        1.0,
        deadline_monotonic_s,
    )
    points = tuple(augmented.waypoints)
    if len(points) < 2:
        raise SimulationError(
            "INITIAL_ROUTE_INFEASIBLE",
            "Assigned-cell coverage augmentation returned no route",
        )
    final_heading = math.atan2(
        points[-1].y - points[-2].y,
        points[-1].x - points[-2].x,
    )
    recovery_heading = (
        final_heading
        if points[-1] == vehicle.recovery
        else math.atan2(
            vehicle.recovery.y - points[-1].y,
            vehicle.recovery.x - points[-1].x,
        )
    )
    recovery = cache.get(
        Pose2D(points[-1], final_heading),
        Pose2D(vehicle.recovery, recovery_heading),
    )
    if recovery is None:
        augmented, recovery = _recoverable_terminal_cleanup(
            augmented,
            vehicle,
            free_space,
            grid,
            cache,
            deadline_monotonic_s,
        )
        if recovery is None:
            raise SimulationError(
                "INITIAL_ROUTE_INFEASIBLE",
                "No turn-feasible recovery follows assigned-cell cleanup",
            )
        points = tuple(augmented.waypoints)
    cost = validate_motion_path(
        points,
        vehicle,
        free_space,
        vehicle.initial_energy_wh,
        current_mps=current_mps,
        coverage_distance_m=sum(
            segment.length_m
            for cell in augmented.coverage_cells
            for segment in cell.segments
        ),
        recovery_points=recovery.points,
        deadline_check=lambda: _check_initial_deadline(deadline_monotonic_s),
    )
    if cost.mission_total_energy_wh + vehicle.reserve_energy_wh > vehicle.initial_energy_wh + 1e-9:
        raise SimulationError(
            "INITIAL_ROUTE_ENERGY_INFEASIBLE",
            "Assigned-cell cleanup exceeds the initial energy budget",
        )
    return replace(
        augmented,
        distance_m=cost.distance_m,
        estimated_energy_wh=cost.mission_total_energy_wh,
        heading_change_rad=cost.heading_change_rad,
        estimated_duration_s=cost.mission_duration_s,
        route_energy_wh=cost.total_energy_wh,
        recovery_duration_s=cost.recovery_duration_s,
        recovery_energy_wh=cost.recovery_energy_wh,
        recovery_waypoints=recovery.points,
        connector_expansions=route.connector_expansions + recovery.new_expansions,
    )


def _recoverable_terminal_cleanup(
    route: RoutePlan,
    vehicle: VehicleSpec,
    free_space: FreeSpaceModel,
    grid: GridGeometry,
    cache: _InitialLatticeConnectorCache,
    deadline_monotonic_s: float,
):
    """Replace a trapped terminal observation with an equivalent egress pose."""
    points = tuple(route.waypoints)
    if len(points) < 3 or not route.assigned_cells:
        return route, None
    optimization_deadline_s = min(
        deadline_monotonic_s,
        time.monotonic() + _TERMINAL_CLEANUP_OPTIMIZATION_BUDGET_S,
    )

    terminal = points[-1]
    sonar_radius_m = vehicle.sonar_swath_m / 2.0
    terminal_geometry = Point(terminal.x, terminal.y)
    candidates = []
    for row, col in np.argwhere(grid.navigable_mask):
        _check_initial_deadline(deadline_monotonic_s)
        if time.monotonic() >= optimization_deadline_s:
            return _terminal_grid_egress_recovery(
                route,
                vehicle,
                free_space,
                grid,
                deadline_monotonic_s,
            )
        candidate = grid.cell_center(int(row), int(col))
        candidate_geometry = Point(candidate.x, candidate.y)
        distance_to_terminal = candidate_geometry.distance(terminal_geometry)
        if distance_to_terminal > sonar_radius_m + 1e-9:
            continue
        candidates.append(
            (
                -candidate_geometry.distance(free_space.navigable.boundary),
                distance_to_terminal,
                candidate.x,
                candidate.y,
                candidate,
            )
        )

    coarse_heading_bins = tuple(range(0, 24, 3))
    heading_bins = coarse_heading_bins + tuple(
        index for index in range(24) if index not in coarse_heading_bins
    )
    sample_step_m = min(
        0.5,
        grid.resolution_m / 2.0,
        vehicle.min_turn_radius_m / 10.0,
    )
    assigned_points = tuple(
        Point(*grid.centers[cell]) for cell in route.assigned_cells
    )

    for anchor_index in range(len(points) - 2, max(0, len(points) - 10), -1):
        _check_initial_deadline(deadline_monotonic_s)
        if time.monotonic() >= optimization_deadline_s:
            return _terminal_grid_egress_recovery(
                route,
                vehicle,
                free_space,
                grid,
                deadline_monotonic_s,
            )
        anchor = points[anchor_index]
        previous = points[anchor_index - 1]
        anchor_heading = math.atan2(
            anchor.y - previous.y,
            anchor.x - previous.x,
        )
        prefix = points[: anchor_index + 1]
        prefix_geometry = LineString(
            [(point.x, point.y) for point in prefix]
        ).buffer(sonar_radius_m)
        missing = tuple(
            point for point in assigned_points if not prefix_geometry.covers(point)
        )
        for candidate_record in sorted(candidates):
            _check_initial_deadline(deadline_monotonic_s)
            if time.monotonic() >= optimization_deadline_s:
                return _terminal_grid_egress_recovery(
                    route,
                    vehicle,
                    free_space,
                    grid,
                    deadline_monotonic_s,
                )
            candidate = candidate_record[-1]
            if candidate == anchor:
                continue
            for heading_bin in heading_bins:
                _check_initial_deadline(deadline_monotonic_s)
                if time.monotonic() >= optimization_deadline_s:
                    return _terminal_grid_egress_recovery(
                        route,
                        vehicle,
                        free_space,
                        grid,
                        deadline_monotonic_s,
                    )
                heading = 2.0 * math.pi * heading_bin / 24.0
                connector = shortest_collision_free_dubins(
                    Pose2D(anchor, anchor_heading),
                    Pose2D(candidate, heading),
                    vehicle.min_turn_radius_m,
                    sample_step_m,
                    free_space.navigable,
                    deadline_check=lambda: _check_initial_deadline(
                        deadline_monotonic_s
                    ),
                )
                if connector is None:
                    continue
                connector_points = (
                    (anchor, candidate)
                    if len(connector.points) <= 2
                    else (anchor,) + tuple(connector.points[1:-1]) + (candidate,)
                )
                connector_geometry = LineString(
                    [(point.x, point.y) for point in connector_points]
                ).buffer(sonar_radius_m)
                if any(not connector_geometry.covers(point) for point in missing):
                    continue
                trial_points = _deduplicate(prefix + connector_points[1:])
                if not _cleanup_motion_is_feasible(
                    trial_points,
                    vehicle,
                    free_space.navigable,
                ):
                    continue
                recovery_heading = math.atan2(
                    vehicle.recovery.y - candidate.y,
                    vehicle.recovery.x - candidate.x,
                )
                recovery = cache.get(
                    Pose2D(candidate, heading),
                    Pose2D(vehicle.recovery, recovery_heading),
                )
                if recovery is None:
                    continue

                mission_segments = tuple(
                    Segment2D(first, second)
                    for first, second in zip(trial_points, trial_points[1:])
                    if first != second
                )
                coverage_cells = (
                    SweepCell("mission-path-coverage", mission_segments),
                )
                footprint = coverage_footprint(
                    coverage_cells,
                    vehicle.sonar_swath_m,
                )
                covered = sum(footprint.covers(point) for point in assigned_points)
                if covered != len(assigned_points):
                    continue
                distance_m = _polyline_distance(trial_points)
                old_suffix_distance_m = _polyline_distance(points[anchor_index:])
                new_suffix_distance_m = _polyline_distance(
                    trial_points[anchor_index:]
                )
                turn_angles = _turn_angles(trial_points)
                duration_s = distance_m / vehicle.speed_mps
                return (
                    replace(
                        route,
                        waypoints=trial_points,
                        distance_m=distance_m,
                        transit_distance_m=max(
                            0.0,
                            route.transit_distance_m
                            - old_suffix_distance_m
                            + new_suffix_distance_m,
                        ),
                        turn_count=sum(
                            value > math.radians(5.0) for value in turn_angles
                        ),
                        estimated_energy_wh=(
                            distance_m * vehicle.distance_energy_wh_per_m
                            + sum(turn_angles) * vehicle.turn_energy_wh_per_rad
                            + duration_s * vehicle.sonar_power_w / 3600.0
                        ),
                        assigned_coverage_ratio=1.0,
                        coverage_cells=coverage_cells,
                        cell_order=(("mission-path-coverage", 0),),
                    ),
                    recovery,
                )
    return _terminal_grid_egress_recovery(
        route,
        vehicle,
        free_space,
        grid,
        deadline_monotonic_s,
    )


def _terminal_grid_egress_recovery(
    route: RoutePlan,
    vehicle: VehicleSpec,
    free_space: FreeSpaceModel,
    grid: GridGeometry,
    deadline_monotonic_s: float,
):
    points = tuple(route.waypoints)
    if len(points) < 2:
        return route, None
    terminal = points[-1]
    assigned_points = tuple(
        Point(*grid.centers[cell]) for cell in route.assigned_cells
    )
    mission_segments = tuple(
        Segment2D(first, second)
        for first, second in zip(points, points[1:])
        if first != second
    )
    coverage_cells = (
        SweepCell("mission-path-coverage", mission_segments),
    )
    footprint = coverage_footprint(
        coverage_cells,
        vehicle.sonar_swath_m,
    )
    covered = 0
    for index, point in enumerate(assigned_points):
        if index % 256 == 0:
            _check_initial_deadline(deadline_monotonic_s)
        covered += footprint.covers(point)
    if covered != len(assigned_points):
        return route, None
    sample_step_m = min(
        0.5,
        grid.resolution_m / 2.0,
        vehicle.min_turn_radius_m / 10.0,
    )
    search_radius_m = 4.0 * vehicle.min_turn_radius_m
    candidates = []
    for row, column in np.argwhere(grid.navigable_mask):
        _check_initial_deadline(deadline_monotonic_s)
        candidate = grid.cell_center(int(row), int(column))
        egress_distance_m = _distance(terminal, candidate)
        if egress_distance_m <= 1e-8 or egress_distance_m > search_radius_m:
            continue
        if not free_space.navigable.covers(
            LineString(
                [(terminal.x, terminal.y), (candidate.x, candidate.y)]
            )
        ):
            continue
        trial_points = _deduplicate(points + (candidate,))
        if not _cleanup_motion_is_feasible(
            trial_points,
            vehicle,
            free_space.navigable,
        ):
            continue
        egress_heading = math.atan2(
            candidate.y - terminal.y,
            candidate.x - terminal.x,
        )
        recovery_heading = (
            egress_heading
            if candidate == vehicle.recovery
            else math.atan2(
                vehicle.recovery.y - candidate.y,
                vehicle.recovery.x - candidate.x,
            )
        )
        recovery = shortest_collision_free_dubins(
            Pose2D(candidate, egress_heading),
            Pose2D(vehicle.recovery, recovery_heading),
            vehicle.min_turn_radius_m,
            sample_step_m,
            free_space.navigable,
            deadline_check=lambda: _check_initial_deadline(
                deadline_monotonic_s
            ),
        )
        if recovery is None:
            continue
        complete_motion = _deduplicate(
            trial_points + tuple(recovery.points[1:])
        )
        if not _cleanup_motion_is_feasible(
            complete_motion,
            vehicle,
            free_space.navigable,
        ):
            continue
        candidates.append(
            (
                egress_distance_m + recovery.length_m,
                candidate.x,
                candidate.y,
                candidate,
                egress_distance_m,
                recovery,
            )
        )
    if not candidates:
        return route, None
    selected = min(candidates, key=lambda item: item[:3])
    candidate, egress_distance_m, recovery = selected[3:]
    trial_points = _deduplicate(points + (candidate,))
    mission_segments = tuple(
        Segment2D(first, second)
        for first, second in zip(trial_points, trial_points[1:])
        if first != second
    )
    coverage_cells = (
        SweepCell("mission-path-coverage", mission_segments),
    )
    distance_m = _polyline_distance(trial_points)
    turn_angles = _turn_angles(trial_points)
    duration_s = distance_m / vehicle.speed_mps
    repaired = replace(
        route,
        waypoints=trial_points,
        distance_m=distance_m,
        transit_distance_m=route.transit_distance_m + egress_distance_m,
        turn_count=sum(
            value > math.radians(5.0) for value in turn_angles
        ),
        estimated_energy_wh=(
            distance_m * vehicle.distance_energy_wh_per_m
            + sum(turn_angles) * vehicle.turn_energy_wh_per_rad
            + duration_s * vehicle.sonar_power_w / 3600.0
        ),
        assigned_coverage_ratio=1.0,
        cleanup_coverage_cell_count=(
            route.cleanup_coverage_cell_count + 1
        ),
        coverage_cells=coverage_cells,
        cell_order=(("mission-path-coverage", 0),),
    )
    return repaired, _InitialRecoveryPath(
        tuple(recovery.points),
        recovery.length_m,
    )


def _estimate_ordered_lattice_duration(
    lattice,
    start_pose,
    ordered,
    vehicle,
    current_mps,
):
    total = 0.0
    pose = start_pose
    for variant in ordered:
        total += _estimate_lattice_variant_duration(
            lattice,
            pose,
            variant,
            vehicle,
            current_mps,
        )
        pose = Pose2D(variant.points[-1], variant.end_heading_rad)
    recovery_heading = (
        pose.heading_rad
        if pose.point == vehicle.recovery
        else math.atan2(
            vehicle.recovery.y - pose.point.y,
            vehicle.recovery.x - pose.point.x,
        )
    )
    return total + _estimate_lattice_connection_duration(
        lattice,
        pose,
        Pose2D(vehicle.recovery, recovery_heading),
        vehicle,
        current_mps,
    )


def _estimate_lattice_variant_duration(lattice, pose, variant, vehicle, current_mps):
    total = 0.0
    current_pose = pose
    for segment_start, segment_end in zip(variant.points[::2], variant.points[1::2]):
        heading = math.atan2(segment_end.y - segment_start.y, segment_end.x - segment_start.x)
        total += _estimate_lattice_connection_duration(
            lattice,
            current_pose,
            Pose2D(segment_start, heading),
            vehicle,
            current_mps,
        ) + evaluate_path_cost(
            (segment_start, segment_end), vehicle, current_mps,
            _distance(segment_start, segment_end),
        ).duration_s
        current_pose = Pose2D(segment_end, heading)
    return total


def _estimate_lattice_connection_duration(
    lattice,
    start_pose,
    goal_pose,
    vehicle,
    current_mps,
):
    direct = shortest_collision_free_dubins(
        start_pose,
        goal_pose,
        vehicle.min_turn_radius_m,
        lattice.sample_step_m,
        lattice.free_space.navigable,
    )
    if direct is not None:
        points = (
            (start_pose.point,)
            if len(direct.points) == 1
            else (start_pose.point,) + direct.points[1:-1] + (goal_pose.point,)
        )
        try:
            return evaluate_path_cost(
                points,
                vehicle,
                current_mps,
                0.0,
                initial_heading_rad=start_pose.heading_rad,
            ).duration_s
        except SimulationError as error:
            if error.code != "CURRENT_INFEASIBLE":
                raise
    distance_m = (
        _distance(start_pose.point, goal_pose.point)
        + lattice.free_space.navigable.boundary.length
    )
    heading_change_rad = abs(
        (goal_pose.heading_rad - start_pose.heading_rad + math.pi)
        % (2.0 * math.pi)
        - math.pi
    )
    optimistic_speed_mps = vehicle.speed_mps + math.hypot(
        current_mps.x, current_mps.y
    )
    return (
        distance_m / optimistic_speed_mps
        + vehicle.min_turn_radius_m * heading_change_rad / vehicle.speed_mps
    )


def _plan_grid_routes(
    scenario: Scenario,
    free_space: FreeSpaceModel,
    grid: GridGeometry,
    partition: PartitionResult,
    *,
    angles: Sequence[int],
    planner_name: str,
    deadline_monotonic_s: float,
) -> Mapping[str, RoutePlan]:
    """Keep legacy sweep-angle variants while using hard-certified assembly."""
    ordered_vehicles = tuple(sorted(scenario.vehicles, key=lambda item: item.id))
    candidates_by_vehicle = {}
    for vehicle in ordered_vehicles:
        _check_initial_deadline(deadline_monotonic_s)
        assigned_cells = partition.cells_by_vehicle[vehicle.id]
        assigned_area = _cells_to_area(grid, assigned_cells).intersection(
            free_space.navigable
        )
        lane_spacing = vehicle.sonar_swath_m * (
            1.0 - scenario.environment.lane_overlap_fraction
        )
        candidates = []
        for angle in angles:
            _check_initial_deadline(deadline_monotonic_s)
            try:
                candidate = _plan_candidate(
                    vehicle,
                    assigned_cells,
                    assigned_area,
                    angle,
                    lane_spacing,
                    free_space,
                    grid,
                )
                candidate = _certify_grid_route(
                    candidate, vehicle, free_space, grid,
                    current_at(scenario, 0.0), scenario.coverage_planner,
                    deadline_monotonic_s=deadline_monotonic_s,
                )
            except SimulationError as error:
                if _is_initial_resource_exhaustion(error):
                    raise
                continue
            _check_initial_deadline(deadline_monotonic_s)
            candidates.append(candidate)
        if not candidates:
            raise SimulationError(
                "INITIAL_ROUTE_INFEASIBLE",
                "No sweep angle produces a navigable turn-feasible route",
                {"vehicle_id": vehicle.id},
            )
        candidates_by_vehicle[vehicle.id] = tuple(candidates)

    selected_by_vehicle = choose_fleet_candidates(
        candidates_by_vehicle,
        ordered_vehicles,
        scenario.planner_weights.initial,
    )
    routes: Dict[str, RoutePlan] = {}
    for vehicle in ordered_vehicles:
        route = selected_by_vehicle[vehicle.id]
        routes[vehicle.id] = (
            route
            if planner_name == "multi-angle-grid"
            else replace(route, planner_name=planner_name)
        )
    return routes


def _certify_grid_route(
    route: RoutePlan,
    vehicle: VehicleSpec,
    free_space: FreeSpaceModel,
    grid: GridGeometry,
    current_mps: Point2D,
    planner,
    *,
    deadline_monotonic_s: float,
) -> RoutePlan:
    """Traverse a selected grid sweep order with real turn-constrained connectors."""
    if route.assigned_coverage_ratio < 0.995 or not route.coverage_cells:
        raise SimulationError(
            "INITIAL_ROUTE_INFEASIBLE",
            "Grid sweep lanes do not meet the coverage hard gate",
            {"vehicle_id": vehicle.id},
        )
    cells_by_id = {cell.cell_id: cell for cell in route.coverage_cells}
    config = HybridConnectorConfig(
        spatial_step_m=grid.resolution_m,
        heading_bins=planner.heading_bins,
        max_expansions=planner.max_expansions,
        timeout_s=planner.connector_timeout_s,
        use_dubins_shot=planner.use_dubins_shot,
        deadline_monotonic_s=deadline_monotonic_s,
        deadline_error_code="INITIAL_PLAN_DEADLINE_EXHAUSTED",
    )
    points = [vehicle.start]
    pose = Pose2D(vehicle.start, 0.0)
    transit_distance_m = 0.0
    coverage_distance_m = 0.0
    connector_expansions = 0
    for cell_id, orientation in route.cell_order:
        _check_initial_deadline(deadline_monotonic_s)
        variants = build_cell_variants(cells_by_id[cell_id])
        start, end = variants[orientation].points
        heading = math.atan2(end.y - start.y, end.x - start.x)
        connector = plan_hybrid_connector(
            pose,
            Pose2D(start, heading),
            vehicle,
            free_space,
            current_mps,
            config,
        )
        if connector.points[0] != pose.point or connector.points[-1] != start:
            raise SimulationError("INITIAL_ROUTE_INFEASIBLE", "Grid connector endpoint mismatch")
        points.extend(connector.points[1:])
        if points[-1] != end:
            points.append(end)
        transit_distance_m += connector.length_m
        coverage_distance_m += _distance(start, end)
        connector_expansions += connector.expansions
        pose = Pose2D(end, heading)
    recovery_heading = pose.heading_rad if pose.point == vehicle.recovery else math.atan2(
        vehicle.recovery.y - pose.point.y,
        vehicle.recovery.x - pose.point.x,
    )
    recovery = plan_hybrid_connector(
        pose,
        Pose2D(vehicle.recovery, recovery_heading),
        vehicle,
        free_space,
        current_mps,
        config,
    )
    cost = validate_motion_path(
        points,
        vehicle,
        free_space,
        vehicle.initial_energy_wh,
        current_mps=current_mps,
        coverage_distance_m=coverage_distance_m,
        recovery_points=recovery.points,
    )
    return replace(
        route,
        waypoints=tuple(points),
        distance_m=cost.distance_m,
        transit_distance_m=transit_distance_m,
        turn_count=sum(angle > math.radians(5.0) for angle in _turn_angles(points)),
        estimated_energy_wh=cost.mission_total_energy_wh,
        heading_change_rad=cost.heading_change_rad,
        connector_expansions=connector_expansions + recovery.expansions,
        estimated_duration_s=cost.mission_duration_s,
        route_energy_wh=cost.total_energy_wh,
        recovery_duration_s=cost.recovery_duration_s,
        recovery_energy_wh=cost.recovery_energy_wh,
        recovery_waypoints=recovery.points,
    )


def _plan_hierarchical_routes(
    scenario: Scenario,
    free_space: FreeSpaceModel,
    grid: GridGeometry,
    partition: PartitionResult,
    *,
    angles: Sequence[int] = _HIERARCHICAL_SWEEP_ANGLES,
    planner_name: str = "hierarchical-hybrid",
    deadline_monotonic_s: float = None,
) -> Mapping[str, RoutePlan]:
    if deadline_monotonic_s is None:
        deadline_monotonic_s = (
            time.monotonic() + scenario.coverage_planner.initial_plan_budget_s
        )
    _check_initial_deadline(deadline_monotonic_s)
    ordered_vehicles = tuple(sorted(scenario.vehicles, key=lambda item: item.id))
    planner = scenario.coverage_planner
    use_cell_order = (
        False if planner_name == "multi-angle-hybrid" else planner.use_cell_order
    )
    current_mps = current_at(scenario, 0.0)
    ranking_current_mps = (
        current_mps if planner.use_current_cost else Point2D(0.0, 0.0)
    )
    connector = HybridConnectorConfig(
        spatial_step_m=grid.resolution_m,
        heading_bins=planner.heading_bins,
        max_expansions=planner.max_expansions,
        timeout_s=planner.connector_timeout_s,
        use_dubins_shot=planner.use_dubins_shot,
        ranking_current_mps=ranking_current_mps,
        deadline_monotonic_s=deadline_monotonic_s,
        deadline_error_code="INITIAL_PLAN_DEADLINE_EXHAUSTED",
    )
    candidates_by_vehicle: Dict[str, Tuple[HierarchicalRouteCandidate, ...]] = {}
    assigned_cells_by_vehicle: Dict[str, Tuple[CellIndex, ...]] = {}
    lane_spacing_by_vehicle: Dict[str, float] = {}
    for vehicle in ordered_vehicles:
        _check_initial_deadline(deadline_monotonic_s)
        assigned_cells = partition.cells_by_vehicle[vehicle.id]
        assigned_area = _cells_to_area(grid, assigned_cells).intersection(
            free_space.navigable
        )
        lane_spacing_m = vehicle.sonar_swath_m * (
            1.0 - scenario.environment.lane_overlap_fraction
        )
        candidates = []
        for angle_deg in angles:
            _check_initial_deadline(deadline_monotonic_s)
            config = HierarchicalPlannerConfig(
                angles_deg=(angle_deg,),
                exact_cell_limit=planner.exact_cell_limit,
                beam_width=planner.beam_width,
                assigned_coverage_ratio=0.995,
                connector=connector,
                use_cell_order=use_cell_order,
            )
            request = HierarchicalPlanRequest(
                assigned_area=assigned_area,
                start_pose=Pose2D(vehicle.start, 0.0),
                vehicle=vehicle,
                free_space=free_space,
                grid=grid,
                current_mps=current_mps,
                ranking_current_mps=ranking_current_mps,
                available_energy_wh=vehicle.initial_energy_wh,
                lane_spacing_m=lane_spacing_m,
                config=config,
            )
            try:
                candidate = plan_hierarchical_route(request)
            except SimulationError as error:
                if _is_initial_resource_exhaustion(error):
                    raise
                continue
            _check_initial_deadline(deadline_monotonic_s)
            candidates.append(candidate)
        if not candidates:
            raise SimulationError(
                "INITIAL_ROUTE_INFEASIBLE",
                "Vehicle has no hard-feasible hierarchical route candidate",
                {
                    "vehicle_id": vehicle.id,
                    "attempted_angles": angles,
                },
            )
        candidates_by_vehicle[vehicle.id] = tuple(candidates)
        assigned_cells_by_vehicle[vehicle.id] = assigned_cells
        lane_spacing_by_vehicle[vehicle.id] = lane_spacing_m

    selected = _choose_hierarchical_fleet_candidates(
        candidates_by_vehicle,
        ordered_vehicles,
    )
    return {
        vehicle.id: _hierarchical_route_plan(
            vehicle,
            assigned_cells_by_vehicle[vehicle.id],
            lane_spacing_by_vehicle[vehicle.id],
            selected[vehicle.id],
            planner_name,
        )
        for vehicle in ordered_vehicles
    }


def _choose_hierarchical_fleet_candidates(
    candidates_by_vehicle: Mapping[str, Sequence[HierarchicalRouteCandidate]],
    vehicles: Sequence[VehicleSpec],
) -> Mapping[str, HierarchicalRouteCandidate]:
    ordered_vehicles = tuple(sorted(vehicles, key=lambda item: item.id))
    eligible = {}
    for vehicle in ordered_vehicles:
        candidates = tuple(candidates_by_vehicle.get(vehicle.id, ()))
        if not candidates:
            raise SimulationError(
                "INITIAL_ROUTE_INFEASIBLE",
                "Vehicle has no hierarchical fleet candidate",
                {"vehicle_id": vehicle.id},
            )
        eligible[vehicle.id] = candidates

    def ranking_cost(candidate):
        return candidate.ranking_cost or candidate.cost

    makespan = max(
        min(
            ranking_cost(candidate).mission_duration_s
            for candidate in eligible[vehicle.id]
        )
        for vehicle in ordered_vehicles
    )
    eligible = {
        vehicle.id: tuple(
            candidate
            for candidate in eligible[vehicle.id]
            if ranking_cost(candidate).mission_duration_s <= makespan
        )
        for vehicle in ordered_vehicles
    }
    for metric in (
        lambda candidate: ranking_cost(candidate).mission_total_energy_wh,
        lambda candidate: candidate.cost.heading_change_rad,
        lambda candidate: candidate.transit_distance_m,
    ):
        eligible = {
            vehicle.id: tuple(
                candidate
                for candidate in eligible[vehicle.id]
                if metric(candidate)
                == min(metric(item) for item in eligible[vehicle.id])
            )
            for vehicle in ordered_vehicles
        }
    return {
        vehicle.id: min(
            eligible[vehicle.id],
            key=lambda candidate: (
                candidate.sweep_angle_deg,
                candidate.cell_order,
                tuple((point.x, point.y) for point in candidate.points),
            ),
        )
        for vehicle in ordered_vehicles
    }


def _hierarchical_route_plan(
    vehicle: VehicleSpec,
    assigned_cells: Tuple[CellIndex, ...],
    lane_spacing_m: float,
    candidate: HierarchicalRouteCandidate,
    planner_name: str = "hierarchical-hybrid",
) -> RoutePlan:
    turn_angles = _turn_angles(candidate.points)
    return RoutePlan(
        vehicle_id=vehicle.id,
        assigned_cells=assigned_cells,
        waypoints=candidate.points,
        sweep_angle_deg=candidate.sweep_angle_deg,
        lane_spacing_m=lane_spacing_m,
        distance_m=candidate.cost.distance_m,
        transit_distance_m=candidate.transit_distance_m,
        turn_count=sum(value > math.radians(5.0) for value in turn_angles),
        estimated_energy_wh=candidate.cost.mission_total_energy_wh,
        planner_name=planner_name,
        assigned_coverage_ratio=candidate.assigned_coverage_ratio,
        heading_change_rad=candidate.cost.heading_change_rad,
        connector_expansions=candidate.connector_expansions,
        cell_order=candidate.cell_order,
        estimated_duration_s=candidate.cost.mission_duration_s,
        route_energy_wh=candidate.cost.total_energy_wh,
        recovery_duration_s=candidate.cost.recovery_duration_s,
        recovery_energy_wh=candidate.cost.recovery_energy_wh,
        raw_coverage_cell_count=candidate.raw_coverage_cell_count,
        cleanup_coverage_cell_count=candidate.cleanup_coverage_cell_count,
        coverage_closure_rounds=candidate.coverage_closure_rounds,
        residual_area_m2=candidate.residual_area_m2,
        recovery_waypoints=candidate.recovery_waypoints,
        coverage_cells=candidate.coverage_cells,
    )


def choose_fleet_candidates(
    candidates_by_vehicle: Mapping[str, Sequence[RoutePlan]],
    vehicles: Sequence[VehicleSpec],
    weights: Sequence[float],
) -> Mapping[str, RoutePlan]:
    ordered_vehicles = tuple(sorted(vehicles, key=lambda item: item.id))
    if len(weights) != 5 or not ordered_vehicles:
        raise ValueError("Fleet objective requires five weights and vehicles")
    for vehicle in ordered_vehicles:
        if not candidates_by_vehicle.get(vehicle.id):
            raise SimulationError(
                "INITIAL_ROUTE_INFEASIBLE",
                "Vehicle has no fleet-objective candidate",
                {"vehicle_id": vehicle.id},
            )
    bounds = _fleet_objective_bounds(candidates_by_vehicle, ordered_vehicles)
    selected = {
        vehicle.id: min(
            candidates_by_vehicle[vehicle.id],
            key=lambda route: (
                route.distance_m
                + 0.35 * route.transit_distance_m
                + route.turn_count * vehicle.min_turn_radius_m,
                route.sweep_angle_deg,
            ),
        )
        for vehicle in ordered_vehicles
    }
    while True:
        changed = False
        for vehicle in ordered_vehicles:
            current = selected[vehicle.id]
            best = current
            best_key = (
                _fleet_objective(selected, ordered_vehicles, weights, bounds),
                tuple(selected[item.id].sweep_angle_deg for item in ordered_vehicles),
            )
            for candidate in candidates_by_vehicle[vehicle.id]:
                trial = dict(selected)
                trial[vehicle.id] = candidate
                key = (
                    _fleet_objective(trial, ordered_vehicles, weights, bounds),
                    tuple(trial[item.id].sweep_angle_deg for item in ordered_vehicles),
                )
                if key < best_key:
                    best = candidate
                    best_key = key
            if best is not current:
                selected[vehicle.id] = best
                changed = True
        if not changed:
            return dict(selected)


def _fleet_objective_bounds(candidates_by_vehicle, vehicles):
    duration_sets = {
        vehicle.id: tuple(
            route.distance_m / vehicle.speed_mps
            for route in candidates_by_vehicle[vehicle.id]
        )
        for vehicle in vehicles
    }
    return (
        (
            max(min(duration_sets[vehicle.id]) for vehicle in vehicles),
            max(max(duration_sets[vehicle.id]) for vehicle in vehicles),
        ),
        (
            sum(min(route.distance_m for route in candidates_by_vehicle[vehicle.id]) for vehicle in vehicles),
            sum(max(route.distance_m for route in candidates_by_vehicle[vehicle.id]) for vehicle in vehicles),
        ),
        (
            sum(min(route.turn_count for route in candidates_by_vehicle[vehicle.id]) for vehicle in vehicles),
            sum(max(route.turn_count for route in candidates_by_vehicle[vehicle.id]) for vehicle in vehicles),
        ),
        (0.0, math.sqrt(max(1, len(vehicles) - 1))),
        (
            sum(min(route.transit_distance_m for route in candidates_by_vehicle[vehicle.id]) for vehicle in vehicles),
            sum(max(route.transit_distance_m for route in candidates_by_vehicle[vehicle.id]) for vehicle in vehicles),
        ),
    )


def _fleet_objective(selected, vehicles, weights, bounds):
    routes = [selected[vehicle.id] for vehicle in vehicles]
    energies = np.asarray([route.estimated_energy_wh for route in routes], dtype=float)
    energy_mean = float(np.mean(energies))
    raw_values = (
        max(route.distance_m / vehicle.speed_mps for route, vehicle in zip(routes, vehicles)),
        sum(route.distance_m for route in routes),
        sum(route.turn_count for route in routes),
        float(np.std(energies) / energy_mean) if energy_mean > 0 else 0.0,
        sum(route.transit_distance_m for route in routes),
    )
    return sum(
        float(weight) * _normalize_objective(value, lower, upper)
        for weight, value, (lower, upper) in zip(weights, raw_values, bounds)
    )


def _normalize_objective(value, lower, upper):
    if upper <= lower + 1e-12:
        return 0.0
    return min(1.0, max(0.0, (value - lower) / (upper - lower)))


def _augment_assigned_cell_coverage(
    route: RoutePlan,
    vehicle: VehicleSpec,
    free_space: FreeSpaceModel,
    grid: GridGeometry,
    target_ratio: float,
    deadline_monotonic_s: float,
) -> RoutePlan:
    _check_initial_deadline(deadline_monotonic_s)
    points = list(route.waypoints)
    original_point_count = len(points)
    transit_distance = route.transit_distance_m
    navigable_indices = np.argwhere(grid.navigable_mask)
    navigable_centers = grid.centers[grid.navigable_mask]
    assigned_coverage_points = tuple(
        Point(*grid.centers[cell]) for cell in route.assigned_cells
    )
    target_cache: Dict[CellIndex, Point2D] = {}
    rejected_targets = set()
    # The sonar remains active while the vehicle follows safe connectors
    # between nominal sweep lanes.  Treat every executed mission leg as an
    # explicit coverage observation so the planner, simulator, and persisted
    # artifact certify the same physical path.  This also avoids adding an
    # artificial grid-path cleanup with zero-radius corners for coverage that
    # the original turn-feasible route already observes.
    original_segments = tuple(
        Segment2D(first, second)
        for first, second in zip(points, points[1:])
        if first != second
    )
    base_footprint = coverage_footprint(
        (SweepCell("mission-path-coverage", original_segments),),
        vehicle.sonar_swath_m,
    )

    def declared_footprint(route_points):
        pieces = [base_footprint]
        cleanup_points = route_points[max(0, original_point_count - 1) :]
        if len(cleanup_points) >= 2:
            pieces.append(
                LineString(
                    [(point.x, point.y) for point in cleanup_points]
                ).buffer(vehicle.sonar_swath_m / 2.0)
            )
        return unary_union(tuple(piece for piece in pieces if not piece.is_empty))

    def extend_coverage(route_points):
        route_points = list(route_points)
        for _ in range(2 * len(route.assigned_cells)):
            _check_initial_deadline(deadline_monotonic_s)
            footprint = declared_footprint(route_points)
            uncovered = tuple(
                cell
                for cell in route.assigned_cells
                if not footprint.covers(Point(*grid.centers[cell]))
            )
            if (
                len(uncovered) / max(1, len(route.assigned_cells))
                <= 1.0 - target_ratio
            ):
                break

            candidates = {}
            for cell in uncovered:
                _check_initial_deadline(deadline_monotonic_s)
                target = target_cache.get(cell)
                if target is None:
                    center = grid.cell_center(*cell)
                    distances = (
                        (navigable_centers[:, 0] - center.x) ** 2
                        + (navigable_centers[:, 1] - center.y) ** 2
                    )
                    selected_index = int(np.argmin(distances))
                    selected_cell = navigable_indices[selected_index]
                    target = grid.cell_center(
                        int(selected_cell[0]), int(selected_cell[1])
                    )
                    target_cache[cell] = target
                target_key = (target.x, target.y)
                if target_key not in rejected_targets:
                    candidates[target_key] = target

            ranked = []
            for target in candidates.values():
                _check_initial_deadline(deadline_monotonic_s)
                local_footprint = Point(target.x, target.y).buffer(
                    vehicle.sonar_swath_m / 2.0
                )
                coverage_gain = sum(
                    local_footprint.covers(Point(*grid.centers[cell]))
                    for cell in uncovered
                )
                ranked.append(
                    (
                        -coverage_gain,
                        _distance(route_points[-1], target),
                        target.x,
                        target.y,
                        target,
                    )
                )
            if not ranked or -min(ranked)[0] <= 0:
                break
            made_progress = False
            for ranked_target in sorted(ranked):
                _check_initial_deadline(deadline_monotonic_s)
                target = ranked_target[-1]
                target_key = (target.x, target.y)
                connector = _safe_connector(
                    route_points[-1], target, free_space, grid, {}
                )
                _check_initial_deadline(deadline_monotonic_s)
                if not connector:
                    rejected_targets.add(target_key)
                    continue
                trial_points = route_points + list(connector)
                trial_footprint = declared_footprint(trial_points)
                trial_uncovered = sum(
                    not trial_footprint.covers(Point(*grid.centers[cell]))
                    for cell in route.assigned_cells
                )
                if trial_uncovered >= len(uncovered):
                    rejected_targets.add(target_key)
                    continue
                route_points = trial_points
                made_progress = True
                break
            if not made_progress:
                break
        return route_points

    points = extend_coverage(points)
    guidance = ()
    footprint = base_footprint
    for _ in range(4):
        # Keep cleanup legs explicit, then certify coverage against the repaired
        # forward-only motion rather than the pre-repair polyline.
        guidance = _repair_cleanup_backtracks(
            _deduplicate(points),
            vehicle,
            free_space.navigable,
            max(0, original_point_count - 2),
            grid=grid,
            coverage_points=assigned_coverage_points,
            coverage_radius_m=vehicle.sonar_swath_m / 2.0,
        )
        footprint = declared_footprint(guidance)
        repaired_uncovered = sum(
            not footprint.covers(Point(*grid.centers[cell]))
            for cell in route.assigned_cells
        )
        if (
            repaired_uncovered / max(1, len(route.assigned_cells))
            <= 1.0 - target_ratio
        ):
            break
        rejected_targets.clear()
        extended = extend_coverage(guidance)
        if tuple(extended) == tuple(guidance):
            break
        points = extended

    covered = sum(
        footprint.covers(Point(*grid.centers[cell]))
        for cell in route.assigned_cells
    )
    if covered / max(1, len(route.assigned_cells)) < target_ratio - 1e-12:
        final_uncovered = tuple(
            cell
            for cell in route.assigned_cells
            if not footprint.covers(Point(*grid.centers[cell]))
        )
        nearest_distances = []
        for cell in final_uncovered:
            _check_initial_deadline(deadline_monotonic_s)
            center = grid.cell_center(*cell)
            nearest_distances.append(
                float(
                    np.sqrt(
                        np.min(
                            (navigable_centers[:, 0] - center.x) ** 2
                            + (navigable_centers[:, 1] - center.y) ** 2
                        )
                    )
                )
            )
        raise SimulationError(
            "INITIAL_ROUTE_INFEASIBLE",
            "Guidance route cannot cover enough assigned cells",
            {
                "vehicle_id": vehicle.id,
                "coverage_ratio": covered / len(route.assigned_cells),
                "uncovered_cells": len(final_uncovered),
                "sample_cells": final_uncovered[:8],
                "maximum_nearest_navigable_distance_m": max(nearest_distances, default=0.0),
                "rejected_targets": len(rejected_targets),
            },
        )
    if not validate_polyline(guidance, free_space.navigable):
        raise SimulationError(
            "INITIAL_ROUTE_INFEASIBLE",
            "Coverage augmentation leaves navigable free space",
            {"vehicle_id": vehicle.id},
        )
    _check_initial_deadline(deadline_monotonic_s)
    distance_m = _polyline_distance(guidance)
    transit_distance = route.transit_distance_m + _polyline_distance(
        guidance[max(0, original_point_count - 1) :]
    )
    turn_angles = _turn_angles(guidance)
    duration_s = distance_m / vehicle.speed_mps
    mission_segments = tuple(
        Segment2D(first, second)
        for first, second in zip(guidance, guidance[1:])
        if first != second
    )
    cleanup_segments = mission_segments[len(original_segments) :]
    coverage_id = "mission-path-coverage"
    coverage_cells = (SweepCell(coverage_id, mission_segments),)
    cell_order = ((coverage_id, 0),)
    return replace(
        route,
        waypoints=guidance,
        distance_m=distance_m,
        transit_distance_m=transit_distance,
        turn_count=sum(value > math.radians(5.0) for value in turn_angles),
        assigned_coverage_ratio=covered / max(1, len(route.assigned_cells)),
        cleanup_coverage_cell_count=(
            route.cleanup_coverage_cell_count + int(bool(cleanup_segments))
        ),
        coverage_cells=coverage_cells,
        cell_order=cell_order,
        estimated_energy_wh=(
            distance_m * vehicle.distance_energy_wh_per_m
            + sum(turn_angles) * vehicle.turn_energy_wh_per_rad
            + duration_s * vehicle.sonar_power_w / 3600.0
        ),
    )


def _repair_cleanup_backtracks(
    points: Sequence[Point2D],
    vehicle: VehicleSpec,
    navigable: BaseGeometry,
    cleanup_start_index: int,
    *,
    grid: GridGeometry = None,
    coverage_points=(),
    coverage_radius_m: float = None,
) -> Tuple[Point2D, ...]:
    repaired = list(_deduplicate(points))
    start_index = max(0, int(cleanup_start_index))
    index = start_index
    while index + 2 < len(repaired):
        first, middle, last = repaired[index : index + 3]
        if not _is_collinear_backtrack(first, middle, last):
            index += 1
            continue
        following = repaired[index + 3] if index + 3 < len(repaired) else None
        if _distance(first, last) <= 1e-8:
            required_coverage_points = ()
            if coverage_points and coverage_radius_m is not None:
                original_footprint = LineString(
                    [(first.x, first.y), (middle.x, middle.y), (last.x, last.y)]
                ).buffer(coverage_radius_m)
                required_coverage_points = tuple(
                    point
                    for point in coverage_points
                    if original_footprint.covers(point)
                )
            replacement = _dead_end_hairpin(
                first,
                middle,
                following,
                vehicle,
                navigable,
                grid=grid,
                required_coverage_points=required_coverage_points,
                coverage_radius_m=coverage_radius_m,
            )
            replace_start = index + 1
        else:
            incoming_heading = math.atan2(
                middle.y - first.y,
                middle.x - first.x,
            )
            preferred_heading = (
                math.atan2(following.y - last.y, following.x - last.x)
                if following is not None
                else math.atan2(last.y - middle.y, last.x - middle.x)
            )
            replacement = _best_cleanup_dubins_replacement(
                middle,
                incoming_heading,
                last,
                preferred_heading,
                following,
                vehicle,
                navigable,
                prefix=(first, middle),
            )
            replace_start = index + 2
        if replacement is None:
            raise SimulationError(
                "INITIAL_ROUTE_INFEASIBLE",
                "Assigned-cell cleanup contains an unrepairable direction reversal",
                {
                    "vehicle_id": vehicle.id,
                    "first": (first.x, first.y),
                    "middle": (middle.x, middle.y),
                    "last": (last.x, last.y),
                },
            )
        repaired[replace_start : index + 3] = replacement
        index = max(start_index, index - 1)
    return _deduplicate(repaired)


def _dead_end_hairpin(
    start: Point2D,
    boundary_target: Point2D,
    following: Point2D,
    vehicle: VehicleSpec,
    navigable: BaseGeometry,
    *,
    grid: GridGeometry = None,
    required_coverage_points=(),
    coverage_radius_m: float = None,
) -> Tuple[Point2D, ...]:
    lane_length = _distance(start, boundary_target)
    radius_m = vehicle.min_turn_radius_m
    candidates = []
    if lane_length > radius_m + 1e-8:
        unit_x = (boundary_target.x - start.x) / lane_length
        unit_y = (boundary_target.y - start.y) / lane_length
        left_x, left_y = -unit_y, unit_x
        arc_start = Point2D(
            boundary_target.x - unit_x * radius_m,
            boundary_target.y - unit_y * radius_m,
        )
        preferred_heading = (
            math.atan2(following.y - start.y, following.x - start.x)
            if following is not None
            else math.atan2(-unit_y, -unit_x)
        )
        sample_count = max(2, int(math.ceil(math.pi * radius_m / 0.5)))
        for turn_sign in (-1.0, 1.0):
            normal_x = turn_sign * left_x
            normal_y = turn_sign * left_y
            center = Point2D(
                arc_start.x + normal_x * radius_m,
                arc_start.y + normal_y * radius_m,
            )
            start_angle = math.atan2(
                arc_start.y - center.y,
                arc_start.x - center.x,
            )
            arc = tuple(
                Point2D(
                    center.x
                    + radius_m
                    * math.cos(
                        start_angle + turn_sign * math.pi * step / sample_count
                    ),
                    center.y
                    + radius_m
                    * math.sin(
                        start_angle + turn_sign * math.pi * step / sample_count
                    ),
                )
                for step in range(sample_count + 1)
            )
            arc_end = arc[-1]
            outgoing_heading = math.atan2(-unit_y, -unit_x)
            for connector in _cleanup_dubins_candidates(
                arc_end,
                outgoing_heading,
                start,
                preferred_heading,
                vehicle,
                navigable,
            ):
                replacement = _deduplicate(
                    (arc_start,) + arc[1:] + connector.points[1:]
                )
                joined = (start,) + replacement
                if following is not None:
                    joined += (following,)
                if not _cleanup_motion_is_feasible(joined, vehicle, navigable):
                    continue
                if not _cleanup_coverage_is_preserved(
                    (start,) + replacement,
                    required_coverage_points,
                    coverage_radius_m,
                ):
                    continue
                candidates.append(
                    (
                        _polyline_distance((start,) + replacement),
                        int(turn_sign > 0.0),
                        replacement,
                    )
                )
                break
    if candidates:
        return min(candidates, key=lambda item: (item[0], item[1], item[2]))[-1]
    grid_egress = _dead_end_grid_egress(
        start,
        boundary_target,
        following,
        vehicle,
        navigable,
        grid,
    )
    if not _cleanup_coverage_is_preserved(
        (start,) + (() if grid_egress is None else grid_egress),
        required_coverage_points,
        coverage_radius_m,
    ):
        return None
    return grid_egress


def _cleanup_coverage_is_preserved(
    points: Sequence[Point2D],
    required_coverage_points,
    coverage_radius_m: float,
) -> bool:
    if not required_coverage_points:
        return True
    if coverage_radius_m is None or coverage_radius_m < 0.0 or len(points) < 2:
        return False
    footprint = LineString(
        [(point.x, point.y) for point in points]
    ).buffer(coverage_radius_m)
    return all(footprint.covers(point) for point in required_coverage_points)


def _dead_end_grid_egress(
    start: Point2D,
    boundary_target: Point2D,
    following: Point2D,
    vehicle: VehicleSpec,
    navigable: BaseGeometry,
    grid: GridGeometry,
) -> Tuple[Point2D, ...]:
    if grid is None or following is None:
        return None
    lane_length = _distance(start, boundary_target)
    if lane_length <= 1e-8:
        return None
    unit_x = (boundary_target.x - start.x) / lane_length
    unit_y = (boundary_target.y - start.y) / lane_length
    search_radius_m = 4.0 * vehicle.min_turn_radius_m
    candidates = []
    for row, column in np.argwhere(grid.navigable_mask):
        candidate = grid.cell_center(int(row), int(column))
        if candidate in {start, boundary_target, following}:
            continue
        if _distance(candidate, boundary_target) > search_radius_m:
            continue
        replacement = (boundary_target, candidate, start)
        joined = (start,) + replacement + (following,)
        if not _cleanup_motion_is_feasible(joined, vehicle, navigable):
            continue
        forward_progress_m = (
            (candidate.x - boundary_target.x) * unit_x
            + (candidate.y - boundary_target.y) * unit_y
        )
        candidates.append(
            (
                int(forward_progress_m < -1e-8),
                _polyline_distance(joined),
                candidate.x,
                candidate.y,
                replacement,
            )
        )
    if not candidates:
        return None
    return min(candidates)[-1]


def _best_cleanup_dubins_replacement(
    start: Point2D,
    start_heading: float,
    goal: Point2D,
    preferred_goal_heading: float,
    following: Point2D,
    vehicle: VehicleSpec,
    navigable: BaseGeometry,
    *,
    prefix: Sequence[Point2D],
) -> Tuple[Point2D, ...]:
    for path in _cleanup_dubins_candidates(
        start,
        start_heading,
        goal,
        preferred_goal_heading,
        vehicle,
        navigable,
    ):
        replacement = tuple(path.points[1:])
        joined = tuple(prefix) + replacement
        if following is not None:
            joined += (following,)
        if _cleanup_motion_is_feasible(joined, vehicle, navigable):
            return replacement
    return None


def _cleanup_dubins_candidates(
    start: Point2D,
    start_heading: float,
    goal: Point2D,
    preferred_goal_heading: float,
    vehicle: VehicleSpec,
    navigable: BaseGeometry,
):
    headings = (preferred_goal_heading,) + tuple(
        2.0 * math.pi * index / 24 for index in range(24)
    )
    candidates = []
    seen = set()
    for heading in headings:
        normalized = heading % (2.0 * math.pi)
        key = round(normalized, 12)
        if key in seen:
            continue
        seen.add(key)
        path = shortest_collision_free_dubins(
            Pose2D(start, start_heading),
            Pose2D(goal, heading),
            vehicle.min_turn_radius_m,
            0.5,
            navigable,
        )
        if path is None:
            continue
        heading_error = abs(
            (heading - preferred_goal_heading + math.pi) % (2.0 * math.pi)
            - math.pi
        )
        candidates.append(
            (heading_error, path.length_m, path.word, normalized, path)
        )
    return tuple(
        item[-1]
        for item in sorted(
            candidates,
            key=lambda item: item[:-1],
        )
    )


def _cleanup_motion_is_feasible(
    points: Sequence[Point2D],
    vehicle: VehicleSpec,
    navigable: BaseGeometry,
) -> bool:
    clean = _deduplicate(points)
    if len(clean) < 2 or not navigable.covers(
        LineString([(point.x, point.y) for point in clean])
    ):
        return False
    if any(
        _is_collinear_backtrack(first, middle, last)
        for first, middle, last in zip(clean, clean[1:], clean[2:])
    ):
        return False
    return polyline_min_turn_radius(clean) >= vehicle.min_turn_radius_m - 0.05


def _is_collinear_backtrack(
    first: Point2D,
    middle: Point2D,
    last: Point2D,
) -> bool:
    incoming_x = middle.x - first.x
    incoming_y = middle.y - first.y
    outgoing_x = last.x - middle.x
    outgoing_y = last.y - middle.y
    cross = incoming_x * outgoing_y - incoming_y * outgoing_x
    dot = incoming_x * outgoing_x + incoming_y * outgoing_y
    return abs(cross) <= 1e-8 and dot < 0.0


def _plan_candidate(
    vehicle: VehicleSpec,
    assigned_cells: Tuple[CellIndex, ...],
    assigned_area: BaseGeometry,
    angle: int,
    lane_spacing: float,
    free_space: FreeSpaceModel,
    grid: GridGeometry,
) -> RoutePlan:
    inset = assigned_area.buffer(-max(1e-6, grid.resolution_m * 1e-6))
    segments = generate_sweep_segments(
        inset if not inset.is_empty else assigned_area,
        angle,
        lane_spacing,
    )
    if not segments:
        raise SimulationError("INITIAL_ROUTE_INFEASIBLE", "Sweep has no segments")
    coverage_cells = tuple(
        SweepCell(f"grid-{index}", (segment,))
        for index, segment in enumerate(segments)
    )
    raw_points = [vehicle.start]
    transit_distance = 0.0
    segment_distance = 0.0
    cache: Dict[Tuple[int, int], CellIndex] = {}
    for segment in segments:
        connector = _safe_connector(
            raw_points[-1],
            segment.start,
            free_space,
            grid,
            cache,
        )
        connector_points = (raw_points[-1],) + connector
        transit_distance += _polyline_distance(connector_points)
        raw_points.extend(connector)
        if _distance(raw_points[-1], segment.end) > 1e-8:
            raw_points.append(segment.end)
        segment_distance += segment.length_m

    guidance = _remove_collinear(_deduplicate(raw_points))
    if not validate_polyline(guidance, free_space.navigable):
        raise SimulationError(
            "INITIAL_ROUTE_INFEASIBLE",
            "Guidance route leaves navigable free space",
        )
    distance_m = _polyline_distance(guidance)
    turn_angles = _turn_angles(guidance)
    turn_count = sum(angle_value > math.radians(5) for angle_value in turn_angles)
    duration_s = distance_m / vehicle.speed_mps
    estimated_energy = (
        distance_m * vehicle.distance_energy_wh_per_m
        + sum(turn_angles) * vehicle.turn_energy_wh_per_rad
        + duration_s * vehicle.sonar_power_w / 3600.0
    )
    return RoutePlan(
        vehicle_id=vehicle.id,
        assigned_cells=assigned_cells,
        waypoints=guidance,
        sweep_angle_deg=angle,
        lane_spacing_m=lane_spacing,
        distance_m=distance_m,
        transit_distance_m=max(0.0, transit_distance),
        turn_count=turn_count,
        estimated_energy_wh=estimated_energy,
        assigned_coverage_ratio=coverage_ratio(
            assigned_area,
            coverage_footprint(coverage_cells, vehicle.sonar_swath_m),
        ),
        cell_order=tuple((cell.cell_id, 0) for cell in coverage_cells),
        raw_coverage_cell_count=len(coverage_cells),
        coverage_cells=coverage_cells,
    )


def _cells_to_area(grid: GridGeometry, cells: Iterable[CellIndex]) -> BaseGeometry:
    half = grid.resolution_m / 2
    boxes = []
    for row, col in cells:
        center = grid.cell_center(row, col)
        boxes.append(
            box(center.x - half, center.y - half, center.x + half, center.y + half)
        )
    if not boxes:
        raise SimulationError("INITIAL_ROUTE_INFEASIBLE", "Partition has no cells")
    return unary_union(boxes)


def _assigned_sensor_area(
    grid: GridGeometry,
    cells: Iterable[CellIndex],
    free_space: FreeSpaceModel,
) -> BaseGeometry:
    """Return assigned water to sense, including sensor-reachable boundary cells.

    Vehicle centerlines remain constrained to ``navigable`` downstream.  The
    coverage target is the larger physical water area because the paper metric
    counts every free grid-cell center, including cells inside the safety inset.
    """
    return _cells_to_area(grid, cells).intersection(free_space.coverage_area)


def _safe_connector(
    start: Point2D,
    end: Point2D,
    free_space: FreeSpaceModel,
    grid: GridGeometry,
    cell_cache: Dict[Tuple[int, int], CellIndex],
    *,
    deadline_check=None,
) -> Tuple[Point2D, ...]:
    if deadline_check is not None:
        deadline_check()
    direct = LineString([(start.x, start.y), (end.x, end.y)])
    if free_space.navigable.covers(direct):
        if deadline_check is not None:
            deadline_check()
        return (end,)
    start_cell = _nearest_visible_navigable_cell(
        grid,
        start,
        free_space.navigable,
        cell_cache,
        deadline_check=deadline_check,
    )
    end_cell = _nearest_visible_navigable_cell(
        grid,
        end,
        free_space.navigable,
        cell_cache,
        deadline_check=deadline_check,
    )
    route = list(
        astar_grid(
            grid,
            start_cell,
            end_cell,
            deadline_check=deadline_check,
        )
    )
    points = []
    if route and _distance(start, route[0]) > 1e-8:
        if not free_space.navigable.covers(
            LineString([(start.x, start.y), (route[0].x, route[0].y)])
        ):
            raise SimulationError("INITIAL_ROUTE_INFEASIBLE", "Connector start is unsafe")
        points.append(route[0])
    points.extend(route[1:] if points else route)
    if not points or _distance(points[-1], end) > 1e-8:
        previous = points[-1] if points else start
        if not free_space.navigable.covers(
            LineString([(previous.x, previous.y), (end.x, end.y)])
        ):
            raise SimulationError("INITIAL_ROUTE_INFEASIBLE", "Connector end is unsafe")
        points.append(end)
    connector = _shortcut_navigable(
        (start,) + _deduplicate(points),
        free_space.navigable,
        deadline_check=deadline_check,
    )
    return connector[1:]


def _nearest_visible_navigable_cell(
    grid: GridGeometry,
    point: Point2D,
    navigable: BaseGeometry,
    cache: Dict[Tuple[int, int], CellIndex],
    *,
    deadline_check=None,
) -> CellIndex:
    if deadline_check is not None:
        deadline_check()
    key = (round(point.x * 1000), round(point.y * 1000))
    if key in cache:
        return cache[key]
    indices = np.argwhere(grid.navigable_mask)
    centers = grid.centers[grid.navigable_mask]
    distances = (centers[:, 0] - point.x) ** 2 + (centers[:, 1] - point.y) ** 2
    for selected_index in np.argsort(distances):
        if deadline_check is not None:
            deadline_check()
        selected = indices[int(selected_index)]
        cell = int(selected[0]), int(selected[1])
        center = grid.cell_center(*cell)
        if navigable.covers(
            LineString([(point.x, point.y), (center.x, center.y)])
        ):
            cache[key] = cell
            return cell
    raise SimulationError(
        "INITIAL_ROUTE_INFEASIBLE",
        "No visible navigable grid cell is reachable from connector endpoint",
        {"x": point.x, "y": point.y},
    )


def _trim_segment(segment: Segment2D, trim_m: float) -> Segment2D:
    length = segment.length_m
    if length <= 1e-9 or trim_m <= 0 or 2 * trim_m >= length:
        return segment
    ratio = trim_m / length
    delta_x = segment.end.x - segment.start.x
    delta_y = segment.end.y - segment.start.y
    return Segment2D(
        start=Point2D(
            segment.start.x + delta_x * ratio,
            segment.start.y + delta_y * ratio,
        ),
        end=Point2D(
            segment.end.x - delta_x * ratio,
            segment.end.y - delta_y * ratio,
        ),
    )


def _fillet_points(
    first: Point2D,
    corner: Point2D,
    last: Point2D,
    radius_m: float,
    sample_step_m: float,
) -> Tuple[Point2D, ...]:
    incoming_length = _distance(first, corner)
    outgoing_length = _distance(corner, last)
    if min(incoming_length, outgoing_length) <= 1e-8:
        return None
    incoming = (
        (corner.x - first.x) / incoming_length,
        (corner.y - first.y) / incoming_length,
    )
    outgoing = (
        (last.x - corner.x) / outgoing_length,
        (last.y - corner.y) / outgoing_length,
    )
    dot = max(-1.0, min(1.0, incoming[0] * outgoing[0] + incoming[1] * outgoing[1]))
    turn_angle = math.acos(dot)
    cross = incoming[0] * outgoing[1] - incoming[1] * outgoing[0]
    if turn_angle <= 1e-5 or abs(cross) <= 1e-8 or math.pi - turn_angle <= 1e-5:
        return None
    tangent_distance = radius_m * math.tan(turn_angle / 2)
    if tangent_distance >= 0.49 * min(incoming_length, outgoing_length):
        return None
    tangent_in = Point2D(
        corner.x - incoming[0] * tangent_distance,
        corner.y - incoming[1] * tangent_distance,
    )
    tangent_out = Point2D(
        corner.x + outgoing[0] * tangent_distance,
        corner.y + outgoing[1] * tangent_distance,
    )
    turn_sign = 1.0 if cross > 0 else -1.0
    left_normal = (-incoming[1], incoming[0])
    center = Point2D(
        tangent_in.x + turn_sign * left_normal[0] * radius_m,
        tangent_in.y + turn_sign * left_normal[1] * radius_m,
    )
    start_angle = math.atan2(tangent_in.y - center.y, tangent_in.x - center.x)
    end_angle = math.atan2(tangent_out.y - center.y, tangent_out.x - center.x)
    if turn_sign > 0:
        while end_angle <= start_angle:
            end_angle += 2 * math.pi
    else:
        while end_angle >= start_angle:
            end_angle -= 2 * math.pi
    arc_angle = end_angle - start_angle
    sample_count = max(2, int(math.ceil(abs(arc_angle) * radius_m / sample_step_m)))
    points = []
    for index in range(sample_count + 1):
        angle = start_angle + arc_angle * index / sample_count
        points.append(
            Point2D(
                center.x + radius_m * math.cos(angle),
                center.y + radius_m * math.sin(angle),
            )
        )
    return tuple(points)


def _remove_collinear(points: Sequence[Point2D]) -> Tuple[Point2D, ...]:
    if len(points) < 3:
        return tuple(points)
    result = [points[0]]
    for middle, last in zip(points[1:-1], points[2:]):
        first = result[-1]
        cross = (
            (middle.x - first.x) * (last.y - middle.y)
            - (middle.y - first.y) * (last.x - middle.x)
        )
        dot = (
            (middle.x - first.x) * (last.x - middle.x)
            + (middle.y - first.y) * (last.y - middle.y)
        )
        if abs(cross) > 1e-8 or dot <= 0.0:
            result.append(middle)
    result.append(points[-1])
    return _deduplicate(result)


def _shortcut_navigable(
    points: Sequence[Point2D],
    navigable: BaseGeometry,
    *,
    deadline_check=None,
) -> Tuple[Point2D, ...]:
    if deadline_check is not None:
        deadline_check()
    clean = _deduplicate(points)
    if len(clean) < 3:
        return clean
    result = [clean[0]]
    anchor = 0
    while anchor < len(clean) - 1:
        if deadline_check is not None:
            deadline_check()
        selected = anchor + 1
        for candidate in range(len(clean) - 1, anchor, -1):
            if deadline_check is not None:
                deadline_check()
            segment = LineString(
                [
                    (clean[anchor].x, clean[anchor].y),
                    (clean[candidate].x, clean[candidate].y),
                ]
            )
            if navigable.covers(segment):
                selected = candidate
                break
        result.append(clean[selected])
        anchor = selected
    return _deduplicate(result)


def _deduplicate(points: Sequence[Point2D]) -> Tuple[Point2D, ...]:
    result = []
    for point in points:
        if not result or _distance(result[-1], point) > 1e-8:
            result.append(point)
    return tuple(result)


def _polyline_distance(points: Sequence[Point2D]) -> float:
    return sum(_distance(first, second) for first, second in zip(points, points[1:]))


def _turn_angles(points: Sequence[Point2D]) -> Tuple[float, ...]:
    values = []
    for first, middle, last in zip(points, points[1:], points[2:]):
        incoming = math.atan2(middle.y - first.y, middle.x - first.x)
        outgoing = math.atan2(last.y - middle.y, last.x - middle.x)
        difference = abs((outgoing - incoming + math.pi) % (2 * math.pi) - math.pi)
        values.append(difference)
    return tuple(values)


def _distance(first: Point2D, second: Point2D) -> float:
    return math.hypot(second.x - first.x, second.y - first.y)


def _check_initial_deadline(deadline_monotonic_s: float) -> None:
    observed = time.monotonic()
    if observed < deadline_monotonic_s:
        return
    raise SimulationError(
        "INITIAL_PLAN_DEADLINE_EXHAUSTED",
        "Whole initial planning deadline exhausted",
        {
            "deadline_monotonic_s": deadline_monotonic_s,
            "observed_monotonic_s": observed,
        },
    )


def _is_initial_resource_exhaustion(error: SimulationError) -> bool:
    return error.code in {
        "HYBRID_TIMEOUT",
        "INITIAL_PLAN_DEADLINE_EXHAUSTED",
    }
