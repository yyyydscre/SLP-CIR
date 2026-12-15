"""Deterministic one-pass local coverage repair."""

import math
import time
import weakref
from dataclasses import dataclass, replace
from typing import Callable, Dict, Mapping, Optional, Tuple

from shapely.geometry import LineString, Point as ShapelyPoint
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from .ara_star import LatticeConnectorResult
from .coordinator import CoordinatorView
from .coverage_cells import (
    SweepCell,
    fit_sweep_cells_to_motion_domain,
    generate_sweep_segments,
)
from .coverage_closure import (
    CoverageClosureRequest,
    close_coverage,
    coverage_ratio as footprint_coverage_ratio,
)
from .dstar_lite import DStarLiteRegistry, connect_online
from .dubins import Pose2D, shortest_collision_free_dubins
from .endpoint_compatibility import (
    EndpointRouteCandidate,
    generate_endpoint_route_candidates,
)
from .errors import SimulationError
from .geometry import CellIndex, FreeSpaceModel, GridGeometry, validate_polyline
from .initial_planner import (
    RoutePlan,
    _cells_to_area,
    _close_lattice_coverage,
    _fillet_points,
    polyline_min_turn_radius,
)
from .models import PathCommand, Point2D, Scenario, VehicleSpec
from .planning_authority import ExactCandidateKey
from .planning_authority import planning_authority
from .planning_cost import current_at, validate_motion_path
from .reverse_adjacency import ReverseAdjacencyArtifactKey
from .replanner import (
    ReplanAssignment,
    ReplanDecision,
    TaskBlock,
    _polyline_distance,
    _route_heading,
)
from .state_lattice import LazyForwardLattice


_LATTICES = weakref.WeakKeyDictionary()
_CANDIDATE_BUDGET_FRACTION = 0.8
_MAX_ENDPOINT_CANDIDATES = 6


@dataclass(frozen=True)
class CandidateLowerBound:
    vehicle_id: str
    insertion_index: int
    approach_distance_m: float
    coverage_distance_m: float
    recovery_distance_m: float
    minimum_energy_wh: float
    normalized_cost: float


@dataclass(frozen=True)
class IncrementalReplanRequest:
    view: CoordinatorView
    blocks: Tuple[TaskBlock, ...]
    scenario: Scenario
    free_space: FreeSpaceModel
    grid: GridGeometry
    lattice_registry: DStarLiteRegistry
    geometry_revision: int
    physical_current_version: int
    ranking_current_version: int
    deadline_monotonic_s: float
    route_book_revisions: Optional[Mapping[str, int]] = None
    reverse_adjacency_registry: Optional[object] = None

    def prefix_length(self, vehicle_id: str) -> int:
        state = self.view.vehicles[vehicle_id]
        route = self.view.route_book[vehicle_id]
        return min(state.waypoint_index, len(route.waypoints))

    def route_book_revision(self, vehicle_id: str) -> int:
        if self.route_book_revisions is None:
            return 0
        return self.route_book_revisions.get(vehicle_id, -1)


@dataclass(frozen=True)
class ExactCandidateRequest:
    key: ExactCandidateKey
    block: TaskBlock
    vehicle: VehicleSpec
    original_route: RoutePlan
    start_pose: Pose2D
    insertion_index: int
    available_energy_wh: float
    request: IncrementalReplanRequest


@dataclass(frozen=True)
class ExactCandidatePlan:
    key: ExactCandidateKey
    waypoints: Tuple[Point2D, ...]
    assigned_cells: Tuple[CellIndex, ...]
    coverage_ratio: float
    task_footprint: BaseGeometry
    total_energy_wh: float
    recovery_energy_wh: float
    rank: Tuple
    hard_feasible: bool
    connector_diagnostics: Tuple[LatticeConnectorResult, ...]
    recovery_waypoints: Tuple[Point2D, ...] = ()
    failure_code: str = ""
    failure_stage: str = ""
    endpoint_candidate_count: int = 1
    endpoint_candidate_attempted_count: int = 1
    selected_endpoint_adjustment_type: str = "original"
    selected_entry_offset_m: float = 0.0
    selected_exit_offset_m: float = 0.0
    selected_entry_pose: Optional[Pose2D] = None
    selected_exit_pose: Optional[Pose2D] = None


@dataclass(frozen=True)
class IncrementalReplanDiagnostics:
    lower_bound_candidate_count: int
    exact_candidate_count: int
    exact_cache_hit_count: int
    first_incumbent_latency_s: float
    final_latency_s: float
    reused_expansion_count: int
    new_expansion_count: int
    failure_stage: str
    connector_call_count: int = 0


class ReplanRequestCache:
    """Memoize immutable exact plans for one local replan request."""

    def __init__(self, exact_planner: Callable[[ExactCandidateRequest], ExactCandidatePlan]):
        self._exact_planner = exact_planner
        self._results: Dict[ExactCandidateKey, ExactCandidatePlan] = {}
        self.hits = 0

    def get_or_plan(self, request: ExactCandidateRequest) -> ExactCandidatePlan:
        if request.key in self._results:
            self.hits += 1
            return self._results[request.key]
        result = self._exact_planner(request)
        self._results[request.key] = result
        return result

    @property
    def connector_call_count(self) -> int:
        return sum(
            len(result.connector_diagnostics)
            for result in self._results.values()
        )


def replan_incremental(request: IncrementalReplanRequest) -> ReplanDecision:
    if not isinstance(request, IncrementalReplanRequest):
        raise TypeError("replan_incremental requires IncrementalReplanRequest")
    started = time.monotonic()
    improvement_deadline = request.deadline_monotonic_s - 0.25
    if time.monotonic() >= improvement_deadline or not request.blocks:
        return _failed_decision(
            request,
            started,
            "LOCAL_REPLAN_DEADLINE_EXHAUSTED" if request.blocks else "",
            "candidate_search" if request.blocks else "",
            0,
            0,
            0,
        )

    block = request.blocks[0]
    exact_authority = replace(
        request, deadline_monotonic_s=improvement_deadline
    )
    ordered = []
    for vehicle_id in select_candidate_vehicles(request, block):
        state = request.view.vehicles[vehicle_id]
        route = request.view.route_book[vehicle_id]
        start_pose = Pose2D(
            state.estimated_position,
            state.heading_rad if state.heading_rad is not None else
            _route_heading(route.waypoints, max(0, state.waypoint_index - 1)),
        )
        for insertion_index in candidate_insertion_indices(
            request, block, vehicle_id
        ):
            lower_bound = _candidate_lower_bound(
                request, block, vehicle_id, insertion_index
            )
            key = ExactCandidateKey.from_request(
                task_block_revision=block.block_id,
                vehicle_id=vehicle_id,
                start_pose=start_pose,
                insertion_index=insertion_index,
                physical_current_version=request.physical_current_version,
                ranking_current_version=request.ranking_current_version,
                route_revision=state.route_revision,
            )
            ordered.append(
                (
                    lower_bound.normalized_cost,
                    insertion_index,
                    vehicle_id,
                    lower_bound,
                    ExactCandidateRequest(
                        key,
                        block,
                        request.view.vehicle_specs[vehicle_id],
                        route,
                        start_pose,
                        insertion_index,
                        state.energy_wh,
                        exact_authority,
                    ),
                )
            )
    ordered.sort(key=lambda item: item[:3])
    request_cache = ReplanRequestCache(_plan_exact_candidate)
    incumbent = None
    exact_count = 0
    first_incumbent_latency = math.nan
    candidate_budget_exhausted = False
    for candidate_index, (_, _, _, _, exact_request) in enumerate(ordered):
        if time.monotonic() >= improvement_deadline:
            break
        exact_count += 1
        now = time.monotonic()
        remaining_candidates = len(ordered) - candidate_index
        candidate_deadline = _candidate_deadline(
            now,
            improvement_deadline,
            remaining_candidates,
        )
        bounded_exact_request = replace(
            exact_request,
            request=replace(
                exact_request.request,
                deadline_monotonic_s=candidate_deadline,
            ),
        )
        try:
            candidate = request_cache.get_or_plan(bounded_exact_request)
        except SimulationError as error:
            if error.code == "LOCAL_REPLAN_DEADLINE_EXHAUSTED":
                observed = time.monotonic()
                reported_deadline = error.details.get("deadline_monotonic_s", candidate_deadline)
                if not isinstance(reported_deadline, (int, float)) or not math.isfinite(reported_deadline):
                    reported_deadline = candidate_deadline
                if (
                    reported_deadline <= candidate_deadline
                    and observed >= reported_deadline
                    and observed < request.deadline_monotonic_s
                ):
                    candidate_budget_exhausted = True
                    if observed >= improvement_deadline:
                        break
                    continue
                if incumbent is not None:
                    break
            raise
        observed = time.monotonic()
        if observed >= candidate_deadline:
            if candidate_deadline < improvement_deadline:
                continue
            break
        if candidate.hard_feasible and (
            incumbent is None or candidate.rank < incumbent.rank
        ):
            incumbent = candidate
            if not math.isfinite(first_incumbent_latency):
                first_incumbent_latency = time.monotonic() - started

    if incumbent is None:
        deadline_exhausted = candidate_budget_exhausted or time.monotonic() >= improvement_deadline
        failure_code = ""
        if deadline_exhausted:
            failure_code = ("LOCAL_REPLAN_DEADLINE_EXHAUSTED"
                            if time.monotonic() >= request.deadline_monotonic_s
                            else "LOCAL_REPLAN_NO_FEASIBLE_CANDIDATE")
        return _failed_decision(
            request,
            started,
            failure_code,
            "exact_search",
            len(ordered),
            exact_count,
            request_cache.hits,
        )
    if time.monotonic() >= request.deadline_monotonic_s:
        return _failed_decision(
            request,
            started,
            "LOCAL_REPLAN_DEADLINE_EXHAUSTED",
            "final_validation",
            len(ordered),
            exact_count,
            request_cache.hits,
        )

    vehicle_id = incumbent.key.vehicle_id
    state = request.view.vehicles[vehicle_id]
    route = request.view.route_book[vehicle_id]
    prefix_length = request.prefix_length(vehicle_id)
    command = PathCommand(
        vehicle_id=vehicle_id,
        route_revision=state.route_revision + 1,
        waypoints=incumbent.waypoints,
        assigned_cells=incumbent.assigned_cells,
        executed_prefix_length=prefix_length,
        recovery_waypoints=incumbent.recovery_waypoints,
    )
    try:
        _validate_final_incumbent(
            request, block, incumbent, command, state, route
        )
    except (SimulationError, ValueError) as error:
        deadline_exhausted = (
            isinstance(error, SimulationError)
            and error.code == "LOCAL_REPLAN_DEADLINE_EXHAUSTED"
        )
        return _failed_decision(
            request,
            started,
            (
                "LOCAL_REPLAN_DEADLINE_EXHAUSTED"
                if deadline_exhausted
                else "LOCAL_REPLAN_FINAL_VALIDATION_FAILED"
            ),
            "final_validation",
            len(ordered),
            exact_count,
            request_cache.hits,
        )
    final_latency = time.monotonic() - started
    reused = sum(
        item.reused_expansions
        for item in incumbent.connector_diagnostics
    )
    new = sum(item.new_expansions for item in incumbent.connector_diagnostics)
    diagnostics = IncrementalReplanDiagnostics(
        len(ordered),
        exact_count,
        request_cache.hits,
        first_incumbent_latency,
        final_latency,
        reused,
        new,
        "",
        connector_call_count=request_cache.connector_call_count,
    )
    if not _diagnostics_are_finite(diagnostics):
        return _failed_decision(
            request,
            started,
            "LOCAL_REPLAN_FINAL_VALIDATION_FAILED",
            "final_validation",
            len(ordered),
            exact_count,
            request_cache.hits,
        )
    if time.monotonic() >= request.deadline_monotonic_s:
        return _failed_decision(
            request,
            started,
            "LOCAL_REPLAN_DEADLINE_EXHAUSTED",
            "final_validation",
            len(ordered),
            exact_count,
            request_cache.hits,
        )
    original_remaining = _polyline_distance(route.waypoints[prefix_length:])
    replacement_remaining = _polyline_distance(command.waypoints[prefix_length:])
    modified = max(0.0, replacement_remaining - original_remaining)
    denominator = original_remaining + modified
    if time.monotonic() >= request.deadline_monotonic_s:
        return _failed_decision(
            request,
            started,
            "LOCAL_REPLAN_DEADLINE_EXHAUSTED",
            "publication",
            len(ordered),
            exact_count,
            request_cache.hits,
        )
    return ReplanDecision(
        assignments=(
            ReplanAssignment(block.block_id, vehicle_id, incumbent.rank[0]),
        ),
        commands=(command,),
        unresolved_blocks=tuple(request.blocks[1:]),
        runtime_s=final_latency,
        changed_vehicle_ids=(vehicle_id,),
        modified_path_fraction=(modified / denominator if denominator else 0.0),
        modified_path_length_m=modified,
        original_remaining_path_length_m=original_remaining,
        diagnostics=diagnostics,
    )


def _candidate_deadline(now, improvement_deadline, remaining_candidates):
    if remaining_candidates <= 1:
        return improvement_deadline
    remaining_budget = max(0.0, improvement_deadline - now)
    return min(
        improvement_deadline,
        now + remaining_budget * _CANDIDATE_BUDGET_FRACTION,
    )


def _plan_exact_candidate(exact: ExactCandidateRequest) -> ExactCandidatePlan:
    request = exact.request
    state = request.view.vehicles[exact.vehicle.id]
    original = exact.original_route.waypoints
    prefix = request.prefix_length(exact.vehicle.id)
    task_area = None
    try:
        task_area = _task_coverage_area(request, exact.block.cells)
        lane_spacing = exact.vehicle.sonar_swath_m * (
            1.0 - request.scenario.environment.lane_overlap_fraction
        )
        closure, local = _local_coverage_for_angle(
            request, task_area, exact.vehicle, exact.original_route.sweep_angle_deg, lane_spacing
        )
        centerline_clearance = min(
            exact.vehicle.min_turn_radius_m,
            exact.vehicle.sonar_swath_m / 2.0,
        )
        if (
            local
            and _polyline_distance(local) < centerline_clearance - 1e-9
            and ShapelyPoint(local[0].x, local[0].y).distance(
                request.free_space.navigable.boundary
            )
            < centerline_clearance - 1e-9
        ):
            closure = _close_lattice_coverage(
                vehicle=exact.vehicle,
                assigned_area=task_area,
                angle_deg=exact.original_route.sweep_angle_deg,
                lane_spacing_m=lane_spacing,
                free_space=request.free_space,
                grid=request.grid,
                deadline_monotonic_s=request.deadline_monotonic_s,
            )
            local = _coverage_waypoints(closure.cells, request)
        orthogonal_tried = False
        if local and polyline_min_turn_radius(local) < exact.vehicle.min_turn_radius_m - 0.05:
            orthogonal_tried = True
            # A narrow released block can make the inherited fleet sweep angle
            # produce turns that endpoint shifts cannot repair. Try one bounded
            # orthogonal sweep, with the same closure and downstream hard gates.
            try:
                alternate_closure, alternate_local = _local_coverage_for_angle(
                    request, task_area, exact.vehicle,
                    (exact.original_route.sweep_angle_deg + 90) % 180, lane_spacing,
                )
            except SimulationError as error:
                if error.code != "COVERAGE_CLOSURE_STALLED":
                    raise
            else:
                if alternate_local and polyline_min_turn_radius(alternate_local) >= exact.vehicle.min_turn_radius_m - 0.05:
                    closure, local = alternate_closure, alternate_local
            # An unusable orthogonal draft must still leave the existing
            # analytic boundary-corner fallback available below.
        if not local:
            raise SimulationError(
                "REPLAN_INFEASIBLE", "Coverage closure returned no route"
            )
        footprint = closure.footprint
        ratio = closure.coverage_ratio
        points = list(original[:prefix])
        if not points or points[-1] != state.estimated_position:
            points.append(state.estimated_position)
        if exact.insertion_index > prefix:
            points.extend(original[prefix:exact.insertion_index])
        before = points[-1]
        start_pose = Pose2D(
            before, (state.heading_rad if exact.insertion_index <= prefix
                     and state.heading_rad is not None
                     else _route_heading(tuple(points), len(points) - 1))
        )
        if exact.insertion_index < len(original):
            # A task is inserted as a loop at ``before``.  Returning to the
            # anchor preserves the original edge from the anchor to the next
            # unexecuted waypoint; connecting straight to that waypoint would
            # keep its endpoints but skip the scan segment between them.
            exit_point = before
            next_point = original[exact.insertion_index]
            exit_heading = math.atan2(
                next_point.y - before.y,
                next_point.x - before.x,
            )
        else:
            exit_point = exact.vehicle.recovery
            exit_heading = None
        corner_paths = _boundary_corner_coverage_paths(
            task_area,
            request.free_space.navigable,
            exact.vehicle,
            deadline_monotonic_s=request.deadline_monotonic_s,
        )
        certified_paths = corner_paths + _boundary_tail_trim_paths(
            tuple(local), task_area, request.free_space.navigable, exact.vehicle,
            deadline_monotonic_s=request.deadline_monotonic_s,
        )
        analytic_local = _select_analytic_coverage_path(
            (tuple(local), tuple(reversed(local))) + certified_paths,
            start_pose,
            exit_point,
            exit_heading,
            exact.vehicle,
            request.free_space.navigable,
            deadline_monotonic_s=request.deadline_monotonic_s,
        )
        boundary_risk = task_area.distance(
            request.free_space.navigable.boundary
        ) < exact.vehicle.min_turn_radius_m
        alternate_angles = []
        if analytic_local is None or boundary_risk:
            if not orthogonal_tried:
                alternate_angles.append((exact.original_route.sweep_angle_deg + 90) % 180)
            min_x, min_y, max_x, max_y = task_area.bounds
            major_axis = 0 if max_x - min_x >= max_y - min_y else 90
            alternate_angles.extend((major_axis, (major_axis + 90) % 180))
        # Raster boundary strips may require a horizontal/vertical pass even
        # when both inherited and orthogonal sweeps are diagonal. All choices
        # share the request deadline and retain the downstream hard gates.
        for alternate_angle in dict.fromkeys(alternate_angles):
            if (alternate_angle == exact.original_route.sweep_angle_deg % 180
                    or (orthogonal_tried and alternate_angle == (exact.original_route.sweep_angle_deg + 90) % 180)):
                continue
            try:
                alternate_closure, alternate_local = _local_coverage_for_angle(
                    request, task_area, exact.vehicle,
                    alternate_angle, lane_spacing,
                )
            except SimulationError as error:
                if error.code != "COVERAGE_CLOSURE_STALLED":
                    raise
            else:
                alternate_paths = (tuple(alternate_local), tuple(reversed(alternate_local)))
                alternate_choice = _select_analytic_coverage_path(
                    alternate_paths + (() if analytic_local is None else (analytic_local,)),
                    start_pose, exit_point, exit_heading, exact.vehicle,
                    request.free_space.navigable,
                    deadline_monotonic_s=request.deadline_monotonic_s,
                )
                if alternate_choice is not None and alternate_choice in alternate_paths:
                    closure, local = alternate_closure, alternate_local
                    footprint, ratio = closure.footprint, closure.coverage_ratio
                    analytic_local = alternate_choice
        if analytic_local is None:
            # Preserve an existing analytic choice; reverse scan directions only
            # when the original and certified alternatives have no analytic connection.
            reversed_scan_paths = _reversed_scan_segment_path(
                closure.cells, task_area, request.free_space.navigable, exact.vehicle,
                deadline_monotonic_s=request.deadline_monotonic_s,
            )
            certified_paths += reversed_scan_paths
            analytic_local = _select_analytic_coverage_path(
                reversed_scan_paths, start_pose, exit_point, exit_heading,
                exact.vehicle, request.free_space.navigable,
                deadline_monotonic_s=request.deadline_monotonic_s,
            )
        if analytic_local is not None:
            local = analytic_local
            if local in certified_paths:
                footprint = LineString(
                    tuple((point.x, point.y) for point in local)
                ).buffer(
                    exact.vehicle.sonar_swath_m / 2.0,
                    cap_style=1,
                    join_style=2,
                ).intersection(task_area)
                ratio = footprint_coverage_ratio(task_area, footprint)
        endpoint_candidates = generate_endpoint_route_candidates(
            tuple(local),
            request.grid,
            request.free_space.navigable,
            request.scenario.coverage_planner.heading_bins,
            exact.vehicle.min_turn_radius_m,
        )
        endpoint_candidates = _ordered_endpoint_candidates(
            endpoint_candidates,
            request.free_space.navigable,
        )
        endpoint_candidates = tuple(
            candidate
            for candidate in endpoint_candidates
            if _endpoint_candidate_passes_cheap_gates(
                candidate,
                request.free_space.navigable,
                exact.vehicle.min_turn_radius_m,
            )
        )
        if not endpoint_candidates:
            raise SimulationError(
                "REPLAN_INFEASIBLE",
                "No endpoint candidate passes the cheap motion gates",
                {"stage": "endpoint_compatibility"},
            )
        endpoint_candidates = _bounded_endpoint_candidates(endpoint_candidates)
        certified_from_actual_local_path = local in certified_paths
        # None recomputes coverage from the entire actual local motion path;
        # approach and continuation connectors do not contribute to this certificate.
        coverage_segments = None if certified_from_actual_local_path else tuple(
            segment
            for cell in closure.cells
            for segment in cell.segments
        )
        incumbent = None
        attempted_count = 0
        last_candidate_error = None
        endpoint_attempts = []
        bound_original_attempt = _original_endpoint_needs_bounded_attempt(
            endpoint_candidates[0],
            request.grid,
            request.free_space.navigable,
            exact.vehicle.min_turn_radius_m,
            request.scenario.coverage_planner.heading_bins,
        )
        for endpoint_index, endpoint_candidate in enumerate(endpoint_candidates):
            attempted_count += 1
            now = time.monotonic()
            endpoint_deadline = _endpoint_candidate_deadline(
                now,
                request.deadline_monotonic_s,
                endpoint_index,
                len(endpoint_candidates),
                bound_original_attempt,
            )
            bounded_exact = replace(
                exact,
                request=replace(
                    request,
                    deadline_monotonic_s=endpoint_deadline,
                ),
            )
            try:
                candidate = _evaluate_endpoint_route_candidate(
                    bounded_exact,
                    task_area,
                    tuple(local),
                    coverage_segments,
                    endpoint_candidate,
                    start_pose,
                )
            except SimulationError as error:
                error.details.setdefault(
                    "endpoint_candidate_index", endpoint_index
                )
                error.details.setdefault(
                    "endpoint_attempt_started_monotonic_s", now
                )
                error.details.setdefault(
                    "endpoint_attempt_deadline_monotonic_s",
                    endpoint_deadline,
                )
                error.details.setdefault(
                    "endpoint_overall_deadline_monotonic_s",
                    request.deadline_monotonic_s,
                )
                error.details.setdefault(
                    "endpoint_original_attempt_bounded",
                    bound_original_attempt,
                )
                error.details.setdefault(
                    "endpoint_adjustment_type",
                    endpoint_candidate.adjustment_type,
                )
                error.details.setdefault(
                    "endpoint_entry_pose",
                    {
                        "x": endpoint_candidate.entry_pose.point.x,
                        "y": endpoint_candidate.entry_pose.point.y,
                        "heading_rad": endpoint_candidate.entry_pose.heading_rad,
                    },
                )
                endpoint_attempts.append(
                    _endpoint_attempt_record(endpoint_candidate, error)
                )
                if error.details.get("stage") == "reverse_adjacency_lookup":
                    _attach_endpoint_attempt_diagnostics(
                        error, endpoint_candidates, endpoint_attempts
                    )
                    raise
                if error.code in {
                    "LOCAL_REPLAN_DEADLINE_EXHAUSTED",
                    "HYBRID_TIMEOUT",
                    "INITIAL_PLAN_DEADLINE_EXHAUSTED",
                }:
                    observed = time.monotonic()
                    reported_observed = error.details.get(
                        "observed_monotonic_s", -math.inf
                    )
                    if isinstance(reported_observed, (int, float)):
                        observed = max(observed, float(reported_observed))
                    reported_deadline = error.details.get(
                        "deadline_monotonic_s", endpoint_deadline
                    )
                    if not isinstance(reported_deadline, (int, float)):
                        reported_deadline = endpoint_deadline
                    reported_deadline = float(reported_deadline)
                    if (
                        reported_deadline
                        < request.deadline_monotonic_s - 1e-12
                        and reported_deadline
                        <= endpoint_deadline + 1e-12
                        and observed >= reported_deadline
                        and observed < request.deadline_monotonic_s
                    ):
                        error.details.setdefault(
                            "endpoint_candidate_index", endpoint_index
                        )
                        error.details.setdefault(
                            "endpoint_candidate_subdeadline", True
                        )
                        last_candidate_error = error
                        continue
                    if incumbent is not None:
                        break
                    _attach_endpoint_attempt_diagnostics(
                        error, endpoint_candidates, endpoint_attempts
                    )
                    raise
                if error.code not in {
                    "COVERAGE_CLOSURE_STALLED",
                    "LATTICE_CONNECTOR_INFEASIBLE",
                    "CURRENT_INFEASIBLE",
                    "ENERGY_INFEASIBLE",
                    "COST_INFEASIBLE",
                    "TURN_RADIUS_INFEASIBLE",
                    "INITIAL_ROUTE_INFEASIBLE",
                    "REPLAN_INFEASIBLE",
                }:
                    raise
                if (
                    last_candidate_error is None
                    or _endpoint_error_priority(error)
                    > _endpoint_error_priority(last_candidate_error)
                ):
                    last_candidate_error = error
                continue
            endpoint_attempts.append(
                _endpoint_attempt_record(endpoint_candidate, None)
            )
            if candidate.hard_feasible and (
                incumbent is None or candidate.rank < incumbent.rank
            ):
                incumbent = candidate
                if endpoint_candidate.adjustment_type == "original":
                    return replace(
                        incumbent,
                        endpoint_candidate_count=len(endpoint_candidates),
                        endpoint_candidate_attempted_count=attempted_count,
                    )
        if incumbent is not None:
            return replace(
                incumbent,
                endpoint_candidate_count=len(endpoint_candidates),
                endpoint_candidate_attempted_count=attempted_count,
            )
        if last_candidate_error is not None:
            _attach_endpoint_attempt_diagnostics(
                last_candidate_error,
                endpoint_candidates,
                endpoint_attempts,
            )
            raise last_candidate_error
        raise SimulationError(
            "REPLAN_INFEASIBLE",
            "No endpoint-compatible coverage route passed the hard gates",
            {"stage": "endpoint_compatibility"},
        )
    except SimulationError as error:
        if error.details.get("stage") == "reverse_adjacency_lookup":
            raise
        if (
            error.code in {
                "LOCAL_REPLAN_DEADLINE_EXHAUSTED",
                "HYBRID_TIMEOUT",
                "INITIAL_PLAN_DEADLINE_EXHAUSTED",
            }
            or time.monotonic() >= request.deadline_monotonic_s
        ):
            raise
        if error.code not in {
            "COVERAGE_CLOSURE_STALLED",
            "LATTICE_CONNECTOR_INFEASIBLE",
            "CURRENT_INFEASIBLE",
            "ENERGY_INFEASIBLE",
            "COST_INFEASIBLE",
            "TURN_RADIUS_INFEASIBLE",
            "INITIAL_ROUTE_INFEASIBLE",
            "REPLAN_INFEASIBLE",
        }:
            raise
        return _infeasible_exact_candidate(
            exact,
            task_area,
            failure_code=error.code,
            failure_stage=str(error.details.get("stage", "")),
        )


def _endpoint_candidate_deadline(
    now,
    overall_deadline,
    candidate_index,
    candidate_count,
    bound_original_attempt,
):
    if candidate_count <= 0 or not 0 <= candidate_index < candidate_count:
        raise ValueError("endpoint candidate index is outside the candidate set")
    if candidate_index == candidate_count - 1:
        return overall_deadline
    remaining = max(0.0, overall_deadline - now)
    if candidate_index == 0:
        if not bound_original_attempt or remaining < 2.0:
            return overall_deadline
        return min(overall_deadline, now + min(0.5, remaining * 0.1))
    return min(overall_deadline, now + remaining * _CANDIDATE_BUDGET_FRACTION)


def _ordered_endpoint_candidates(candidates, navigable):
    candidates = tuple(candidates)
    if not candidates:
        return ()
    original = tuple(
        candidate
        for candidate in candidates
        if candidate.adjustment_type == "original"
    )
    adjusted = tuple(
        candidate
        for candidate in candidates
        if candidate.adjustment_type != "original"
    )

    def adjusted_key(candidate):
        compatibility_rank = {
            "entry_and_exit": 0,
            "entry": 1,
            "exit": 2,
        }.get(candidate.adjustment_type, 3)
        clearances = []
        if candidate.entry_lattice_key is not None:
            clearances.append(
                ShapelyPoint(
                    candidate.entry_pose.point.x,
                    candidate.entry_pose.point.y,
                ).distance(navigable.boundary)
            )
        if candidate.exit_lattice_key is not None:
            clearances.append(
                ShapelyPoint(
                    candidate.exit_pose.point.x,
                    candidate.exit_pose.point.y,
                ).distance(navigable.boundary)
            )
        minimum_clearance = min(clearances) if clearances else -math.inf
        return (
            compatibility_rank,
            -minimum_clearance,
            candidate.entry_offset_m + candidate.exit_offset_m,
            candidate.stable_key,
        )

    return original[:1] + tuple(sorted(adjusted, key=adjusted_key))


def _bounded_endpoint_candidates(candidates):
    """Keep a deterministic, geometry-diverse endpoint shortlist.

    Endpoint compatibility can produce dozens of tiny offset variants. Each
    variant may invoke a collision-checked analytic connector, so trying all
    of them can consume the complete local-replan budget without changing the
    coverage certificate. Keep the original endpoint, prioritize combined
    entry/exit adjustments, retain a few single-end alternatives, then fill
    any remaining slots in the established order.
    """
    candidates = tuple(candidates)
    if len(candidates) <= _MAX_ENDPOINT_CANDIDATES:
        return candidates
    selected = []
    selected_keys = set()
    quotas = {"entry_and_exit": 3, "entry": 1, "exit": 1}
    counts = {key: 0 for key in quotas}
    for candidate in candidates:
        if candidate.adjustment_type == "original":
            selected.append(candidate)
            selected_keys.add(candidate.stable_key)
            break
    for candidate in candidates:
        kind = candidate.adjustment_type
        if kind not in quotas or counts[kind] >= quotas[kind]:
            continue
        if candidate.stable_key in selected_keys:
            continue
        selected.append(candidate)
        selected_keys.add(candidate.stable_key)
        counts[kind] += 1
    for candidate in candidates:
        if len(selected) >= _MAX_ENDPOINT_CANDIDATES:
            break
        if candidate.stable_key in selected_keys:
            continue
        selected.append(candidate)
        selected_keys.add(candidate.stable_key)
    return tuple(selected)


def _endpoint_candidate_passes_cheap_gates(candidate, navigable, min_turn_radius_m):
    """Reject endpoint geometry that cannot pass later motion validation."""
    points = tuple(candidate.points)
    if len(points) < 2 or not validate_polyline(points, navigable):
        return False
    return polyline_min_turn_radius(points) >= min_turn_radius_m - 0.05


def _original_endpoint_needs_bounded_attempt(
    candidate,
    grid,
    navigable,
    min_turn_radius_m,
    heading_bins,
):
    pose = candidate.entry_pose
    try:
        row, col = grid.cell_at(pose.point)
    except SimulationError:
        return True
    center = grid.cell_center(row, col)
    heading_step = 2.0 * math.pi / heading_bins
    heading_bin = int(
        math.floor((pose.heading_rad % (2.0 * math.pi)) / heading_step + 0.5)
    ) % heading_bins
    exact_heading = heading_bin * heading_step
    is_exact_lattice_pose = (
        _distance(pose.point, center) <= 1e-9
        and abs(
            (pose.heading_rad - exact_heading + math.pi)
            % (2.0 * math.pi)
            - math.pi
        )
        <= 1e-9
    )
    if is_exact_lattice_pose:
        return False
    clearance = ShapelyPoint(pose.point.x, pose.point.y).distance(
        navigable.boundary
    )
    return clearance < min_turn_radius_m - 1e-9


def _evaluate_endpoint_route_candidate(
    exact,
    task_area,
    original_local,
    coverage_segments,
    endpoint_candidate,
    start_pose,
):
    request = exact.request
    state = request.view.vehicles[exact.vehicle.id]
    original = exact.original_route.waypoints
    prefix = request.prefix_length(exact.vehicle.id)
    local = endpoint_candidate.points
    _check_publication_deadline(request.deadline_monotonic_s)
    footprint = _endpoint_candidate_footprint(
        task_area,
        original_local,
        coverage_segments,
        endpoint_candidate,
        exact.vehicle.sonar_swath_m,
    )
    ratio = footprint_coverage_ratio(task_area, footprint)
    _check_publication_deadline(request.deadline_monotonic_s)
    if ratio < 0.995:
        raise SimulationError(
            "REPLAN_INFEASIBLE",
            "Adjusted endpoint route does not close task coverage at 0.995",
            {
                "stage": "endpoint_coverage",
                "coverage_ratio": ratio,
                "adjustment_type": endpoint_candidate.adjustment_type,
            },
        )

    points = list(original[:prefix])
    if not points or points[-1] != state.estimated_position:
        points.append(state.estimated_position)
    if exact.insertion_index > prefix:
        points.extend(original[prefix:exact.insertion_index])
    approach = _online_connector_for_role(
        request,
        exact.vehicle,
        start_pose,
        endpoint_candidate.entry_pose,
        "approach",
    )
    points.extend(approach.points)
    points.extend(local[1:])
    connectors = [approach]
    if exact.insertion_index < len(original):
        anchor = start_pose.point
        after = original[exact.insertion_index]
        resume_heading = math.atan2(
            after.y - anchor.y,
            after.x - anchor.x,
        )
        continuation = _online_connector_for_role(
            request,
            exact.vehicle,
            endpoint_candidate.exit_pose,
            Pose2D(anchor, resume_heading),
            "continuation",
        )
        points.extend(continuation.points)
        points.extend(original[exact.insertion_index :])
        connectors.append(continuation)
    points = _deduplicate(points)
    recovery = _reusable_original_recovery(exact, points)
    if not recovery:
        recovery_connector = _online_connector_for_role(
            request,
            exact.vehicle,
            Pose2D(points[-1], _route_heading(points, len(points) - 1)),
            Pose2D(
                exact.vehicle.recovery,
                _route_heading((points[-1], exact.vehicle.recovery), 1),
            ),
            "recovery",
        )
        recovery = _deduplicate(recovery_connector.points)
        connectors.append(recovery_connector)
    future = _deduplicate(
        (state.estimated_position,) + tuple(points[prefix:])
    )
    # VehicleRuntime keeps sonar enabled throughout ACTIVE motion, including
    # transit and the pre-existing unfinished coverage route.
    coverage_distance = _polyline_distance(future)
    cost = validate_motion_path(
        future,
        exact.vehicle,
        request.free_space,
        exact.available_energy_wh,
        current_mps=current_at(request.scenario, request.view.now_s),
        coverage_distance_m=coverage_distance,
        recovery_points=recovery,
        deadline_check=lambda: _check_publication_deadline(
            request.deadline_monotonic_s
        ),
    )
    _check_publication_deadline(request.deadline_monotonic_s)
    hard_feasible = (
        validate_polyline(points, request.free_space.navigable)
        and cost.mission_total_energy_wh + exact.vehicle.reserve_energy_wh
        <= exact.available_energy_wh + 1e-9
    )
    normalized = cost.mission_total_energy_wh / max(
        exact.available_energy_wh, 1e-9
    )
    rank = (
        normalized,
        cost.distance_m,
        cost.heading_change_rad,
        endpoint_candidate.entry_offset_m + endpoint_candidate.exit_offset_m,
        exact.insertion_index,
        exact.vehicle.id,
        endpoint_candidate.stable_key,
    )
    return ExactCandidatePlan(
        key=exact.key,
        waypoints=tuple(points),
        assigned_cells=tuple(sorted(exact.block.cells)),
        coverage_ratio=ratio,
        task_footprint=footprint,
        total_energy_wh=cost.mission_total_energy_wh,
        recovery_energy_wh=cost.recovery_energy_wh,
        rank=rank,
        hard_feasible=hard_feasible,
        connector_diagnostics=tuple(connectors),
        recovery_waypoints=recovery,
        selected_endpoint_adjustment_type=endpoint_candidate.adjustment_type,
        selected_entry_offset_m=endpoint_candidate.entry_offset_m,
        selected_exit_offset_m=endpoint_candidate.exit_offset_m,
        selected_entry_pose=endpoint_candidate.entry_pose,
        selected_exit_pose=endpoint_candidate.exit_pose,
    )


def _endpoint_error_priority(error):
    return {
        "TURN_RADIUS_INFEASIBLE": 5,
        "CURRENT_INFEASIBLE": 4,
        "ENERGY_INFEASIBLE": 4,
        "COST_INFEASIBLE": 4,
        "INITIAL_ROUTE_INFEASIBLE": 3,
        "LATTICE_CONNECTOR_INFEASIBLE": 2,
        "COVERAGE_CLOSURE_STALLED": 1,
        "REPLAN_INFEASIBLE": 0,
    }.get(error.code, -1)


def _endpoint_attempt_record(candidate, error):
    return {
        "adjustment_type": candidate.adjustment_type,
        "entry_pose": {
            "x": candidate.entry_pose.point.x,
            "y": candidate.entry_pose.point.y,
            "heading_rad": candidate.entry_pose.heading_rad,
        },
        "exit_pose": {
            "x": candidate.exit_pose.point.x,
            "y": candidate.exit_pose.point.y,
            "heading_rad": candidate.exit_pose.heading_rad,
        },
        "entry_offset_m": candidate.entry_offset_m,
        "exit_offset_m": candidate.exit_offset_m,
        "status": "feasible" if error is None else "rejected",
        "failure_code": "" if error is None else error.code,
        "failure_stage": "" if error is None else str(
            error.details.get("stage", "")
        ),
    }


def _attach_endpoint_attempt_diagnostics(error, candidates, attempts):
    error.details.setdefault("endpoint_candidate_count", len(candidates))
    error.details.setdefault("endpoint_candidate_attempted_count", len(attempts))
    error.details.setdefault("endpoint_candidate_attempts", tuple(attempts))


def _endpoint_candidate_footprint(
    task_area,
    original_local,
    coverage_segments,
    endpoint_candidate,
    sonar_swath_m,
):
    if coverage_segments is None:
        line = LineString(
            tuple((point.x, point.y) for point in endpoint_candidate.points)
        )
        return line.buffer(
            sonar_swath_m / 2.0,
            cap_style=1,
            join_style=2,
        ).intersection(task_area)

    adjusted_local = endpoint_candidate.points
    original_entry = (original_local[0], original_local[1])
    adjusted_entry = (adjusted_local[0], adjusted_local[1])
    original_exit = (original_local[-2], original_local[-1])
    adjusted_exit = (adjusted_local[-2], adjusted_local[-1])
    rebuilt = []
    entry_replaced = adjusted_entry == original_entry
    exit_replaced = adjusted_exit == original_exit
    for segment in coverage_segments:
        original_pair = (segment.start, segment.end)
        pair = original_pair
        matches_entry = _same_undirected_segment(original_pair, original_entry)
        matches_exit = _same_undirected_segment(original_pair, original_exit)
        if matches_entry:
            pair = _orient_adjusted_segment(
                original_pair, original_entry, adjusted_entry
            )
            entry_replaced = True
        if matches_exit:
            pair = _orient_adjusted_segment(
                original_pair, original_exit, adjusted_exit
            )
            exit_replaced = True
        rebuilt.append(
            LineString(((pair[0].x, pair[0].y), (pair[1].x, pair[1].y))).buffer(
                sonar_swath_m / 2.0,
                cap_style=1,
                join_style=2,
            )
        )
    if not entry_replaced or not exit_replaced:
        raise SimulationError(
            "REPLAN_INFEASIBLE",
            "Adjusted endpoint segment is absent from coverage closure",
            {"stage": "endpoint_footprint"},
        )
    return unary_union(rebuilt).intersection(task_area)


def _same_undirected_segment(first, second):
    return first == second or first == tuple(reversed(second))


def _orient_adjusted_segment(actual, original, adjusted):
    return adjusted if actual == original else tuple(reversed(adjusted))


def _failed_decision(
    request,
    started,
    failure_code,
    failure_stage,
    lower_count,
    exact_count,
    cache_hits,
):
    latency = max(0.0, time.monotonic() - started)
    diagnostics = IncrementalReplanDiagnostics(
        lower_count,
        exact_count,
        cache_hits,
        0.0,
        latency,
        0,
        0,
        failure_stage,
    )
    return ReplanDecision(
        assignments=(),
        commands=(),
        unresolved_blocks=request.blocks,
        runtime_s=latency,
        changed_vehicle_ids=(),
        modified_path_fraction=0.0,
        modified_path_length_m=0.0,
        original_remaining_path_length_m=0.0,
        failure_code=failure_code,
        diagnostics=diagnostics,
    )


def _infeasible_exact_candidate(
    exact, task_area, *, failure_code="", failure_stage=""
):
    if task_area is None:
        task_area = _task_coverage_area(exact.request, exact.block.cells)
    return ExactCandidatePlan(
        exact.key,
        (),
        tuple(sorted(exact.block.cells)),
        0.0,
        task_area,
        math.inf,
        math.inf,
        (math.inf, math.inf, math.inf, exact.insertion_index, exact.vehicle.id),
        False,
        (),
        (),
        failure_code,
        failure_stage,
    )


def _reusable_original_recovery(exact, points):
    original = exact.original_route.waypoints
    recovery = _deduplicate(exact.original_route.recovery_waypoints)
    if (
        exact.insertion_index >= len(original)
        or not points
        or not original
        or points[-1] != original[-1]
        or not recovery
        or recovery[0] != original[-1]
        or recovery[-1] != exact.vehicle.recovery
    ):
        return ()
    terminal_motion = tuple(points[-2:]) if len(points) > 1 else (points[-1],)
    try:
        validate_motion_path(
            terminal_motion,
            exact.vehicle,
            exact.request.free_space,
            exact.available_energy_wh,
            current_mps=current_at(
                exact.request.scenario, exact.request.view.now_s
            ),
            coverage_distance_m=0.0,
            recovery_points=recovery,
            deadline_check=lambda: _check_publication_deadline(
                exact.request.deadline_monotonic_s
            ),
        )
    except SimulationError as error:
        if error.code == "LOCAL_REPLAN_DEADLINE_EXHAUSTED":
            raise
        return ()
    except ValueError:
        return ()
    return recovery


def _validate_final_incumbent(
    request, block, incumbent, command, state, route
):
    deadline_check = lambda: _check_publication_deadline(
        request.deadline_monotonic_s
    )
    deadline_check()
    prefix = command.executed_prefix_length
    if (
        incumbent.key.route_revision != state.route_revision
        or request.route_book_revision(command.vehicle_id)
        != state.route_revision
    ):
        raise SimulationError(
            "STALE_ROUTE_REVISION", "Route authority changed before publication"
        )
    if command.waypoints[:prefix] != route.waypoints[:prefix]:
        raise SimulationError(
            "EXECUTED_PREFIX_CHANGED", "Executed route prefix changed"
        )
    if not command.waypoints or not validate_polyline(
        command.waypoints,
        request.free_space.navigable,
        deadline_check=deadline_check,
    ):
        raise SimulationError(
            "REPLAN_INFEASIBLE", "Published route leaves navigable free space"
        )
    numeric = (
        incumbent.coverage_ratio,
        incumbent.total_energy_wh,
        incumbent.recovery_energy_wh,
    ) + tuple(incumbent.rank[:3])
    if (
        not all(math.isfinite(value) for value in numeric)
        or incumbent.total_energy_wh < 0.0
        or incumbent.recovery_energy_wh < 0.0
    ):
        raise SimulationError(
            "REPLAN_INFEASIBLE", "Stored exact feasibility is not finite"
        )
    task_area = _task_coverage_area(request, block.cells)
    actual_ratio = footprint_coverage_ratio(
        task_area, incumbent.task_footprint
    )
    if actual_ratio < 0.995 or abs(actual_ratio - incumbent.coverage_ratio) > 1e-9:
        raise SimulationError(
            "REPLAN_INFEASIBLE", "Task footprint does not close at 0.995"
        )
    if not _connector_diagnostics_are_finite(incumbent.connector_diagnostics):
        raise SimulationError(
            "REPLAN_INFEASIBLE", "Connector diagnostics are not finite"
        )
    recovery = incumbent.recovery_waypoints
    if (
        not recovery
        or recovery[0] != command.waypoints[-1]
        or recovery[-1] != request.view.vehicle_specs[command.vehicle_id].recovery
    ):
        raise SimulationError(
            "REPLAN_INFEASIBLE", "Verified recovery geometry is missing"
        )
    future = _deduplicate(
        (state.estimated_position,) + tuple(command.waypoints[prefix:])
    )
    vehicle = request.view.vehicle_specs[command.vehicle_id]
    coverage_distance = _polyline_distance(future)
    recomputed = validate_motion_path(
        future,
        vehicle,
        request.free_space,
        state.energy_wh,
        current_mps=current_at(request.scenario, request.view.now_s),
        coverage_distance_m=coverage_distance,
        recovery_points=recovery,
        deadline_check=deadline_check,
    )
    if (
        incumbent.total_energy_wh + 1e-9
        < recomputed.mission_total_energy_wh
        or abs(incumbent.recovery_energy_wh - recomputed.recovery_energy_wh)
        > 1e-6
    ):
        raise SimulationError(
            "REPLAN_INFEASIBLE", "Stored exact energy does not revalidate"
        )
    deadline_check()


def _connector_diagnostics_are_finite(diagnostics):
    for item in diagnostics:
        values = (
            item.length_m,
            item.duration_s,
            item.propulsion_energy_wh,
            item.heading_change_rad,
            item.first_incumbent_latency_s,
            item.final_latency_s,
            item.km,
        )
        if not all(math.isfinite(value) for value in values):
            return False
        if item.reused_expansions < 0 or item.new_expansions < 0:
            return False
        for search_pass in item.passes:
            if not all(
                math.isfinite(value)
                for value in (
                    search_pass.weight,
                    search_pass.incumbent_cost,
                )
            ):
                return False
    return True


def _diagnostics_are_finite(diagnostics):
    return all(
        math.isfinite(value)
        for value in (
            diagnostics.first_incumbent_latency_s,
            diagnostics.final_latency_s,
        )
    )


def _check_publication_deadline(deadline):
    observed = time.monotonic()
    if observed >= deadline:
        raise SimulationError(
            "LOCAL_REPLAN_DEADLINE_EXHAUSTED",
            "Local replan deadline exhausted during final validation",
            {
                "deadline_monotonic_s": deadline,
                "observed_monotonic_s": observed,
            },
        )


def _deduplicate(points):
    result = []
    for point in points:
        if not result or point != result[-1]:
            result.append(point)
    return tuple(result)


def _coverage_waypoints(cells, request):
    points = []
    for cell in cells:
        for segment in cell.segments:
            start, end = segment.start, segment.end
            if (
                points
                and _distance(points[-1], end) <= 1e-9
                and _distance(start, end) > 1e-12
            ):
                start, end = end, start
            if not points:
                points.append(start)
            elif points[-1] != start:
                points.extend(
                    _validated_direct_join(
                        points[-1], start, request
                    )
                )
            points.append(end)
    return _deduplicate(points)


def _split_cells_by_energy(cells, task_area, request, vehicle, available_energy_wh):
    """Split ordered scan cells at cell boundaries under an energy budget.

    The estimate is deliberately conservative: it includes all scan and join
    distance, sonar-on energy, and a straight recovery leg from the current
    prefix endpoint.  The geometry is not modified, so later certification can
    still apply the exact connector, curvature, and footprint gates.
    """
    del task_area  # Exact footprint certification remains the caller's job.
    ordered = tuple(cells)
    budget = float(available_energy_wh) - float(vehicle.reserve_energy_wh)
    if budget < -1e-9:
        return (), ordered

    def path_length(group):
        total = 0.0
        previous = None
        for cell in group:
            for segment in cell.segments:
                if previous is not None:
                    total += _distance(previous, segment.start)
                total += segment.length_m
                previous = segment.end
        return total, previous

    prefix = []
    for cell in ordered:
        candidate = tuple(prefix) + (cell,)
        distance_m, endpoint = path_length(candidate)
        if endpoint is None:
            continue
        distance_m += _distance(endpoint, vehicle.recovery)
        energy = (
            distance_m * vehicle.distance_energy_wh_per_m
            + distance_m / max(vehicle.speed_mps, 1e-9)
            * vehicle.sonar_power_w / 3600.0
        )
        if energy <= budget + 1e-9:
            prefix.append(cell)
            continue
        break
    return tuple(prefix), ordered[len(prefix):]


def _local_coverage_for_angle(request, task_area, vehicle, angle_deg, lane_spacing):
    _check_publication_deadline(request.deadline_monotonic_s)
    sweep_area = task_area.buffer(-max(1e-6, request.grid.resolution_m * 1e-6))
    raw_segments = generate_sweep_segments(
        sweep_area if not sweep_area.is_empty else task_area, angle_deg, lane_spacing
    )
    _check_publication_deadline(request.deadline_monotonic_s)
    cells = fit_sweep_cells_to_motion_domain(
        tuple(SweepCell(f"block-{index:04d}", (segment,)) for index, segment in enumerate(raw_segments)),
        request.free_space.navigable, vehicle.sonar_swath_m, request.free_space.navigable,
    )
    _check_publication_deadline(request.deadline_monotonic_s)
    closure = close_coverage(CoverageClosureRequest(
        assigned_navigable=task_area, initial_cells=cells, motion_domain=request.free_space.navigable,
        sweep_angle_deg=angle_deg, lane_spacing_m=lane_spacing, sonar_swath_m=vehicle.sonar_swath_m,
        grid_cell_area_m2=request.grid.resolution_m**2, deadline_monotonic_s=request.deadline_monotonic_s,
    ))
    return closure, _coverage_waypoints(closure.cells, request)


def _task_coverage_area(request, cells):
    return _cells_to_area(request.grid, cells).intersection(
        request.free_space.coverage_area
    )


def _reversed_scan_segment_path(cells, task_area, motion_domain, vehicle, *, deadline_monotonic_s):
    """Certify at most one path with every original scan segment reversed in place."""
    _check_publication_deadline(deadline_monotonic_s)
    if task_area.is_empty or task_area.area <= 0:
        return ()
    points = []
    for cell in cells:
        _check_publication_deadline(deadline_monotonic_s)
        for segment in cell.segments:
            _check_publication_deadline(deadline_monotonic_s)
            if _distance(segment.start, segment.end) <= 1e-9:
                return ()
            for point in (segment.end, segment.start):
                if not points or point != points[-1]:
                    points.append(point)
    _check_publication_deadline(deadline_monotonic_s)
    if len(points) < 2:
        return ()
    candidate = tuple(points)
    previous_direction = None
    for first, second in zip(candidate, candidate[1:]):
        _check_publication_deadline(deadline_monotonic_s)
        dx, dy = second.x - first.x, second.y - first.y
        length = math.hypot(dx, dy)
        if length <= 1e-9:
            return ()
        direction = (dx / length, dy / length)
        # Collinear reversals have no finite circumcircle, so the radius
        # estimate alone cannot reject this instantaneous 180-degree turn.
        if previous_direction is not None and (
            previous_direction[0] * direction[0] + previous_direction[1] * direction[1]
            <= -1.0 + 1e-10
        ):
            return ()
        previous_direction = direction
    line = LineString(tuple((point.x, point.y) for point in candidate))
    _check_publication_deadline(deadline_monotonic_s)
    navigable = motion_domain.covers(line)
    _check_publication_deadline(deadline_monotonic_s)
    if not navigable:
        return ()
    radius = polyline_min_turn_radius(candidate)
    _check_publication_deadline(deadline_monotonic_s)
    if radius < vehicle.min_turn_radius_m - 0.05:
        return ()
    footprint = line.buffer(vehicle.sonar_swath_m / 2.0, cap_style=1, join_style=2)
    _check_publication_deadline(deadline_monotonic_s)
    footprint = footprint.intersection(task_area)
    _check_publication_deadline(deadline_monotonic_s)
    ratio = footprint_coverage_ratio(task_area, footprint)
    _check_publication_deadline(deadline_monotonic_s)
    return (candidate,) if ratio >= 0.995 else ()


def _boundary_tail_trim_paths(local, task_area, motion_domain, vehicle, *, deadline_monotonic_s):
    """Certify one short tail trim near outer or obstacle motion-domain boundaries.

    Both boundary types are intentional; the actual trimmed path must still pass
    the coverage, curvature, navigability, and downstream connection hard gates.
    """
    _check_publication_deadline(deadline_monotonic_s)
    if len(local) < 3 or task_area.is_empty or task_area.area <= 0:
        return ()
    limit = min(vehicle.min_turn_radius_m, vehicle.sonar_swath_m / 2.0)
    if (
        _distance(local[-2], local[-1]) > limit
        or ShapelyPoint(local[-1].x, local[-1].y).distance(motion_domain.boundary) >= limit
    ):
        return ()
    candidate = tuple(local[:-1])
    line = LineString(tuple((point.x, point.y) for point in candidate))
    if not motion_domain.covers(line) or polyline_min_turn_radius(candidate) < vehicle.min_turn_radius_m - 0.05:
        return ()
    _check_publication_deadline(deadline_monotonic_s)
    footprint = line.buffer(vehicle.sonar_swath_m / 2.0, cap_style=1, join_style=2).intersection(task_area)
    ratio = footprint_coverage_ratio(task_area, footprint)
    _check_publication_deadline(deadline_monotonic_s)
    if ratio < 0.995:
        return ()
    return candidate, tuple(reversed(candidate))


def _boundary_corner_coverage_paths(
    task_area, motion_domain, vehicle, *, deadline_monotonic_s=math.inf
):
    _check_publication_deadline(deadline_monotonic_s)
    if task_area.is_empty or task_area.area <= 0.0:
        return ()
    task_vertices = _geometry_vertices(task_area)
    components = getattr(motion_domain, "geoms", (motion_domain,))
    candidates = {}
    for component in components:
        _check_publication_deadline(deadline_monotonic_s)
        rings = (component.exterior,) + tuple(component.interiors)
        for ring in rings:
            _check_publication_deadline(deadline_monotonic_s)
            coordinates = tuple(ring.coords[:-1])
            if len(coordinates) < 3:
                continue
            for index, (corner_x, corner_y) in enumerate(coordinates):
                _check_publication_deadline(deadline_monotonic_s)
                previous_x, previous_y = coordinates[index - 1]
                next_x, next_y = coordinates[(index + 1) % len(coordinates)]
                points = _fillet_points(
                    Point2D(float(previous_x), float(previous_y)),
                    Point2D(float(corner_x), float(corner_y)),
                    Point2D(float(next_x), float(next_y)),
                    vehicle.min_turn_radius_m,
                    0.5,
                )
                _check_publication_deadline(deadline_monotonic_s)
                if not points or len(points) < 2:
                    continue
                incoming_length = math.hypot(
                    corner_x - previous_x, corner_y - previous_y
                )
                outgoing_length = math.hypot(next_x - corner_x, next_y - corner_y)
                incoming = (
                    (corner_x - previous_x) / incoming_length,
                    (corner_y - previous_y) / incoming_length,
                )
                outgoing = (
                    (next_x - corner_x) / outgoing_length,
                    (next_y - corner_y) / outgoing_length,
                )
                base_extensions = {
                    vehicle.min_turn_radius_m * fraction
                    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0)
                }
                useful_entry = max(
                    (
                        (points[0].x - point.x) * incoming[0]
                        + (points[0].y - point.y) * incoming[1]
                        for point in task_vertices
                    ),
                    default=0.0,
                )
                useful_exit = max(
                    (
                        (point.x - points[-1].x) * outgoing[0]
                        + (point.y - points[-1].y) * outgoing[1]
                        for point in task_vertices
                    ),
                    default=0.0,
                )
                entry_extensions = tuple(
                    sorted(
                        base_extensions
                        | {
                            max(0.0, useful_entry),
                            max(
                                0.0,
                                useful_entry - vehicle.sonar_swath_m / 2.0,
                            ),
                        }
                    )
                )
                exit_extensions = tuple(
                    sorted(
                        base_extensions
                        | {
                            max(0.0, useful_exit),
                            max(
                                0.0,
                                useful_exit - vehicle.sonar_swath_m / 2.0,
                            ),
                        }
                    )
                )
                for entry_extension in entry_extensions:
                    for exit_extension in exit_extensions:
                        _check_publication_deadline(deadline_monotonic_s)
                        expanded = list(points)
                        if entry_extension > 0.0:
                            expanded.insert(
                                0,
                                Point2D(
                                    points[0].x - incoming[0] * entry_extension,
                                    points[0].y - incoming[1] * entry_extension,
                                ),
                            )
                        if exit_extension > 0.0:
                            expanded.append(
                                Point2D(
                                    points[-1].x + outgoing[0] * exit_extension,
                                    points[-1].y + outgoing[1] * exit_extension,
                                )
                            )
                        line = LineString(
                            tuple((point.x, point.y) for point in expanded)
                        )
                        _check_publication_deadline(deadline_monotonic_s)
                        if not motion_domain.covers(line):
                            continue
                        footprint = line.buffer(
                            vehicle.sonar_swath_m / 2.0,
                            cap_style=1,
                            join_style=2,
                        )
                        _check_publication_deadline(deadline_monotonic_s)
                        ratio = task_area.intersection(footprint).area / task_area.area
                        _check_publication_deadline(deadline_monotonic_s)
                        if ratio < 0.995:
                            continue
                        for candidate in (
                            tuple(expanded),
                            tuple(reversed(expanded)),
                        ):
                            key = tuple(
                                (point.x.hex(), point.y.hex()) for point in candidate
                            )
                            candidates[key] = candidate
    _check_publication_deadline(deadline_monotonic_s)
    result = tuple(
        candidate
        for _, candidate in sorted(
            (
                (
                    (
                        _polyline_distance(candidate),
                        tuple((point.x, point.y) for point in candidate),
                    ),
                    candidate,
                )
                for candidate in candidates.values()
            ),
            key=lambda item: item[0],
        )
    )
    _check_publication_deadline(deadline_monotonic_s)
    return result


def _geometry_vertices(geometry):
    if geometry.is_empty:
        return ()
    if geometry.geom_type == "Polygon":
        return tuple(
            Point2D(float(x), float(y))
            for ring in (geometry.exterior,) + tuple(geometry.interiors)
            for x, y in ring.coords[:-1]
        )
    return tuple(
        point
        for component in getattr(geometry, "geoms", ())
        for point in _geometry_vertices(component)
    )


def _select_analytic_coverage_path(
    candidates,
    start_pose,
    exit_point,
    exit_heading_rad,
    vehicle,
    motion_domain,
    *,
    deadline_monotonic_s=math.inf,
):
    _check_publication_deadline(deadline_monotonic_s)
    ranked = []
    for candidate in candidates:
        _check_publication_deadline(deadline_monotonic_s)
        points = _deduplicate(candidate)
        if len(points) < 2:
            continue
        line = LineString(tuple((point.x, point.y) for point in points))
        if not motion_domain.covers(line):
            continue
        if polyline_min_turn_radius(points) < vehicle.min_turn_radius_m - 0.05:
            continue
        entry_pose = Pose2D(points[0], _route_heading(points, 0))
        approach = shortest_collision_free_dubins(
            start_pose,
            entry_pose,
            vehicle.min_turn_radius_m,
            0.5,
            motion_domain,
        )
        _check_publication_deadline(deadline_monotonic_s)
        if approach is None:
            continue
        terminal_heading = (
            exit_heading_rad
            if exit_heading_rad is not None
            else math.atan2(
                exit_point.y - points[-1].y,
                exit_point.x - points[-1].x,
            )
        )
        departure = shortest_collision_free_dubins(
            Pose2D(points[-1], _route_heading(points, len(points) - 1)),
            Pose2D(exit_point, terminal_heading),
            vehicle.min_turn_radius_m,
            0.5,
            motion_domain,
        )
        _check_publication_deadline(deadline_monotonic_s)
        if departure is None:
            continue
        rank = (
            approach.length_m + _polyline_distance(points) + departure.length_m,
            tuple((point.x, point.y) for point in points),
        )
        ranked.append((rank, points))
    _check_publication_deadline(deadline_monotonic_s)
    return None if not ranked else min(ranked, key=lambda item: item[0])[1]


def _validated_direct_join(start, end, request):
    _check_publication_deadline(request.deadline_monotonic_s)
    if not validate_polyline((start, end), request.free_space.navigable):
        raise SimulationError(
            "LATTICE_CONNECTOR_INFEASIBLE",
            "Online coverage sweep join requires a mapped D* connector",
            {"stage": "coverage_join"},
        )
    _check_publication_deadline(request.deadline_monotonic_s)
    return (end,)


def _online_connector(request, vehicle, start_pose, goal_pose):
    if (
        isinstance(request.lattice_registry, DStarLiteRegistry)
        and request.reverse_adjacency_registry is None
        and bool(
            getattr(
                request.scenario.coverage_planner,
                "require_precomputed_adjacency",
                True,
            )
        )
    ):
        raise SimulationError(
            "LATTICE_CONNECTOR_INFEASIBLE",
            "Validated reverse adjacency is unavailable",
            {"stage": "reverse_adjacency_lookup"},
        )
    by_vehicle = _LATTICES.setdefault(request.lattice_registry, {})
    authority_key = (
        vehicle.id,
        request.geometry_revision,
        id(request.reverse_adjacency_registry),
    )
    lattice = by_vehicle.get(authority_key)
    if lattice is None:
        provider = None
        if request.reverse_adjacency_registry is not None:
            artifact_key = ReverseAdjacencyArtifactKey.from_inputs(
                request.scenario,
                request.grid,
                vehicle,
                heading_bins=request.scenario.coverage_planner.heading_bins,
                sample_step_m=0.5,
            )
            provider = request.reverse_adjacency_registry.provider_for(
                artifact_key
            )
        lattice = LazyForwardLattice(
            planning_authority(
                request.scenario,
                request.grid,
                vehicle,
                request.physical_current_version,
                request.ranking_current_version,
            ),
            vehicle,
            request.free_space,
            request.grid,
            heading_bins=request.scenario.coverage_planner.heading_bins,
            sample_step_m=0.5,
            template_provider=provider,
        )
        by_vehicle[authority_key] = lattice
    try:
        return connect_online(
            lattice,
            start_pose,
            goal_pose,
            current_at(request.scenario, request.view.now_s),
            registry=request.lattice_registry,
            geometry_revision=request.geometry_revision,
            physical_current_version=request.physical_current_version,
            ranking_current_version=request.ranking_current_version,
            deadline_monotonic_s=request.deadline_monotonic_s,
            require_precomputed_adjacency=(
                request.reverse_adjacency_registry is not None
            ),
            prefer_direct_analytic=True,
        )
    except SimulationError as error:
        error.details.setdefault("stage", "online_connector")
        raise


def _online_connector_for_role(
    request, vehicle, start_pose, goal_pose, connector_role
):
    try:
        return _online_connector(request, vehicle, start_pose, goal_pose)
    except SimulationError as error:
        error.details.setdefault("connector_role", connector_role)
        error.details.setdefault(
            "connector_start_pose",
            {
                "x": start_pose.point.x,
                "y": start_pose.point.y,
                "heading_rad": start_pose.heading_rad,
            },
        )
        error.details.setdefault(
            "connector_goal_pose",
            {
                "x": goal_pose.point.x,
                "y": goal_pose.point.y,
                "heading_rad": goal_pose.heading_rad,
            },
        )
        raise


def candidate_insertion_indices(
    request: IncrementalReplanRequest,
    block: TaskBlock,
    vehicle_id: str,
) -> Tuple[int, ...]:
    prefix = request.prefix_length(vehicle_id)
    route = request.view.route_book[vehicle_id].waypoints
    centroid = task_block_centroid(block, request.grid)
    nearest = min(
        range(prefix, len(route) + 1),
        key=lambda index: (_distance(_insertion_point(route, index), centroid), index),
    )
    ranked = sorted(
        {prefix, nearest, len(route)},
        key=lambda index: (
            _geometric_increment_lower_bound(request, block, vehicle_id, index),
            index,
        ),
    )
    return tuple(ranked[:2])


def select_candidate_vehicles(
    request: IncrementalReplanRequest,
    block: TaskBlock,
) -> Tuple[str, ...]:
    ranked = []
    for vehicle_id in sorted(request.view.vehicle_specs):
        state = request.view.vehicles.get(vehicle_id)
        route = request.view.route_book.get(vehicle_id)
        if state is None or route is None:
            continue
        is_source = vehicle_id == block.source_vehicle_id
        if (is_source and state.health != "COMPLETED") or (
            not is_source and state.health not in {"ACTIVE", "HOLDING", "COMPLETED"}
        ):
            continue
        if (
            state.received_at_s > request.view.now_s
            or state.packet_timestamp_s > request.view.now_s
            or not math.isfinite(state.energy_wh)
            or request.view.now_s - state.packet_timestamp_s
            > request.scenario.communication.period_s + 1e-9
            or request.view.now_s - state.received_at_s
            > request.scenario.communication.period_s + 1e-9
            or request.route_book_revision(vehicle_id)
            != state.route_revision
        ):
            continue
        bounds = tuple(
            _candidate_lower_bound(request, block, vehicle_id, insertion_index)
            for insertion_index in candidate_insertion_indices(
                request, block, vehicle_id
            )
        )
        feasible = tuple(
            bound
            for bound in bounds
            if math.isfinite(bound.normalized_cost)
            and bound.minimum_energy_wh
            + request.view.vehicle_specs[vehicle_id].reserve_energy_wh
            <= state.energy_wh + 1e-9
        )
        if not feasible:
            continue
        best = min(feasible, key=lambda item: (item.normalized_cost, item.insertion_index))
        ranked.append(
            (
                best.normalized_cost,
                len(route.assigned_cells),
                vehicle_id,
            )
        )
    return tuple(item[2] for item in sorted(ranked)[:2])


def task_block_centroid(block: TaskBlock, grid: GridGeometry) -> Point2D:
    centers = tuple(grid.cell_center(row, col) for row, col in block.cells)
    if not centers:
        raise ValueError("task block must contain at least one cell")
    return Point2D(
        sum(point.x for point in centers) / len(centers),
        sum(point.y for point in centers) / len(centers),
    )


def _candidate_lower_bound(request, block, vehicle_id, insertion_index):
    spec = request.view.vehicle_specs[vehicle_id]
    route = request.view.route_book[vehicle_id].waypoints
    centroid = task_block_centroid(block, request.grid)
    insertion = _insertion_point(route, insertion_index)
    approach = _distance(insertion, centroid)
    coverage = max(
        request.grid.resolution_m,
        len(block.cells) * request.grid.resolution_m**2 / spec.sonar_swath_m,
    )
    recovery = _distance(centroid, spec.recovery)
    current = current_at(request.scenario, request.view.now_s)
    reachable = (
        _straight_current_reachable(insertion, centroid, spec, current)
        and _straight_current_reachable(
            centroid, spec.recovery, spec, current
        )
    )
    minimum_energy = (
        (approach + coverage + recovery) * spec.distance_energy_wh_per_m
        + spec.sonar_power_w * coverage / max(spec.speed_mps, 1e-9) / 3600.0
    )
    scale = max(request.grid.width, request.grid.height) * request.grid.resolution_m
    normalized = (approach + coverage + recovery) / max(scale, 1e-9)
    if not reachable:
        minimum_energy = math.inf
        normalized = math.inf
    return CandidateLowerBound(
        vehicle_id,
        insertion_index,
        approach,
        coverage,
        recovery,
        minimum_energy,
        normalized,
    )


def _geometric_increment_lower_bound(request, block, vehicle_id, insertion_index):
    route = request.view.route_book[vehicle_id].waypoints
    centroid = task_block_centroid(block, request.grid)
    before = _insertion_point(route, insertion_index)
    after = route[insertion_index] if insertion_index < len(route) else None
    increment = _distance(before, centroid)
    if after is not None:
        increment += _distance(centroid, after) - _distance(before, after)
    return max(0.0, increment)


def _insertion_point(route, insertion_index):
    if not route:
        raise ValueError("route must contain at least one waypoint")
    if insertion_index <= 0:
        return route[0]
    return route[min(insertion_index - 1, len(route) - 1)]


def _straight_current_reachable(start, goal, vehicle, current):
    distance = _distance(start, goal)
    if distance <= 1e-12:
        return True
    ux = (goal.x - start.x) / distance
    uy = (goal.y - start.y) / distance
    return vehicle.speed_mps + current.x * ux + current.y * uy > 1e-9


def _distance(first, second):
    return math.hypot(second.x - first.x, second.y - first.y)
