"""Belief-only local coverage task release and route repair."""

import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from shapely import affinity
from shapely.geometry import LineString

from .coordinator import CoordinatorView, ReplanTrigger
from .coverage_cells import generate_sweep_segments, fit_segment_to_motion_domain
from .coverage_map import CellStatus
from .dubins import Pose2D
from .errors import SimulationError
from .geometry import CellIndex, FreeSpaceModel, GridGeometry, validate_polyline
from .hierarchical_planner import (
    HierarchicalPlanRequest,
    HierarchicalPlannerConfig,
    plan_hierarchical_route,
)
from .hybrid_connector import HybridConnectorConfig, plan_hybrid_connector
from .initial_planner import (
    RoutePlan,
    _cells_to_area,
    _safe_connector,
)
from .models import PathCommand, Point2D, Scenario, VehicleSpec
from .planning_cost import current_at, validate_motion_path

if TYPE_CHECKING:
    from .incremental_replanner import IncrementalReplanDiagnostics


@dataclass(frozen=True)
class TaskBlock:
    block_id: str
    cells: Tuple[CellIndex, ...]
    source_vehicle_id: str


@dataclass(frozen=True)
class ReplanAssignment:
    block_id: str
    vehicle_id: str
    incremental_cost: float


@dataclass(frozen=True)
class ReplanDecision:
    assignments: Tuple[ReplanAssignment, ...]
    commands: Tuple[PathCommand, ...]
    unresolved_blocks: Tuple[TaskBlock, ...]
    runtime_s: float
    changed_vehicle_ids: Tuple[str, ...]
    modified_path_fraction: float
    modified_path_length_m: float
    original_remaining_path_length_m: float
    failure_code: str = ""
    diagnostics: Optional["IncrementalReplanDiagnostics"] = None


@dataclass(frozen=True)
class _CandidateEstimate:
    approach_distance_m: float
    cover_distance_m: float
    recovery_distance_m: float
    turn_radians: float
    overlap_fraction: float
    mission_energy_wh: float


def find_affected_blocks(
    view: CoordinatorView,
    trigger: ReplanTrigger,
    grid: GridGeometry,
    buffer_m: float,
) -> Tuple[TaskBlock, ...]:
    if not isinstance(view, CoordinatorView):
        raise TypeError("find_affected_blocks requires CoordinatorView")
    seeds = set(trigger.cells)
    if not seeds:
        seeds.update(view.pending_released_cells)
    radius = max(0, int(math.ceil(buffer_m / grid.resolution_m)))
    affected = set()
    for seed_row, seed_col in seeds:
        for row in range(max(0, seed_row - radius), min(grid.height, seed_row + radius + 1)):
            for col in range(max(0, seed_col - radius), min(grid.width, seed_col + radius + 1)):
                if grid.free_mask[row, col] and abs(row - seed_row) + abs(col - seed_col) <= radius:
                    if view.belief_coverage.status[row, col] != CellStatus.COVERED or (row, col) in seeds:
                        affected.add((row, col))
    components = _connected_components(affected, grid)
    return tuple(
        TaskBlock(
            block_id=f"{trigger.vehicle_id}-{index:03d}",
            cells=component,
            source_vehicle_id=trigger.vehicle_id,
        )
        for index, component in enumerate(components)
    )


def replan_local(
    view: CoordinatorView,
    blocks: Sequence[TaskBlock] = None,
    scenario: Scenario = None,
    free_space: FreeSpaceModel = None,
    grid: GridGeometry = None,
) -> ReplanDecision:
    from .incremental_replanner import (
        IncrementalReplanRequest,
        replan_incremental,
    )

    if isinstance(view, IncrementalReplanRequest):
        if any(value is not None for value in (blocks, scenario, free_space, grid)):
            raise TypeError("incremental replan request must be the only argument")
        return replan_incremental(view)
    if not isinstance(view, CoordinatorView):
        raise TypeError("replan_local requires CoordinatorView")
    deadline_monotonic_s = (
        time.monotonic() + scenario.coverage_planner.local_replan_budget_s
    )
    _check_local_deadline(deadline_monotonic_s)
    started = time.perf_counter()
    pending = list(blocks)
    assignments = []
    unresolved = []
    load = {vehicle_id: 0.0 for vehicle_id in view.vehicle_specs}
    energy_spent = {vehicle_id: 0.0 for vehicle_id in view.vehicle_specs}
    assignment_blocks: Dict[str, List[TaskBlock]] = {}

    while pending:
        _check_local_deadline(deadline_monotonic_s)
        ranked = []
        for block in pending:
            _check_local_deadline(deadline_monotonic_s)
            costs = _candidate_costs(
                view,
                block,
                scenario,
                free_space,
                grid,
                load,
                energy_spent,
                deadline_monotonic_s,
            )
            finite = sorted(
                (cost, vehicle_id)
                for vehicle_id, cost in costs.items()
                if math.isfinite(cost)
            )
            if not finite:
                regret = -math.inf
                best = None
            elif len(finite) == 1:
                regret = math.inf
                best = finite[0]
            else:
                regret = finite[1][0] - finite[0][0]
                best = finite[0]
            ranked.append((regret, block.block_id, block, best))
        _, _, block, best = min(
            ranked,
            key=lambda item: (-item[0], item[1]),
        )
        pending.remove(block)
        if best is None:
            unresolved.append(block)
            continue
        cost, vehicle_id = best
        assignments.append(ReplanAssignment(block.block_id, vehicle_id, cost))
        assignment_blocks.setdefault(vehicle_id, []).append(block)
        load[vehicle_id] += len(block.cells)
        spec = view.vehicle_specs[vehicle_id]
        estimate = _candidate_estimate(
            view,
            block,
            scenario,
            spec,
            free_space,
            grid,
            deadline_monotonic_s,
        )
        energy_spent[vehicle_id] += estimate.mission_energy_wh

    commands = []
    failed_block_ids = set()
    total_original_remaining = 0.0
    total_modified = 0.0
    for vehicle_id in sorted(assignment_blocks):
        _check_local_deadline(deadline_monotonic_s)
        state = view.vehicles[vehicle_id]
        original = view.route_book[vehicle_id]
        current_points = tuple(original.waypoints)
        assigned_cells = set(original.assigned_cells)
        prefix_length = min(state.waypoint_index, len(current_points))
        original_remaining = _polyline_distance(current_points[prefix_length:])
        total_original_remaining += original_remaining
        applied = []
        for block in assignment_blocks[vehicle_id]:
            _check_local_deadline(deadline_monotonic_s)
            if _uses_hierarchical_repair(scenario):
                insertion = _insert_hierarchical_block_guidance(
                    current_points,
                    prefix_length,
                    block,
                    view.vehicle_specs[vehicle_id],
                    state.estimated_position,
                    _route_heading(
                        original.waypoints, max(0, prefix_length - 1)
                    ),
                    state.energy_wh,
                    scenario,
                    free_space,
                    grid,
                    view.now_s,
                    deadline_monotonic_s,
                )
            else:
                insertion = _insert_block_guidance(
                    current_points,
                    prefix_length,
                    block,
                    view.vehicle_specs[vehicle_id],
                    free_space,
                    grid,
                    original.sweep_angle_deg,
                )
            _check_local_deadline(deadline_monotonic_s)
            if insertion is None:
                failed_block_ids.add(block.block_id)
                unresolved.append(block)
                continue
            current_points = insertion
            assigned_cells.update(block.cells)
            applied.append(block)
        if not applied:
            continue
        total_modified += max(
            0.0,
            _polyline_distance(current_points[prefix_length:]) - original_remaining,
        )
        command = PathCommand(
            vehicle_id=vehicle_id,
            route_revision=state.route_revision + 1,
            waypoints=current_points,
            assigned_cells=tuple(
                sorted(cell for block in applied for cell in block.cells)
            ),
            executed_prefix_length=prefix_length,
        )
        if _uses_hierarchical_repair(scenario):
            try:
                _validate_hierarchical_command(
                    command, state, original, view.vehicle_specs[vehicle_id],
                    scenario, free_space, grid, view.now_s,
                    deadline_monotonic_s,
                )
            except SimulationError as error:
                if _is_planning_resource_exhaustion(error):
                    raise
                for block in applied:
                    failed_block_ids.add(block.block_id)
                    unresolved.append(block)
                continue
        commands.append(command)

    if failed_block_ids:
        assignments = [
            assignment
            for assignment in assignments
            if assignment.block_id not in failed_block_ids
        ]
    changed = tuple(command.vehicle_id for command in commands)
    denominator = total_original_remaining + total_modified
    modified_fraction = total_modified / denominator if denominator > 0 else 0.0
    _check_local_deadline(deadline_monotonic_s)
    return ReplanDecision(
        assignments=tuple(assignments),
        commands=tuple(commands),
        unresolved_blocks=tuple(sorted(set(unresolved), key=lambda block: block.block_id)),
        runtime_s=time.perf_counter() - started,
        changed_vehicle_ids=changed,
        modified_path_fraction=modified_fraction,
        modified_path_length_m=total_modified,
        original_remaining_path_length_m=total_original_remaining,
    )


def _candidate_costs(
    view: CoordinatorView,
    block: TaskBlock,
    scenario: Scenario,
    free_space: FreeSpaceModel,
    grid: GridGeometry,
    load: Mapping[str, float],
    energy_spent: Mapping[str, float],
    deadline_monotonic_s: float,
) -> Mapping[str, float]:
    result = {}
    max_dimension = max(grid.width, grid.height) * grid.resolution_m
    for vehicle_id, spec in view.vehicle_specs.items():
        _check_local_deadline(deadline_monotonic_s)
        state = view.vehicles.get(vehicle_id)
        if (
            state is None
            or vehicle_id == block.source_vehicle_id
            or state.health not in {"ACTIVE", "HOLDING", "COMPLETED"}
        ):
            result[vehicle_id] = math.inf
            continue
        try:
            estimate = _candidate_estimate(
                view,
                block,
                scenario,
                spec,
                free_space,
                grid,
                deadline_monotonic_s,
            )
        except SimulationError as error:
            if _is_planning_resource_exhaustion(error):
                raise
            result[vehicle_id] = math.inf
            continue
        energy = (
            estimate.mission_energy_wh
            + spec.reserve_energy_wh
            + energy_spent[vehicle_id]
        )
        if energy > state.energy_wh + 1e-9:
            result[vehicle_id] = math.inf
            continue
        energy_risk = energy / max(state.energy_wh, 1e-9)
        imbalance = (load[vehicle_id] + len(block.cells)) / max(1, len(block.cells))
        weights = scenario.planner_weights.replan
        result[vehicle_id] = (
            weights[0]
            * estimate.approach_distance_m
            / max(max_dimension, 1e-9)
            + weights[1]
            * estimate.cover_distance_m
            / max(max_dimension, 1e-9)
            + weights[2] * min(1.0, estimate.turn_radians / (2.0 * math.pi))
            + weights[3] * energy_risk
            + weights[4] * min(1.0, imbalance / 10.0)
            + weights[5] * estimate.overlap_fraction
        )
    return result


def _candidate_estimate(
    view: CoordinatorView,
    block: TaskBlock,
    scenario: Scenario,
    spec: VehicleSpec,
    free_space: FreeSpaceModel,
    grid: GridGeometry,
    deadline_monotonic_s: float,
) -> _CandidateEstimate:
    _check_local_deadline(deadline_monotonic_s)
    if _uses_hierarchical_repair(scenario):
        return _hierarchical_candidate_estimate(
            view, block, scenario, spec, free_space, grid,
            deadline_monotonic_s,
        )
    state = view.vehicles[spec.id]
    local = _block_guidance(
        block,
        spec,
        free_space,
        grid,
        view.route_book[spec.id].sweep_angle_deg,
    )
    approach = (state.estimated_position,) + _safe_connector(
        state.estimated_position,
        local[0],
        free_space,
        grid,
        {},
    )
    recovery = (local[-1],) + _safe_connector(
        local[-1],
        spec.recovery,
        free_space,
        grid,
        {},
    )
    _check_local_deadline(deadline_monotonic_s)
    combined = _deduplicate(approach + local[1:] + recovery[1:])
    approach_distance = _polyline_distance(approach)
    cover_distance = _polyline_distance(local)
    recovery_distance = _polyline_distance(recovery)
    turn_radians = _total_heading_change(combined)
    overlap = sum(
        view.belief_coverage.status[cell] == CellStatus.COVERED
        for cell in block.cells
    ) / max(1, len(block.cells))
    mission_energy = (
        (approach_distance + cover_distance + recovery_distance)
        * spec.distance_energy_wh_per_m
        + turn_radians * spec.turn_energy_wh_per_rad
        + spec.sonar_power_w
        * (cover_distance / max(spec.speed_mps, 1e-9))
        / 3600.0
    )
    return _CandidateEstimate(
        approach_distance,
        cover_distance,
        recovery_distance,
        turn_radians,
        overlap,
        mission_energy,
    )


def _hierarchical_candidate_estimate(
    view: CoordinatorView,
    block: TaskBlock,
    scenario: Scenario,
    spec: VehicleSpec,
    free_space: FreeSpaceModel,
    grid: GridGeometry,
    deadline_monotonic_s: float,
) -> _CandidateEstimate:
    state = view.vehicles[spec.id]
    route = view.route_book[spec.id]
    candidate = _plan_hierarchical_block(
        block,
        spec,
        scenario,
        free_space,
        grid,
        Pose2D(
            state.estimated_position,
            _route_heading(route.waypoints, max(0, state.waypoint_index - 1)),
        ),
        state.energy_wh,
        view.now_s,
        deadline_monotonic_s,
    )
    overlap = sum(
        view.belief_coverage.status[cell] == CellStatus.COVERED
        for cell in block.cells
    ) / max(1, len(block.cells))
    return _CandidateEstimate(
        candidate.transit_distance_m,
        candidate.coverage_distance_m,
        0.0,
        candidate.cost.heading_change_rad,
        overlap,
        candidate.cost.total_energy_wh,
    )


def _insert_block_guidance(
    original: Tuple[Point2D, ...],
    prefix_length: int,
    block: TaskBlock,
    spec: VehicleSpec,
    free_space: FreeSpaceModel,
    grid: GridGeometry,
    angle: int,
) -> Tuple[Point2D, ...]:
    try:
        local = _block_guidance(
            block,
            spec,
            free_space,
            grid,
            angle,
        )
    except SimulationError as error:
        if _is_planning_resource_exhaustion(error):
            raise
        return None
    best = None
    start_index = max(1, min(prefix_length, len(original)))
    block_center = _block_center(block, grid)
    nearest_index = min(
        range(start_index, len(original) + 1),
        key=lambda index: (
            _distance(
                original[index - 1] if index else original[0],
                block_center,
            ),
            index,
        ),
    )
    insertion_indices = sorted({start_index, nearest_index, len(original)})
    for index in insertion_indices:
        before = original[index - 1]
        after = original[index] if index < len(original) else None
        try:
            to_local = _safe_connector(before, local[0], free_space, grid, {})
            candidate = list(original[:index])
            candidate.extend(to_local)
            candidate.extend(local[1:])
            if after is not None:
                candidate.extend(
                    _safe_connector(candidate[-1], after, free_space, grid, {})
                )
                candidate.extend(original[index + 1 :])
            points = _deduplicate(candidate)
        except SimulationError as error:
            if _is_planning_resource_exhaustion(error):
                raise
            continue
        if not validate_polyline(points, free_space.navigable):
            continue
        added = _polyline_distance(points) - _polyline_distance(original)
        key = (added, index, tuple((point.x, point.y) for point in points))
        if best is None or key < best[0]:
            best = key, points
    return None if best is None else best[1]


def _insert_hierarchical_block_guidance(
    original: Tuple[Point2D, ...],
    prefix_length: int,
    block: TaskBlock,
    spec: VehicleSpec,
    current_position: Point2D,
    current_heading_rad: float,
    available_energy_wh: float,
    scenario: Scenario,
    free_space: FreeSpaceModel,
    grid: GridGeometry,
    now_s: float,
    deadline_monotonic_s: float,
) -> Tuple[Point2D, ...]:
    """Splice one hierarchy-planned block while retaining the existing suffix."""
    if not original:
        return None
    start_index = max(1, min(prefix_length, len(original)))
    block_center = _block_center(block, grid)
    nearest_index = min(
        range(start_index, len(original) + 1),
        key=lambda index: (
            _distance(original[index - 1], block_center),
            index,
        ),
    )
    best = None
    for index in sorted({start_index, nearest_index, len(original)}):
        _check_local_deadline(deadline_monotonic_s)
        after = original[index] if index < len(original) else None
        try:
            points = list(original[:prefix_length])
            points.append(current_position)
            if index == prefix_length:
                start_pose = Pose2D(current_position, current_heading_rad)
            else:
                points.extend(original[prefix_length:index])
                start_pose = Pose2D(
                    original[index - 1], _route_heading(original, index - 1)
                )
            local = _plan_hierarchical_block(
                block,
                spec,
                scenario,
                free_space,
                grid,
                start_pose,
                available_energy_wh,
                now_s,
                deadline_monotonic_s,
            )
            points.extend(local.points[1:])
            if after is not None:
                continuation = plan_hybrid_connector(
                    Pose2D(points[-1], _route_heading(local.points, len(local.points))),
                    Pose2D(after, _route_heading(original, index)),
                    spec,
                    free_space,
                    _planning_current(scenario, now_s),
                    _connector_config(
                        scenario, grid, now_s, deadline_monotonic_s
                    ),
                )
                points.extend(continuation.points[1:])
                points.extend(original[index + 1 :])
            points = _deduplicate(points)
        except SimulationError as error:
            if _is_planning_resource_exhaustion(error):
                raise
            continue
        if not validate_polyline(points, free_space.navigable):
            continue
        added = _polyline_distance(points) - _polyline_distance(original)
        key = (added, index, tuple((point.x, point.y) for point in points))
        if best is None or key < best[0]:
            best = key, points
    return None if best is None else best[1]


def _plan_hierarchical_block(
    block: TaskBlock,
    spec: VehicleSpec,
    scenario: Scenario,
    free_space: FreeSpaceModel,
    grid: GridGeometry,
    start_pose: Pose2D,
    available_energy_wh: float,
    now_s: float,
    deadline_monotonic_s: float,
):
    _check_local_deadline(deadline_monotonic_s)
    return plan_hierarchical_route(
        HierarchicalPlanRequest(
            assigned_area=_cells_to_area(grid, block.cells).intersection(
                free_space.navigable
            ),
            start_pose=start_pose,
            vehicle=spec,
            free_space=free_space,
            grid=grid,
            current_mps=_planning_current(scenario, now_s),
            ranking_current_mps=_ranking_current(scenario, now_s),
            available_energy_wh=available_energy_wh,
            lane_spacing_m=spec.sonar_swath_m * (
                1.0 - scenario.environment.lane_overlap_fraction
            ),
            config=HierarchicalPlannerConfig(
                angles_deg=(0,),
                exact_cell_limit=scenario.coverage_planner.exact_cell_limit,
                beam_width=scenario.coverage_planner.beam_width,
                assigned_coverage_ratio=0.995,
                connector=_connector_config(
                    scenario, grid, now_s, deadline_monotonic_s
                ),
                use_cell_order=scenario.coverage_planner.use_cell_order,
            ),
        )
    )


def _connector_config(
    scenario: Scenario,
    grid: GridGeometry,
    now_s: float,
    deadline_monotonic_s: float,
) -> HybridConnectorConfig:
    planner = scenario.coverage_planner
    return HybridConnectorConfig(
        spatial_step_m=grid.resolution_m,
        heading_bins=planner.heading_bins,
        max_expansions=planner.max_expansions,
        timeout_s=planner.connector_timeout_s,
        use_dubins_shot=planner.use_dubins_shot,
        ranking_current_mps=_ranking_current(scenario, now_s),
        deadline_monotonic_s=deadline_monotonic_s,
        deadline_error_code="LOCAL_REPLAN_DEADLINE_EXHAUSTED",
    )


def _validate_hierarchical_command(
    command: PathCommand,
    state,
    original: RoutePlan,
    spec: VehicleSpec,
    scenario: Scenario,
    free_space: FreeSpaceModel,
    grid: GridGeometry,
    now_s: float,
    deadline_monotonic_s: float,
) -> None:
    if command.route_revision != state.route_revision + 1:
        raise SimulationError("STALE_ROUTE_REVISION", "Local repair skipped a revision")
    prefix_length = command.executed_prefix_length
    if tuple(command.waypoints[:prefix_length]) != tuple(original.waypoints[:prefix_length]):
        raise SimulationError("EXECUTED_PREFIX_CHANGED", "Local repair changed executed work")
    if not validate_polyline(command.waypoints, free_space.navigable):
        raise SimulationError("REPLAN_INFEASIBLE", "Local repair leaves navigable space")
    suffix = _deduplicate(
        (state.estimated_position,) + tuple(command.waypoints[prefix_length:])
    )
    if not suffix:
        raise SimulationError("REPLAN_INFEASIBLE", "Local repair has no remaining route")
    recovery = plan_hybrid_connector(
        Pose2D(suffix[-1], _route_heading(suffix, len(suffix))),
        Pose2D(spec.recovery, _route_heading(suffix, len(suffix))),
        spec,
        free_space,
        _planning_current(scenario, now_s),
        _connector_config(scenario, grid, now_s, deadline_monotonic_s),
    )
    validate_motion_path(
        suffix,
        spec,
        free_space,
        state.energy_wh,
        current_mps=_planning_current(scenario, now_s),
        coverage_distance_m=_polyline_distance(suffix),
        recovery_points=recovery.points,
    )


def _uses_hierarchical_repair(scenario: Scenario) -> bool:
    return scenario.coverage_planner.method in {
        "multi-angle-hybrid",
        "hierarchical-hybrid",
        "fixed-sweep-hybrid",
    }


def _planning_current(scenario: Scenario, now_s: float) -> Point2D:
    return current_at(scenario, now_s)


def _ranking_current(scenario: Scenario, now_s: float) -> Point2D:
    if scenario.coverage_planner.use_current_cost:
        return current_at(scenario, now_s)
    return Point2D(0.0, 0.0)


def _check_local_deadline(deadline_monotonic_s: float) -> None:
    observed = time.monotonic()
    if observed < deadline_monotonic_s:
        return
    raise SimulationError(
        "LOCAL_REPLAN_DEADLINE_EXHAUSTED",
        "Whole local replanning deadline exhausted",
        {
            "deadline_monotonic_s": deadline_monotonic_s,
            "observed_monotonic_s": observed,
        },
    )


def _is_planning_resource_exhaustion(error: SimulationError) -> bool:
    return error.code in {
        "HYBRID_TIMEOUT",
        "INITIAL_PLAN_DEADLINE_EXHAUSTED",
        "LOCAL_REPLAN_DEADLINE_EXHAUSTED",
    }


def _route_heading(points: Sequence[Point2D], index: int) -> float:
    if len(points) < 2:
        return 0.0
    bounded = min(max(0, index), len(points) - 1)
    for first, second in zip(points[bounded:], points[bounded + 1 :]):
        if _distance(first, second) > 1e-9:
            return math.atan2(second.y - first.y, second.x - first.x)
    for first, second in zip(reversed(points[:bounded]), reversed(points[1:bounded + 1])):
        if _distance(first, second) > 1e-9:
            return math.atan2(second.y - first.y, second.x - first.x)
    return 0.0


def _block_guidance(
    block: TaskBlock,
    spec: VehicleSpec,
    free_space: FreeSpaceModel,
    grid: GridGeometry,
    angle: int,
    *,
    bridge_scan_gaps: bool = False,
    deadline_check=None,
) -> Tuple[Point2D, ...]:
    if deadline_check is not None:
        deadline_check()
    area = _cells_to_area(grid, block.cells).intersection(free_space.coverage_area)
    if bridge_scan_gaps:
        # Previously covered gaps need not truncate a useful continuous scan.
        # Expand scan guidance only; task ownership and completion still refer
        # to the original cells. Obstacles remain excluded from this domain.
        area = area.envelope.intersection(free_space.coverage_area)
    inset = area.buffer(-max(1e-6, grid.resolution_m * 1e-6))
    rotated = affinity.rotate(area, -angle, origin='centroid')
    cross_span = rotated.bounds[3] - rotated.bounds[1]
    spacing = spec.sonar_swath_m if cross_span <= spec.sonar_swath_m + 1e-9 else spec.sonar_swath_m * .8
    segments = generate_sweep_segments(
        inset if not inset.is_empty else area,
        angle,
        spacing,
        balance_edges=True,
    )
    segments = tuple(fitted for segment in segments
        for fitted in (fit_segment_to_motion_domain(segment, free_space.navigable,
                         spec.sonar_swath_m / 2.),) if fitted is not None)
    if not segments:
        raise SimulationError(
            "REPLAN_INFEASIBLE",
            "Affected block has no sweep guidance",
            {"block_id": block.block_id},
        )
    local = [segments[0].start, segments[0].end]
    cache = {}
    for segment in segments[1:]:
        if deadline_check is not None:
            deadline_check()
        try:
            local.extend(
                _safe_connector(
                    local[-1],
                    segment.start,
                    free_space,
                    grid,
                    cache,
                    deadline_check=deadline_check,
                )
            )
        except SimulationError as error:
            if _is_planning_resource_exhaustion(error):
                raise
            raise SimulationError(
                "REPLAN_INFEASIBLE",
                "Affected block sweep segments are disconnected",
                {"block_id": block.block_id},
            )
        if local[-1] != segment.end:
            local.append(segment.end)
    if deadline_check is not None:
        deadline_check()
    return _deduplicate(local)


def _connected_components(
    cells: Iterable[CellIndex], grid: GridGeometry
) -> Tuple[Tuple[CellIndex, ...], ...]:
    remaining = set(cells)
    components = []
    while remaining:
        seed = min(remaining)
        remaining.remove(seed)
        stack = [seed]
        component = []
        while stack:
            cell = stack.pop()
            component.append(cell)
            for neighbor in grid.neighbors4(*cell):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    stack.append(neighbor)
        components.append(tuple(sorted(component)))
    return tuple(sorted(components, key=lambda component: component[0]))


def _block_center(block: TaskBlock, grid: GridGeometry) -> Point2D:
    centers = [grid.cell_center(*cell) for cell in block.cells]
    return Point2D(
        sum(point.x for point in centers) / len(centers),
        sum(point.y for point in centers) / len(centers),
    )


def _deduplicate(points: Sequence[Point2D]) -> Tuple[Point2D, ...]:
    result = []
    for point in points:
        if not result or _distance(result[-1], point) > 1e-8:
            result.append(point)
    return tuple(result)


def _polyline_distance(points: Sequence[Point2D]) -> float:
    return sum(_distance(first, second) for first, second in zip(points, points[1:]))


def _distance(first: Point2D, second: Point2D) -> float:
    return math.hypot(second.x - first.x, second.y - first.y)


def _total_heading_change(points: Sequence[Point2D]) -> float:
    headings = [
        math.atan2(second.y - first.y, second.x - first.x)
        for first, second in zip(points, points[1:])
        if _distance(first, second) > 1e-9
    ]
    return sum(
        abs((second - first + math.pi) % (2.0 * math.pi) - math.pi)
        for first, second in zip(headings, headings[1:])
    )
