"""Belief-scoped deterministic candidate planning for distributed task bids."""

import math
import time
from dataclasses import dataclass, replace
from typing import Optional, Sequence

from shapely.geometry import LineString, Point

from .coordinator import CoordinatorView, ReportedVehicleState
from .distributed_models import TaskDelta
from .errors import SimulationError
from .dubins import Pose2D, shortest_collision_free_dubins
from .hybrid_connector import HybridConnectorConfig, plan_hybrid_connector
from .initial_planner import RoutePlan, _cells_to_area
from .incremental_replanner import IncrementalReplanRequest
from .models import PathCommand, Scenario, VehicleEvaluation, VehicleSpec
from .planning_cost import (
    _validate_turn_radius,
    current_at,
    evaluate_path_cost,
    validate_motion_path,
)
from .coverage_closure import coverage_ratio as footprint_coverage_ratio
from .geometry import validate_polyline
from .replanner import (
    ReplanAssignment,
    ReplanDecision,
    TaskBlock,
    _block_guidance,
    _check_local_deadline,
    _connector_config,
    _deduplicate,
    _is_planning_resource_exhaustion,
    _polyline_distance,
    _route_heading,
    _safe_connector,
    replan_local,
)
from .rule_policy import RuleCommunicationPolicy, TaskFeasibility
from .task_leases import TaskBid


_EVENT_LONG_RESERVE_BURSTS = 4


@dataclass(frozen=True)
class BidPlan:
    bid: TaskBid
    command: PathCommand
    incremental_cost: float
    modified_path_length_m: float
    original_remaining_path_length_m: float
    replan_latency_s: float
    dstar_reused_expansion_count: int = 0
    dstar_new_expansion_count: int = 0
    exact_cache_hit_count: int = 0
    connector_call_count: int = 0


def _communication_energy_allowance_wh(scenario, vehicle, now_s):
    """Reserve periodic short traffic plus bounded event-driven long bursts."""
    remaining_s = max(0.0, scenario.environment.max_time_s - float(now_s))
    protocol = scenario.acoustic_protocol
    remaining_frames = int(
        math.ceil(max(0.0, remaining_s - 1e-12) / protocol.superframe_s)
    )
    periodic_airtime_s = (
        protocol.probe_bytes + protocol.ack_bytes
    ) * 8.0 / protocol.rate_bps
    long_page_budget = min(
        remaining_frames,
        _EVENT_LONG_RESERVE_BURSTS * protocol.max_long_slots,
    )
    event_airtime_s = (
        long_page_budget
        * protocol.long_page_bytes
        * 8.0
        / protocol.rate_bps
    )
    return (
        (remaining_frames * periodic_airtime_s + event_airtime_s)
        * vehicle.transmit_power_w
        / 3600.0
    )


def _execution_energy_allowance_wh(scenario, vehicle, now_s):
    """Reserve communication plus one frame of tracking uncertainty."""
    protocol = scenario.acoustic_protocol
    current = current_at(scenario, now_s)
    tracking_distance_m = (
        vehicle.speed_mps + math.hypot(current.x, current.y)
    ) * protocol.superframe_s
    tracking_guard_wh = (
        tracking_distance_m * vehicle.distance_energy_wh_per_m
        + math.pi * vehicle.turn_energy_wh_per_rad
        + vehicle.sonar_power_w * protocol.superframe_s / 3600.0
    )
    return (
        _communication_energy_allowance_wh(scenario, vehicle, now_s)
        + tracking_guard_wh
    )


def build_bid_plan(
    task: TaskDelta,
    cells: Sequence[tuple],
    bidder: VehicleSpec,
    evaluation: VehicleEvaluation,
    route: RoutePlan,
    belief,
    scenario: Scenario,
    free_space,
    grid,
    policy,
    frame_index: int,
    on_replan_started=None,
    on_replan_rejected=None,
    *,
    lattice_registry=None,
    reverse_adjacency_registry=None,
    geometry_revision: int = 0,
    physical_current_version: int = 0,
    ranking_current_version: int = 0,
    deadline_monotonic_s: Optional[float] = None,
    force_fast_sweep: bool = False,
    allow_certified_recovery_rejoin: bool = False,
    allow_hybrid_connector: bool = True,
    acquire_hybrid_attempt=None,
    allow_active_source: bool = False,
    require_recovery: Optional[bool] = None,
    allow_terminal_hold: bool = False,
) -> Optional[BidPlan]:
    if require_recovery is None:
        require_recovery = bool(
            getattr(evaluation, "require_recovery", True)
        )
    if (
        bidder.id == task.key.source_vehicle_id
        and evaluation.status != "COMPLETED"
        and not allow_active_source
    ):
        return None
    if evaluation.status not in {"ACTIVE", "HOLDING", "COMPLETED"}:
        return None
    state = ReportedVehicleState(
        vehicle_id=bidder.id,
        estimated_position=evaluation.estimated_position,
        energy_wh=evaluation.energy_wh,
        health=evaluation.status,
        health_severity=0.0,
        route_revision=evaluation.route_revision,
        waypoint_index=evaluation.waypoint_index,
        remaining_task_fraction=0.5,
        sequence=frame_index,
        packet_timestamp_s=frame_index * scenario.acoustic_protocol.superframe_s,
        received_at_s=frame_index * scenario.acoustic_protocol.superframe_s,
        released_cells=(),
        heading_rad=getattr(evaluation, "heading_rad", None),
    )
    view = CoordinatorView(
        now_s=frame_index * scenario.acoustic_protocol.superframe_s,
        vehicles={bidder.id: state},
        belief_coverage=belief.coverage,
        route_book={bidder.id: route},
        vehicle_specs={bidder.id: bidder},
        pending_released_cells=(),
    )
    if on_replan_started is not None:
        on_replan_started()
    replan_started_at = time.perf_counter()
    local_deadline_monotonic_s = (
        time.monotonic() + scenario.coverage_planner.local_replan_budget_s
    )
    deadline_monotonic_s = min(
        local_deadline_monotonic_s,
        deadline_monotonic_s
        if deadline_monotonic_s is not None
        else local_deadline_monotonic_s,
    )
    incremental_request = None
    try:
        block = TaskBlock(
            block_id=(
                f"{task.key.source_vehicle_id}-"
                f"{task.key.source_route_revision}-"
                f"{task.key.block_sequence}"
            ),
            cells=tuple(sorted(cells)),
            source_vehicle_id=task.key.source_vehicle_id,
        )
        # Large released regions are deliberately handled by the fast sweep
        # insertion layer. One- and two-cell completion residuals also try the
        # bounded analytic path first: exhaustive endpoint/D* enumeration can
        # otherwise spend the complete online budget on a few metres of scan.
        large_block_threshold = scenario.coverage_planner.exact_cell_limit
        use_optimized_repair = (
            scenario.coverage_planner.method
            != "coverage-closure-static-replan"
        )
        decision = None
        micro_residual = (
            use_optimized_repair
            and not force_fast_sweep
            and len(block.cells) <= 2
        )
        if micro_residual:
            micro_budget_s = min(
                0.5,
                max(
                    0.05,
                    0.1 * scenario.coverage_planner.local_replan_budget_s,
                ),
            )
            micro_deadline_monotonic_s = min(
                deadline_monotonic_s,
                time.monotonic() + micro_budget_s,
            )
            try:
                micro_decision = _fast_large_block_plan(
                    view,
                    block,
                    bidder,
                    route,
                    scenario,
                    free_space,
                    grid,
                    deadline_monotonic_s=micro_deadline_monotonic_s,
                    optimize_insertion=(
                        getattr(policy, "allocation_strategy", "") == "optimize"
                    ),
                    allow_certified_recovery_rejoin=(
                        allow_certified_recovery_rejoin
                    ),
                    allow_maneuver_guidance=True,
                    allow_hybrid_connector=allow_hybrid_connector,
                    acquire_hybrid_attempt=acquire_hybrid_attempt,
                    require_recovery=require_recovery,
                )
            except SimulationError as error:
                if (
                    error.code != "LOCAL_REPLAN_DEADLINE_EXHAUSTED"
                    or time.monotonic() >= deadline_monotonic_s
                ):
                    raise
            else:
                if micro_decision.commands:
                    decision = micro_decision

        if decision is not None:
            pass
        elif use_optimized_repair and (
            force_fast_sweep or len(block.cells) > large_block_threshold
        ):
            decision = _fast_large_block_plan(
                view, block, bidder, route, scenario, free_space, grid,
                deadline_monotonic_s=deadline_monotonic_s,
                optimize_insertion=getattr(policy, "allocation_strategy", "") == "optimize",
                allow_certified_recovery_rejoin=(
                    allow_certified_recovery_rejoin
                ),
                allow_maneuver_guidance=force_fast_sweep,
                allow_hybrid_connector=allow_hybrid_connector,
                acquire_hybrid_attempt=acquire_hybrid_attempt,
                require_recovery=require_recovery,
            )
        elif lattice_registry is None:
            decision = replan_local(
                view, (block,), scenario, free_space, grid
            )
        else:
            incremental_request = IncrementalReplanRequest(
                    view=view,
                    blocks=(block,),
                    scenario=scenario,
                    free_space=free_space,
                    grid=grid,
                    lattice_registry=lattice_registry,
                    geometry_revision=geometry_revision,
                    physical_current_version=physical_current_version,
                    ranking_current_version=ranking_current_version,
                    deadline_monotonic_s=deadline_monotonic_s,
                    route_book_revisions={
                        bidder.id: evaluation.route_revision
                    },
                    reverse_adjacency_registry=reverse_adjacency_registry,
            )
            decision = replan_local(incremental_request)
        decision = _ensure_safe_terminal(
            decision,
            task,
            bidder,
            evaluation,
            scenario,
            free_space,
            grid,
            view.now_s,
            deadline_monotonic_s,
            allow_hybrid_connector=allow_hybrid_connector,
            acquire_hybrid_attempt=acquire_hybrid_attempt,
            require_recovery=require_recovery,
            allow_terminal_hold=allow_terminal_hold,
        )
    except SimulationError as error:
        if incremental_request is not None:
            error.replan_request = replace(incremental_request,
                lattice_registry=None, reverse_adjacency_registry=None)
        raise
    finally:
        replan_latency_s = time.perf_counter() - replan_started_at
    _check_local_deadline(deadline_monotonic_s)
    if decision.failure_code == "LOCAL_REPLAN_DEADLINE_EXHAUSTED":
        diagnostics = getattr(decision, "diagnostics", None)
        error = SimulationError(
            decision.failure_code,
            "Incremental bid planning exhausted its local deadline",
            {
                "stage": getattr(diagnostics, "failure_stage", "")
                or "incremental_replan",
            },
        )
        if incremental_request is not None:
            error.replan_request = replace(incremental_request,
                lattice_registry=None, reverse_adjacency_registry=None)
        raise error
    if not decision.assignments or not decision.commands:
        if on_replan_rejected is not None:
            on_replan_rejected(decision.failure_code or "REPLAN_INFEASIBLE")
        return None
    assignment = decision.assignments[0]
    normalized_cost = max(0.0, min(1.0, assignment.incremental_cost))
    command = decision.commands[0]
    before = _deduplicate((evaluation.estimated_position,) + tuple(route.waypoints[evaluation.waypoint_index:]))
    after = _deduplicate((evaluation.estimated_position,) + tuple(command.waypoints[command.executed_prefix_length:]))
    current = current_at(scenario, view.now_s)
    before_cost = evaluate_path_cost(before, bidder, current, _polyline_distance(before))
    after_cost = evaluate_path_cost(after, bidder, current, _polyline_distance(after))
    feasibility = TaskFeasibility(
        feasible=True,
        projected_finish_s=after_cost.duration_s,
        incremental_energy_wh=max(0.0, after_cost.total_energy_wh-before_cost.total_energy_wh),
        normalized_cost=normalized_cost,
        energy_risk=max(
            0.0,
            min(1.0, bidder.reserve_energy_wh / max(evaluation.energy_wh, 1e-9)),
        ),
        reachable=True,
        workload_ratio=(
            min(
                1.0,
                max(
                    0.0,
                    (len(route.waypoints) - evaluation.waypoint_index)
                    / max(1, len(route.waypoints)),
                ),
            )
        ),
    )
    score = policy.task_bid(task, feasibility)
    _check_local_deadline(deadline_monotonic_s)
    if score is None or not math.isfinite(score):
        return None
    return BidPlan(
        bid=TaskBid(task.key, bidder.id, score, frame_index, True),
        command=decision.commands[0],
        incremental_cost=assignment.incremental_cost,
        modified_path_length_m=decision.modified_path_length_m,
        original_remaining_path_length_m=decision.original_remaining_path_length_m,
        replan_latency_s=replan_latency_s,
        dstar_reused_expansion_count=int(
            getattr(getattr(decision, "diagnostics", None), "reused_expansion_count", 0)
        ),
        dstar_new_expansion_count=int(
            getattr(getattr(decision, "diagnostics", None), "new_expansion_count", 0)
        ),
        exact_cache_hit_count=int(
            getattr(getattr(decision, "diagnostics", None), "exact_cache_hit_count", 0)
        ),
        connector_call_count=int(
            getattr(getattr(decision, "diagnostics", None), "connector_call_count", 0)
        ),
    )


def _ensure_safe_terminal(
    decision,
    task,
    bidder,
    evaluation,
    scenario,
    free_space,
    grid,
    now_s,
    deadline_monotonic_s,
    *,
    allow_hybrid_connector,
    acquire_hybrid_attempt,
    require_recovery,
    allow_terminal_hold,
):
    """Finish online task commands at the selected mission terminal."""
    if not decision.commands:
        return decision
    command = decision.commands[0]
    if not isinstance(command, PathCommand):
        return decision
    if not require_recovery:
        points = list(_deduplicate(command.waypoints))
        terminal = points[-1]
        required_clearance_m = 2.0 * bidder.min_turn_radius_m
        terminal_clearance_m = Point(
            terminal.x, terminal.y
        ).distance(free_space.navigable.boundary)
        if (
            not allow_terminal_hold
            and terminal_clearance_m + 1e-9 < required_clearance_m
        ):
            continuation = _local_continuation_connector(
                terminal,
                _route_heading(points, len(points) - 1),
                bidder,
                free_space,
                grid,
                deadline_monotonic_s,
            )
            points.extend(continuation[1:])
        points = list(_deduplicate(points))
        if not validate_polyline(points, free_space.navigable):
            raise SimulationError(
                "REPLAN_INFEASIBLE",
                "Task continuation exit leaves navigable free space",
            )
        prefix_length = command.executed_prefix_length
        future = _deduplicate(
            (evaluation.estimated_position,) + tuple(points[prefix_length:])
        )
        validate_motion_path(
            future,
            bidder,
            free_space,
            evaluation.energy_wh,
            current_mps=current_at(scenario, now_s),
            coverage_distance_m=_polyline_distance(future),
            recovery_points=(),
            additional_reserve_wh=_execution_energy_allowance_wh(
                scenario, bidder, now_s
            ),
            deadline_check=lambda: _check_local_deadline(
                deadline_monotonic_s
            ),
            require_recovery=False,
        )
        previous_remaining = _polyline_distance(
            command.waypoints[prefix_length:]
        )
        updated_remaining = _polyline_distance(points[prefix_length:])
        modified_path_length_m = (
            decision.modified_path_length_m
            + max(0.0, updated_remaining - previous_remaining)
        )
        denominator = (
            decision.original_remaining_path_length_m + modified_path_length_m
        )
        return replace(
            decision,
            commands=(replace(
                command,
                waypoints=tuple(points),
                recovery_waypoints=(),
                require_recovery=False,
            ),) + tuple(decision.commands[1:]),
            modified_path_fraction=(
                modified_path_length_m / denominator if denominator > 0.0 else 0.0
            ),
            modified_path_length_m=modified_path_length_m,
        )
    if command.waypoints[-1] == bidder.recovery:
        recovery = (bidder.recovery,)
        if getattr(command, "recovery_waypoints", ()) != recovery:
            command = replace(command, recovery_waypoints=recovery)
            decision = replace(
                decision,
                commands=(command,) + tuple(decision.commands[1:]),
            )

    _check_local_deadline(deadline_monotonic_s)
    points = list(command.waypoints)
    terminal = points[-1]
    planning_current = current_at(scenario, now_s)
    recovery = tuple(getattr(command, "recovery_waypoints", ()))
    if (
        not recovery
        or recovery[0] != terminal
        or recovery[-1] != bidder.recovery
    ):
        recovery_heading = math.atan2(
            bidder.recovery.y - terminal.y,
            bidder.recovery.x - terminal.x,
        )
        hybrid_config = (
            _connector_config(
                scenario,
                grid,
                now_s,
                deadline_monotonic_s,
            )
            if allow_hybrid_connector
            else None
        )
        recovery = _pose_connector(
            terminal,
            _route_heading(points, len(points) - 1),
            bidder.recovery,
            recovery_heading,
            bidder,
            free_space,
            grid,
            deadline_monotonic_s,
            current_mps=planning_current if allow_hybrid_connector else None,
            hybrid_config=hybrid_config,
            acquire_hybrid_attempt=acquire_hybrid_attempt,
        )

    required_clearance_m = 2.0 * bidder.min_turn_radius_m
    terminal_clearance_m = Point(
        terminal.x, terminal.y
    ).distance(free_space.navigable.boundary)
    if terminal_clearance_m + 1e-9 < required_clearance_m:
        staging_index = len(recovery) - 1
        for index, point in enumerate(recovery[1:], start=1):
            clearance_m = Point(point.x, point.y).distance(
                free_space.navigable.boundary
            )
            if clearance_m + 1e-9 >= required_clearance_m:
                staging_index = index
                break
        points.extend(recovery[1 : staging_index + 1])
        recovery = recovery[staging_index:]
    points = _deduplicate(points)
    if not validate_polyline(points, free_space.navigable):
        raise SimulationError(
            "REPLAN_INFEASIBLE",
            "Completed-owner cleanup exit leaves navigable free space",
        )

    prefix_length = command.executed_prefix_length
    future = _deduplicate(
        (evaluation.estimated_position,) + tuple(points[prefix_length:])
    )
    validate_motion_path(
        future,
        bidder,
        free_space,
        evaluation.energy_wh,
        current_mps=planning_current,
        coverage_distance_m=_polyline_distance(future),
        recovery_points=recovery,
        additional_reserve_wh=_execution_energy_allowance_wh(
            scenario, bidder, now_s
        ),
        deadline_check=lambda: _check_local_deadline(deadline_monotonic_s),
    )
    _check_local_deadline(deadline_monotonic_s)

    previous_remaining = _polyline_distance(
        command.waypoints[prefix_length:]
    )
    updated_remaining = _polyline_distance(points[prefix_length:])
    modified_path_length_m = (
        decision.modified_path_length_m
        + max(0.0, updated_remaining - previous_remaining)
    )
    denominator = (
        decision.original_remaining_path_length_m + modified_path_length_m
    )
    return replace(
        decision,
        commands=(replace(
            command,
            waypoints=tuple(points),
            recovery_waypoints=tuple(recovery),
        ),)
        + tuple(decision.commands[1:]),
        modified_path_fraction=(
            modified_path_length_m / denominator if denominator > 0.0 else 0.0
        ),
        modified_path_length_m=modified_path_length_m,
    )


def _fast_large_block_plan(
    view, block, bidder, route, scenario, free_space, grid, *, deadline_monotonic_s,
    optimize_insertion=False,
    allow_certified_recovery_rejoin=False,
    allow_maneuver_guidance=False,
    allow_hybrid_connector=True,
    acquire_hybrid_attempt=None,
    require_recovery=True,
):
    """Try task-aligned sweeps under one shared online planning deadline.

    An inherited owner route angle can miss the tips of a released staircase
    shaped strip. Axis-aligned alternatives respect the raster task geometry.
    Every alternative still passes the complete coverage/motion/energy checks.
    """
    rows, columns = zip(*block.cells)
    major_axis = 0 if max(columns) - min(columns) >= max(rows) - min(rows) else 90
    primary_angle = int(round(route.sweep_angle_deg)) % 180
    angles = dict.fromkeys((primary_angle,
                            major_axis, (major_axis + 90) % 180))
    started = time.perf_counter()
    informative_rejection = None
    base_candidates = tuple((angle, False) for angle in angles) + (
        (major_axis, True), ((major_axis + 90) % 180, True))
    plain_candidates = tuple(
        (angle, bridge, reverse, False)
        for angle, bridge in base_candidates
        for reverse in (False, True)
    )
    candidates = plain_candidates
    boundary_residual = False
    if allow_maneuver_guidance:
        maneuver_candidates = tuple(
            (angle, False, reverse, True)
            for angle in angles
            for reverse in (False, True)
        )
        boundary_residual = any(
            not bool(grid.navigable_mask[cell]) for cell in block.cells
        )
        candidates = (
            maneuver_candidates + plain_candidates
            if boundary_residual
            else plain_candidates + maneuver_candidates
        )
    state = view.vehicles[bidder.id]
    prefix = min(state.waypoint_index, len(route.waypoints))
    insertions = (prefix,)
    prefer_current_safe_escape = False
    if optimize_insertion:
        centers = [grid.cell_center(*cell) for cell in block.cells]
        center = type(state.estimated_position)(
            sum(p.x for p in centers) / len(centers),
            sum(p.y for p in centers) / len(centers))
        distance = lambda a, b: math.hypot(a.x-b.x, a.y-b.y)
        # Rank insertion segments by a cheap detour bound, then certify a
        # bounded shortlist. This is not an own-region-first restriction.
        ranked = []
        for index in range(prefix + 1, len(route.waypoints) + 1):
            before = route.waypoints[index-1]
            after = route.waypoints[index] if index < len(route.waypoints) else bidder.recovery
            lower_bound = distance(before, center) + distance(center, after) - distance(before, after)
            ranked.append((lower_bound, index))
        selected = []
        for _, index in sorted(ranked):
            if all(distance(route.waypoints[index-1], route.waypoints[prior-1])
                   >= bidder.min_turn_radius_m for prior in selected):
                selected.append(index)
            if len(selected) == 2:
                break
        insertions = tuple(selected) + (prefix,)
        prefer_current_safe_escape = (
            prefix < len(route.waypoints)
            and route.recovery_waypoints
            and _route_coverage_complete(
                view,
                route,
                scenario.environment.confidence_threshold,
            )
        )
        if prefer_current_safe_escape:
            # Once the assigned scan is complete, try branching from the
            # current certified exit before spending the online budget on
            # later geometric insertion anchors.
            insertions = (prefix,) + tuple(
                index for index in insertions if index != prefix
            )
            def candidate_entry_rank(candidate):
                angle, bridge, reverse, maneuver = candidate
                try:
                    guidance = _block_guidance(
                        block,
                        bidder,
                        free_space,
                        grid,
                        angle,
                        bridge_scan_gaps=bridge,
                    )
                    entry = guidance[-1] if reverse else guidance[0]
                    entry_distance_m = distance(
                        state.estimated_position, entry
                    )
                except (SimulationError, ValueError):
                    entry_distance_m = math.inf
                return maneuver, entry_distance_m, bridge, angle, reverse

            # Cheap straight sweeps can reuse the certified exit guide. Keep
            # maneuver-adjusted and hybrid searches as bounded fallbacks.
            candidates = tuple(sorted(candidates, key=candidate_entry_rank))
    incumbent, best_rank = None, None
    optimized_candidate_count = 0
    maximum_optimized_candidates = 10
    for insertion in insertions:
        for angle, bridge_scan_gaps, reverse_sweep, maneuver_adjusted in candidates:
            _check_local_deadline(deadline_monotonic_s)
            decision = _fast_large_block_plan_at_angle(
                view, block, bidder, replace(route, sweep_angle_deg=angle),
                scenario, free_space, grid, deadline_monotonic_s=deadline_monotonic_s,
                bridge_scan_gaps=bridge_scan_gaps,
                reverse_sweep=reverse_sweep, insertion_index=insertion,
                maneuver_adjusted=maneuver_adjusted,
                allow_certified_recovery_rejoin=(
                    allow_certified_recovery_rejoin
                ),
                allow_hybrid_connector=(
                    allow_hybrid_connector
                    and insertion == prefix
                    and angle == major_axis
                    and not bridge_scan_gaps
                    and not reverse_sweep
                    and maneuver_adjusted == boundary_residual
                ),
                acquire_hybrid_attempt=acquire_hybrid_attempt,
                require_recovery=require_recovery,
            )
            optimized_candidate_count += 1
            if decision.commands:
                if (
                    not optimize_insertion
                    or state.health == "COMPLETED"
                    or prefer_current_safe_escape
                ):
                    return replace(decision, runtime_s=time.perf_counter() - started)
                command = decision.commands[0]
                future = _deduplicate(
                    (state.estimated_position,) + command.waypoints[prefix:]
                )
                cost = evaluate_path_cost(
                    future,
                    bidder,
                    current_at(scenario, view.now_s),
                    _polyline_distance(future),
                )
                rank = (
                    .7 * cost.duration_s / 600.
                    + .3 * cost.total_energy_wh / 100.,
                    cost.distance_m,
                    insertion,
                    angle,
                    bridge_scan_gaps,
                    reverse_sweep,
                )
                if best_rank is None or rank < best_rank:
                    incumbent, best_rank = decision, rank
            elif decision.failure_code != "REPLAN_INFEASIBLE":
                informative_rejection = decision
            if (
                optimize_insertion
                and incumbent is not None
                and optimized_candidate_count >= maximum_optimized_candidates
            ):
                return replace(incumbent, runtime_s=time.perf_counter() - started)
    _check_local_deadline(deadline_monotonic_s)
    return replace(incumbent or informative_rejection or decision,
                   runtime_s=time.perf_counter() - started)


def _task_centers_covered(grid, cells, footprint):
    return all(
        footprint.covers(Point(center.x, center.y))
        for center in (grid.cell_center(*cell) for cell in cells)
    )


def _is_boundary_tail(block, grid):
    return bool(block.cells) and all(
        not bool(grid.navigable_mask[cell]) for cell in block.cells
    )


def _coverage_critical_waypoints(local, block, grid, coverage_radius_m):
    """Select the waypoint that must be reached to scan each boundary residual."""
    if any(bool(grid.navigable_mask[cell]) for cell in block.cells):
        return ()
    selected = []
    for cell in block.cells:
        if bool(grid.navigable_mask[cell]):
            continue
        center = grid.cell_center(*cell)
        distance_m, _, waypoint = min(
            (
                math.hypot(point.x - center.x, point.y - center.y),
                index,
                point,
            )
            for index, point in enumerate(local)
        )
        if distance_m <= coverage_radius_m + 1e-9 and waypoint not in selected:
            selected.append(waypoint)
    return tuple(selected)


def _route_coverage_complete(view, route, confidence_threshold):
    coverage = getattr(view, "belief_coverage", None)
    confidence = getattr(coverage, "confidence", None)
    if confidence is None:
        return not route.assigned_cells
    return all(
        float(confidence[cell]) >= confidence_threshold
        for cell in route.assigned_cells
    )


def _coverage_certification_radius_m(scenario, bidder):
    localization_margin_m = 3.0 * scenario.environment.localization_sigma_m
    return max(1e-6, bidder.sonar_swath_m / 2.0 - localization_margin_m)


def _inset_terminal_for_recovery(
    local,
    block,
    bidder,
    free_space,
    grid,
    required_clearance_m=None,
):
    """Move a low-clearance straight-sweep exit inward without losing coverage."""
    if len(local) != 2:
        return tuple(local)
    first, last = local
    terminal_clearance_m = Point(last.x, last.y).distance(
        free_space.navigable.boundary
    )
    if required_clearance_m is None:
        required_clearance_m = (
            bidder.min_turn_radius_m + grid.resolution_m / 2.0
        )
    trim_m = required_clearance_m - terminal_clearance_m
    if trim_m <= 1e-9:
        return tuple(local)
    length_m = math.hypot(last.x - first.x, last.y - first.y)
    if length_m <= trim_m + 1e-9:
        return tuple(local)
    unit_x = (last.x - first.x) / length_m
    unit_y = (last.y - first.y) / length_m
    adjusted = (
        first,
        type(last)(
            last.x - unit_x * (trim_m + 1e-6),
            last.y - unit_y * (trim_m + 1e-6),
        ),
    )
    if not validate_polyline(adjusted, free_space.navigable):
        return tuple(local)
    footprint = LineString(
        tuple((point.x, point.y) for point in adjusted)
    ).buffer(
        bidder.sonar_swath_m / 2.0,
        cap_style=1,
        join_style=1,
    )
    return (
        adjusted
        if _task_centers_covered(grid, block.cells, footprint)
        else tuple(local)
    )


def _maneuver_adjusted_guidance(
    local,
    block,
    bidder,
    start,
    start_heading,
    free_space,
    grid,
    deadline_monotonic_s,
    *,
    current_mps=None,
    hybrid_config=None,
    acquire_hybrid_attempt=None,
    coverage_radius_m=None,
    defer_boundary_entry_validation=False,
):
    """Extend and offset a short sweep until its entry pose is reachable."""
    if len(local) != 2:
        raise SimulationError(
            "POSE_CONNECTOR_INFEASIBLE",
            "Maneuver adjustment requires one straight residual sweep",
        )
    first, last = local
    length_m = math.hypot(last.x - first.x, last.y - first.y)
    if length_m <= 1e-9:
        raise SimulationError(
            "REPLAN_INFEASIBLE",
            "Residual sweep has zero length",
        )
    unit_x = (last.x - first.x) / length_m
    unit_y = (last.y - first.y) / length_m
    normal_x = -unit_y
    normal_y = unit_x
    half_swath_m = bidder.sonar_swath_m / 2.0
    certification_radius_m = (
        half_swath_m
        if coverage_radius_m is None
        else float(coverage_radius_m)
    )
    if defer_boundary_entry_validation and _is_boundary_tail(block, grid):
        return _boundary_hook_guidance(
            block,
            bidder,
            start,
            start_heading,
            free_space,
            grid,
            deadline_monotonic_s,
            current_mps=current_mps,
            hybrid_config=hybrid_config,
            acquire_hybrid_attempt=acquire_hybrid_attempt,
            coverage_radius_m=certification_radius_m,
            defer_entry_validation=True,
        )
    extension_m = max(
        2.0 * bidder.min_turn_radius_m,
        half_swath_m,
        2.0 * grid.resolution_m,
    )
    offset_step_m = min(grid.resolution_m, max(half_swath_m / 4.0, 1e-6))
    offset_limit = int(math.floor(half_swath_m / offset_step_m + 1e-9))
    offsets = [0.0]
    for step in range(1, offset_limit + 1):
        offset = step * offset_step_m
        offsets.extend((offset, -offset))

    cell_centers = tuple(grid.cell_center(*cell) for cell in block.cells)
    candidates = []
    for offset_m in offsets:
        _check_local_deadline(deadline_monotonic_s)
        offset_x = normal_x * offset_m
        offset_y = normal_y * offset_m
        axis = LineString(
            (
                (
                    first.x - unit_x * extension_m + offset_x,
                    first.y - unit_y * extension_m + offset_y,
                ),
                (
                    last.x + unit_x * extension_m + offset_x,
                    last.y + unit_y * extension_m + offset_y,
                ),
            )
        )
        clipped = axis.intersection(free_space.navigable)
        parts = (
            (clipped,)
            if clipped.geom_type == "LineString"
            else tuple(
                part
                for part in getattr(clipped, "geoms", ())
                if part.geom_type == "LineString"
            )
        )
        for part in parts:
            if part.length <= 1e-9:
                continue
            coordinates = list(part.coords)
            start_xy, end_xy = coordinates[0], coordinates[-1]
            if (
                (end_xy[0] - start_xy[0]) * unit_x
                + (end_xy[1] - start_xy[1]) * unit_y
                < 0.0
            ):
                start_xy, end_xy = end_xy, start_xy
            candidate = (
                type(first)(float(start_xy[0]), float(start_xy[1])),
                type(first)(float(end_xy[0]), float(end_xy[1])),
            )
            candidate_line = LineString(
                ((candidate[0].x, candidate[0].y), (candidate[1].x, candidate[1].y))
            )
            footprint = candidate_line.buffer(
                certification_radius_m,
                cap_style=1,
                join_style=1,
            )
            if not all(
                footprint.covers(Point(center.x, center.y))
                for center in cell_centers
            ):
                continue
            candidate_heading = math.atan2(
                candidate[1].y - candidate[0].y,
                candidate[1].x - candidate[0].x,
            )
            try:
                connector = _pose_connector(
                    start,
                    start_heading,
                    candidate[0],
                    candidate_heading,
                    bidder,
                    free_space,
                    grid,
                    deadline_monotonic_s,
                    current_mps=current_mps,
                    hybrid_config=hybrid_config,
                    acquire_hybrid_attempt=acquire_hybrid_attempt,
                )
            except SimulationError as error:
                if _is_planning_resource_exhaustion(error):
                    raise
                continue
            candidates.append(
                (
                    _polyline_distance(connector) + candidate_line.length,
                    abs(offset_m),
                    candidate[0].x,
                    candidate[0].y,
                    candidate[1].x,
                    candidate[1].y,
                    candidate,
                )
            )
    if not candidates and _is_boundary_tail(block, grid):
        return _boundary_hook_guidance(
            block,
            bidder,
            start,
            start_heading,
            free_space,
            grid,
            deadline_monotonic_s,
            current_mps=current_mps,
            hybrid_config=hybrid_config,
            acquire_hybrid_attempt=acquire_hybrid_attempt,
            coverage_radius_m=certification_radius_m,
            defer_entry_validation=defer_boundary_entry_validation,
        )
    if not candidates:
        raise SimulationError(
            "POSE_CONNECTOR_INFEASIBLE",
            "No maneuver-adjusted residual sweep has a feasible entry pose",
        )
    return min(candidates)[-1]


def _boundary_hook_guidance(
    block,
    bidder,
    start,
    start_heading,
    free_space,
    grid,
    deadline_monotonic_s,
    *,
    current_mps=None,
    hybrid_config=None,
    acquire_hybrid_attempt=None,
    coverage_radius_m,
    defer_entry_validation=False,
):
    """Reach a tiny non-navigable boundary residual with a certified L sweep."""
    task_centers = tuple(grid.cell_center(*cell) for cell in block.cells)
    navigable_cells = zip(*grid.navigable_mask.nonzero())
    ranked_anchors = sorted(
        (
            min(
                (anchor.x - center.x) ** 2 + (anchor.y - center.y) ** 2
                for center in task_centers
            ),
            int(row),
            int(column),
            anchor,
        )
        for row, column in navigable_cells
        for anchor in (grid.cell_center(int(row), int(column)),)
    )
    arm_m = max(
        2.0 * bidder.min_turn_radius_m,
        2.0 * grid.resolution_m,
    )
    directions = ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))
    geometry_candidates = []
    for _, _, _, anchor in ranked_anchors[:8]:
        _check_local_deadline(deadline_monotonic_s)
        for entry_direction in directions:
            for exit_direction in directions:
                if (
                    entry_direction[0] * exit_direction[0]
                    + entry_direction[1] * exit_direction[1]
                    != 0.0
                ):
                    continue
                candidate = (
                    type(anchor)(
                        anchor.x + entry_direction[0] * arm_m,
                        anchor.y + entry_direction[1] * arm_m,
                    ),
                    anchor,
                    type(anchor)(
                        anchor.x + exit_direction[0] * arm_m,
                        anchor.y + exit_direction[1] * arm_m,
                    ),
                )
                if not validate_polyline(candidate, free_space.navigable):
                    continue
                footprint = LineString(
                    tuple((point.x, point.y) for point in candidate)
                ).buffer(
                    coverage_radius_m,
                    cap_style=1,
                    join_style=1,
                )
                if not _task_centers_covered(grid, block.cells, footprint):
                    continue
                estimated_cost = (
                    math.hypot(candidate[0].x - start.x, candidate[0].y - start.y)
                    + 2.0 * arm_m
                )
                geometry_candidates.append(
                    (
                        estimated_cost,
                        candidate[0].x,
                        candidate[0].y,
                        candidate[-1].x,
                        candidate[-1].y,
                        candidate,
                    )
                )

    ranked_candidates = sorted(
        geometry_candidates, key=lambda item: item[:-1]
    )
    if defer_entry_validation and ranked_candidates:
        # A completed route can leave its terminal along a previously
        # certified recovery path.  The caller validates that complete entry
        # after selecting the local scan geometry, so repeating a remote pose
        # search here only consumes the shared online deadline.
        return ranked_candidates[0][-1]

    for *_, candidate in ranked_candidates:
        _check_local_deadline(deadline_monotonic_s)
        entry_heading = math.atan2(
            candidate[1].y - candidate[0].y,
            candidate[1].x - candidate[0].x,
        )
        try:
            connector = _pose_connector(
                start,
                start_heading,
                candidate[0],
                entry_heading,
                bidder,
                free_space,
                grid,
                deadline_monotonic_s,
                current_mps=current_mps,
                hybrid_config=hybrid_config,
                acquire_hybrid_attempt=acquire_hybrid_attempt,
            )
            _validate_turn_radius(
                _deduplicate(tuple(connector) + candidate[1:]),
                bidder,
                0.05,
                lambda: _check_local_deadline(deadline_monotonic_s),
            )
        except SimulationError as error:
            if _is_planning_resource_exhaustion(error):
                raise
            continue
        return candidate

    raise SimulationError(
        "POSE_CONNECTOR_INFEASIBLE",
        "No reachable boundary hook covers the micro residual",
    )


def _fast_large_block_plan_at_angle(
    view,
    block,
    bidder,
    route,
    scenario,
    free_space,
    grid,
    *,
    deadline_monotonic_s,
    bridge_scan_gaps=False,
    reverse_sweep=False,
    insertion_index=None,
    maneuver_adjusted=False,
    allow_certified_recovery_rejoin=False,
    allow_hybrid_connector=False,
    acquire_hybrid_attempt=None,
    require_recovery=True,
):
    """Build one bounded takeover route for a large released sweep block."""
    started = time.perf_counter()
    state = view.vehicles[bidder.id]
    planning_current = (
        current_at(scenario, view.now_s) if allow_hybrid_connector else None
    )
    hybrid_config = (
        _connector_config(
            scenario,
            grid,
            view.now_s,
            deadline_monotonic_s,
        )
        if allow_hybrid_connector
        else None
    )
    candidate_acquire_hybrid_attempt = _memoized_expensive_attempt(
        acquire_hybrid_attempt
    )
    coverage_radius_m = _coverage_certification_radius_m(
        scenario, bidder
    )
    original = tuple(route.waypoints)
    prefix_length = min(state.waypoint_index, len(original))
    insertion = prefix_length if insertion_index is None else insertion_index
    if not prefix_length <= insertion <= len(original):
        raise ValueError("Insertion must preserve the executed prefix")
    branch_from_remaining_route = (
        insertion == prefix_length
        and prefix_length < len(original)
        and bool(route.recovery_waypoints)
        and _route_coverage_complete(
            view,
            route,
            scenario.environment.confidence_threshold,
        )
    )
    try:
        _check_local_deadline(deadline_monotonic_s)
        local = _block_guidance(
            block,
            bidder,
            free_space,
            grid,
            int(round(route.sweep_angle_deg)),
            bridge_scan_gaps=bridge_scan_gaps,
            deadline_check=lambda: _check_local_deadline(
                deadline_monotonic_s
            ),
        )
        if reverse_sweep:
            local = tuple(reversed(local))
        if (
            (
                state.health == "COMPLETED"
                and insertion == len(original)
            )
            or branch_from_remaining_route
        ):
            local = _inset_terminal_for_recovery(
                local,
                block,
                bidder,
                free_space,
                grid,
            )
        _check_local_deadline(deadline_monotonic_s)
        prefix = list(original[:prefix_length])
        if not prefix or prefix[-1] != state.estimated_position:
            prefix.append(state.estimated_position)
        prefix.extend(original[prefix_length:insertion])
        entry_heading = (state.heading_rad if state.heading_rad is not None
                         else _route_heading(original, prefix_length))
        if insertion > prefix_length and len(prefix) >= 2:
            entry_heading = math.atan2(prefix[-1].y-prefix[-2].y, prefix[-1].x-prefix[-2].x)
        if maneuver_adjusted:
            defer_boundary_entry_validation = bool(
                route.recovery_waypoints
                and (
                    branch_from_remaining_route
                    or insertion == len(original)
                )
            )
            local = _maneuver_adjusted_guidance(
                local,
                block,
                bidder,
                prefix[-1],
                entry_heading,
                free_space,
                grid,
                deadline_monotonic_s,
                current_mps=planning_current,
                hybrid_config=hybrid_config,
                acquire_hybrid_attempt=candidate_acquire_hybrid_attempt,
                coverage_radius_m=coverage_radius_m,
                defer_boundary_entry_validation=(
                    defer_boundary_entry_validation
                ),
            )
            if (
                (
                    state.health == "COMPLETED"
                    and insertion == len(original)
                )
                or branch_from_remaining_route
            ):
                local = _inset_terminal_for_recovery(
                    local,
                    block,
                    bidder,
                    free_space,
                    grid,
                    required_clearance_m=bidder.min_turn_radius_m,
                )
        footprint = LineString(
            tuple((point.x, point.y) for point in local)
        ).buffer(
            coverage_radius_m,
            cap_style=1,
            join_style=1,
        )
        _check_local_deadline(deadline_monotonic_s)
        if not _task_centers_covered(grid, block.cells, footprint):
            raise SimulationError(
                "REPLAN_INFEASIBLE",
                "Fast takeover sweep misses an assigned coverage cell",
            )
        coverage_critical_waypoints = _coverage_critical_waypoints(
            local,
            block,
            grid,
            coverage_radius_m,
        )
        can_branch_from_remaining_route = branch_from_remaining_route
        can_escape_from_terminal = (
            insertion == len(original) and bool(route.recovery_waypoints)
        )
        boundary_tail = _is_boundary_tail(block, grid)
        escaped_remaining_route = False
        if can_branch_from_remaining_route:
            escape_guide = _deduplicate(
                (prefix[-1],)
                + tuple(original[prefix_length:])
                + tuple(route.recovery_waypoints)
            )
        elif can_escape_from_terminal:
            # A completed route already owns a collision-checked exit. Use it
            # once before starting any new pose search for the tail task.
            escape_guide = route.recovery_waypoints
        else:
            escape_guide = ()

        if escape_guide and boundary_tail:
            try:
                entry_connector = _recovery_escape_connector(
                    prefix[-1],
                    entry_heading,
                    local[0],
                    _route_heading(local, 0),
                    escape_guide,
                    bidder,
                    free_space,
                    grid,
                    deadline_monotonic_s,
                )
            except SimulationError as escape_error:
                if _is_planning_resource_exhaustion(escape_error):
                    raise
                entry_connector = _pose_connector(
                    prefix[-1],
                    entry_heading,
                    local[0],
                    _route_heading(local, 0),
                    bidder,
                    free_space,
                    grid,
                    deadline_monotonic_s,
                )
            escaped_remaining_route = can_branch_from_remaining_route
        else:
            try:
                entry_connector = _pose_connector(
                    prefix[-1], entry_heading,
                    local[0],
                    _route_heading(local, 0),
                    bidder,
                    free_space,
                    grid,
                    deadline_monotonic_s,
                    current_mps=planning_current,
                    hybrid_config=hybrid_config,
                    acquire_hybrid_attempt=candidate_acquire_hybrid_attempt,
                )
            except SimulationError as error:
                if (
                    error.code != "POSE_CONNECTOR_INFEASIBLE"
                    or not escape_guide
                ):
                    raise
                try:
                    entry_connector = _recovery_escape_connector(
                        prefix[-1],
                        entry_heading,
                        local[0],
                        _route_heading(local, 0),
                        escape_guide,
                        bidder,
                        free_space,
                        grid,
                        deadline_monotonic_s,
                    )
                except SimulationError as escape_error:
                    if _is_planning_resource_exhaustion(escape_error):
                        raise
                    if not boundary_tail:
                        raise
                    entry_connector = _staged_recovery_connector(
                        prefix[-1],
                        entry_heading,
                        local[0],
                        bidder,
                        free_space,
                        grid,
                        deadline_monotonic_s,
                    )
                escaped_remaining_route = can_branch_from_remaining_route
        points = prefix + list(entry_connector) + list(local[1:])
        _check_local_deadline(deadline_monotonic_s)
        suffix = (
            ()
            if escaped_remaining_route or branch_from_remaining_route
            else original[insertion:]
        )
        planned_recovery = None
        if suffix:
            # Return to the insertion anchor before resuming the original
            # route.  Connecting directly to suffix[0] would retain both
            # endpoints while silently replacing the still-unscanned edge
            # between them with a task detour.
            anchor = prefix[-1]
            resume_heading = math.atan2(
                suffix[0].y - anchor.y,
                suffix[0].x - anchor.x,
            )
            points.extend(
                _pose_connector(
                    points[-1], _route_heading(local, len(local)-1),
                    anchor, resume_heading,
                    bidder, free_space, grid, deadline_monotonic_s,
                    current_mps=planning_current,
                    hybrid_config=hybrid_config,
                    acquire_hybrid_attempt=candidate_acquire_hybrid_attempt,
                )
            )
            points.extend(suffix)
        elif require_recovery and points[-1] != bidder.recovery:
            # A completed vehicle needs a certified recovery connector after
            # either its own cleanup sweep or a remote fault takeover.
            recovery_heading = math.atan2(
                bidder.recovery.y - points[-1].y,
                bidder.recovery.x - points[-1].x,
            )
            try:
                planned_recovery = _pose_connector(
                    points[-1],
                    _route_heading(points, len(points) - 1),
                    bidder.recovery,
                    recovery_heading,
                    bidder,
                    free_space,
                    grid,
                    deadline_monotonic_s,
                    current_mps=planning_current,
                    hybrid_config=hybrid_config,
                    acquire_hybrid_attempt=candidate_acquire_hybrid_attempt,
                )
            except SimulationError as error:
                if _is_planning_resource_exhaustion(error):
                    raise
                certified_recovery = _deduplicate(route.recovery_waypoints)
                if (
                    allow_certified_recovery_rejoin
                    and len(block.cells) <= 2
                    and state.health == "COMPLETED"
                    and len(certified_recovery) >= 2
                    and certified_recovery[-1] == bidder.recovery
                ):
                    try:
                        rejoin, recovery_suffix = (
                            _certified_recovery_rejoin_connector(
                            points[-1],
                            _route_heading(points, len(points) - 1),
                            certified_recovery,
                            bidder,
                            free_space,
                            grid,
                            deadline_monotonic_s,
                        )
                        )
                    except SimulationError as rejoin_error:
                        if _is_planning_resource_exhaustion(rejoin_error):
                            raise
                    else:
                        points.extend(rejoin[1:])
                        planned_recovery = recovery_suffix
                if planned_recovery is None:
                    planned_recovery = _staged_recovery_connector(
                        points[-1],
                        _route_heading(points, len(points) - 1),
                        bidder.recovery,
                        bidder,
                        free_space,
                        grid,
                        deadline_monotonic_s,
                    )
        _check_local_deadline(deadline_monotonic_s)
        points = _deduplicate(points)
        if not validate_polyline(points, free_space.navigable):
            raise SimulationError(
                "REPLAN_INFEASIBLE",
                "Fast takeover route leaves navigable free space",
            )
        recovery = ()
        if require_recovery:
            recovery = planned_recovery or (
                (bidder.recovery,)
                if points[-1] == bidder.recovery
                else tuple(route.recovery_waypoints)
            )
            if recovery and recovery[0] != points[-1]:
                recovery = (points[-1],) + tuple(recovery)
            if recovery and recovery[-1] != bidder.recovery:
                recovery = tuple(recovery) + (bidder.recovery,)
        future = _deduplicate(
            (state.estimated_position,) + tuple(points[prefix_length:])
        )
        cost = validate_motion_path(
            future,
            bidder,
            free_space,
            state.energy_wh,
            current_mps=current_at(scenario, view.now_s),
            coverage_distance_m=_polyline_distance(future),
            recovery_points=recovery,
            additional_reserve_wh=_execution_energy_allowance_wh(
                scenario, bidder, view.now_s
            ),
            deadline_check=lambda: _check_local_deadline(deadline_monotonic_s),
            require_recovery=require_recovery,
        )
        _check_local_deadline(deadline_monotonic_s)
        if cost.mission_total_energy_wh + bidder.reserve_energy_wh > state.energy_wh + 1e-9:
            raise SimulationError(
                "ENERGY_INFEASIBLE",
                "Fast takeover route exceeds the remaining energy reserve",
            )
        command = PathCommand(
            vehicle_id=bidder.id,
            route_revision=state.route_revision + 1,
            waypoints=tuple(points),
            assigned_cells=tuple(sorted(block.cells)),
            executed_prefix_length=prefix_length,
            recovery_waypoints=tuple(recovery),
            coverage_critical_waypoints=coverage_critical_waypoints,
            require_recovery=require_recovery,
        )
        original_remaining = _polyline_distance(original[prefix_length:])
        replacement_remaining = _polyline_distance(points[prefix_length:])
        modified = max(0.0, replacement_remaining - original_remaining)
        _check_local_deadline(deadline_monotonic_s)
        return ReplanDecision(
            assignments=(
                ReplanAssignment(
                    block.block_id,
                    bidder.id,
                    cost.mission_total_energy_wh / max(state.energy_wh, 1e-9),
                ),
            ),
            commands=(command,),
            unresolved_blocks=(),
            runtime_s=time.perf_counter() - started,
            changed_vehicle_ids=(bidder.id,),
            modified_path_fraction=(
                modified / (original_remaining + modified)
                if original_remaining + modified > 0.0
                else 0.0
            ),
            modified_path_length_m=modified,
            original_remaining_path_length_m=original_remaining,
        )
    except ValueError as error:
        if isinstance(error, SimulationError) and _is_planning_resource_exhaustion(error):
            raise
        _check_local_deadline(deadline_monotonic_s)
        return ReplanDecision(
            assignments=(),
            commands=(),
            unresolved_blocks=(block,),
            runtime_s=time.perf_counter() - started,
            changed_vehicle_ids=(),
            modified_path_fraction=0.0,
            modified_path_length_m=0.0,
            original_remaining_path_length_m=0.0,
            failure_code=(error.code if isinstance(error, SimulationError)
                          else "REPLAN_INVALID_GEOMETRY"),
        )


def _certified_recovery_rejoin_connector(
    start,
    start_heading,
    recovery_waypoints,
    vehicle,
    free_space,
    grid,
    deadline,
):
    """Join any reachable anchor of an already certified recovery path."""
    _check_local_deadline(deadline)
    recovery = _deduplicate(tuple(recovery_waypoints))
    if len(recovery) < 2 or recovery[-1] != vehicle.recovery:
        raise SimulationError(
            "POSE_CONNECTOR_INFEASIBLE",
            "Completed route has no usable certified recovery path",
        )

    remaining_distance_m = [0.0] * len(recovery)
    for index in range(len(recovery) - 2, -1, -1):
        remaining_distance_m[index] = (
            remaining_distance_m[index + 1]
            + math.hypot(
                recovery[index + 1].x - recovery[index].x,
                recovery[index + 1].y - recovery[index].y,
            )
        )

    candidate_indices = [0]
    distance_since_candidate_m = 0.0
    candidate_spacing_m = max(
        vehicle.min_turn_radius_m,
        grid.resolution_m,
    )
    for index, (first, second) in enumerate(
        zip(recovery, recovery[1:]),
        start=1,
    ):
        distance_since_candidate_m += math.hypot(
            second.x - first.x,
            second.y - first.y,
        )
        if distance_since_candidate_m + 1e-9 >= candidate_spacing_m:
            candidate_indices.append(index)
            distance_since_candidate_m = 0.0
    if candidate_indices[-1] != len(recovery) - 1:
        candidate_indices.append(len(recovery) - 1)

    ranked_tail = sorted(
        candidate_indices[1:],
        key=lambda index: (
            math.hypot(
                recovery[index].x - start.x,
                recovery[index].y - start.y,
            )
            + remaining_distance_m[index],
            index,
        ),
    )
    candidate_indices = tuple([0] + ranked_tail[:31])

    def accepted_rejoin(connector, index):
        candidate = _deduplicate(
            tuple(connector) + tuple(recovery[index + 1 :])
        )
        return _guided_connector_is_feasible(
            candidate,
            vehicle,
            free_space,
            deadline,
        )

    for index in candidate_indices:
        _check_local_deadline(deadline)
        try:
            connector = _pose_connector(
                start,
                start_heading,
                recovery[index],
                _route_heading(recovery, index),
                vehicle,
                free_space,
                grid,
                deadline,
            )
        except SimulationError as error:
            if _is_planning_resource_exhaustion(error):
                raise
            continue
        if accepted_rejoin(connector, index):
            return tuple(connector), tuple(recovery[index:])

    for index in candidate_indices:
        _check_local_deadline(deadline)
        connector = _grid_guided_pose_connector(
            start,
            start_heading,
            recovery[index],
            _route_heading(recovery, index),
            vehicle,
            free_space,
            grid,
            deadline,
        )
        if connector is not None and accepted_rejoin(connector, index):
            return tuple(connector), tuple(recovery[index:])

    raise SimulationError(
        "POSE_CONNECTOR_INFEASIBLE",
        "Takeover endpoint cannot rejoin the certified recovery path",
    )


def _recovery_escape_connector(
    start,
    start_heading,
    goal,
    goal_heading,
    recovery_waypoints,
    vehicle,
    free_space,
    grid,
    deadline,
):
    """Leave a route-terminal dead end along its certified recovery path."""
    _check_local_deadline(deadline)
    if not math.isfinite(float(start_heading)):
        raise ValueError("Recovery escape start heading must be finite")
    recovery = _deduplicate(tuple(recovery_waypoints))
    if len(recovery) < 2:
        raise SimulationError(
            "POSE_CONNECTOR_INFEASIBLE",
            "Completed route has no usable recovery escape",
        )
    terminal_offset_m = math.hypot(
        start.x - recovery[0].x,
        start.y - recovery[0].y,
    )
    if terminal_offset_m > max(grid.resolution_m / 2.0, 1e-6):
        raise SimulationError(
            "POSE_CONNECTOR_INFEASIBLE",
            "Completed vehicle is not at its certified recovery-path origin",
            {"terminal_offset_m": terminal_offset_m},
        )

    offset_x = start.x - recovery[0].x
    offset_y = start.y - recovery[0].y
    guide = _deduplicate(
        tuple(
            type(point)(point.x + offset_x, point.y + offset_y)
            for point in recovery
        )
    )
    candidate_indices = []
    distance_since_candidate_m = 0.0
    candidate_spacing_m = max(
        vehicle.min_turn_radius_m,
        grid.resolution_m,
    )
    for index, (first, second) in enumerate(
        zip(guide, guide[1:]),
        start=1,
    ):
        _check_local_deadline(deadline)
        distance_since_candidate_m += math.hypot(
            second.x - first.x,
            second.y - first.y,
        )
        if distance_since_candidate_m + 1e-9 >= candidate_spacing_m:
            candidate_indices.append(index)
            distance_since_candidate_m = 0.0
    if not candidate_indices or candidate_indices[-1] != len(guide) - 1:
        candidate_indices.append(len(guide) - 1)

    for index in candidate_indices:
        _check_local_deadline(deadline)
        try:
            connector = _pose_connector(
                guide[index],
                _route_heading(guide, index),
                goal,
                goal_heading,
                vehicle,
                free_space,
                grid,
                deadline,
            )
        except SimulationError as error:
            if _is_planning_resource_exhaustion(error):
                raise
            continue
        candidate = _deduplicate(
            guide[: index + 1] + tuple(connector[1:])
        )
        if _guided_connector_is_feasible(
            candidate,
            vehicle,
            free_space,
            deadline,
        ):
            return candidate

    # Direct Dubins checks are cheap and often become feasible near the end of
    # the certified escape.  Only after every such anchor fails do we spend
    # the remaining deadline on obstacle-guided connector searches.
    for index in candidate_indices:
        _check_local_deadline(deadline)
        connector = _grid_guided_pose_connector(
            guide[index],
            _route_heading(guide, index),
            goal,
            goal_heading,
            vehicle,
            free_space,
            grid,
            deadline,
        )
        if connector is None:
            continue
        candidate = _deduplicate(
            guide[: index + 1] + tuple(connector[1:])
        )
        if _guided_connector_is_feasible(
            candidate,
            vehicle,
            free_space,
            deadline,
        ):
            return candidate

    raise SimulationError(
        "POSE_CONNECTOR_INFEASIBLE",
        "Certified recovery escape cannot reach the takeover entry pose",
    )


def _local_continuation_connector(
    start,
    start_heading,
    vehicle,
    free_space,
    grid,
    deadline,
):
    """Reach the nearest local pose with room for a later task connector."""
    _check_local_deadline(deadline)
    required_clearance_m = 2.0 * vehicle.min_turn_radius_m
    if (
        Point(start.x, start.y).distance(free_space.navigable.boundary)
        + 1e-9
        >= required_clearance_m
    ):
        return (start,)

    search_radius_m = max(
        8.0 * vehicle.min_turn_radius_m,
        2.0 * vehicle.sonar_swath_m,
    )
    step_m = max(grid.resolution_m, vehicle.min_turn_radius_m / 2.0)
    step_count = int(math.ceil(search_radius_m / step_m))
    candidates = []
    for row_offset in range(-step_count, step_count + 1):
        for column_offset in range(-step_count, step_count + 1):
            _check_local_deadline(deadline)
            if row_offset == 0 and column_offset == 0:
                continue
            point = type(start)(
                start.x + column_offset * step_m,
                start.y + row_offset * step_m,
            )
            geometry = Point(point.x, point.y)
            if (
                not free_space.navigable.covers(geometry)
                or geometry.distance(free_space.navigable.boundary) + 1e-9
                < required_clearance_m
            ):
                continue
            distance_m = math.hypot(point.x - start.x, point.y - start.y)
            candidates.append((distance_m, point.x, point.y, point))

    sample_step_m = min(
        0.5,
        grid.resolution_m / 2.0,
        vehicle.min_turn_radius_m / 10.0,
    )
    heading_offsets = (
        0.0,
        math.pi / 4.0,
        -math.pi / 4.0,
        math.pi / 2.0,
        -math.pi / 2.0,
        math.pi,
        3.0 * math.pi / 4.0,
        -3.0 * math.pi / 4.0,
    )
    for _, _, _, point in sorted(candidates)[:32]:
        direct_heading = math.atan2(point.y - start.y, point.x - start.x)
        for offset in heading_offsets:
            _check_local_deadline(deadline)
            exit_path = shortest_collision_free_dubins(
                Pose2D(start, start_heading),
                Pose2D(point, direct_heading + offset),
                vehicle.min_turn_radius_m,
                sample_step_m,
                free_space.navigable,
                deadline_check=lambda: _check_local_deadline(deadline),
            )
            if exit_path is None:
                continue
            connector = _deduplicate(_dubins_points(exit_path, start, point))
            if _guided_connector_is_feasible(
                connector,
                vehicle,
                free_space,
                deadline,
            ):
                return connector

    raise SimulationError(
        "POSE_CONNECTOR_INFEASIBLE",
        "Task exit cannot reach a maneuverable continuation pose",
    )


def _staged_recovery_connector(
    start,
    start_heading,
    goal,
    vehicle,
    free_space,
    grid,
    deadline,
):
    """Reach recovery through a nearby pose with enough room to maneuver."""
    _check_local_deadline(deadline)
    required_clearance_m = 2.0 * vehicle.min_turn_radius_m
    search_radius_m = max(
        8.0 * vehicle.min_turn_radius_m,
        2.0 * vehicle.sonar_swath_m,
    )
    step_m = max(grid.resolution_m, vehicle.min_turn_radius_m / 2.0)
    step_count = int(math.ceil(search_radius_m / step_m))
    sample_step_m = min(
        0.5,
        grid.resolution_m / 2.0,
        vehicle.min_turn_radius_m / 10.0,
    )
    headings = tuple(index * math.pi / 4.0 for index in range(8))
    candidates = []
    for row_offset in range(-step_count, step_count + 1):
        for column_offset in range(-step_count, step_count + 1):
            _check_local_deadline(deadline)
            if row_offset == 0 and column_offset == 0:
                continue
            point = type(start)(
                start.x + column_offset * step_m,
                start.y + row_offset * step_m,
            )
            point_geometry = Point(point.x, point.y)
            if (
                not free_space.navigable.covers(point_geometry)
                or point_geometry.distance(free_space.navigable.boundary)
                + 1e-9
                < required_clearance_m
            ):
                continue
            for heading in headings:
                _check_local_deadline(deadline)
                exit_path = shortest_collision_free_dubins(
                    Pose2D(start, start_heading),
                    Pose2D(point, heading),
                    vehicle.min_turn_radius_m,
                    sample_step_m,
                    free_space.navigable,
                    deadline_check=lambda: _check_local_deadline(deadline),
                )
                if exit_path is None:
                    continue
                exit_points = _dubins_points(exit_path, start, point)
                exit_distance_m = _polyline_distance(exit_points)
                recovery_lower_bound_m = math.hypot(
                    goal.x - point.x,
                    goal.y - point.y,
                )
                candidates.append(
                    (
                        exit_distance_m + recovery_lower_bound_m,
                        exit_distance_m,
                        point.x,
                        point.y,
                        heading,
                        exit_points,
                    )
                )

    for candidate in sorted(candidates)[:4]:
        _check_local_deadline(deadline)
        point = candidate[-1][-1]
        heading = candidate[4]
        recovery_heading = math.atan2(goal.y - point.y, goal.x - point.x)
        recovery = _grid_guided_pose_connector(
            point,
            heading,
            goal,
            recovery_heading,
            vehicle,
            free_space,
            grid,
            deadline,
        )
        if recovery is None:
            continue
        connector = _deduplicate(candidate[-1] + tuple(recovery[1:]))
        if _guided_connector_is_feasible(
            connector,
            vehicle,
            free_space,
            deadline,
        ):
            return connector

    raise SimulationError(
        "POSE_CONNECTOR_INFEASIBLE",
        "No maneuverable local staging pose reaches recovery",
    )


def _pose_connector(
    start,
    start_heading,
    goal,
    goal_heading,
    vehicle,
    free_space,
    grid,
    deadline,
    *,
    current_mps=None,
    hybrid_config: Optional[HybridConnectorConfig] = None,
    acquire_hybrid_attempt=None,
):
    """Prefer direct Dubins, then search around obstacles when authorized."""
    _check_local_deadline(deadline)
    path = shortest_collision_free_dubins(
        Pose2D(start, start_heading), Pose2D(goal, goal_heading),
        vehicle.min_turn_radius_m,
        min(.5, grid.resolution_m / 2, vehicle.min_turn_radius_m / 10),
        free_space.navigable,
        deadline_check=lambda: _check_local_deadline(deadline),
    )
    _check_local_deadline(deadline)
    if path is not None:
        return (
            (start,)
            if len(path.points) == 1
            else (start,) + tuple(path.points[1:-1]) + (goal,)
        )
    if current_mps is None or hybrid_config is None:
        raise SimulationError(
            "POSE_CONNECTOR_INFEASIBLE",
            "No collision-free Dubins entry/exit",
        )
    if acquire_hybrid_attempt is not None and not acquire_hybrid_attempt():
        raise SimulationError(
            "POSE_CONNECTOR_INFEASIBLE",
            "Guided entry/exit search budget is unavailable",
        )
    guided = _grid_guided_pose_connector(
        start,
        start_heading,
        goal,
        goal_heading,
        vehicle,
        free_space,
        grid,
        deadline,
    )
    if guided is not None:
        return guided
    try:
        fallback = plan_hybrid_connector(
            Pose2D(start, start_heading),
            Pose2D(goal, goal_heading),
            vehicle,
            free_space,
            current_mps,
            hybrid_config,
        )
    except SimulationError as error:
        _check_local_deadline(deadline)
        if error.code == "LOCAL_REPLAN_DEADLINE_EXHAUSTED":
            raise
        raise SimulationError(
            "POSE_CONNECTOR_INFEASIBLE",
            "No collision-free direct or hybrid entry/exit",
            {"hybrid_failure_code": error.code},
        ) from error
    _check_local_deadline(deadline)
    return (
        (start,)
        if len(fallback.points) == 1
        else (start,) + tuple(fallback.points[1:-1]) + (goal,)
    )


def _memoized_expensive_attempt(acquire_attempt):
    acquired = None

    def acquire_once():
        nonlocal acquired
        if acquired is None:
            acquired = (
                True
                if acquire_attempt is None
                else bool(acquire_attempt())
            )
        return acquired

    return acquire_once


def _grid_guided_pose_connector(
    start,
    start_heading,
    goal,
    goal_heading,
    vehicle,
    free_space,
    grid,
    deadline,
):
    """Fit feasible Dubins poses to both ends of a safe grid corridor."""
    _check_local_deadline(deadline)
    try:
        guide = _deduplicate(
            (start,)
            + tuple(
                _safe_connector(
                    start,
                    goal,
                    free_space,
                    grid,
                    {},
                    deadline_check=lambda: _check_local_deadline(deadline),
                )
            )
        )
    except SimulationError:
        _check_local_deadline(deadline)
        return None
    _check_local_deadline(deadline)
    if len(guide) < 3:
        return None

    sample_step_m = min(
        0.5,
        grid.resolution_m / 2.0,
        vehicle.min_turn_radius_m / 10.0,
    )
    for entry_index in range(1, len(guide) - 1):
        _check_local_deadline(deadline)
        entry_heading = _segment_heading(
            guide[entry_index], guide[entry_index + 1]
        )
        entry_path = shortest_collision_free_dubins(
            Pose2D(start, start_heading),
            Pose2D(guide[entry_index], entry_heading),
            vehicle.min_turn_radius_m,
            sample_step_m,
            free_space.navigable,
            deadline_check=lambda: _check_local_deadline(deadline),
        )
        if entry_path is None:
            continue
        entry_points = _dubins_points(entry_path, start, guide[entry_index])

        final_heading = _segment_heading(guide[-2], guide[-1])
        if abs(_heading_difference(final_heading, goal_heading)) <= 1e-6:
            candidate = _deduplicate(entry_points + guide[entry_index + 1 :])
            if _guided_connector_is_feasible(
                candidate, vehicle, free_space, deadline
            ):
                return candidate

        for exit_index in range(len(guide) - 2, entry_index, -1):
            _check_local_deadline(deadline)
            exit_heading = _segment_heading(
                guide[exit_index - 1], guide[exit_index]
            )
            exit_path = shortest_collision_free_dubins(
                Pose2D(guide[exit_index], exit_heading),
                Pose2D(goal, goal_heading),
                vehicle.min_turn_radius_m,
                sample_step_m,
                free_space.navigable,
                deadline_check=lambda: _check_local_deadline(deadline),
            )
            if exit_path is None:
                continue
            candidate = _deduplicate(
                entry_points
                + guide[entry_index + 1 : exit_index]
                + _dubins_points(exit_path, guide[exit_index], goal)
            )
            if _guided_connector_is_feasible(
                candidate, vehicle, free_space, deadline
            ):
                return candidate
    return None


def _dubins_points(path, start, goal):
    if len(path.points) == 1:
        return (start,)
    return _deduplicate((start,) + tuple(path.points[1:-1]) + (goal,))


def _guided_connector_is_feasible(
    points, vehicle, free_space, deadline
):
    _check_local_deadline(deadline)
    if not validate_polyline(points, free_space.navigable):
        return False
    try:
        _validate_turn_radius(
            tuple(points),
            vehicle,
            0.05,
            lambda: _check_local_deadline(deadline),
        )
    except SimulationError as error:
        if error.code == "TURN_RADIUS_INFEASIBLE":
            return False
        raise
    _check_local_deadline(deadline)
    return True


def _segment_heading(start, end):
    return math.atan2(end.y - start.y, end.x - start.x)


def _heading_difference(first, second):
    return (first - second + math.pi) % (2.0 * math.pi) - math.pi


def route_after_command(route: RoutePlan, command: PathCommand) -> RoutePlan:
    distance_m = sum(
        math.hypot(second.x - first.x, second.y - first.y)
        for first, second in zip(command.waypoints, command.waypoints[1:])
    )
    return replace(
        route,
        waypoints=tuple(command.waypoints),
        assigned_cells=tuple(
            sorted(set(route.assigned_cells).union(command.assigned_cells))
        ),
        distance_m=distance_m,
        recovery_waypoints=(
            tuple(command.recovery_waypoints)
            if command.recovery_waypoints
            else route.recovery_waypoints
        ),
    )
