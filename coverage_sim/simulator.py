"""End-to-end broadcast-aware multi-AUV coverage simulation."""

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Optional, Tuple

from .communication import (
    CommunicationEngine,
    StageInterval,
    WindowResult,
    scheduler_from_name,
    slot_duration_s,
)
from .config import scenario_hash
from .coordinator import CoordinatorBelief
from .coverage_map import BeliefCoverage, GroundTruthCoverage
from .errors import SimulationError
from .geometry import FreeSpaceModel, GridGeometry, build_free_space, rasterize_free_space
from .initial_planner import RoutePlan, _uses_lattice_planner, plan_initial_routes
from .models import PathCommand, Point2D, Scenario, VehicleEvaluation
from .partition import PartitionResult, partition_free_cells
from .planning_artifacts import load_or_build_initial_route_artifact
from .planning_authority import planning_authority
from .randomness import RandomOracle
from .replanner import ReplanDecision, find_affected_blocks, replan_local
from .reverse_adjacency import (
    ReverseAdjacencyArtifactKey,
    ReverseAdjacencyBinding,
    ReverseAdjacencyRegistry,
    ReverseAdjacencyResolution,
    _build_deadline_checker as _build_reverse_adjacency_deadline_checker,
    load_or_build_reverse_adjacency_artifact,
)
from .state_lattice import LazyForwardLattice
from .vehicle import VehicleRuntime


DEFAULT_REVERSE_ADJACENCY_ROOT = Path(
    "results/coverage-first-incremental/reverse-adjacency"
)
FORMAL_COVERAGE_TARGET = 1.0


def _validate_coverage_target_ratio(coverage_target_ratio: float) -> float:
    if isinstance(coverage_target_ratio, bool):
        raise ValueError("coverage_target_ratio must be a finite number in (0, 1]")
    target = float(coverage_target_ratio)
    if not math.isfinite(target) or not 0.0 < target <= 1.0:
        raise ValueError("coverage_target_ratio must be a finite number in (0, 1]")
    return target


def _coverage_target_reached(
    coverage_ratio: float,
    coverage_target_ratio: float = FORMAL_COVERAGE_TARGET,
) -> bool:
    return coverage_ratio >= _validate_coverage_target_ratio(coverage_target_ratio)


@dataclass(frozen=True)
class GroundTruthState:
    coverage: GroundTruthCoverage
    vehicles: Mapping[str, VehicleEvaluation]


@dataclass(frozen=True)
class SimulationEvent:
    sequence: int
    time_s: float
    kind: str
    window_index: Optional[int] = None
    vehicle_id: Optional[str] = None
    success: Optional[bool] = None
    details: Mapping[str, object] = None


@dataclass(frozen=True)
class TrajectoryPoint:
    time_s: float
    vehicle_id: str
    truth_x: float
    truth_y: float
    estimated_x: float
    estimated_y: float
    heading_rad: float
    energy_wh: float
    status: str
    route_revision: int


@dataclass(frozen=True)
class SimulationResult:
    scenario_hash: str
    exogenous_trace_hash: str
    scheduler: str
    seed: int
    termination: str
    duration_s: float
    truth_coverage: GroundTruthCoverage
    belief_coverage: BeliefCoverage
    vehicle_evaluations: Tuple[VehicleEvaluation, ...]
    windows: Tuple[WindowResult, ...]
    replans: Tuple[ReplanDecision, ...]
    events: Tuple[SimulationEvent, ...]
    trajectories: Tuple[TrajectoryPoint, ...]
    coverage_timeline: Tuple[Tuple[float, float], ...]
    age_samples: Tuple[Tuple[float, str, float], ...]
    initial_energy_wh: Mapping[str, float]
    scenario: Scenario
    free_space: FreeSpaceModel
    grid: GridGeometry
    initial_routes: Mapping[str, RoutePlan]
    partition: PartitionResult


@dataclass(frozen=True)
class _InitialSetup:
    free_space: FreeSpaceModel
    grid: GridGeometry
    partition: PartitionResult
    routes: Mapping[str, RoutePlan]
    planning_runtime_s: float = 0.0
    reverse_adjacency_registry: Optional[ReverseAdjacencyRegistry] = None


@dataclass(frozen=True)
class ReverseAdjacencySetupDiagnostic:
    key_digest: str
    artifact_hash: str
    vehicle_ids: Tuple[str, ...]
    build_runtime_s: float
    peak_memory_bytes: int
    byte_size: int
    cache_hit: bool


@dataclass(frozen=True)
class _InitialGeometry:
    free_space: FreeSpaceModel
    grid: GridGeometry
    partition: PartitionResult


def run_simulation(
    scenario: Scenario, scheduler_name: str, seed: int
) -> SimulationResult:
    scheduler = scheduler_from_name(scheduler_name)
    setup = _initial_setup(scenario)
    oracle = RandomOracle(seed)
    truth_coverage = GroundTruthCoverage.empty(
        setup.grid, scenario.environment.confidence_threshold
    )
    for owner_index, vehicle in enumerate(scenario.vehicles):
        truth_coverage.mark_assigned(
            setup.partition.cells_by_vehicle[vehicle.id], owner_index
        )
    coordinator = CoordinatorBelief.from_initial_plan(
        setup.grid,
        setup.routes,
        scenario.vehicles,
        scenario.environment.confidence_threshold,
    )
    runtimes = {
        vehicle.id: VehicleRuntime.from_plan(
            vehicle,
            setup.routes[vehicle.id],
            scenario.communication,
            setup.grid,
            setup.free_space,
            scenario.coverage_planner.local_replan_budget_s,
        )
        for vehicle in scenario.vehicles
    }
    engine = CommunicationEngine(
        scenario.communication,
        scheduler,
        scenario.scheduler_weights,
    )

    raw_events = []
    insertion_sequence = 0

    def record(
        time_s,
        kind,
        window_index=None,
        vehicle_id=None,
        success=None,
        details=None,
    ):
        nonlocal insertion_sequence
        raw_events.append(
            (
                float(time_s),
                insertion_sequence,
                kind,
                window_index,
                vehicle_id,
                success,
                dict(details or {}),
            )
        )
        insertion_sequence += 1

    trajectories = []
    windows = []
    replans = []
    coverage_timeline = []
    age_samples = []
    last_success = {vehicle.id: 0.0 for vehicle in scenario.vehicles}
    applied_events = set()
    handled_triggers = set()
    handled_low_confidence_cells = set()
    command_queue = []
    deferred_blocks = []
    deferred_anomaly_starts = {}
    recovery_targets = {}
    pending_window = None
    dt_s = scenario.environment.dt_s
    max_step = int(math.floor(scenario.environment.max_time_s / dt_s + 1e-9))
    period_steps = max(1, int(round(scenario.communication.period_s / dt_s)))
    termination = "MAX_TIME_REACHED"
    final_time = 0.0

    for step_index in range(max_step):
        now_s = step_index * dt_s
        step_end_s = min(scenario.environment.max_time_s, now_s + dt_s)
        final_time = step_end_s
        for event_index, event in enumerate(scenario.events):
            event_step = int(round(event.start_s / dt_s))
            if event_step != step_index or event_index in applied_events:
                continue
            applied_events.add(event_index)
            if event.kind == "current_pulse":
                record(
                    now_s,
                    "CURRENT_PULSE_STARTED",
                    details={
                        "end_s": event.end_s,
                        "current_x_mps": event.current_mps.x,
                        "current_y_mps": event.current_mps.y,
                    },
                )
                continue
            runtime = runtimes[event.vehicle_id]
            if (
                event.kind == "low_energy"
                and event.energy_target_initial_fraction is not None
            ):
                runtime.apply_low_energy_target(
                    event.energy_target_initial_fraction,
                    current_mps=_current_at(scenario, now_s),
                    physical_current_version=_physical_current_version(
                        scenario, now_s
                    ),
                )
            else:
                runtime.apply_event(event)
            record(
                now_s,
                "FAULT_APPLIED" if event.kind == "mission_fault" else "LOW_ENERGY_APPLIED",
                vehicle_id=event.vehicle_id,
                details={"energy_delta_wh": event.energy_delta_wh},
            )

        if (
            step_index % period_steps == 0
            and now_s + scenario.communication.window_s
            <= scenario.environment.max_time_s + 1e-9
        ):
            if pending_window is not None:
                raise SimulationError(
                    "COMM_WINDOW_INFEASIBLE",
                    "Communication windows overlap",
                )
            window_index = step_index // period_steps
            pending_window = _start_window(
                window_index,
                now_s,
                scenario,
                runtimes,
                last_success,
                coordinator,
                engine,
                oracle,
                command_queue,
                age_samples,
                record,
            )

        current = _current_at(scenario, now_s)
        for vehicle in scenario.vehicles:
            runtime = runtimes[vehicle.id]
            result = runtime.step(
                step_index,
                dt_s,
                current,
                scenario.environment.localization_sigma_m,
                oracle,
                truth_coverage,
                setup.free_space,
            )
            evaluation = runtime.snapshot_for_evaluation()
            trajectories.append(
                TrajectoryPoint(
                    step_end_s,
                    vehicle.id,
                    evaluation.truth_position.x,
                    evaluation.truth_position.y,
                    evaluation.estimated_position.x,
                    evaluation.estimated_position.y,
                    evaluation.heading_rad,
                    evaluation.energy_wh,
                    evaluation.status,
                    evaluation.route_revision,
                )
            )
            if result.status == "HOLDING":
                record(step_end_s, "SAFETY_HOLD", vehicle_id=vehicle.id)

        coverage_ratio = truth_coverage.coverage_ratio()
        coverage_timeline.append((step_end_s, coverage_ratio))

        if (
            pending_window is not None
            and pending_window.end_s <= step_end_s + 1e-9
        ):
            completed_window, command_queue = _finalize_window(
                pending_window,
                command_queue,
                runtimes,
                coordinator,
                scenario,
                setup,
                oracle,
                last_success,
                handled_triggers,
                handled_low_confidence_cells,
                replans,
                deferred_blocks,
                deferred_anomaly_starts,
                recovery_targets,
                record,
            )
            windows.append(completed_window)
            pending_window = None

        _record_completed_recoveries(
            step_end_s,
            recovery_targets,
            truth_coverage,
            record,
        )

        if _coverage_target_reached(coverage_ratio):
            termination = "COVERAGE_TARGET_REACHED"
            break
        evaluations = tuple(
            runtime.snapshot_for_evaluation() for runtime in runtimes.values()
        )
        if (
            step_index > 0
            and all(
                evaluation.status in {"RETURNING", "FAULTED"}
                for evaluation in evaluations
            )
            and not command_queue
        ):
            termination = "NO_ACTIVE_OR_RECOVERABLE_TASKS"
            break

    ordered_raw = sorted(raw_events, key=lambda item: (item[0], item[1]))
    events = tuple(
        SimulationEvent(
            sequence=index,
            time_s=item[0],
            kind=item[2],
            window_index=item[3],
            vehicle_id=item[4],
            success=item[5],
            details=item[6],
        )
        for index, item in enumerate(ordered_raw)
    )
    return SimulationResult(
        scenario_hash=scenario_hash(scenario),
        exogenous_trace_hash=exogenous_trace_hash(scenario, seed),
        scheduler=scheduler_name,
        seed=int(seed),
        termination=termination,
        duration_s=final_time,
        truth_coverage=truth_coverage,
        belief_coverage=coordinator.coverage,
        vehicle_evaluations=tuple(
            runtimes[vehicle.id].snapshot_for_evaluation()
            for vehicle in scenario.vehicles
        ),
        windows=tuple(windows),
        replans=tuple(replans),
        events=events,
        trajectories=tuple(trajectories),
        coverage_timeline=tuple(coverage_timeline),
        age_samples=tuple(age_samples),
        initial_energy_wh={
            vehicle.id: vehicle.initial_energy_wh for vehicle in scenario.vehicles
        },
        scenario=scenario,
        free_space=setup.free_space,
        grid=setup.grid,
        initial_routes=setup.routes,
        partition=setup.partition,
    )


def resolve_reverse_adjacency_root(value) -> Path:
    return Path(value or DEFAULT_REVERSE_ADJACENCY_ROOT).resolve()


def _initial_setup(
    scenario: Scenario, adjacency_artifact_root=None
) -> _InitialSetup:
    planning_scenario = replace(
        scenario,
        environment=replace(scenario.environment, max_time_s=1.0),
        events=(),
    )
    resolved_root = resolve_reverse_adjacency_root(adjacency_artifact_root)
    prepare_adjacency = _uses_lattice_planner(planning_scenario) and bool(
        getattr(
            planning_scenario.coverage_planner,
            "require_precomputed_adjacency",
            True,
        )
    )
    return _initial_setup_cached(
        planning_scenario,
        str(resolved_root),
        prepare_adjacency,
    )


def prepare_initial_geometry(scenario: Scenario) -> _InitialGeometry:
    """Build deterministic geometry and ownership preparation without caching."""
    planning_scenario = replace(
        scenario,
        environment=replace(scenario.environment, max_time_s=1.0),
        events=(),
    )
    free_space = build_free_space(planning_scenario)
    grid = rasterize_free_space(
        free_space, planning_scenario.environment.grid_resolution_m
    )
    return _InitialGeometry(
        free_space,
        grid,
        partition_free_cells(grid, planning_scenario.vehicles),
    )


def prepare_initial_setup(
    scenario: Scenario,
    prepared_geometry: _InitialGeometry = None,
    adjacency_artifact_root=None,
) -> _InitialSetup:
    """Build deterministic initial geometry and routes for one owned invocation."""
    planning_scenario = replace(
        scenario,
        environment=replace(scenario.environment, max_time_s=1.0),
        events=(),
    )
    geometry = prepared_geometry or prepare_initial_geometry(scenario)
    resolved_root = resolve_reverse_adjacency_root(adjacency_artifact_root)
    return _prepare_routes_with_artifact(
        planning_scenario,
        geometry,
        adjacency_artifact_root=resolved_root,
        prepare_reverse_adjacency=_uses_lattice_planner(planning_scenario),
    )


@lru_cache(maxsize=32)
def _initial_setup_cached(
    scenario: Scenario,
    adjacency_artifact_root: str,
    prepare_reverse_adjacency: bool,
) -> _InitialSetup:
    return _build_initial_setup(
        scenario,
        adjacency_artifact_root=Path(adjacency_artifact_root),
        prepare_reverse_adjacency=prepare_reverse_adjacency,
    )


def _build_initial_setup(
    scenario: Scenario,
    *,
    adjacency_artifact_root=None,
    prepare_reverse_adjacency=False,
) -> _InitialSetup:
    free_space = build_free_space(scenario)
    grid = rasterize_free_space(
        free_space, scenario.environment.grid_resolution_m
    )
    partition = partition_free_cells(grid, scenario.vehicles)
    return _prepare_routes_with_artifact(
        scenario,
        _InitialGeometry(free_space, grid, partition),
        adjacency_artifact_root=adjacency_artifact_root,
        prepare_reverse_adjacency=prepare_reverse_adjacency,
    )


def _prepare_routes_with_artifact(
    scenario: Scenario,
    geometry: _InitialGeometry,
    *,
    adjacency_artifact_root=None,
    prepare_reverse_adjacency=False,
) -> _InitialSetup:
    reverse_deadline = None
    reverse_deadline_check = None
    if prepare_reverse_adjacency:
        reverse_deadline = (
            time.monotonic() + scenario.coverage_planner.initial_plan_budget_s
        )
        reverse_deadline_check = _build_reverse_adjacency_deadline_checker(
            reverse_deadline
        )

    def build(current_scenario, current_geometry):
        started = time.monotonic()
        routes = plan_initial_routes(
            current_scenario,
            current_geometry.free_space,
            current_geometry.grid,
            current_geometry.partition,
        )
        return routes, current_geometry.partition, max(0.0, time.monotonic() - started)

    if _uses_lattice_planner(scenario):
        artifact = load_or_build_initial_route_artifact(
            Path(".initial_route_artifacts"), scenario, geometry, build
        )
        reverse_registry = (
            prepare_reverse_adjacency_registry(
                scenario,
                geometry,
                adjacency_artifact_root,
                deadline_monotonic_s=reverse_deadline,
                _deadline_check=reverse_deadline_check,
            )
            if prepare_reverse_adjacency
            and bool(
                getattr(
                    scenario.coverage_planner,
                    "require_precomputed_adjacency",
                    True,
                )
            )
            else None
        )
        return _InitialSetup(
            geometry.free_space,
            geometry.grid,
            artifact.partition,
            artifact.routes,
            artifact.planning_runtime_s,
            reverse_registry,
        )
    routes, partition, runtime = build(scenario, geometry)
    reverse_registry = (
        prepare_reverse_adjacency_registry(
            scenario,
            geometry,
            adjacency_artifact_root,
            deadline_monotonic_s=reverse_deadline,
            _deadline_check=reverse_deadline_check,
        )
        if prepare_reverse_adjacency
        else None
    )
    return _InitialSetup(
        geometry.free_space,
        geometry.grid,
        partition,
        routes,
        runtime,
        reverse_registry,
    )


def prepare_reverse_adjacency_registry(
    scenario: Scenario,
    geometry: _InitialGeometry,
    artifact_root=None,
    *,
    deadline_monotonic_s=None,
    _deadline_check=None,
) -> ReverseAdjacencyRegistry:
    """Build or load every exact motion authority before online execution."""
    deadline = (
        time.monotonic() + scenario.coverage_planner.initial_plan_budget_s
        if deadline_monotonic_s is None
        else deadline_monotonic_s
    )
    default_deadline_check = _build_reverse_adjacency_deadline_checker(deadline)
    check_deadline = (
        default_deadline_check if _deadline_check is None else _deadline_check
    )
    check_deadline()
    root = resolve_reverse_adjacency_root(artifact_root)
    grouped = {}
    for vehicle in sorted(scenario.vehicles, key=lambda item: item.id):
        check_deadline()
        key = ReverseAdjacencyArtifactKey.from_inputs(
            scenario,
            geometry.grid,
            vehicle,
            heading_bins=scenario.coverage_planner.heading_bins,
            sample_step_m=0.5,
        )
        grouped.setdefault(key, []).append(vehicle)

    bindings = []
    diagnostics = []
    for key in sorted(grouped, key=lambda item: item.digest()):
        check_deadline()
        vehicles = grouped[key]
        representative = vehicles[0]
        lattice = LazyForwardLattice(
            planning_authority(
                scenario,
                geometry.grid,
                representative,
                0,
                0,
            ),
            representative,
            geometry.free_space,
            geometry.grid,
            heading_bins=scenario.coverage_planner.heading_bins,
            sample_step_m=0.5,
        )
        resolution = load_or_build_reverse_adjacency_artifact(
            root,
            key,
            lattice,
            deadline_monotonic_s=deadline,
            return_resolution=True,
            _deadline_check=check_deadline,
        )
        check_deadline()
        artifact = resolution.artifact
        bindings.append(
            ReverseAdjacencyBinding(
                artifact,
                geometry.free_space,
                geometry.grid,
                representative,
            )
        )
        byte_size = 0
        for path in artifact.path.rglob("*"):
            check_deadline()
            if path.is_file():
                check_deadline()
                byte_size += path.stat().st_size
                check_deadline()
        diagnostics.append(
            ReverseAdjacencySetupDiagnostic(
                key.digest(),
                artifact.manifest_hash,
                tuple(vehicle.id for vehicle in vehicles),
                artifact.build_runtime_s,
                artifact.peak_memory_bytes,
                byte_size,
                resolution.cache_hit,
            )
        )
        check_deadline()

    registry = None
    try:
        registry = ReverseAdjacencyRegistry(
            tuple(bindings), _deadline_check=check_deadline
        )
        registry.setup_diagnostics = tuple(diagnostics)
        check_deadline()
        return registry
    except Exception:
        if registry is not None:
            registry.close()
        raise


def _start_window(
    window_index,
    now_s,
    scenario,
    runtimes,
    last_success,
    coordinator,
    engine,
    oracle,
    command_queue,
    age_samples,
    record,
):
    requests = []
    for vehicle in scenario.vehicles:
        runtime = runtimes[vehicle.id]
        request = runtime.prepare_slot_request(now_s, last_success[vehicle.id])
        position = request.estimated_position
        distance = math.sqrt(
            (position.x - scenario.environment.coordinator.x) ** 2
            + (position.y - scenario.environment.coordinator.y) ** 2
            + scenario.environment.operating_depth_m**2
        )
        requests.append(replace(request, distance_m=distance))
        age_samples.append(
            (now_s, vehicle.id, coordinator.age_s(vehicle.id, now_s))
        )
    window = engine.run_uplink(
        window_index,
        now_s,
        tuple(requests),
        {
            vehicle.id: (
                lambda runtime=runtimes[vehicle.id], timestamp=now_s: runtime.build_state_packet(timestamp)
            )
            for vehicle in scenario.vehicles
        },
        {vehicle.id: last_success[vehicle.id] for vehicle in scenario.vehicles},
        oracle,
        reserved_downlink_s=_command_reservation_s(
            command_queue, runtimes, scenario
        ),
    )
    for outcome in window.request_outcomes:
        record(
            _interval_end(window, "request", outcome.vehicle_id),
            "SLOT_REQUEST_RECEIVED" if outcome.success else "SLOT_REQUEST_LOST",
            window_index,
            outcome.vehicle_id,
            outcome.success,
        )
    return window


def _finalize_window(
    window,
    command_queue,
    runtimes,
    coordinator,
    scenario,
    setup,
    oracle,
    last_success,
    handled_triggers,
    handled_low_confidence_cells,
    replans,
    deferred_blocks,
    deferred_anomaly_starts,
    recovery_targets,
    record,
):
    for outcome in window.request_outcomes:
        runtimes[outcome.vehicle_id].consume_transmit_energy(
            outcome.duration_s
        )
    for outcome in window.packet_outcomes:
        if outcome.reason != "GRANT_LOST":
            runtimes[outcome.vehicle_id].consume_transmit_energy(
                outcome.duration_s
            )
    for packet in window.received_packets:
        received_at = _interval_end(window, "data", packet.vehicle_id)
        last_success[packet.vehicle_id] = received_at
        triggers = coordinator.receive(packet, received_at)
        record(
            received_at,
            "STATE_PACKET_RECEIVED",
            window.window_index,
            packet.vehicle_id,
            True,
            {
                "health": packet.health,
                "sequence": packet.sequence,
                "route_revision": packet.route_revision,
                "packet_timestamp_s": packet.timestamp_s,
            },
        )
        for trigger in triggers:
            if trigger.kind == "LOW_CONFIDENCE" and (
                command_queue
                or any(
                    evaluation.route_revision > 0
                    and evaluation.status == "ACTIVE"
                    for evaluation in (
                        runtime.snapshot_for_evaluation()
                        for runtime in runtimes.values()
                    )
                )
            ):
                continue
            if (
                trigger.kind == "LOW_CONFIDENCE"
                and packet.health == "COMPLETED"
                and not all(
                    runtime.snapshot_for_evaluation().status
                    in {"COMPLETED", "RETURNING", "FAULTED"}
                    for runtime in runtimes.values()
                )
            ):
                continue
            if trigger.kind == "LOW_CONFIDENCE":
                new_cells = tuple(
                    sorted(
                        set(trigger.cells) - handled_low_confidence_cells
                    )
                )
                if not new_cells:
                    continue
                handled_low_confidence_cells.update(new_cells)
                trigger = replace(trigger, cells=new_cells)
            trigger_key = (trigger.kind, trigger.vehicle_id)
            if trigger_key in handled_triggers and trigger.kind in {
                "VEHICLE_FAULT",
                "ENERGY_INFEASIBLE",
            }:
                continue
            handled_triggers.add(trigger_key)
            buffer_m = setup.routes[trigger.vehicle_id].lane_spacing_m / 0.8
            blocks = find_affected_blocks(
                coordinator.view(received_at),
                trigger,
                setup.grid,
                buffer_m,
            )
            if not blocks:
                continue
            anomaly_start_s = _anomaly_start_s(
                scenario,
                trigger.kind,
                trigger.vehicle_id,
                received_at,
            )
            if _defer_blocks_if_command_pending(
                command_queue,
                blocks,
                deferred_blocks,
                deferred_anomaly_starts,
                anomaly_start_s,
            ):
                record(
                    received_at,
                    "REPLAN_DEFERRED",
                    window.window_index,
                    trigger.vehicle_id,
                    None,
                    {
                        "trigger": trigger.kind,
                        "blocks": len(blocks),
                    },
                )
                continue
            decision = replan_local(
                coordinator.view(received_at),
                blocks,
                scenario,
                setup.free_space,
                setup.grid,
            )
            replans.append(decision)
            for command in decision.commands:
                if any(
                    pending.vehicle_id == command.vehicle_id
                    and pending.route_revision == command.route_revision
                    for pending, _ in command_queue
                ):
                    continue
                command_queue.append((command, window.window_index))
            recovery_details = _register_recovery_target(
                recovery_targets,
                window.window_index,
                len(replans) - 1,
                scenario,
                trigger.kind,
                trigger.vehicle_id,
                received_at,
                blocks,
                anomaly_start_s,
            )
            record(
                received_at,
                "REPLAN_CREATED",
                window.window_index,
                trigger.vehicle_id,
                bool(decision.commands),
                {
                    "trigger": trigger.kind,
                    "blocks": len(blocks),
                    "unresolved": len(decision.unresolved_blocks),
                    "changed_vehicle_ids": list(decision.changed_vehicle_ids),
                    **recovery_details,
                },
            )
    completed_window, next_queue = _attempt_commands(
        window,
        command_queue,
        runtimes,
        coordinator,
        scenario,
        oracle,
        record,
    )
    if not next_queue and deferred_blocks:
        blocks = tuple(deferred_blocks)
        deferred_blocks.clear()
        anomaly_start_s = min(
            deferred_anomaly_starts.pop(block, window.end_s)
            for block in blocks
        )
        decision = replan_local(
            coordinator.view(window.end_s),
            blocks,
            scenario,
            setup.free_space,
            setup.grid,
        )
        replans.append(decision)
        next_queue.extend(
            (command, window.window_index) for command in decision.commands
        )
        recovery_details = _register_recovery_target(
            recovery_targets,
            window.window_index,
            len(replans) - 1,
            scenario,
            "DEFERRED_BATCH",
            None,
            window.end_s,
            blocks,
            anomaly_start_s,
        )
        record(
            window.end_s,
            "REPLAN_CREATED",
            window.window_index,
            None,
            bool(decision.commands),
            {
                "trigger": "DEFERRED_BATCH",
                "blocks": len(blocks),
                "unresolved": len(decision.unresolved_blocks),
                "changed_vehicle_ids": list(decision.changed_vehicle_ids),
                **recovery_details,
            },
        )
    return completed_window, next_queue


def _defer_blocks_if_command_pending(
    command_queue,
    blocks,
    deferred_blocks,
    deferred_anomaly_starts=None,
    anomaly_start_s=None,
) -> bool:
    if not command_queue:
        return False
    for block in blocks:
        if block not in deferred_blocks:
            deferred_blocks.append(block)
        if deferred_anomaly_starts is not None and anomaly_start_s is not None:
            deferred_anomaly_starts[block] = min(
                float(anomaly_start_s),
                deferred_anomaly_starts.get(block, float(anomaly_start_s)),
            )
    return True


def _register_recovery_target(
    recovery_targets,
    window_index,
    replan_index,
    scenario,
    trigger_kind,
    vehicle_id,
    detected_at_s,
    blocks,
    anomaly_start_s=None,
):
    cells = tuple(
        sorted({cell for block in blocks for cell in block.cells})
    )
    recovery_id = f"window-{window_index}-replan-{replan_index}"
    if anomaly_start_s is None:
        anomaly_start_s = _anomaly_start_s(
            scenario,
            trigger_kind,
            vehicle_id,
            detected_at_s,
        )
    recovery_targets[recovery_id] = (anomaly_start_s, cells)
    return {
        "recovery_id": recovery_id,
        "anomaly_start_s": anomaly_start_s,
        "affected_cells": [list(cell) for cell in cells],
    }


def _anomaly_start_s(
    scenario,
    trigger_kind,
    vehicle_id,
    detected_at_s,
):
    event_kind = {
        "VEHICLE_FAULT": "mission_fault",
        "ENERGY_INFEASIBLE": "low_energy",
    }.get(trigger_kind)
    if event_kind is None:
        return float(detected_at_s)
    candidates = [
        event.start_s
        for event in scenario.events
        if event.start_s <= detected_at_s + 1e-9
        and event.kind == event_kind
        and (event.vehicle_id is None or event.vehicle_id == vehicle_id)
    ]
    return float(max(candidates) if candidates else detected_at_s)


def _record_completed_recoveries(
    now_s,
    recovery_targets,
    truth_coverage,
    record,
):
    completed = []
    for recovery_id, (anomaly_start_s, cells) in recovery_targets.items():
        if cells and all(
            truth_coverage.confidence[cell]
            >= truth_coverage.confidence_threshold
            for cell in cells
        ):
            record(
                now_s,
                "COVERAGE_RECOVERED",
                details={
                    "recovery_id": recovery_id,
                    "anomaly_start_s": anomaly_start_s,
                    "affected_cells": [list(cell) for cell in cells],
                },
            )
            completed.append(recovery_id)
    for recovery_id in completed:
        del recovery_targets[recovery_id]


def _physical_current_version(scenario: Scenario, now_s: float) -> int:
    version = 0
    for event in scenario.events:
        if event.kind != "current_pulse":
            continue
        version += int(event.start_s <= now_s)
        version += int(event.end_s is not None and event.end_s <= now_s)
    return version


def _current_at(scenario: Scenario, now_s: float) -> Point2D:
    x = scenario.environment.base_current_mps.x
    y = scenario.environment.base_current_mps.y
    for event in scenario.events:
        if (
            event.kind == "current_pulse"
            and event.end_s is not None
            and event.start_s <= now_s < event.end_s
        ):
            x += event.current_mps.x
            y += event.current_mps.y
    return Point2D(x, y)


def _interval_end(
    window: WindowResult, stage: str, vehicle_id: str
) -> float:
    for interval in window.intervals:
        if interval.stage == stage and interval.vehicle_id == vehicle_id:
            return interval.end_s
    return window.start_s


def _attempt_commands(
    window: WindowResult,
    queue,
    runtimes,
    coordinator,
    scenario,
    oracle,
    record,
):
    intervals = [interval for interval in window.intervals if interval.stage != "unused"]
    cursor = window.end_s - window.remaining_s
    remaining = window.remaining_s
    next_queue = []
    for command, created_window in sorted(
        queue, key=lambda item: (item[1], item[0].vehicle_id, item[0].route_revision)
    ):
        runtime = runtimes[command.vehicle_id]
        evaluation = runtime.snapshot_for_evaluation()
        position = evaluation.estimated_position
        distance = math.sqrt(
            (position.x - scenario.environment.coordinator.x) ** 2
            + (position.y - scenario.environment.coordinator.y) ** 2
            + scenario.environment.operating_depth_m**2
        )
        duration = slot_duration_s(
            scenario.communication.command_bytes,
            scenario.communication.rate_bps,
            distance,
            scenario.communication.sound_speed_mps,
            scenario.communication.guard_s,
        )
        if duration > remaining + 1e-9:
            next_queue.append((command, created_window))
            record(
                window.end_s,
                "PATH_COMMAND_ATTEMPTED",
                window.window_index,
                command.vehicle_id,
                False,
                {"reason": "WINDOW_FULL", "route_revision": command.route_revision},
            )
            continue
        end = cursor + duration
        probability = math.exp(
            -scenario.communication.attenuation_per_m * distance
        )
        success = (
            oracle.uniform(
                "command_link",
                window.window_index,
                command.vehicle_id,
                command.route_revision,
            )
            < probability
        )
        applied = success and runtime.apply_path_command(command)
        if applied:
            coordinator.apply_commands((command,))
        elif not success:
            next_queue.append((command, created_window))
        if applied:
            reason = ""
        elif not success:
            reason = "LINK_LOST"
        elif evaluation.status in {"RETURNING", "FAULTED"}:
            reason = "VEHICLE_UNAVAILABLE"
        else:
            reason = "REVISION_REJECTED"
        intervals.append(
            StageInterval(
                "command", cursor, end, command.vehicle_id, bool(applied)
            )
        )
        record(
            end,
            "PATH_COMMAND_ATTEMPTED",
            window.window_index,
            command.vehicle_id,
            bool(applied),
            {
                "reason": reason,
                "route_revision": command.route_revision,
            },
        )
        cursor = end
        remaining -= duration
    if remaining > 1e-12:
        intervals.append(StageInterval("unused", cursor, window.end_s))
    return replace(window, intervals=tuple(intervals), remaining_s=max(0.0, remaining)), next_queue


def _command_reservation_s(queue, runtimes, scenario) -> float:
    if not queue:
        return 0.0
    durations = []
    for command, _ in queue:
        position = runtimes[command.vehicle_id].snapshot_for_evaluation().estimated_position
        distance = math.sqrt(
            (position.x - scenario.environment.coordinator.x) ** 2
            + (position.y - scenario.environment.coordinator.y) ** 2
            + scenario.environment.operating_depth_m**2
        )
        durations.append(
            slot_duration_s(
                scenario.communication.command_bytes,
                scenario.communication.rate_bps,
                distance,
                scenario.communication.sound_speed_mps,
                scenario.communication.guard_s,
            )
        )
    return min(max(durations), scenario.communication.window_s * 0.45)


def exogenous_trace_hash(scenario: Scenario, seed: int) -> str:
    payload = {
        "seed": int(seed),
        "events": [asdict(event) for event in scenario.events],
        "base_current_mps": asdict(scenario.environment.base_current_mps),
        "localization_sigma_m": scenario.environment.localization_sigma_m,
        "communication": asdict(scenario.communication),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]
