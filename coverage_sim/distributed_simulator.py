"""Five-AUV distributed coverage simulation with causal packet delivery."""

import math
import time
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Mapping, Optional, Tuple

from shapely.geometry import LineString, Point
from shapely.ops import nearest_points

from .config import scenario_hash
from .coverage_summary import coverage_summary_deltas
from .task_geometry import encode_task_cells, decode_task_cells, pack_task_deltas, partition_task_tiles, partition_task_strips
from .communication import encode_compact_probe, estimate_safe_endurance
from .communication_conditions import (
    CommunicationCondition,
    communication_condition as resolve_communication_condition,
    condition_decisions,
    local_ack_authorization,
)
from .coverage_map import GroundTruthCoverage
from .distributed_models import (
    CoverageDelta,
    CompactProbePayload,
    LongAction,
    LongPage,
    LongPhaseResult,
    LongProposal,
    LongReservation,
    LongRequest,
    OperationState,
    ProbeAckResult,
    ProbeAction,
    ProbePacket,
    ReservationResult,
    SafeEnduranceEstimate,
    SafeEnduranceLevel,
    StateDelta,
    TaskDelta,
    TaskKey,
)
from .distributed_protocol import (
    deliver_long_pages,
    reserve_long_slots,
    run_probe_ack,
)
from .distributed_replanner import (
    _execution_energy_allowance_wh,
    build_bid_plan,
    route_after_command,
)
from .ara_star import AraStarRegistry
from .dstar_lite import DStarLiteRegistry, online_connector_accounting
from .errors import SimulationError
from .initial_planner import _safe_connector, _uses_lattice_planner
from .local_belief import LocalBelief, LocalObservation
from .models import PathCommand, Point2D, Scenario, VehicleEvaluation
from .planning_cost import evaluate_path_cost
from .randomness import RandomOracle
from .rule_policy import (
    AckView,
    CommunicationObservation,
    LongDecision,
    ProbeDecision,
    RuleCommunicationPolicy,
)
from .simulator import (
    FORMAL_COVERAGE_TARGET,
    SimulationEvent,
    TrajectoryPoint,
    _coverage_target_reached,
    _current_at,
    _initial_setup,
    _validate_coverage_target_ratio,
    exogenous_trace_hash,
    resolve_reverse_adjacency_root,
)
from .vehicle import VehicleRuntime
from .task_leases import LeaseProgress, TaskLease, choose_lease, expire_leases
from .terminal_closure import TerminalDispatchGate, plan_terminal_closure


_SETUP_CACHE = {}
_MAX_PARTIAL_ATTEMPTS_PER_BIDDER = 3
_HYBRID_RETRY_COOLDOWN_FRAMES = 3
_TAIL_CLOSURE_COVERAGE_GATE = 0.995
_MIN_ATTEMPT_BUDGET_FRACTION = 0.3
_SEARCH_DEADLINE_GUARD_S = 1.0
_CLOSURE_REPLAN_BUDGET_S = 4.0
_CLOSURE_FAST_BUDGET_FAILURE_CODE = (
    "LOCAL_REPLAN_FAST_BUDGET_EXHAUSTED"
)
_TASK_RECEIPT_QUORUM = 4
_CLOSURE_ENTRY_COVERAGE_GATE = 0.70
_CLOSURE_ENTRY_TIME_FRACTION = 0.55
_CLOSURE_STABLE_FRAMES = 12
_CLOSURE_SYNC_MIN_FRAMES = 12
_CLOSURE_SYNC_FRAMES = 60
_CLOSURE_SYNC_STABLE_FRAMES = 3
_CLOSURE_NEIGHBOR_FRESHNESS_S = 60.0
_CLOSURE_RENDEZVOUS_RANGE_FRACTION = 0.80
_CLOSURE_RENDEZVOUS_CANDIDATE_LIMIT = 8
_CLOSURE_WAVE_TASK_LIMIT = 4
_TAKEOVER_TASK_CELL_LIMIT = 128
_CLOSURE_TASK_RECEIVER_QUORUM = 2
_CLOSURE_WAVE_SETTLE_FRAMES = 3
_CLOSURE_WAVE_TIMEOUT_FRAMES = 30
_CLOSURE_ACTIVE_GRACE_FRAMES = 90
_CLOSURE_NO_PROGRESS_FRAMES = 30
_TAKEOVER_OBJECTIVE_WEIGHTS = {
    "finish_time": 0.45,
    "energy": 0.30,
    "distance": 0.15,
    "workload": 0.10,
}


def _online_replanner_registry(scenario):
    if not _uses_lattice_planner(scenario):
        return None
    if scenario.coverage_planner.method == "coverage-closure-ara-replan":
        return AraStarRegistry()
    return DStarLiteRegistry()


def _connector_accounting_details(registry, before):
    after = online_connector_accounting(registry)
    fields = {
        "invocation_count": "online_connector_invocation_count",
        "success_count": "online_connector_success_count",
        "failure_count": "online_connector_failure_count",
        "deadline_exhaustion_count": (
            "online_connector_deadline_exhaustion_count"
        ),
        "new_expansion_count": "online_connector_new_expansion_count",
        "reused_expansion_count": "online_connector_reused_expansion_count",
    }
    return {
        output_name: max(
            0,
            int(getattr(after, field_name)) - int(getattr(before, field_name)),
        )
        for field_name, output_name in fields.items()
    }
_EVENT_REPLAN_RETRY_FRAMES = 4
_EVENT_REPLAN_MAX_RETRY_FRAMES = 20
_STRUCTURAL_GEOMETRY_FAILURE_CODES = frozenset({
    "REPLAN_INFEASIBLE",
    "POSE_CONNECTOR_INFEASIBLE",
    "LOCAL_REPLAN_NO_FEASIBLE_CANDIDATE",
    "TURN_RADIUS_INFEASIBLE",
    "MOTION_GEOMETRY_INFEASIBLE",
})


def _coverage_stagnated(
    now_s,
    last_progress_s,
    coverage_ratio,
    coverage_target_ratio,
    timeout_s,
    minimum_coverage_ratio,
    *,
    active_closure_lease=False,
):
    if timeout_s is None or active_closure_lease:
        return False
    return (
        coverage_ratio >= minimum_coverage_ratio
        and not _coverage_target_reached(
            coverage_ratio, coverage_target_ratio
        )
        and now_s - last_progress_s >= timeout_s - 1e-9
    )


@dataclass
class _ClosurePhaseState:
    active: bool = False
    leader_id: Optional[str] = None
    candidate_leader_id: Optional[str] = None
    last_covered_count: int = -1
    stable_frame_count: int = 0
    sync_minimum_frame: int = -1
    sync_until_frame: int = -1
    sync_last_covered_count: int = -1
    sync_stable_frame_count: int = 0
    sync_completed: bool = False
    wave_index: int = 0
    wave_created_frame: int = -1
    wave_last_covered_count: int = -1
    wave_last_progress_frame: int = -1
    next_wave_frame: int = 0
    active_task_keys: Tuple[TaskKey, ...] = ()
    terminal_hold_task_keys: set = field(default_factory=set)
    quarantined_task_keys: set = field(default_factory=set)
    disseminated_task_keys: set = field(default_factory=set)
    considered_task_keys: set = field(default_factory=set)
    energy_infeasible_task_keys: set = field(default_factory=set)
    task_keys_by_cells: dict = field(default_factory=dict)
    task_receiver_ids: dict = field(default_factory=dict)
    deferred_cells: set = field(default_factory=set)
    sync_return_attempted_routes: set = field(default_factory=set)
    sync_return_vehicle_ids: set = field(default_factory=set)
    terminal_gate: TerminalDispatchGate = field(default_factory=TerminalDispatchGate)
    terminal_assignee_ids: Tuple[str, ...] = ()


@dataclass(frozen=True)
class _DirectRendezvousPlan:
    command: PathCommand
    incremental_cost: float
    modified_path_length_m: float


@dataclass(frozen=True)
class _ReplanTriggerSnapshot:
    task_signatures: tuple
    lease_signatures: tuple
    vehicle_signatures: tuple
    blocked_task_keys: tuple
    closure_signature: tuple


_REPLAN_TRIGGER_SNAPSHOT_KEY = ("event_replan_trigger_snapshot",)
_REPLAN_RETRY_UNTIL_KEY = ("event_replan_retry_until_frame",)
_REPLAN_OUTCOME_FRAME_KEY = ("event_replan_outcome_frame",)


def _replan_trigger_reasons(previous, current):
    if previous is None:
        return ("TASK_RECEIVED",) if current.task_signatures else ()

    reasons = []
    if previous.task_signatures != current.task_signatures:
        reasons.append("TASK_RECEIVED")
    if previous.lease_signatures != current.lease_signatures:
        reasons.append("LEASE_STATE_CHANGED")

    previous_vehicles = {
        signature[0]: signature[1:]
        for signature in previous.vehicle_signatures
    }
    for vehicle_id, status, route_revision, own_region_finished in (
        current.vehicle_signatures
    ):
        old = previous_vehicles.get(vehicle_id)
        if old is None:
            continue
        old_status, old_route_revision, old_own_region_finished = old
        if status == "FAULTED" and old_status != "FAULTED":
            reasons.append("FAULT_DETECTED")
        if status == "RETURNING" and old_status != "RETURNING":
            reasons.append("ENERGY_WITHDRAWAL")
        if (
            own_region_finished
            and not old_own_region_finished
            or status == "COMPLETED" and old_status != "COMPLETED"
        ):
            reasons.append("BIDDER_AVAILABLE")
        if route_revision != old_route_revision:
            reasons.append("ROUTE_STATE_CHANGED")

    if previous.blocked_task_keys != current.blocked_task_keys:
        reasons.append("TASK_DELIVERY_STATE_CHANGED")
    if previous.closure_signature != current.closure_signature:
        reasons.append("CLOSURE_WAVE_PUBLISHED")
    if not reasons and previous != current:
        reasons.append("TASK_STATE_CHANGED")
    return tuple(dict.fromkeys(reasons))


def _schedule_event_replan(cache, snapshot, frame_index):
    """Open a short auction window only when distributed task state changes."""
    previous = cache.get(_REPLAN_TRIGGER_SNAPSHOT_KEY)
    if not snapshot.task_signatures:
        cache[_REPLAN_TRIGGER_SNAPSHOT_KEY] = snapshot
        cache[_REPLAN_RETRY_UNTIL_KEY] = -1
        cache.pop(_REPLAN_OUTCOME_FRAME_KEY, None)
        return False, ()

    reasons = _replan_trigger_reasons(previous, snapshot)
    if previous != snapshot:
        retry_frames = _event_replan_retry_frames(snapshot)
        cache[_REPLAN_TRIGGER_SNAPSHOT_KEY] = snapshot
        cache.pop(_REPLAN_OUTCOME_FRAME_KEY, None)
        cache[_REPLAN_RETRY_UNTIL_KEY] = (
            int(frame_index) + retry_frames
        )
        return True, reasons or ("TASK_STATE_CHANGED",)

    outcome_frame = cache.get(_REPLAN_OUTCOME_FRAME_KEY)
    if outcome_frame is not None and int(frame_index) >= int(outcome_frame):
        cache.pop(_REPLAN_OUTCOME_FRAME_KEY, None)
        return True, ("PLANNING_OUTCOME_CHANGED",)

    retry_until = int(cache.get(_REPLAN_RETRY_UNTIL_KEY, -1))
    if int(frame_index) <= retry_until:
        return True, ("BOUNDED_AUCTION_RETRY",)
    return False, ()


def _request_event_replan_after_outcome(cache, frame_index):
    """Schedule one follow-up after a concrete planning outcome changes."""
    requested_frame = int(frame_index) + 1
    existing_frame = cache.get(_REPLAN_OUTCOME_FRAME_KEY)
    if existing_frame is None or int(existing_frame) > requested_frame:
        cache[_REPLAN_OUTCOME_FRAME_KEY] = requested_frame


def _event_replan_retry_frames(snapshot):
    if snapshot.closure_signature and snapshot.closure_signature[0]:
        return 0
    task_keys = {signature[1] for signature in snapshot.task_signatures}
    candidate_count = max(1, len(snapshot.vehicle_signatures))
    return min(
        _EVENT_REPLAN_MAX_RETRY_FRAMES,
        max(
            _EVENT_REPLAN_RETRY_FRAMES,
            len(task_keys) * candidate_count,
        ),
    )


def _capture_replan_trigger_snapshot(
    views,
    leases,
    runtimes,
    evaluations,
    blocked_task_keys,
    closure_task_keys,
):
    task_signatures = []
    for receiver_id, view in views.items():
        for key, task in view.tasks.items():
            task_signatures.append((
                receiver_id,
                key,
                getattr(task, "cell_bitmap_hex", ""),
                getattr(task, "source_health", ""),
            ))
    task_signatures.sort(key=lambda item: (
        item[0],
        item[1].source_vehicle_id,
        item[1].source_route_revision,
        item[1].block_sequence,
        item[2],
        item[3],
    ))
    lease_signatures = tuple(sorted(
        [
            (
            key,
            lease.status,
            lease.winner_id,
            lease.revision,
            )
            for key, lease in leases.items()
        ],
        key=lambda item: (
            item[0].source_vehicle_id,
            item[0].source_route_revision,
            item[0].block_sequence,
        ),
    ))
    vehicle_signatures = tuple(sorted(
        (
            vehicle_id,
            getattr(evaluations[vehicle_id], "status", ""),
            int(getattr(evaluations[vehicle_id], "route_revision", 0)),
            bool(getattr(runtimes[vehicle_id], "initial_route_finished", False)),
        )
        for vehicle_id in runtimes
    ))
    task_key_sort = lambda key: (
        key.source_vehicle_id,
        key.source_route_revision,
        key.block_sequence,
    )
    return _ReplanTriggerSnapshot(
        task_signatures=tuple(task_signatures),
        lease_signatures=lease_signatures,
        vehicle_signatures=vehicle_signatures,
        blocked_task_keys=tuple(sorted(blocked_task_keys, key=task_key_sort)),
        closure_signature=(
            bool(closure_task_keys),
            tuple(sorted(closure_task_keys, key=task_key_sort)),
        ),
    )


def _operation_state(status):
    if status == "RETURNING":
        return OperationState.RETURNING
    if status == "REPLANNING":
        return OperationState.REPLANNING
    if status in ("ACTIVE", "COMPLETED", "RECOVERED"):
        return OperationState.COVERAGE
    return OperationState.FAULTED_OR_RESTRICTED


def _full_protocol_frame_airtime_s(spec):
    return (
        spec.probe_bytes + spec.ack_bytes + spec.long_page_bytes
    ) * 8.0 / spec.rate_bps


def _energy_safe_probe_decision(runtime, spec, decision):
    can_transmit = getattr(runtime, "can_transmit_energy", None)
    if (
        decision.action == ProbeAction.SILENT
        or can_transmit is None
        or can_transmit(_full_protocol_frame_airtime_s(spec))
    ):
        return decision
    return ProbeDecision(
        ProbeAction.SILENT,
        0,
        0.0,
        "ENERGY_RESERVE",
    )


def _local_safe_endurance(vehicle, evaluation, runtime, superframe_s, *, scenario, route_book, now_s):
    """Cost this vehicle's existing verified paths under the current physical flow."""
    recovery = remaining_s = None
    try:
        if route_book is None or route_book.vehicle_id != vehicle.id:
            raise ValueError("Local route book is missing")
        if (getattr(route_book, "route_revision", evaluation.route_revision) != evaluation.route_revision
                or (evaluation.status != "RETURNING" and tuple(runtime.route_waypoints) != tuple(route_book.waypoints))):
            raise ValueError("Local route book does not match the active route")
        points = _deduplicate_local_path((evaluation.estimated_position,) +
                                        tuple(runtime.route_waypoints[evaluation.waypoint_index:]))
        current = _current_at(scenario, now_s)
        # A stationary one-point path has zero duration, without needing the cost API's two points.
        remaining_cost = (evaluate_path_cost(
            points, vehicle, current, 0., initial_heading_rad=evaluation.heading_rad,
        ) if len(points) > 1 else None)
        remaining_s = remaining_cost.duration_s if remaining_cost is not None else 0.
        if evaluation.estimated_position == vehicle.recovery:
            recovery = 0.0
        elif evaluation.status == "RETURNING":
            if points[-1] != vehicle.recovery or remaining_cost is None:
                raise ValueError("Remaining recovery path does not reach recovery")
            # The cached Wh may describe an earlier current/version; reuse geometry only.
            recovery = remaining_cost.total_energy_wh
        else:
            recovery_points = tuple(route_book.recovery_waypoints)
            if points[-1] != vehicle.recovery and (
                    not recovery_points or recovery_points[0] != points[-1]):
                raise ValueError("Local recovery continuation is missing")
            complete = _deduplicate_local_path(points + recovery_points)
            if complete[-1] != vehicle.recovery:
                raise ValueError("Local recovery path does not reach recovery")
            recovery = evaluate_path_cost(complete, vehicle, current, 0.,
                         initial_heading_rad=evaluation.heading_rad).total_energy_wh
    except (AttributeError, TypeError, ValueError, OverflowError, IndexError):
        recovery = remaining_s = None
    power = (vehicle.distance_energy_wh_per_m * vehicle.speed_mps * 3600.
             + vehicle.sonar_power_w + vehicle.transmit_power_w)
    return estimate_safe_endurance(evaluation.energy_wh, recovery, vehicle.reserve_energy_wh,
                                   power, remaining_s, superframe_s,
                                   return_feasible=recovery is not None)


def _deduplicate_local_path(points):
    return tuple(point for index, point in enumerate(points)
                 if index == 0 or point != points[index - 1])


def _local_long_request(decision, observation, safe_endurance, operation_state):
    if decision.action != ProbeAction.PROBE_AND_BID:
        return LongRequest.NONE
    if (safe_endurance.level == SafeEnduranceLevel.CRITICAL or
            operation_state in (OperationState.RETURNING, OperationState.FAULTED_OR_RESTRICTED)):
        return LongRequest.SAFETY
    if max(observation.coverage_delta_fraction, observation.pending_task_fraction,
           observation.anomaly_severity) > 0:
        return LongRequest.COVERAGE_OR_TASK
    return LongRequest.STATE_UPDATE


def _build_probe_packet(
    vehicle_id: str, sequence: int, sampled_at_s: float,
    observation: CommunicationObservation, safe_endurance: SafeEnduranceEstimate,
    compact_probe_enabled: bool, *, probe_decision: ProbeDecision,
    legacy_energy_fraction: float, operation_state: OperationState,
    long_request: Optional[LongRequest] = None,
) -> ProbePacket:
    if long_request is None:
        long_request = _local_long_request(probe_decision, observation, safe_endurance, operation_state)
    payload = (encode_compact_probe(CompactProbePayload(
        safe_endurance.level, operation_state, long_request, sequence % 4,
    )) if compact_probe_enabled else None)
    return ProbePacket(
        protocol_version=2 if compact_probe_enabled else 1,
        sender_id=vehicle_id, sequence=sequence, sampled_at_s=sampled_at_s,
        urgency=probe_decision.urgency_level,
        anomaly=min(3, int(round(observation.anomaly_severity * 3.0))),
        bid_requested=probe_decision.action == ProbeAction.PROBE_AND_BID,
        energy_level=min(3, max(0, int(legacy_energy_fraction * 4.0))),
        route_revision=observation.route_revision,
        long_age_level=min(3, int(observation.information_age_s // 10.0)),
        application_payload=payload,
    )


def _schedule_link_attempts(spec, outcomes, scheduled):
    if spec.compact_probe_enabled:
        scheduled.extend((outcome.arrived_at_s, "link_attempt", outcome.receiver_id,
                          outcome, outcome.snr_db) for outcome in outcomes)


@dataclass(frozen=True)
class DistributedFrame:
    frame_index: int
    probe_ack: ProbeAckResult
    reservation: ReservationResult
    long_phase: LongPhaseResult
    probe_decisions: Tuple[Tuple[str, ProbeDecision], ...]
    long_decisions: Tuple[Tuple[str, LongDecision], ...]
    communication_condition: str = "probe-ack-long"


@dataclass(frozen=True)
class DistributedSimulationResult:
    scenario_hash: str
    exogenous_trace_hash: str
    seed: int
    termination: str
    duration_s: float
    truth_coverage: GroundTruthCoverage
    local_beliefs: Mapping[str, LocalBelief]
    vehicle_evaluations: Tuple[VehicleEvaluation, ...]
    frames: Tuple[DistributedFrame, ...]
    events: Tuple[SimulationEvent, ...]
    trajectories: Tuple[TrajectoryPoint, ...]
    coverage_timeline: Tuple[Tuple[float, float], ...]
    initial_energy_wh: Mapping[str, float]
    policy_fallback_count: int
    task_leases: Tuple[TaskLease, ...]
    scenario: Scenario
    free_space: object
    grid: object
    initial_routes: Mapping[str, object]
    partition: object
    adjacency_artifact_hashes: Tuple[str, ...] = ()


@dataclass(frozen=True)
class KernelSnapshot:
    frame_index: int
    time_s: float
    local_beliefs: Mapping[str, object]
    vehicle_evaluations: Tuple[VehicleEvaluation, ...]
    truth_coverage_ratio: float
    terminated: bool
    termination: str


@dataclass(frozen=True)
class PostAckKernelState:
    frame_index: int
    time_s: float
    probe_ack: ProbeAckResult
    ack_views: Mapping[str, AckView]
    local_beliefs: Mapping[str, object]
    communication_observations: Mapping[str, CommunicationObservation]


@dataclass(frozen=True)
class KernelStepResult:
    frame_index: int
    time_s: float
    frame: DistributedFrame
    local_beliefs: Mapping[str, object]
    vehicle_evaluations: Tuple[VehicleEvaluation, ...]
    truth_coverage_ratio: float
    trajectories: Tuple[TrajectoryPoint, ...]
    free_space: object
    terminated: bool
    termination: str
    leases_added: int


class DistributedSuperframeKernel:
    """Resumable production simulator paused between ACK and long actions."""

    def __init__(
        self,
        scenario: Scenario,
        seed: int = 0,
        adjacency_artifact_root=None,
        *,
        coverage_target_ratio: float = FORMAL_COVERAGE_TARGET,
    ) -> None:
        spec = scenario.acoustic_protocol
        if spec is None:
            raise SimulationError(
                "SCENARIO_INVALID",
                "Distributed simulation requires acoustic_protocol configuration",
            )
        if not 3 <= len(scenario.vehicles) <= 6:
            raise SimulationError(
                "SCENARIO_INVALID",
                "Distributed simulation requires three to six active vehicles",
            )
        self.scenario = scenario
        self.spec = spec
        self.seed = int(seed)
        self.coverage_target_ratio = _validate_coverage_target_ratio(
            coverage_target_ratio
        )
        self.oracle = RandomOracle(self.seed)
        self.fallback = RuleCommunicationPolicy()
        resolved_root = resolve_reverse_adjacency_root(
            adjacency_artifact_root
        )
        setup_key = (scenario_hash(scenario), str(resolved_root))
        if setup_key not in _SETUP_CACHE:
            _SETUP_CACHE[setup_key] = _initial_setup(
                scenario,
                adjacency_artifact_root=(
                    resolved_root
                    if adjacency_artifact_root is not None
                    else None
                ),
            )
        self.setup = _SETUP_CACHE[setup_key]
        self.truth_coverage = GroundTruthCoverage.empty(
            self.setup.grid,
            scenario.environment.confidence_threshold,
        )
        for owner_index, vehicle in enumerate(scenario.vehicles):
            self.truth_coverage.mark_assigned(
                self.setup.partition.cells_by_vehicle[vehicle.id], owner_index
            )
        self.runtimes = {
            vehicle.id: VehicleRuntime.from_plan(
                vehicle,
                self.setup.routes[vehicle.id],
                scenario.communication,
                self.setup.grid,
                self.setup.free_space,
                scenario.coverage_planner.local_replan_budget_s,
                require_recovery=False,
            )
            for vehicle in scenario.vehicles
        }
        self.beliefs = {
            vehicle.id: LocalBelief.from_initial_plan(
                vehicle.id, scenario, self.setup.grid, self.setup.routes
            )
            for vehicle in scenario.vehicles
        }
        self.vehicle_ids = tuple(vehicle.id for vehicle in scenario.vehicles)
        self.last_success_s = {vehicle_id: -30.0 for vehicle_id in self.vehicle_ids}
        self.probe_sequences = {vehicle_id: 0 for vehicle_id in self.vehicle_ids}
        self.page_sequences = {vehicle_id: 0 for vehicle_id in self.vehicle_ids}
        self.block_sequences = {vehicle_id: 0 for vehicle_id in self.vehicle_ids}
        self.pending_coverage = {vehicle_id: {} for vehicle_id in self.vehicle_ids}
        self.pending_tasks = {vehicle_id: {} for vehicle_id in self.vehicle_ids}
        self.task_receipts = {}
        self.task_cells = {}
        self.route_books = dict(self.setup.routes)
        self.task_leases = {}
        self.lease_execution_cells = {}
        self.lease_motion_state = {}
        self.seen_released = {vehicle_id: set() for vehicle_id in self.vehicle_ids}
        self.pending_deliveries = []
        self.delivery_order = 0
        self.frames = []
        self.trajectories = []
        self.coverage_timeline = []
        self.applied_events = set()
        self.raw_events = []
        self.insertion_sequence = 0
        self.policy_fallback_count = 0
        self.replan_accounting = {
            "local_replan_request_count": 0,
            "local_replan_deadline_exhaustion_count": 0,
        }
        self.replan_rejection_cache = {}
        self.closure_phase = _ClosurePhaseState()
        self.lattice_registry = _online_replanner_registry(scenario)
        self.dt_s = scenario.environment.dt_s
        self.max_steps = int(
            math.floor(scenario.environment.max_time_s / self.dt_s + 1e-9)
        )
        self.frame_steps = max(1, int(round(spec.superframe_s / self.dt_s)))
        self.step_index = 0
        self.time_s = 0.0
        self.termination = "MAX_TIME_REACHED"
        self.terminated = False
        self._prepared_phase = None
        self._pending_phase = None
        self._active_task_policy = self.fallback
        self._initialize_local_states()

    def _initialize_local_states(self):
        for vehicle_id in self.vehicle_ids:
            evaluation = self.runtimes[vehicle_id].snapshot_for_evaluation()
            self.beliefs[vehicle_id].observe_local(
                LocalObservation(
                    owner_id=vehicle_id,
                    sampled_at_s=0.0,
                    coverage_delta=(),
                    state_delta=_state_delta(evaluation, 0.0),
                    task_deltas=(),
                )
            )

    def record(
        self,
        time_s,
        kind,
        frame_index=None,
        vehicle_id=None,
        success=None,
        details=None,
    ):
        self.raw_events.append(
            (
                float(time_s),
                self.insertion_sequence,
                kind,
                frame_index,
                vehicle_id,
                success,
                dict(details or {}),
            )
        )
        self.insertion_sequence += 1

    def snapshot(self) -> KernelSnapshot:
        return KernelSnapshot(
            frame_index=len(self.frames),
            time_s=self.time_s,
            local_beliefs=MappingProxyType(
                {
                    vehicle_id: self.beliefs[vehicle_id].snapshot(self.time_s)
                    for vehicle_id in self.vehicle_ids
                }
            ),
            vehicle_evaluations=tuple(
                self.runtimes[vehicle_id].snapshot_for_evaluation()
                for vehicle_id in self.vehicle_ids
            ),
            truth_coverage_ratio=self.truth_coverage.coverage_ratio(),
            terminated=self.terminated,
            termination=self.termination,
        )

    def _build_communication_observations(self, evaluations=None):
        evaluations = evaluations or {
            vehicle_id: self.runtimes[vehicle_id].snapshot_for_evaluation()
            for vehicle_id in self.vehicle_ids
        }
        observations = {}
        for vehicle_id in self.vehicle_ids:
            request = self.runtimes[vehicle_id].prepare_slot_request(
                self.time_s, self.last_success_s[vehicle_id]
            )
            observations[vehicle_id] = CommunicationObservation(
                vehicle_id=vehicle_id,
                health_severity=request.health_severity,
                anomaly_severity=request.coverage_anomaly_fraction,
                coverage_delta_fraction=min(
                    1.0,
                    len(self.pending_coverage[vehicle_id])
                    / max(1, len(self.runtimes[vehicle_id].assigned_cells)),
                ),
                information_age_s=request.information_age_s,
                energy_risk=request.energy_risk,
                pending_task_fraction=min(
                    1.0, len(self.pending_tasks[vehicle_id]) / 4.0
                ),
                route_revision=evaluations[vehicle_id].route_revision,
            )
        return MappingProxyType(observations)

    def prepare_superframe(self, task_policy=None) -> KernelSnapshot:
        if self._pending_phase is not None:
            return self._prepared_phase["snapshot"]
        if self._prepared_phase is not None:
            prepared_policy = self._prepared_phase["task_policy"]
            if task_policy is not None and prepared_policy is not task_policy:
                raise RuntimeError("Superframe was prepared with another task policy")
            return self._prepared_phase["snapshot"]

        leases_added = 0
        if not self.terminated:
            self._apply_due_deliveries(self.time_s)
            affected_vehicle_ids = self._apply_events(self.step_index)
            self._refresh_event_local_states(affected_vehicle_ids)
            _refresh_task_leases(
                self.task_leases,
                self.runtimes,
                int(round(self.time_s / self.spec.superframe_s)),
                self.record,
                self.time_s,
                self.lease_motion_state,
                beliefs=self.beliefs, task_cells=self.task_cells,
                lease_execution_cells=self.lease_execution_cells,
                confidence_threshold=self.scenario.environment.confidence_threshold,
            )
            active_task_policy = task_policy or self.fallback
            _advance_distributed_closure_phase(
                self.scenario,
                self.time_s,
                self.runtimes,
                self.beliefs,
                self.task_cells,
                self.route_books,
                self.task_leases,
                self.pending_coverage,
                self.pending_tasks,
                self.task_receipts,
                self.lease_execution_cells,
                self.lease_motion_state,
                self.block_sequences,
                self.setup.grid,
                self.record,
                self.closure_phase,
                policy=active_task_policy,
                free_space=self.setup.free_space,
                lattice_registry=self.lattice_registry,
                reverse_adjacency_registry=(
                    self.setup.reverse_adjacency_registry
                ),
                replan_accounting=self.replan_accounting,
                allocation_strategy=getattr(
                    active_task_policy, "allocation_strategy", ""
                ),
            )
            blocked_task_keys = _closure_blocked_task_keys(
                self.closure_phase,
                self.pending_tasks,
                self.task_receipts,
            )
            leases_added, replan_fallbacks = _resolve_known_tasks(
                self.scenario,
                self.time_s,
                self.runtimes,
                self.beliefs,
                self.task_cells,
                self.route_books,
                self.task_leases,
                active_task_policy,
                self.fallback,
                self.setup.free_space,
                self.setup.grid,
                self.record,
                self.replan_accounting,
                self.replan_rejection_cache,
                lease_execution_cells=self.lease_execution_cells,
                lattice_registry=self.lattice_registry,
                reverse_adjacency_registry=(
                    self.setup.reverse_adjacency_registry
                ),
                blocked_task_keys=blocked_task_keys,
                closure_task_keys=set(self.closure_phase.active_task_keys),
                closure_terminal_hold_task_keys=(
                    self.closure_phase.terminal_hold_task_keys
                ),
                closure_considered_task_keys=(
                    self.closure_phase.considered_task_keys
                ),
                closure_energy_infeasible_task_keys=(
                    self.closure_phase.energy_infeasible_task_keys
                ),
                closure_publisher_id=self.closure_phase.leader_id,
            )
            self.policy_fallback_count += replan_fallbacks
        else:
            active_task_policy = task_policy or self.fallback

        evaluations = {
            vehicle_id: self.runtimes[vehicle_id].snapshot_for_evaluation()
            for vehicle_id in self.vehicle_ids
        }
        observations = self._build_communication_observations(evaluations)
        snapshot = self.snapshot()
        self._prepared_phase = {
            "step_index": self.step_index,
            "time_s": self.time_s,
            "snapshot": snapshot,
            "evaluations": evaluations,
            "observations": observations,
            "leases_added": leases_added,
            "task_policy": active_task_policy,
        }
        return snapshot

    def communication_observations(self):
        self.prepare_superframe()
        return self._prepared_phase["observations"]

    def begin_superframe(
        self,
        probe_decisions: Mapping[str, ProbeDecision],
        task_policy=None,
    ) -> PostAckKernelState:
        if self.terminated:
            raise RuntimeError("Simulation kernel is terminated")
        if self._pending_phase is not None:
            raise RuntimeError("Previous superframe is awaiting long decisions")
        if set(probe_decisions) != set(self.vehicle_ids):
            raise ValueError("Probe decisions must cover the active AUV fleet")
        if not all(isinstance(item, ProbeDecision) for item in probe_decisions.values()):
            raise TypeError("Probe phase requires ProbeDecision values")
        self.prepare_superframe(task_policy)
        prepared = self._prepared_phase
        evaluations = prepared["evaluations"]
        observations = prepared["observations"]
        applied_probe_decisions = dict(probe_decisions)
        probes = {}
        for vehicle in self.scenario.vehicles:
            vehicle_id = vehicle.id
            decision = _energy_safe_probe_decision(
                self.runtimes[vehicle_id],
                self.spec,
                probe_decisions[vehicle_id],
            )
            applied_probe_decisions[vehicle_id] = decision
            self.probe_sequences[vehicle_id] += 1
            energy_fraction = evaluations[vehicle_id].energy_wh / max(
                vehicle.initial_energy_wh, 1e-9
            )
            observation = observations[vehicle_id]
            safe_endurance = _local_safe_endurance(
                vehicle, evaluations[vehicle_id], self.runtimes[vehicle_id], self.spec.superframe_s,
                scenario=self.scenario, route_book=self.route_books[vehicle_id], now_s=self.time_s,
            ) if self.spec.compact_probe_enabled else SafeEnduranceEstimate(0., 0., SafeEnduranceLevel.CRITICAL, False)
            operation_state = _operation_state(evaluations[vehicle_id].status)
            probes[vehicle_id] = _build_probe_packet(
                vehicle_id, self.probe_sequences[vehicle_id], self.time_s,
                observation, safe_endurance, self.spec.compact_probe_enabled,
                probe_decision=decision, legacy_energy_fraction=energy_fraction,
                operation_state=operation_state,
                long_request=_local_long_request(decision, observation, safe_endurance, operation_state),
            )
        positions = {
            vehicle_id: evaluation.truth_position
            for vehicle_id, evaluation in evaluations.items()
        }
        probe_ack = run_probe_ack(
            self.spec,
            self.time_s,
            positions,
            {
                vehicle_id: decision.action
                for vehicle_id, decision in applied_probe_decisions.items()
            },
            probes,
            self.oracle,
            ack_authorization=({key: local_ack_authorization(value) for key, value in observations.items()}
                               if self.spec.compact_probe_enabled else None),
            ack_enabled={
                vehicle_id: applied_probe_decisions[vehicle_id].reason
                != "ENERGY_RESERVE"
                for vehicle_id in self.vehicle_ids
            },
        )
        scheduled = []
        _schedule_link_attempts(self.spec, probe_ack.probe_outcomes + probe_ack.ack_outcomes, scheduled)
        transmitted = {packet.sender_id: packet for packet in probe_ack.probes}
        for outcome in probe_ack.probe_outcomes:
            if outcome.success:
                scheduled.append(
                    (
                        outcome.arrived_at_s,
                        "probe",
                        outcome.receiver_id,
                        transmitted[outcome.sender_id],
                        outcome.snr_db,
                    )
                )
        ack_views = {
            vehicle_id: _ack_view(vehicle_id, probe_ack)
            for vehicle_id in self.vehicle_ids
        }
        self._pending_phase = {
            "evaluations": evaluations,
            "observations": observations,
            "probe_decisions": applied_probe_decisions,
            "probe_ack": probe_ack,
            "positions": positions,
            "scheduled": scheduled,
            "ack_views": ack_views,
            "leases_added": prepared["leases_added"],
        }
        snapshot = self.snapshot()
        return PostAckKernelState(
            frame_index=probe_ack.frame_index,
            time_s=self.time_s,
            probe_ack=probe_ack,
            ack_views=MappingProxyType(ack_views),
            local_beliefs=snapshot.local_beliefs,
            communication_observations=observations,
        )

    def finish_superframe(
        self, long_decisions: Mapping[str, LongDecision]
    ) -> KernelStepResult:
        if self._pending_phase is None:
            raise RuntimeError("Probe/ACK phase has not been started")
        if set(long_decisions) != set(self.vehicle_ids):
            raise ValueError("Long decisions must cover the active AUV fleet")
        if not all(isinstance(item, LongDecision) for item in long_decisions.values()):
            raise TypeError("Long phase requires LongDecision values")
        phase = self._pending_phase
        probe_ack = phase["probe_ack"]
        evaluations = phase["evaluations"]
        proposals = []
        applied_long_decisions = {}
        for vehicle_id in self.vehicle_ids:
            if (
                phase["probe_decisions"][vehicle_id].action
                != ProbeAction.PROBE_AND_BID
            ):
                continue
            decision = _event_triggered_long_decision(
                long_decisions[vehicle_id],
                has_coverage=bool(self.pending_coverage[vehicle_id]),
                has_tasks=bool(self.pending_tasks[vehicle_id]),
            )
            applied_long_decisions[vehicle_id] = decision
            if decision.action == LongAction.CANCEL_LONG:
                continue
            self.page_sequences[vehicle_id] += 1
            coverage = tuple(
                self.pending_coverage[vehicle_id][cell]
                for cell in sorted(
                    self.pending_coverage[vehicle_id],
                    key=lambda cell: (
                        -self.pending_coverage[vehicle_id][cell].information_value,
                        cell,
                    ),
                )[:8]
            )
            tasks, task_bytes = _pack_rotating_task_page(
                self.pending_tasks[vehicle_id],
                self.spec.long_page_bytes - 40,
                self.page_sequences[vehicle_id],
            )
            coverage = coverage_summary_deltas(self.pending_coverage[vehicle_id],
                self.spec.long_page_bytes - 40 - task_bytes,
                self.scenario.environment.confidence_threshold, self.time_s)
            action = decision.action
            if action == LongAction.SEND_DELTA_PAGE and not coverage and not tasks:
                action = LongAction.SEND_STATE_PAGE
            evaluation = evaluations[vehicle_id]
            page = LongPage(
                source_id=vehicle_id,
                sequence=self.page_sequences[vehicle_id],
                route_revision=evaluation.route_revision,
                page_index=0,
                page_count=1,
                kind=action,
                sampled_at_s=self.time_s,
                coverage_delta=(
                    coverage if action == LongAction.SEND_DELTA_PAGE else ()
                ),
                task_deltas=tasks if action == LongAction.SEND_DELTA_PAGE else (),
                state_delta=_state_delta(evaluation, self.time_s),
            )
            proposals.append(LongProposal(vehicle_id, action, decision.priority, page))
        reservation = reserve_long_slots(self.spec, probe_ack, tuple(proposals))
        long_phase = deliver_long_pages(
            self.spec,
            probe_ack,
            reservation.reservations,
            phase["positions"],
            self.oracle,
        )
        scheduled = list(phase["scheduled"])
        _schedule_link_attempts(self.spec, long_phase.outcomes, scheduled)
        for delivery in long_phase.deliveries:
            scheduled.append(
                (
                    delivery.arrived_at_s,
                    "page",
                    delivery.receiver_id,
                    delivery.page,
                    delivery.snr_db,
                )
            )
        _retire_coverage_after_long_phase(
            reservation.reservations,
            long_phase.outcomes,
            self.pending_coverage,
            sync_receiver_id=_closure_coverage_receiver_id(
                self.closure_phase
            ),
        )
        _retire_delivered_tasks(
            reservation.reservations,
            long_phase.outcomes,
            evaluations,
            self.pending_tasks,
            receipt_state=self.task_receipts,
            required_receivers=_TASK_RECEIPT_QUORUM,
        )
        self._consume_protocol_energy(probe_ack, reservation)
        frame = DistributedFrame(
            frame_index=probe_ack.frame_index,
            probe_ack=probe_ack,
            reservation=reservation,
            long_phase=long_phase,
            probe_decisions=tuple(sorted(phase["probe_decisions"].items())),
            long_decisions=tuple(sorted(applied_long_decisions.items())),
        )
        self.frames.append(frame)
        self.record(
            self.time_s,
            "SUPERFRAME_SCHEDULED",
            frame_index=probe_ack.frame_index,
            details={
                "probe_count": len(probe_ack.probes),
                "long_count": len(reservation.reservations),
                "collision_count": long_phase.collision_count,
                "communication_condition": "probe-ack-long",
                **({"probe_application_payload_bytes": 1} if self.spec.compact_probe_enabled else {}),
            },
        )
        for arrival_s, kind, receiver_id, payload, snr_db in scheduled:
            self.pending_deliveries.append(
                (
                    arrival_s,
                    self.delivery_order,
                    kind,
                    receiver_id,
                    payload,
                    snr_db,
                )
            )
            self.delivery_order += 1
        self.pending_deliveries.sort(key=lambda item: (item[0], item[1]))
        trajectory_start = len(self.trajectories)
        self._pending_phase = None
        self._advance_motion()
        self._prepared_phase = None
        snapshot = self.snapshot()
        return KernelStepResult(
            frame_index=snapshot.frame_index,
            time_s=snapshot.time_s,
            frame=frame,
            local_beliefs=snapshot.local_beliefs,
            vehicle_evaluations=snapshot.vehicle_evaluations,
            truth_coverage_ratio=snapshot.truth_coverage_ratio,
            trajectories=tuple(self.trajectories[trajectory_start:]),
            free_space=self.setup.free_space,
            terminated=snapshot.terminated,
            termination=snapshot.termination,
            leases_added=phase["leases_added"],
        )

    def run_superframe(self, policy=None) -> KernelStepResult:
        active = policy or self.fallback
        self.prepare_superframe(task_policy=active)
        observations = self.communication_observations()
        probes = {}
        for vehicle_id in self.vehicle_ids:
            decision, fell_back = _probe_decision(
                active, self.fallback, observations[vehicle_id]
            )
            probes[vehicle_id] = decision
            self.policy_fallback_count += int(fell_back)
        post_ack = self.begin_superframe(probes, task_policy=active)
        longs = {}
        for vehicle_id in self.vehicle_ids:
            if probes[vehicle_id].action == ProbeAction.PROBE_AND_BID:
                decision, fell_back = _long_decision(
                    active,
                    self.fallback,
                    observations[vehicle_id],
                    post_ack.ack_views[vehicle_id],
                )
                self.policy_fallback_count += int(fell_back)
                longs[vehicle_id] = decision
            else:
                longs[vehicle_id] = LongDecision(
                    LongAction.CANCEL_LONG, 0, 0.0, "NO_BID_PROBE"
                )
        return self.finish_superframe(longs)

    def _consume_protocol_energy(self, probe_ack, reservation):
        probe_airtime = self.spec.probe_bytes * 8.0 / self.spec.rate_bps
        ack_airtime = self.spec.ack_bytes * 8.0 / self.spec.rate_bps
        long_airtime = self.spec.long_page_bytes * 8.0 / self.spec.rate_bps
        for packet in probe_ack.probes:
            self.runtimes[packet.sender_id].consume_transmit_energy(probe_airtime)
        for packet in probe_ack.acks:
            self.runtimes[packet.sender_id].consume_transmit_energy(ack_airtime)
        for item in reservation.reservations:
            self.runtimes[item.sender_id].consume_transmit_energy(long_airtime)

    def _apply_due_deliveries(self, now_s):
        self.pending_deliveries, delivered_fallback = _apply_due_deliveries(
            self.pending_deliveries,
            now_s,
            self.beliefs,
            self.last_success_s,
            self.record,
            pending_coverage=self.pending_coverage,
            pending_tasks=self.pending_tasks,
            coverage_sync_receiver_id=_closure_coverage_receiver_id(
                self.closure_phase
            ),
            closure_delivery_receipts=(
                self.closure_phase.disseminated_task_keys
                if self.closure_phase.active
                else None
            ),
            closure_task_receivers=(
                self.closure_phase.task_receiver_ids
                if self.closure_phase.active
                else None
            ),
        )
        self.policy_fallback_count += delivered_fallback

    def _apply_events(self, step_index):
        now_s = step_index * self.dt_s
        affected_vehicle_ids = []
        for event_index, event in enumerate(self.scenario.events):
            if event_index in self.applied_events:
                continue
            if int(round(event.start_s / self.dt_s)) != step_index:
                continue
            self.applied_events.add(event_index)
            if event.kind == "current_pulse":
                self.record(
                    now_s,
                    "CURRENT_PULSE_STARTED",
                    details={"end_s": event.end_s},
                )
                continue
            runtime = self.runtimes[event.vehicle_id]
            if (
                event.kind == "low_energy"
                and event.energy_target_initial_fraction is not None
            ):
                runtime.apply_low_energy_target(
                    event.energy_target_initial_fraction,
                    current_mps=_current_at(self.scenario, now_s),
                    physical_current_version=_physical_current_version(
                        self.scenario, now_s
                    ),
                )
            else:
                runtime.apply_event(event)
            affected_vehicle_ids.append(event.vehicle_id)
            self.record(
                now_s,
                "FAULT_APPLIED"
                if event.kind == "mission_fault"
                else "LOW_ENERGY_APPLIED",
                vehicle_id=event.vehicle_id,
                details={"energy_delta_wh": event.energy_delta_wh},
            )
        return tuple(affected_vehicle_ids)

    def _refresh_event_local_states(self, vehicle_ids):
        for vehicle_id in vehicle_ids:
            evaluation = self.runtimes[vehicle_id].snapshot_for_evaluation()
            self.beliefs[vehicle_id].observe_local(
                LocalObservation(
                    owner_id=vehicle_id,
                    sampled_at_s=self.time_s,
                    coverage_delta=(),
                    state_delta=_state_delta(evaluation, self.time_s),
                    task_deltas=tuple(
                        self.pending_tasks[vehicle_id][key]
                        for key in sorted(self.pending_tasks[vehicle_id])
                    ),
                )
            )

    def _advance_motion(self):
        target_step = min(self.max_steps, self.step_index + self.frame_steps)
        for step_index in range(self.step_index, target_step):
            now_s = step_index * self.dt_s
            step_end_s = min(self.scenario.environment.max_time_s, now_s + self.dt_s)
            if step_index != self.step_index:
                self._apply_due_deliveries(now_s)
                self._apply_events(step_index)
            current = _current_at(self.scenario, now_s)
            previous_positions = {
                vehicle.id: self.runtimes[vehicle.id].snapshot_for_evaluation().truth_position
                for vehicle in self.scenario.vehicles
            }
            moved_segments = {}
            for vehicle in self.scenario.vehicles:
                runtime = self.runtimes[vehicle.id]
                blocked_segments = []
                for other in self.scenario.vehicles:
                    if other.id == vehicle.id:
                        continue
                    if other.id in moved_segments:
                        blocked_segments.append(moved_segments[other.id])
                    else:
                        position = previous_positions[other.id]
                        blocked_segments.append((position, position))
                start_position = previous_positions[vehicle.id]
                step_result = runtime.step(
                    step_index,
                    self.dt_s,
                    current,
                    self.scenario.environment.localization_sigma_m,
                    self.oracle,
                    self.truth_coverage,
                    self.setup.free_space,
                    blocked_segments=tuple(blocked_segments),
                    minimum_separation_m=self.scenario.environment.safety_clearance_m,
                )
                evaluation = runtime.snapshot_for_evaluation()
                moved_segments[vehicle.id] = (
                    start_position,
                    evaluation.truth_position,
                )
                coverage_delta = tuple(
                    CoverageDelta(
                        cell,
                        step_result.observation_quality,
                        1.0,
                        step_end_s,
                    )
                    for cell in step_result.covered_cells
                )
                for item in coverage_delta:
                    _queue_local_coverage_delta(
                        self.pending_coverage,
                        vehicle.id,
                        item,
                        previous_confidence=float(
                            self.beliefs[vehicle.id].coverage.confidence[item.cell]
                        ),
                        confidence_threshold=(
                            self.scenario.environment.confidence_threshold
                        ),
                        coverage_sync_receiver_id=(
                            _closure_coverage_receiver_id(self.closure_phase)
                        ),
                    )
                new_released = (
                    set(step_result.released_cells) - self.seen_released[vehicle.id]
                )
                if new_released:
                    self.seen_released[vehicle.id].update(new_released)
                    for released_block in _partition_released_task_strips(
                        new_released,
                        self.scenario,
                        self.setup.grid,
                        self.route_books[vehicle.id].sweep_angle_deg,
                    ):
                        task = _task_from_cells(
                            vehicle.id,
                            evaluation.route_revision,
                            self.block_sequences[vehicle.id],
                            released_block,
                            self.setup.grid,
                            0.0,
                            evaluation.status,
                            step_end_s,
                        )
                        self.block_sequences[vehicle.id] += 1
                        self.pending_tasks[vehicle.id][task.key] = task
                        self.task_cells[task.key] = released_block
                        self.record(
                            step_end_s,
                            "TASK_BLOCK_CREATED",
                            vehicle_id=vehicle.id,
                            details={
                                "task_key": (
                                    f"{task.key.source_vehicle_id}:"
                                    f"{task.key.source_route_revision}:"
                                    f"{task.key.block_sequence}"
                                ),
                                "cell_count": len(released_block),
                            },
                        )
                self.beliefs[vehicle.id].observe_local(
                    LocalObservation(
                        owner_id=vehicle.id,
                        sampled_at_s=step_end_s,
                        coverage_delta=coverage_delta,
                        state_delta=_state_delta(evaluation, step_end_s),
                        task_deltas=tuple(
                            self.pending_tasks[vehicle.id][key]
                            for key in sorted(self.pending_tasks[vehicle.id])
                        ),
                    )
                )
                self.trajectories.append(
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
                if step_result.status == "HOLDING":
                    self.record(step_end_s, "SAFETY_HOLD", vehicle_id=vehicle.id)
            coverage_ratio = self.truth_coverage.coverage_ratio()
            self.coverage_timeline.append((step_end_s, coverage_ratio))
            self.time_s = step_end_s
            if _coverage_target_reached(
                coverage_ratio, self.coverage_target_ratio
            ):
                self.termination = "COVERAGE_TARGET_REACHED"
                self.terminated = True
                target_step = step_index + 1
                break
            evaluations = tuple(
                self.runtimes[vehicle_id].snapshot_for_evaluation()
                for vehicle_id in self.vehicle_ids
            )
            if step_index > 0 and all(
                item.status in {"RETURNING", "FAULTED"} for item in evaluations
            ):
                self.termination = "NO_ACTIVE_OR_RECOVERABLE_TASKS"
                self.terminated = True
                target_step = step_index + 1
                break
        self.step_index = target_step
        self.time_s = min(
            self.scenario.environment.max_time_s, self.step_index * self.dt_s
        )
        self._apply_due_deliveries(self.time_s)
        if self.step_index >= self.max_steps and not self.terminated:
            self.termination = "MAX_TIME_REACHED"
            self.terminated = True

    def result(self) -> DistributedSimulationResult:
        if self._pending_phase is not None:
            raise RuntimeError("Cannot finalize during a superframe")
        ordered_raw = sorted(self.raw_events, key=lambda item: (item[0], item[1]))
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
        return DistributedSimulationResult(
            scenario_hash=scenario_hash(self.scenario),
            exogenous_trace_hash=exogenous_trace_hash(self.scenario, self.seed),
            seed=self.seed,
            termination=self.termination,
            duration_s=self.time_s,
            truth_coverage=self.truth_coverage,
            local_beliefs=self.beliefs,
            vehicle_evaluations=tuple(
                self.runtimes[vehicle_id].snapshot_for_evaluation()
                for vehicle_id in self.vehicle_ids
            ),
            frames=tuple(self.frames),
            events=events,
            trajectories=tuple(self.trajectories),
            coverage_timeline=tuple(self.coverage_timeline),
            initial_energy_wh={
                vehicle.id: vehicle.initial_energy_wh
                for vehicle in self.scenario.vehicles
            },
            policy_fallback_count=self.policy_fallback_count,
            task_leases=tuple(
                self.task_leases[key] for key in sorted(self.task_leases)
            ),
            scenario=self.scenario,
            free_space=self.setup.free_space,
            grid=self.setup.grid,
            initial_routes=self.setup.routes,
            partition=self.setup.partition,
            adjacency_artifact_hashes=_adjacency_artifact_hashes(
                self.setup
            ),
        )


def run_distributed_simulation(
    scenario: Scenario,
    policy=None,
    seed: int = 0,
    adjacency_artifact_root=None,
    *,
    prepared_setup=None,
    communication_condition="probe-ack-long",
    coverage_target_ratio: float = FORMAL_COVERAGE_TARGET,
    coverage_stagnation_timeout_s=None,
    coverage_stagnation_min_ratio: float = 0.995,
    on_failure=None,
    on_progress=None,
) -> DistributedSimulationResult:
    spec = scenario.acoustic_protocol
    if spec is None:
        raise SimulationError(
            "SCENARIO_INVALID",
            "Distributed simulation requires acoustic_protocol configuration",
        )
    if not 3 <= len(scenario.vehicles) <= 6:
        raise SimulationError(
            "SCENARIO_INVALID",
            "Distributed simulation requires three to six active vehicles",
        )
    coverage_target_ratio = _validate_coverage_target_ratio(
        coverage_target_ratio
    )
    coverage_stagnation_min_ratio = _validate_coverage_target_ratio(
        coverage_stagnation_min_ratio
    )
    if coverage_stagnation_timeout_s is not None and (
        not math.isfinite(float(coverage_stagnation_timeout_s))
        or float(coverage_stagnation_timeout_s) <= 0.0
    ):
        raise ValueError("coverage_stagnation_timeout_s must be positive")
    selected_condition = resolve_communication_condition(
        communication_condition
    )
    resolved_root = resolve_reverse_adjacency_root(adjacency_artifact_root)
    setup_key = (scenario_hash(scenario), str(resolved_root))
    if prepared_setup is None:
        if setup_key not in _SETUP_CACHE:
            _SETUP_CACHE[setup_key] = _initial_setup(
                scenario,
                adjacency_artifact_root=(
                    resolved_root
                    if adjacency_artifact_root is not None
                    else None
                ),
            )
        setup = _SETUP_CACHE[setup_key]
    else:
        setup = prepared_setup
    oracle = RandomOracle(seed)
    fallback = RuleCommunicationPolicy()
    active_policy = policy or fallback
    truth_coverage = GroundTruthCoverage.empty(
        setup.grid,
        scenario.environment.confidence_threshold,
    )
    for owner_index, vehicle in enumerate(scenario.vehicles):
        truth_coverage.mark_assigned(
            setup.partition.cells_by_vehicle[vehicle.id],
            owner_index,
        )
    runtimes = {
        vehicle.id: VehicleRuntime.from_plan(
            vehicle,
            setup.routes[vehicle.id],
            scenario.communication,
            setup.grid,
            setup.free_space,
            scenario.coverage_planner.local_replan_budget_s,
            require_recovery=False,
        )
        for vehicle in scenario.vehicles
    }
    beliefs = {
        vehicle.id: LocalBelief.from_initial_plan(
            vehicle.id,
            scenario,
            setup.grid,
            setup.routes,
        )
        for vehicle in scenario.vehicles
    }
    raw_events = []
    insertion_sequence = 0

    def record(time_s, kind, frame_index=None, vehicle_id=None, success=None, details=None):
        nonlocal insertion_sequence
        raw_events.append(
            (
                float(time_s),
                insertion_sequence,
                kind,
                frame_index,
                vehicle_id,
                success,
                dict(details or {}),
            )
        )
        insertion_sequence += 1

    vehicle_ids = tuple(vehicle.id for vehicle in scenario.vehicles)
    last_success_s = {vehicle_id: -30.0 for vehicle_id in vehicle_ids}
    probe_sequences = {vehicle_id: 0 for vehicle_id in vehicle_ids}
    page_sequences = {vehicle_id: 0 for vehicle_id in vehicle_ids}
    block_sequences = {vehicle_id: 0 for vehicle_id in vehicle_ids}
    pending_coverage = {vehicle_id: {} for vehicle_id in vehicle_ids}
    pending_tasks = {vehicle_id: {} for vehicle_id in vehicle_ids}
    task_receipts = {}
    task_cells = {}
    route_books = dict(setup.routes)
    task_leases = {}
    lease_execution_cells = {}
    lease_motion_state = {}
    seen_released = {vehicle_id: set() for vehicle_id in vehicle_ids}
    pending_deliveries = []
    delivery_order = 0
    frames = []
    trajectories = []
    coverage_timeline = []
    applied_events = set()
    fallback_count = 0
    replan_accounting = {
        "local_replan_request_count": 0,
        "local_replan_deadline_exhaustion_count": 0,
    }
    replan_rejection_cache = {}
    closure_phase = _ClosurePhaseState()

    lattice_registry = _online_replanner_registry(scenario)
    dt_s = scenario.environment.dt_s
    max_steps = int(math.floor(scenario.environment.max_time_s / dt_s + 1e-9))
    frame_steps = max(1, int(round(spec.superframe_s / dt_s)))
    final_time = 0.0
    termination = "MAX_TIME_REACHED"
    last_covered_count = 0
    last_coverage_progress_s = 0.0

    try:
        for step_index in range(max_steps):
            now_s = step_index * dt_s
            step_end_s = min(scenario.environment.max_time_s, now_s + dt_s)
            final_time = step_end_s
            pending_deliveries, delivered_fallback = _apply_due_deliveries(
                pending_deliveries,
                now_s,
                beliefs,
                last_success_s,
                record,
                communication_condition=selected_condition.name,
                pending_coverage=pending_coverage,
                pending_tasks=pending_tasks,
                coverage_sync_receiver_id=_closure_coverage_receiver_id(
                    closure_phase
                ),
                closure_delivery_receipts=(
                    closure_phase.disseminated_task_keys
                    if closure_phase.active
                    else None
                ),
                closure_task_receivers=(
                    closure_phase.task_receiver_ids
                    if closure_phase.active
                    else None
                ),
            )
            fallback_count += delivered_fallback

            for event_index, event in enumerate(scenario.events):
                if event_index in applied_events:
                    continue
                if int(round(event.start_s / dt_s)) != step_index:
                    continue
                applied_events.add(event_index)
                if event.kind == "current_pulse":
                    record(now_s, "CURRENT_PULSE_STARTED", details={"end_s": event.end_s})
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
                if event.kind == "mission_fault":
                    reopened = 0
                    for task_key, lease in tuple(task_leases.items()):
                        if (
                            task_key.source_vehicle_id != event.vehicle_id
                            or lease.status != "ACTIVE"
                        ):
                            continue
                        task_leases[task_key] = replace(
                            lease,
                            winner_id=None,
                            score=0.0,
                            revision=lease.revision + 1,
                            updated_frame=int(round(now_s / spec.superframe_s)),
                            expires_frame=int(round(now_s / spec.superframe_s)),
                            status="OPEN",
                        )
                        lease_execution_cells.pop(task_key, None)
                        lease_motion_state.pop(task_key, None)
                        reopened += 1
                    if reopened:
                        record(
                            now_s,
                            "FAULT_LEASES_REOPENED",
                            vehicle_id=event.vehicle_id,
                            details={"reopened_count": reopened},
                        )
                record(
                    now_s,
                    "FAULT_APPLIED" if event.kind == "mission_fault" else "LOW_ENERGY_APPLIED",
                    vehicle_id=event.vehicle_id,
                    details={"energy_delta_wh": event.energy_delta_wh},
                )

            if (
                step_index % frame_steps == 0
                and now_s + spec.superframe_s
                <= scenario.environment.max_time_s + 1e-9
            ):
                _refresh_task_leases(
                    task_leases,
                    runtimes,
                    int(round(now_s / spec.superframe_s)),
                    record,
                    now_s,
                    lease_motion_state,
                    beliefs=beliefs, task_cells=task_cells,
                    lease_execution_cells=lease_execution_cells,
                    confidence_threshold=scenario.environment.confidence_threshold,
                )
                _advance_distributed_closure_phase(
                    scenario,
                    now_s,
                    runtimes,
                    beliefs,
                    task_cells,
                    route_books,
                    task_leases,
                    pending_coverage,
                    pending_tasks,
                    task_receipts,
                    lease_execution_cells,
                    lease_motion_state,
                    block_sequences,
                    setup.grid,
                    record,
                    closure_phase,
                    policy=active_policy,
                    free_space=setup.free_space,
                    lattice_registry=lattice_registry,
                    reverse_adjacency_registry=(
                        setup.reverse_adjacency_registry
                    ),
                    replan_accounting=replan_accounting,
                    allocation_strategy=getattr(
                        active_policy, "allocation_strategy", ""
                    ),
                )
                blocked_task_keys = _closure_blocked_task_keys(
                    closure_phase,
                    pending_tasks,
                    task_receipts,
                )
                leases_added, replan_fallbacks = _resolve_known_tasks(
                    scenario,
                    now_s,
                    runtimes,
                    beliefs,
                    task_cells,
                    route_books,
                    task_leases,
                    active_policy,
                    fallback,
                    setup.free_space,
                    setup.grid,
                    record,
                    replan_accounting,
                    replan_rejection_cache,
                    lease_execution_cells=lease_execution_cells,
                    lattice_registry=lattice_registry,
                    reverse_adjacency_registry=(
                        setup.reverse_adjacency_registry
                    ),
                    blocked_task_keys=blocked_task_keys,
                    closure_task_keys=set(closure_phase.active_task_keys),
                    closure_terminal_hold_task_keys=(
                        closure_phase.terminal_hold_task_keys
                    ),
                    closure_considered_task_keys=(
                        closure_phase.considered_task_keys
                    ),
                    closure_energy_infeasible_task_keys=(
                        closure_phase.energy_infeasible_task_keys
                    ),
                    closure_publisher_id=closure_phase.leader_id,
                )
                fallback_count += replan_fallbacks
                frame, scheduled, used_fallback = _run_frame(
                    scenario,
                    now_s,
                    runtimes,
                    beliefs,
                    pending_coverage,
                    pending_tasks,
                    last_success_s,
                    probe_sequences,
                    page_sequences,
                    active_policy,
                    fallback,
                    oracle,
                    record,
                    selected_condition,
                    route_books=route_books,
                    task_receipts=task_receipts,
                    coverage_sync_receiver_id=_closure_coverage_receiver_id(
                        closure_phase
                    ),
                )
                frames.append(frame)
                fallback_count += used_fallback
                for arrival_s, kind, receiver_id, payload, snr_db in scheduled:
                    pending_deliveries.append(
                        (
                            arrival_s,
                            delivery_order,
                            kind,
                            receiver_id,
                            payload,
                            snr_db,
                        )
                    )
                    delivery_order += 1
                pending_deliveries.sort(key=lambda item: (item[0], item[1]))

            current = _current_at(scenario, now_s)
            previous_positions = {
                vehicle.id: runtimes[vehicle.id].snapshot_for_evaluation().truth_position
                for vehicle in scenario.vehicles
            }
            moved_segments = {}
            for vehicle in scenario.vehicles:
                runtime = runtimes[vehicle.id]
                blocked_segments = []
                for other in scenario.vehicles:
                    if other.id == vehicle.id:
                        continue
                    if other.id in moved_segments:
                        blocked_segments.append(moved_segments[other.id])
                    else:
                        position = previous_positions[other.id]
                        blocked_segments.append((position, position))
                start_position = previous_positions[vehicle.id]
                step_result = runtime.step(
                    step_index,
                    dt_s,
                    current,
                    scenario.environment.localization_sigma_m,
                    oracle,
                    truth_coverage,
                    setup.free_space,
                    blocked_segments=tuple(blocked_segments),
                    minimum_separation_m=scenario.environment.safety_clearance_m,
                )
                evaluation = runtime.snapshot_for_evaluation()
                moved_segments[vehicle.id] = (
                    start_position,
                    evaluation.truth_position,
                )
                coverage_delta = tuple(
                    CoverageDelta(
                        cell,
                        step_result.observation_quality,
                        1.0,
                        step_end_s,
                    )
                    for cell in step_result.covered_cells
                )
                for item in coverage_delta:
                    _queue_local_coverage_delta(
                        pending_coverage,
                        vehicle.id,
                        item,
                        previous_confidence=float(
                            beliefs[vehicle.id].coverage.confidence[item.cell]
                        ),
                        confidence_threshold=(
                            scenario.environment.confidence_threshold
                        ),
                        coverage_sync_receiver_id=(
                            _closure_coverage_receiver_id(closure_phase)
                        ),
                    )
                new_released = set(step_result.released_cells) - seen_released[vehicle.id]
                if new_released:
                    seen_released[vehicle.id].update(new_released)
                    for released_block in _partition_released_task_strips(
                        new_released,
                        scenario,
                        setup.grid,
                        route_books[vehicle.id].sweep_angle_deg,
                    ):
                        task = _task_from_cells(
                            vehicle.id,
                            evaluation.route_revision,
                            block_sequences[vehicle.id],
                            released_block,
                            setup.grid,
                            0.0,
                            evaluation.status,
                            step_end_s,
                        )
                        block_sequences[vehicle.id] += 1
                        pending_tasks[vehicle.id][task.key] = task
                        task_cells[task.key] = released_block
                        record(
                            step_end_s,
                            "TASK_BLOCK_CREATED",
                            vehicle_id=vehicle.id,
                            details={
                                "task_key": (
                                    f"{task.key.source_vehicle_id}:"
                                    f"{task.key.source_route_revision}:"
                                    f"{task.key.block_sequence}"
                                ),
                                "cell_count": len(released_block),
                            },
                        )
                local_state = _state_delta(evaluation, step_end_s)
                beliefs[vehicle.id].observe_local(
                    LocalObservation(
                        owner_id=vehicle.id,
                        sampled_at_s=step_end_s,
                        coverage_delta=coverage_delta,
                        state_delta=local_state,
                        task_deltas=tuple(
                            pending_tasks[vehicle.id][key]
                            for key in sorted(pending_tasks[vehicle.id])
                        ),
                    )
                )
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
                if step_result.status == "HOLDING":
                    record(step_end_s, "SAFETY_HOLD", vehicle_id=vehicle.id)

            coverage_ratio = truth_coverage.coverage_ratio()
            coverage_timeline.append((step_end_s, coverage_ratio))
            if on_progress is not None and step_index % max(1, int(100 / scenario.environment.dt_s)) == 0:
                on_progress(step_end_s, coverage_ratio)
            if _coverage_target_reached(coverage_ratio, coverage_target_ratio):
                termination = "COVERAGE_TARGET_REACHED"
                break
            covered = (
                setup.grid.free_mask
                & (
                    truth_coverage.confidence
                    >= truth_coverage.confidence_threshold
                )
            )
            covered_count = int(covered.sum())
            if covered_count > last_covered_count:
                last_covered_count = covered_count
                last_coverage_progress_s = step_end_s
            if _coverage_stagnated(
                step_end_s,
                last_coverage_progress_s,
                coverage_ratio,
                coverage_target_ratio,
                coverage_stagnation_timeout_s,
                coverage_stagnation_min_ratio,
                active_closure_lease=any(
                    task_leases.get(key) is not None
                    and task_leases[key].status == "ACTIVE"
                    for key in closure_phase.active_task_keys
                ),
            ):
                residual_cells = tuple(
                    tuple(int(value) for value in cell)
                    for cell in zip(*(
                        setup.grid.free_mask & ~covered
                    ).nonzero())
                )
                record(
                    step_end_s,
                    "COVERAGE_STAGNATION_DETECTED",
                    success=False,
                    details={
                        "coverage_ratio": coverage_ratio,
                        "last_progress_s": last_coverage_progress_s,
                        "stagnation_duration_s": (
                            step_end_s - last_coverage_progress_s
                        ),
                        "residual_cell_count": len(residual_cells),
                        "residual_cells": residual_cells,
                    },
                )
                termination = "COVERAGE_STAGNATED"
                break
            evaluations = tuple(
                runtimes[vehicle_id].snapshot_for_evaluation()
                for vehicle_id in vehicle_ids
            )
            if step_index > 0 and all(
                item.status in {"RETURNING", "FAULTED"} for item in evaluations
            ):
                termination = "NO_ACTIVE_OR_RECOVERABLE_TASKS"
                break

    except Exception as error:
        if on_failure is not None:
            # Keep observed state only: no future delivery, coverage, or duration
            # is fabricated after a failed planning/control step.
            checkpoint = dict(
                complete=False, termination="SIMULATION_FAILED",
                duration_s=coverage_timeline[-1][0] if coverage_timeline else 0.0,
                failure_time_s=now_s,
                final_coverage_ratio=truth_coverage.coverage_ratio(),
                events=tuple(raw_events), trajectories=tuple(trajectories),
                coverage_timeline=tuple(coverage_timeline),
                vehicle_evaluations=tuple(runtimes[v].snapshot_for_evaluation()
                                          for v in vehicle_ids),
                replan_accounting=dict(replan_accounting),
            )
            on_failure(error, checkpoint)
        raise

    pending_deliveries, delivered_fallback = _apply_due_deliveries(
        pending_deliveries,
        final_time,
        beliefs,
        last_success_s,
        record,
        communication_condition=selected_condition.name,
        pending_coverage=pending_coverage,
        pending_tasks=pending_tasks,
        coverage_sync_receiver_id=_closure_coverage_receiver_id(closure_phase),
        closure_delivery_receipts=(
            closure_phase.disseminated_task_keys
            if closure_phase.active
            else None
        ),
        closure_task_receivers=(
            closure_phase.task_receiver_ids
            if closure_phase.active
            else None
        ),
    )
    fallback_count += delivered_fallback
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
    return DistributedSimulationResult(
        scenario_hash=scenario_hash(scenario),
        exogenous_trace_hash=exogenous_trace_hash(scenario, seed),
        seed=int(seed),
        termination=termination,
        duration_s=final_time,
        truth_coverage=truth_coverage,
        local_beliefs=beliefs,
        vehicle_evaluations=tuple(
            runtimes[vehicle_id].snapshot_for_evaluation()
            for vehicle_id in vehicle_ids
        ),
        frames=tuple(frames),
        events=events,
        trajectories=tuple(trajectories),
        coverage_timeline=tuple(coverage_timeline),
        initial_energy_wh={
            vehicle.id: vehicle.initial_energy_wh for vehicle in scenario.vehicles
        },
        policy_fallback_count=fallback_count,
        task_leases=tuple(task_leases[key] for key in sorted(task_leases)),
        scenario=scenario,
        free_space=setup.free_space,
        grid=setup.grid,
        initial_routes=setup.routes,
        partition=setup.partition,
        adjacency_artifact_hashes=_adjacency_artifact_hashes(setup),
    )


def _retire_delivered_tasks(
    reservations,
    outcomes,
    evaluations,
    pending_tasks,
    *,
    receipt_state=None,
    required_receivers=_TASK_RECEIPT_QUORUM,
):
    if required_receivers < 1:
        raise ValueError("required_receivers must be positive")
    eligible_receivers = {
        vehicle_id
        for vehicle_id, evaluation in evaluations.items()
        if evaluation.status in {"ACTIVE", "HOLDING", "COMPLETED"}
    }
    for reservation in reservations:
        sender_id = reservation.sender_id
        delivered_receivers = {
            outcome.receiver_id
            for outcome in outcomes
            if (
                outcome.packet_kind == "long"
                and outcome.success
                and outcome.sender_id == sender_id
                and outcome.sequence == reservation.page.sequence
                and outcome.receiver_id in eligible_receivers
            )
        }
        if not delivered_receivers:
            continue
        # Intermittent links may expose only one receiver in a given window.
        # Keep the task queued until the requested number of distinct healthy
        # peers have accumulated receipts across windows.
        potential_receivers = eligible_receivers.difference((sender_id,))
        for task in reservation.page.task_deltas:
            task_receiver_count = required_receivers
            if (
                task.cell_bitmap_hex
                and len(decode_task_cells(task.cell_bitmap_hex)) <= 2
            ):
                task_receiver_count = max(task_receiver_count, 3)
            quorum = min(
                task_receiver_count,
                max(1, len(potential_receivers)),
            )
            if receipt_state is None:
                receivers = delivered_receivers
            else:
                sender_receipts = receipt_state.setdefault(sender_id, {})
                receivers = sender_receipts.setdefault(task.key, set())
                receivers.update(delivered_receivers)
            if len(receivers) < quorum:
                continue
            pending_tasks[sender_id].pop(task.key, None)
            if receipt_state is not None:
                sender_receipts.pop(task.key, None)
                if not sender_receipts:
                    receipt_state.pop(sender_id, None)


def _refresh_task_leases(
    task_leases,
    runtimes,
    frame_index,
    record,
    now_s,
    motion_state,
    *, beliefs=None, task_cells=None, lease_execution_cells=None,
    confidence_threshold=0.8,
):
    """Expire stalled leases while extending leases that show real motion."""
    if lease_execution_cells is None:
        lease_execution_cells = {}
    progress = {}
    for task_key, lease in task_leases.items():
        if lease.status != "ACTIVE" or lease.winner_id not in runtimes:
            continue
        task_cell_set = tuple((task_cells or {}).get(task_key, ()))
        execution_cells = tuple(
            lease_execution_cells.get(task_key, task_cell_set)
        )
        if execution_cells and beliefs is not None and lease.winner_id in beliefs:
            local = beliefs[lease.winner_id].snapshot(now_s)
            if all(
                float(local.coverage_confidence[cell]) >= confidence_threshold
                for cell in execution_cells
            ):
                remaining_cells = tuple(
                    cell
                    for cell in task_cell_set
                    if float(local.coverage_confidence[cell]) < confidence_threshold
                )
                lease_execution_cells.pop(task_key, None)
                motion_state.pop(task_key, None)
                task_id = (
                    f"{task_key.source_vehicle_id}:"
                    f"{task_key.source_route_revision}:"
                    f"{task_key.block_sequence}"
                )
                if remaining_cells:
                    task_leases[task_key] = replace(
                        lease,
                        winner_id=None,
                        score=0.0,
                        revision=lease.revision + 1,
                        updated_frame=frame_index,
                        expires_frame=frame_index,
                        status="OPEN",
                    )
                    record(
                        now_s,
                        "TASK_PARTIAL_COVERAGE_COMPLETED",
                        vehicle_id=lease.winner_id,
                        success=True,
                        details={
                            "task_key": task_id,
                            "executed_cell_count": len(execution_cells),
                            "remaining_cell_count": len(remaining_cells),
                        },
                    )
                else:
                    task_leases[task_key] = replace(
                        lease,
                        status="COMPLETED",
                        updated_frame=frame_index,
                    )
                    record(
                        now_s,
                        "TASK_COVERAGE_COMPLETED",
                        vehicle_id=lease.winner_id,
                        success=True,
                        details={
                            "task_key": task_id,
                            "cell_count": len(task_cell_set),
                        },
                    )
                continue
        evaluation = runtimes[lease.winner_id].snapshot_for_evaluation()
        if evaluation.status in {"RETURNING", "FAULTED"}:
            task_leases[task_key] = replace(
                lease,
                winner_id=None,
                score=0.0,
                revision=lease.revision + 1,
                updated_frame=frame_index,
                expires_frame=frame_index,
                status="OPEN",
            )
            lease_execution_cells.pop(task_key, None)
            motion_state.pop(task_key, None)
            record(
                now_s,
                "LEASE_RELEASED_BY_TRIGGER",
                vehicle_id=lease.winner_id,
                success=True,
                details={
                    "task_key": (
                        f"{task_key.source_vehicle_id}:"
                        f"{task_key.source_route_revision}:"
                        f"{task_key.block_sequence}"
                    ),
                    "trigger": (
                        "ENERGY_RETURN"
                        if evaluation.status == "RETURNING"
                        else "WINNER_FAULT"
                    ),
                },
            )
            continue
        position = (
            float(evaluation.estimated_position.x),
            float(evaluation.estimated_position.y),
        )
        previous = motion_state.get(task_key)
        if previous is None:
            motion_state[task_key] = (
                position,
                int(evaluation.route_revision),
                int(lease.progress_revision),
            )
            continue
        previous_position, previous_revision, previous_token = previous
        moved = math.hypot(
            position[0] - previous_position[0],
            position[1] - previous_position[1],
        )
        route_changed = int(evaluation.route_revision) > int(previous_revision)
        if moved >= 0.25 or route_changed:
            progress_token = max(
                int(lease.progress_revision) + 1,
                int(previous_token) + 1,
            )
            motion_state[task_key] = (
                position,
                int(evaluation.route_revision),
                progress_token,
            )
            progress[task_key] = LeaseProgress(
                task_key=task_key,
                winner_id=lease.winner_id,
                progress_revision=progress_token,
                frame_index=frame_index,
            )
        else:
            motion_state[task_key] = previous

    refreshed = expire_leases(tuple(task_leases.values()), frame_index, progress)
    for lease in refreshed:
        previous = task_leases.get(lease.task_key)
        task_leases[lease.task_key] = lease
        if (
            previous is not None
            and previous.status == "ACTIVE"
            and lease.status == "OPEN"
        ):
            lease_execution_cells.pop(lease.task_key, None)
            motion_state.pop(lease.task_key, None)
            record(
                now_s,
                "LEASE_EXPIRED",
                vehicle_id=previous.winner_id,
                success=True,
                details={
                    "task_key": (
                        f"{lease.task_key.source_vehicle_id}:"
                        f"{lease.task_key.source_route_revision}:"
                        f"{lease.task_key.block_sequence}"
                    ),
                    "previous_winner_id": previous.winner_id,
                    "updated_frame": lease.updated_frame,
                },
            )


def _closure_coverage_receiver_id(state):
    return state.leader_id if state.active else None


def _queue_local_coverage_delta(
    pending_coverage,
    vehicle_id,
    delta,
    *,
    previous_confidence,
    confidence_threshold,
    coverage_sync_receiver_id=None,
):
    if (
        coverage_sync_receiver_id is None
        or vehicle_id == coverage_sync_receiver_id
    ):
        return False
    if previous_confidence < confidence_threshold <= delta.confidence:
        pending_coverage[vehicle_id][delta.cell] = delta
        return True
    return False


def _retire_coverage_after_long_phase(
    reservations,
    outcomes,
    pending_coverage,
    *,
    sync_receiver_id=None,
):
    if sync_receiver_id is not None:
        # Synchronization pages may need to traverse an intermediate AUV.
        # Retire them only after the receiving belief has applied the page so
        # queue ownership can move causally toward the selected leader.
        return
    successful_receivers = {}
    for outcome in outcomes:
        if outcome.success:
            successful_receivers.setdefault(outcome.sender_id, set()).add(
                outcome.receiver_id
            )
    for reservation in reservations:
        receivers = successful_receivers.get(reservation.sender_id, set())
        queues = (
            (pending_coverage[reservation.sender_id],)
            if receivers
            else ()
        )
        for queue in queues:
            for delta in reservation.page.coverage_delta:
                queue.pop(delta.cell, None)


def _run_frame(
    scenario,
    now_s,
    runtimes,
    beliefs,
    pending_coverage,
    pending_tasks,
    last_success_s,
    probe_sequences,
    page_sequences,
    policy,
    fallback,
    oracle,
    record,
    communication_condition="probe-ack-long",
    *, route_books=None, task_receipts=None,
    coverage_sync_receiver_id=None,
):
    spec = scenario.acoustic_protocol
    selected_condition = (
        resolve_communication_condition(communication_condition)
        if isinstance(communication_condition, str)
        else communication_condition
    )
    if not isinstance(selected_condition, CommunicationCondition):
        raise TypeError(
            "communication_condition must be a name or CommunicationCondition"
        )
    evaluations = {
        vehicle_id: runtime.snapshot_for_evaluation()
        for vehicle_id, runtime in runtimes.items()
    }
    observations = {}
    probe_decisions = {}
    probes = {}
    used_fallback = 0
    for vehicle in scenario.vehicles:
        vehicle_id = vehicle.id
        request = runtimes[vehicle_id].prepare_slot_request(
            now_s,
            last_success_s[vehicle_id],
        )
        observation = CommunicationObservation(
            vehicle_id=vehicle_id,
            health_severity=request.health_severity,
            anomaly_severity=request.coverage_anomaly_fraction,
            coverage_delta_fraction=min(
                1.0,
                len(pending_coverage[vehicle_id])
                / max(1, len(runtimes[vehicle_id].assigned_cells)),
            ),
            information_age_s=request.information_age_s,
            energy_risk=request.energy_risk,
            pending_task_fraction=min(1.0, len(pending_tasks[vehicle_id]) / 4.0),
            route_revision=evaluations[vehicle_id].route_revision,
        )
        observations[vehicle_id] = observation
    positions = {
        vehicle_id: evaluation.truth_position
        for vehicle_id, evaluation in evaluations.items()
    }
    if selected_condition.name != "probe-ack-long":
        return _run_non_probe_condition_frame(
            selected_condition,
            spec,
            now_s,
            runtimes,
            evaluations,
            observations,
            positions,
            beliefs,
            pending_coverage,
            pending_tasks,
            last_success_s,
            page_sequences,
            fallback,
            oracle,
            record,
            task_receipts,
        )

    for vehicle in scenario.vehicles:
        vehicle_id = vehicle.id
        observation = observations[vehicle_id]
        decision, fell_back = _probe_decision(policy, fallback, observation)
        if evaluations[vehicle_id].status == "FAULTED":
            # A fault notice is the highest-priority distributed message.  It
            # still uses the normal probe/ACK phase; it does not create a
            # coordinator-side assignment or bypass acoustic reachability.
            decision = ProbeDecision(
                ProbeAction.PROBE_AND_BID,
                3,
                1.0,
                "FAULT_NOTICE",
            )
        decision = _energy_safe_probe_decision(
            runtimes[vehicle_id],
            spec,
            decision,
        )
        used_fallback += int(fell_back)
        probe_decisions[vehicle_id] = decision
        probe_sequences[vehicle_id] += 1
        energy_fraction = evaluations[vehicle_id].energy_wh / max(
            vehicle.initial_energy_wh,
            1e-9,
        )
        safe_endurance = (_local_safe_endurance(
            vehicle, evaluations[vehicle_id], runtimes[vehicle_id], spec.superframe_s,
            scenario=scenario, route_book=(route_books or {}).get(vehicle_id), now_s=now_s,
        ) if spec.compact_probe_enabled else SafeEnduranceEstimate(0., 0., SafeEnduranceLevel.CRITICAL, False))
        operation_state = _operation_state(evaluations[vehicle_id].status)
        probes[vehicle_id] = _build_probe_packet(
            vehicle_id, probe_sequences[vehicle_id], now_s, observation, safe_endurance,
            spec.compact_probe_enabled, probe_decision=decision,
            legacy_energy_fraction=energy_fraction, operation_state=operation_state,
            long_request=_local_long_request(decision, observation, safe_endurance, operation_state),
        )
    probe_ack = run_probe_ack(
        spec,
        now_s,
        positions,
        {vehicle_id: item.action for vehicle_id, item in probe_decisions.items()},
        probes,
        oracle,
        ack_authorization=({key: local_ack_authorization(value) for key, value in observations.items()}
                           if spec.compact_probe_enabled else None),
        ack_enabled={
            vehicle_id: probe_decisions[vehicle_id].reason
            != "ENERGY_RESERVE"
            for vehicle_id in evaluations
        },
    )
    scheduled = []
    _schedule_link_attempts(spec, probe_ack.probe_outcomes + probe_ack.ack_outcomes, scheduled)
    transmitted_probes = {packet.sender_id: packet for packet in probe_ack.probes}
    for outcome in probe_ack.probe_outcomes:
        if outcome.success:
            scheduled.append(
                (
                    outcome.arrived_at_s,
                    "probe",
                    outcome.receiver_id,
                    transmitted_probes[outcome.sender_id],
                    outcome.snr_db,
                )
            )

    ack_views = {
        vehicle_id: _ack_view(vehicle_id, probe_ack)
        for vehicle_id in evaluations
    }
    long_decisions = {}
    proposals = []
    for vehicle_id in sorted(evaluations):
        if probe_decisions[vehicle_id].action != ProbeAction.PROBE_AND_BID:
            continue
        decision, fell_back = _long_decision(
            policy,
            fallback,
            observations[vehicle_id],
            ack_views[vehicle_id],
        )
        if (
            evaluations[vehicle_id].status == "FAULTED"
            and ack_views[vehicle_id].reachable_vehicle_ids
        ):
            # A faulted vehicle publishes one explicit state/task page after
            # a successful short-packet ACK.  This keeps takeover causal:
            # healthy vehicles can bid only after receiving this page.
            decision = LongDecision(
                LongAction.SEND_DELTA_PAGE,
                3,
                1.0,
                "FAULT_NOTICE",
            )
        decision = _event_triggered_long_decision(
            decision,
            has_coverage=bool(pending_coverage[vehicle_id]),
            has_tasks=bool(pending_tasks[vehicle_id]),
        )
        used_fallback += int(fell_back)
        long_decisions[vehicle_id] = decision
        if decision.action == LongAction.CANCEL_LONG:
            continue
        page_sequences[vehicle_id] += 1
        evaluation = evaluations[vehicle_id]
        coverage = tuple(
            pending_coverage[vehicle_id][cell]
            for cell in sorted(
                pending_coverage[vehicle_id],
                key=lambda cell: (
                    -pending_coverage[vehicle_id][cell].information_value,
                    cell,
                ),
            )[:8]
        )
        tasks, task_bytes = _pack_rotating_task_page(
            pending_tasks[vehicle_id],
            spec.long_page_bytes - 40,
            page_sequences[vehicle_id],
        )
        coverage = coverage_summary_deltas(pending_coverage[vehicle_id],
            spec.long_page_bytes - 40 - task_bytes,
            scenario.environment.confidence_threshold, now_s)
        action = decision.action
        if action == LongAction.SEND_DELTA_PAGE and not coverage and not tasks:
            action = LongAction.SEND_STATE_PAGE
        page = LongPage(
            source_id=vehicle_id,
            sequence=page_sequences[vehicle_id],
            route_revision=evaluation.route_revision,
            page_index=0,
            page_count=1,
            kind=action,
            sampled_at_s=now_s,
            coverage_delta=coverage if action == LongAction.SEND_DELTA_PAGE else (),
            task_deltas=tasks if action == LongAction.SEND_DELTA_PAGE else (),
            state_delta=_state_delta(evaluation, now_s),
        )
        proposals.append(
            LongProposal(vehicle_id, action, decision.priority, page)
        )
    reservation = reserve_long_slots(spec, probe_ack, tuple(proposals))
    long_phase = deliver_long_pages(
        spec,
        probe_ack,
        reservation.reservations,
        positions,
        oracle,
    )
    for delivery in long_phase.deliveries:
        scheduled.append(
            (
                delivery.arrived_at_s,
                "page",
                delivery.receiver_id,
                delivery.page,
                delivery.snr_db,
            )
        )
    _schedule_link_attempts(spec, long_phase.outcomes, scheduled)
    _retire_coverage_after_long_phase(
        reservation.reservations,
        long_phase.outcomes,
        pending_coverage,
        sync_receiver_id=coverage_sync_receiver_id,
    )
    _retire_delivered_tasks(
        reservation.reservations,
        long_phase.outcomes,
        evaluations,
        pending_tasks,
        receipt_state=task_receipts,
        required_receivers=(
            _TASK_RECEIPT_QUORUM if task_receipts is not None else 1
        ),
    )

    probe_airtime = spec.probe_bytes * 8.0 / spec.rate_bps
    ack_airtime = spec.ack_bytes * 8.0 / spec.rate_bps
    long_airtime = spec.long_page_bytes * 8.0 / spec.rate_bps
    for packet in probe_ack.probes:
        runtimes[packet.sender_id].consume_transmit_energy(probe_airtime)
    for packet in probe_ack.acks:
        runtimes[packet.sender_id].consume_transmit_energy(ack_airtime)
    for reservation_item in reservation.reservations:
        runtimes[reservation_item.sender_id].consume_transmit_energy(long_airtime)
    record(
        now_s,
        "SUPERFRAME_SCHEDULED",
        frame_index=probe_ack.frame_index,
        details={
            "probe_count": len(probe_ack.probes),
            "long_count": len(reservation.reservations),
            "collision_count": long_phase.collision_count,
            "communication_condition": selected_condition.name,
            **({"probe_application_payload_bytes": 1} if spec.compact_probe_enabled else {}),
        },
    )
    return (
        DistributedFrame(
            frame_index=probe_ack.frame_index,
            probe_ack=probe_ack,
            reservation=reservation,
            long_phase=long_phase,
            probe_decisions=tuple(sorted(probe_decisions.items())),
            long_decisions=tuple(sorted(long_decisions.items())),
            communication_condition=selected_condition.name,
        ),
        tuple(scheduled),
        used_fallback,
    )


def _run_non_probe_condition_frame(
    condition,
    spec,
    now_s,
    runtimes,
    evaluations,
    observations,
    positions,
    beliefs,
    pending_coverage,
    pending_tasks,
    last_success_s,
    page_sequences,
    fallback,
    oracle,
    record,
    task_receipts=None,
):
    frame_index = int(math.floor(now_s / spec.superframe_s + 1e-9))
    probe_ack = ProbeAckResult(
        frame_index=frame_index,
        start_s=now_s,
        end_s=now_s,
        intervals=(),
        probes=(),
        acks=(),
        probe_outcomes=(),
        ack_outcomes=(),
    )
    decisions = condition_decisions(
        condition,
        frame_index,
        observations,
        fallback,
        slot_count=spec.max_long_slots,
    )
    reservation = ReservationResult((), ())
    long_phase = LongPhaseResult(now_s, now_s, (), (), (), 0)
    scheduled = []
    confidence_threshold = next(
        iter(beliefs.values())
    ).coverage.confidence_threshold

    if condition.ideal_delivery:
        ideal_decisions = []
        for vehicle_id in sorted(evaluations):
            action = (
                LongAction.SEND_DELTA_PAGE
                if pending_coverage[vehicle_id] or pending_tasks[vehicle_id]
                else LongAction.SEND_STATE_PAGE
            )
            decision = LongDecision(action, 3, 1.0, "IDEAL_DELIVERY")
            ideal_decisions.append((vehicle_id, decision))
            page = _build_long_page(
                vehicle_id,
                decision,
                now_s,
                evaluations,
                pending_coverage,
                pending_tasks,
                page_sequences,
                long_page_bytes=spec.long_page_bytes,
                confidence_threshold=confidence_threshold,
            )
            applied_any = False
            for receiver_id in sorted(evaluations):
                if receiver_id == vehicle_id:
                    continue
                merge = beliefs[receiver_id].receive_page(page, now_s)
                applied_any = applied_any or merge.applied
                if merge.applied:
                    last_success_s[vehicle_id] = max(
                        last_success_s[vehicle_id], now_s
                    )
                record(
                    now_s,
                    "IDEAL_REMOTE_STATE_DELIVERED",
                    frame_index=frame_index,
                    vehicle_id=vehicle_id,
                    success=merge.applied,
                    details={
                        "receiver_id": receiver_id,
                        "sequence": page.sequence,
                        "sampled_at_s": page.sampled_at_s,
                        "merge_reason": merge.reason,
                        "updated_cell_count": len(merge.updated_cells),
                        "updated_task_count": len(merge.updated_tasks),
                        "communication_condition": condition.name,
                    },
                )
                if (
                    merge.applied
                    and page.state_delta is not None
                    and page.state_delta.health == "FAULTED"
                ):
                    record(
                        now_s,
                        "REMOTE_FAULT_OBSERVED",
                        frame_index=frame_index,
                        vehicle_id=vehicle_id,
                        success=True,
                        details={
                            "receiver_id": receiver_id,
                            "communication_condition": condition.name,
                        },
                    )
            if applied_any:
                pending_coverage[vehicle_id].clear()
                pending_tasks[vehicle_id].clear()
                if task_receipts is not None:
                    task_receipts.pop(vehicle_id, None)
        decisions = type(decisions)(
            decisions.probe_decisions, tuple(ideal_decisions)
        )
    elif condition.name not in ("no-communication", "ideal"):
        proposals = []
        for vehicle_id, decision in decisions.long_decisions:
            if decision.action == LongAction.CANCEL_LONG:
                continue
            can_transmit = getattr(
                runtimes[vehicle_id], "can_transmit_energy", None
            )
            long_airtime_s = spec.long_page_bytes * 8.0 / spec.rate_bps
            if can_transmit is not None and not can_transmit(long_airtime_s):
                continue
            page = _build_long_page(
                vehicle_id,
                decision,
                now_s,
                evaluations,
                pending_coverage,
                pending_tasks,
                page_sequences,
                long_page_bytes=spec.long_page_bytes,
                confidence_threshold=confidence_threshold,
            )
            proposals.append(
                LongProposal(vehicle_id, page.kind, decision.priority, page)
            )
        ranked = sorted(
            proposals,
            key=lambda proposal: (-proposal.priority, proposal.sender_id),
        )
        selected = ranked[: spec.max_long_slots]
        rejected = tuple(
            (proposal.sender_id, "CAPACITY_EXHAUSTED")
            for proposal in ranked[spec.max_long_slots :]
        )
        reservations = tuple(
            LongReservation(
                sender_id=proposal.sender_id,
                slot_index=slot_index,
                action=proposal.action,
                priority=proposal.priority,
                recipients=tuple(
                    vehicle_id
                    for vehicle_id in sorted(evaluations)
                    if vehicle_id != proposal.sender_id
                ),
                page=proposal.page,
            )
            for slot_index, proposal in enumerate(selected)
        )
        reservation = ReservationResult(reservations, rejected)
        long_phase = deliver_long_pages(
            spec, probe_ack, reservations, positions, oracle
        )
        _schedule_link_attempts(spec, long_phase.outcomes, scheduled)
        for delivery in long_phase.deliveries:
            scheduled.append(
                (
                    delivery.arrived_at_s,
                    "page",
                    delivery.receiver_id,
                    delivery.page,
                    delivery.snr_db,
                )
            )
        successful_sources = {
            outcome.sender_id
            for outcome in long_phase.outcomes
            if outcome.success
        }
        for item in reservations:
            if item.sender_id in successful_sources:
                for delta in item.page.coverage_delta:
                    pending_coverage[item.sender_id].pop(delta.cell, None)
            runtimes[item.sender_id].consume_transmit_energy(
                spec.long_page_bytes * 8.0 / spec.rate_bps
            )
        _retire_delivered_tasks(
            reservations,
            long_phase.outcomes,
            evaluations,
            pending_tasks,
            receipt_state=task_receipts,
            required_receivers=(
                _TASK_RECEIPT_QUORUM if task_receipts is not None else 1
            ),
        )

    record(
        now_s,
        "SUPERFRAME_SCHEDULED",
        frame_index=frame_index,
        details={
            "probe_count": 0,
            "long_count": len(reservation.reservations),
            "collision_count": long_phase.collision_count,
            "communication_condition": condition.name,
        },
    )
    return (
        DistributedFrame(
            frame_index=frame_index,
            probe_ack=probe_ack,
            reservation=reservation,
            long_phase=long_phase,
            probe_decisions=decisions.probe_decisions,
            long_decisions=decisions.long_decisions,
            communication_condition=condition.name,
        ),
        tuple(scheduled),
        0,
    )


def _pack_rotating_task_page(pending, byte_budget, page_sequence):
    ordered = tuple(
        pending[key]
        for key in sorted(
            pending,
            key=lambda key: (
                -pending[key].severity,
                -pending[key].age_s,
                key,
            ),
        )
    )
    first_page, _ = pack_task_deltas(ordered, byte_budget)
    if not first_page:
        return (), 0
    offset = (
        (max(1, int(page_sequence)) - 1) * len(first_page)
    ) % len(ordered)
    rotated = ordered[offset:] + ordered[:offset]
    return pack_task_deltas(rotated, byte_budget)


def _build_long_page(
    vehicle_id,
    decision,
    now_s,
    evaluations,
    pending_coverage,
    pending_tasks,
    page_sequences,
    *, long_page_bytes=128, confidence_threshold=.8,
):
    page_sequences[vehicle_id] += 1
    coverage = tuple(
        pending_coverage[vehicle_id][cell]
        for cell in sorted(
            pending_coverage[vehicle_id],
            key=lambda cell: (
                -pending_coverage[vehicle_id][cell].information_value,
                cell,
            ),
        )[:8]
    )
    tasks, task_bytes = _pack_rotating_task_page(
        pending_tasks[vehicle_id],
        long_page_bytes - 40,
        page_sequences[vehicle_id],
    )
    coverage = coverage_summary_deltas(pending_coverage[vehicle_id],
        long_page_bytes - 40 - task_bytes, confidence_threshold, now_s)
    action = decision.action
    if action == LongAction.SEND_DELTA_PAGE and not coverage and not tasks:
        action = LongAction.SEND_STATE_PAGE
    evaluation = evaluations[vehicle_id]
    return LongPage(
        source_id=vehicle_id,
        sequence=page_sequences[vehicle_id],
        route_revision=evaluation.route_revision,
        page_index=0,
        page_count=1,
        kind=action,
        sampled_at_s=now_s,
        coverage_delta=coverage if action == LongAction.SEND_DELTA_PAGE else (),
        task_deltas=tasks if action == LongAction.SEND_DELTA_PAGE else (),
        state_delta=_state_delta(evaluation, now_s),
    )


def _apply_due_deliveries(
    pending,
    now_s,
    beliefs,
    last_success_s,
    record,
    communication_condition="probe-ack-long",
    pending_coverage=None,
    pending_tasks=None,
    closure_delivery_receipts=None,
    closure_task_receivers=None,
    coverage_sync_receiver_id=None,
):
    remaining = []
    for item in pending:
        arrival_s, _, kind, receiver_id, payload, snr_db = item
        if arrival_s > now_s + 1e-9:
            remaining.append(item)
            continue
        if kind == "link_attempt":
            beliefs[receiver_id].observe_link_attempt(payload)
            continue
        if kind == "probe":
            beliefs[receiver_id].receive_probe(payload, arrival_s, snr_db)
            record(
                arrival_s,
                "PROBE_RECEIVED",
                vehicle_id=payload.sender_id,
                success=True,
                details={
                    "receiver_id": receiver_id,
                    "sequence": payload.sequence,
                    "communication_condition": communication_condition,
                },
            )
            continue
        leader_confirmed_cells = set()
        new_sync_cells = set()
        if (
            pending_coverage is not None
            and coverage_sync_receiver_id is not None
            and receiver_id != coverage_sync_receiver_id
        ):
            receiver_coverage = beliefs[receiver_id].coverage
            leader_coverage = beliefs[coverage_sync_receiver_id].coverage
            leader_confirmed_cells = {
                delta.cell
                for delta in payload.coverage_delta
                if float(leader_coverage.confidence[delta.cell])
                >= leader_coverage.confidence_threshold
            }
            new_sync_cells = {
                delta.cell
                for delta in payload.coverage_delta
                if float(receiver_coverage.confidence[delta.cell])
                < receiver_coverage.confidence_threshold
                and delta.cell not in leader_confirmed_cells
            }
        result = beliefs[receiver_id].receive_page(payload, arrival_s)
        if (
            pending_coverage is not None
            and coverage_sync_receiver_id is not None
        ):
            if receiver_id == coverage_sync_receiver_id and result.applied:
                for delta in payload.coverage_delta:
                    for queue in pending_coverage.values():
                        queue.pop(delta.cell, None)
            elif receiver_id != coverage_sync_receiver_id:
                for cell in leader_confirmed_cells:
                    for queue in pending_coverage.values():
                        queue.pop(cell, None)
            if (
                receiver_id != coverage_sync_receiver_id
                and result.applied
                and new_sync_cells
            ):
                source_queue = pending_coverage[payload.source_id]
                relay_queue = pending_coverage[receiver_id]
                for delta in payload.coverage_delta:
                    if delta.cell in new_sync_cells:
                        source_queue.pop(delta.cell, None)
                        relay_queue[delta.cell] = delta
        if closure_delivery_receipts is not None:
            closure_delivery_receipts.update(
                task.key for task in payload.task_deltas
            )
        if closure_task_receivers is not None and result.applied:
            for task in payload.task_deltas:
                closure_task_receivers.setdefault(task.key, set()).add(
                    receiver_id
                )
        if pending_tasks is not None and result.updated_tasks:
            received_tasks = beliefs[receiver_id].snapshot(arrival_s).tasks
            for task_key in result.updated_tasks:
                if task_key.source_vehicle_id != receiver_id:
                    pending_tasks[receiver_id][task_key] = received_tasks[task_key]
        if result.applied:
            last_success_s[payload.source_id] = max(
                last_success_s[payload.source_id],
                arrival_s,
            )
        record(
            arrival_s,
            "LONG_PAGE_RECEIVED",
            vehicle_id=payload.source_id,
            success=True,
            details={
                "receiver_id": receiver_id,
                "sequence": payload.sequence,
                "sampled_at_s": payload.sampled_at_s,
                "success": True,
                "merge_reason": result.reason,
                "updated_cell_count": len(result.updated_cells),
                "updated_task_count": len(result.updated_tasks),
                "communication_condition": communication_condition,
            },
        )
        if (
            result.applied
            and payload.state_delta is not None
            and payload.state_delta.health == "FAULTED"
        ):
            record(
                arrival_s,
                "REMOTE_FAULT_OBSERVED",
                vehicle_id=payload.source_id,
                success=True,
                details={
                    "receiver_id": receiver_id,
                    "communication_condition": communication_condition,
                },
            )
    return remaining, 0


def _ack_view(vehicle_id: str, probe_ack: ProbeAckResult) -> AckView:
    ack_by_sender = {packet.sender_id: packet for packet in probe_ack.acks}
    own_ack = ack_by_sender.get(vehicle_id)
    if own_ack is None:
        return AckView((), False, float("-inf"))
    received = {
        outcome.sender_id: outcome
        for outcome in probe_ack.ack_outcomes
        if outcome.receiver_id == vehicle_id and outcome.success
    }
    reachable = tuple(
        sorted(
            sender_id
            for sender_id in received
            if vehicle_id in ack_by_sender[sender_id].received_probe_ids
        )
    )
    complete = set(own_ack.received_probe_ids).issubset(received)
    best_snr = max(
        (received[sender_id].snr_db for sender_id in reachable),
        default=0.0,
    )
    return AckView(reachable, complete, best_snr)


def _probe_decision(policy, fallback, observation):
    try:
        decision = policy.probe_action(observation)
        if not isinstance(decision, ProbeDecision):
            raise TypeError("probe policy returned an invalid decision")
        return decision, False
    except Exception:
        return fallback.safe_probe_action(observation), True


def _long_decision(policy, fallback, observation, ack_view):
    try:
        decision = policy.long_action(observation, ack_view)
        if not isinstance(decision, LongDecision):
            raise TypeError("long policy returned an invalid decision")
        return decision, False
    except Exception:
        return fallback.long_action(observation, ack_view), True


def _event_triggered_long_decision(
    decision,
    *,
    has_coverage,
    has_tasks,
):
    if decision.action == LongAction.CANCEL_LONG:
        return decision
    if has_coverage or has_tasks:
        return decision
    return LongDecision(
        LongAction.CANCEL_LONG,
        0,
        0.0,
        "NO_LONG_TRIGGER",
    )


def _state_delta(evaluation: VehicleEvaluation, sampled_at_s: float) -> StateDelta:
    return StateDelta(
        position_x=evaluation.estimated_position.x,
        position_y=evaluation.estimated_position.y,
        heading_rad=evaluation.heading_rad,
        energy_wh=evaluation.energy_wh,
        health=evaluation.status,
        sampled_at_s=float(sampled_at_s),
    )


def _physical_current_version(scenario, now_s):
    """Increment on each current-pulse boundary observed by ``now_s``."""
    version = 0
    for event in scenario.events:
        if event.kind != "current_pulse":
            continue
        version += int(event.start_s <= now_s)
        version += int(event.end_s is not None and event.end_s <= now_s)
    return version


def _task_from_cells(
    source_id,
    route_revision,
    block_sequence,
    cells,
    grid,
    age_s,
    source_health="",
    source_sampled_at_s=0.0,
):
    centers = [grid.cell_center(*cell) for cell in cells]
    return TaskDelta(
        key=TaskKey(source_id, route_revision, block_sequence),
        centroid_x=sum(point.x for point in centers) / len(centers),
        centroid_y=sum(point.y for point in centers) / len(centers),
        area_m2=len(cells) * grid.resolution_m**2,
        age_s=age_s,
        severity=3,
        information_value=1.0,
        cell_bitmap_hex=encode_task_cells(cells),
        source_health=source_health,
        source_sampled_at_s=float(source_sampled_at_s),
    )


def _partition_released_cells(cells, maximum_cells=64):
    """Return deterministic connected task blocks with a bounded cell count."""
    if not isinstance(maximum_cells, int) or isinstance(maximum_cells, bool) or maximum_cells <= 0:
        raise ValueError("maximum_cells must be a positive integer")
    remaining = set(cells)
    blocks = []
    while remaining:
        seed = min(remaining)
        remaining.remove(seed)
        block = [seed]
        frontier = []

        def add_neighbors(cell):
            row, column = cell
            for neighbor in (
                (row - 1, column),
                (row, column - 1),
                (row, column + 1),
                (row + 1, column),
            ):
                if neighbor in remaining and neighbor not in frontier:
                    frontier.append(neighbor)
            frontier.sort()

        add_neighbors(seed)
        while frontier and len(block) < maximum_cells:
            cell = frontier.pop(0)
            if cell not in remaining:
                continue
            remaining.remove(cell)
            block.append(cell)
            add_neighbors(cell)
        blocks.append(tuple(block))
    return tuple(blocks)


def _partition_released_task_strips(cells, scenario, grid, sweep_angle_deg):
    return partition_task_strips(
        cells,
        grid.resolution_m,
        min(vehicle.sonar_swath_m for vehicle in scenario.vehicles),
        scenario.acoustic_protocol.long_page_bytes - 40,
        sweep_angle_deg,
        maximum_cells=_TAKEOVER_TASK_CELL_LIMIT,
        connectivity_cells=cells,
    )


def _closure_fault_is_known(view):
    if any(
        neighbor.state is not None and neighbor.state.health == "FAULTED"
        for neighbor in view.neighbors.values()
    ):
        return True
    return any(
        getattr(task, "source_health", "") == "FAULTED"
        for task in view.tasks.values()
    )


def _closure_leader_id(views, evaluations, grid, *, confidence_threshold):
    """Elect an informed AUV that can still reach a healthy teammate."""
    candidates = []
    for vehicle_id in sorted(views):
        evaluation = evaluations.get(vehicle_id)
        if evaluation is None or evaluation.status not in {
            "ACTIVE",
            "HOLDING",
            "COMPLETED",
        }:
            continue
        if _closure_fault_is_known(views[vehicle_id]):
            covered_count = int(
                (
                    views[vehicle_id].coverage_confidence[grid.free_mask]
                    >= confidence_threshold
                ).sum()
            )
            healthy_neighbor_count = sum(
                neighbor.state is not None
                and neighbor.state.health != "FAULTED"
                and float(getattr(neighbor, "information_age_s", 0.0))
                <= _CLOSURE_NEIGHBOR_FRESHNESS_S
                for neighbor in views[vehicle_id].neighbors.values()
            )
            candidates.append(
                (
                    healthy_neighbor_count == 0,
                    -covered_count,
                    -healthy_neighbor_count,
                    vehicle_id,
                )
            )
    return None if not candidates else min(candidates)[3]


def _closure_sync_leader_id(
    target_id,
    views,
    evaluations,
    grid,
    *,
    confidence_threshold,
):
    """Keep the synchronization target while it remains operational."""
    target_view = views.get(target_id)
    target_evaluation = evaluations.get(target_id)
    if (
        target_view is not None
        and target_evaluation is not None
        and target_evaluation.status
        in {"ACTIVE", "HOLDING", "RETURNING", "COMPLETED"}
        and _closure_fault_is_known(target_view)
    ):
        return target_id
    return _closure_leader_id(
        views,
        evaluations,
        grid,
        confidence_threshold=confidence_threshold,
    )


def _closure_wave_blocks(
    residual_cells,
    scenario,
    grid,
    route,
    evaluations,
    now_s=0.0,
    *,
    reserve_urgent=True,
    free_space=None,
):
    exact_wave_capacity = (
        _CLOSURE_WAVE_TASK_LIMIT
        * scenario.coverage_planner.exact_cell_limit
    )
    closure_block_limit = scenario.coverage_planner.exact_cell_limit
    if len(residual_cells) > exact_wave_capacity:
        closure_block_limit = min(
            _TAKEOVER_TASK_CELL_LIMIT,
            max(
                scenario.coverage_planner.exact_cell_limit,
                math.ceil(
                    len(residual_cells)
                    / (_CLOSURE_WAVE_TASK_LIMIT + 1)
                ),
            ),
        )
    blocks = partition_task_strips(
        residual_cells,
        grid.resolution_m,
        min(vehicle.sonar_swath_m for vehicle in scenario.vehicles),
        scenario.acoustic_protocol.long_page_bytes - 40,
        route.sweep_angle_deg,
        maximum_cells=closure_block_limit,
        connectivity_cells=residual_cells,
    )
    specs = {vehicle.id: vehicle for vehicle in scenario.vehicles}
    energy_profiles = {}

    def energy_profile(block):
        block = tuple(block)
        cached = energy_profiles.get(block)
        if cached is not None:
            return cached
        feasible_margins_wh = {}
        for vehicle_id, evaluation in evaluations.items():
            if evaluation.status not in {"ACTIVE", "HOLDING", "COMPLETED"}:
                continue
            vehicle = specs.get(vehicle_id)
            if vehicle is None:
                continue
            available_energy_wh = getattr(evaluation, "energy_wh", None)
            if (
                available_energy_wh is None
                or not math.isfinite(float(available_energy_wh))
            ):
                feasible_margins_wh[vehicle_id] = math.inf
                continue
            energy_lower_bound_wh = _task_recovery_energy_lower_bound_wh(
                block,
                evaluation,
                vehicle,
                scenario,
                grid,
                now_s,
                require_recovery=False,
            )
            margin_wh = float(available_energy_wh) - energy_lower_bound_wh
            if margin_wh >= -1e-9:
                feasible_margins_wh[vehicle_id] = max(0.0, margin_wh)
        profile = (
            len(feasible_margins_wh),
            max(feasible_margins_wh.values(), default=math.inf),
            frozenset(feasible_margins_wh),
        )
        energy_profiles[block] = profile
        return profile

    def has_energy_feasible_bidder(block):
        feasible_bidder_count, _, _ = energy_profile(block)
        return feasible_bidder_count > 0

    access_profiles = {}

    def access_profile(block):
        block = tuple(block)
        cached = access_profiles.get(block)
        if cached is not None:
            return cached
        if free_space is None:
            profile = (0, 0)
        else:
            full_direct_count = 0
            entry_direct_count = 0
            _, _, feasible_vehicle_ids = energy_profile(block)
            for vehicle_id in feasible_vehicle_ids:
                observable, direct_entry, direct_recovery = (
                    _task_access_signature(
                        block,
                        evaluations[vehicle_id],
                        specs[vehicle_id],
                        free_space,
                        grid,
                    )
                )
                if observable and direct_entry:
                    entry_direct_count += 1
                    if direct_recovery:
                        full_direct_count += 1
            profile = (full_direct_count, entry_direct_count)
        access_profiles[block] = profile
        return profile

    def access_priority(block):
        full_direct_count, entry_direct_count = access_profile(block)
        return (
            full_direct_count == 0,
            entry_direct_count == 0,
            -full_direct_count,
            -entry_direct_count,
        )

    blocks = tuple(
        micro_block
        for block in blocks
        for micro_block in (
            (block,)
            if len(block) <= 2
            or (len(block) != 3 and has_energy_feasible_bidder(block))
            else _partition_released_cells(block, maximum_cells=2)
        )
    )

    estimated_costs = {}

    def estimated_cost(block):
        block = tuple(block)
        cached = estimated_costs.get(block)
        if cached is not None:
            return cached
        centers = tuple(grid.cell_center(*cell) for cell in block)
        centroid_x = sum(point.x for point in centers) / len(centers)
        centroid_y = sum(point.y for point in centers) / len(centers)
        candidates = []
        _, _, feasible_vehicle_ids = energy_profile(block)
        for vehicle_id, evaluation in evaluations.items():
            if evaluation.status not in {"ACTIVE", "HOLDING", "COMPLETED"}:
                continue
            if vehicle_id not in feasible_vehicle_ids:
                continue
            vehicle = specs[vehicle_id]
            travel_m = math.hypot(
                evaluation.estimated_position.x - centroid_x,
                evaluation.estimated_position.y - centroid_y,
            )
            scan_m = (
                len(block)
                * grid.resolution_m**2
                / max(vehicle.sonar_swath_m, grid.resolution_m)
            )
            energy_risk = vehicle.reserve_energy_wh / max(
                float(getattr(evaluation, "energy_wh", 0.0)),
                1e-9,
            )
            candidates.append(
                (travel_m + scan_m) / vehicle.speed_mps
                + scenario.acoustic_protocol.superframe_s * energy_risk
            )
        cost = min(candidates, default=math.inf)
        estimated_costs[block] = cost
        return cost

    boundary_cell_counts = {}

    def boundary_cell_count(block):
        block = tuple(block)
        if block not in boundary_cell_counts:
            boundary_cell_counts[block] = sum(
                not bool(grid.navigable_mask[cell]) for cell in block
            )
        return boundary_cell_counts[block]

    def closure_priority(block):
        feasible_bidder_count, best_energy_margin_wh, _ = energy_profile(block)
        difficult_cell_count = boundary_cell_count(block)
        cost = estimated_cost(block)
        return (
            feasible_bidder_count == 0,
            *access_priority(block),
            difficult_cell_count == 0,
            best_energy_margin_wh,
            feasible_bidder_count if feasible_bidder_count else math.inf,
            cost / max(len(block), 1),
            cost,
            tuple(block),
        )

    efficiency_ordered = sorted(
        blocks,
        key=lambda block: (
            not has_energy_feasible_bidder(block),
            *access_priority(block),
            estimated_cost(block) / max(len(block), 1),
            estimated_cost(block),
            tuple(block),
        ),
    )
    if efficiency_ordered and reserve_urgent:
        urgent = min(efficiency_ordered, key=closure_priority)
        ordered = [urgent] + [
            block for block in efficiency_ordered if block != urgent
        ]
    else:
        ordered = efficiency_ordered
    return tuple(ordered[:_CLOSURE_WAVE_TASK_LIMIT])


def _closure_blocked_task_keys(state, pending_tasks, task_receipts):
    blocked = set(state.quarantined_task_keys)
    if not state.active or state.leader_id is None:
        return blocked
    leader_pending = pending_tasks.get(state.leader_id, {})
    leader_receipts = task_receipts.get(state.leader_id, {})
    for key in state.active_task_keys:
        delivered = (
            key in state.disseminated_task_keys
            or bool(leader_receipts.get(key))
            or key not in leader_pending
        )
        if not delivered:
            blocked.add(key)
    return blocked


def _closure_wave_timed_out(
    state,
    leases,
    frame_index,
    *,
    pending_tasks=None,
    covered_count=None,
):
    if not state.active_task_keys:
        return False
    if covered_count is not None:
        covered_count = int(covered_count)
        if (
            state.wave_last_progress_frame < 0
            or covered_count > state.wave_last_covered_count
        ):
            state.wave_last_covered_count = covered_count
            state.wave_last_progress_frame = int(frame_index)
        elif (
            int(frame_index) - state.wave_last_progress_frame
            >= _CLOSURE_NO_PROGRESS_FRAMES
        ):
            return True
    age_frames = frame_index - state.wave_created_frame
    has_active_lease = any(
        leases.get(key) is not None and leases[key].status == "ACTIVE"
        for key in state.active_task_keys
    )
    if has_active_lease:
        return False
    all_tasks_disseminated = all(
        len(state.task_receiver_ids.get(key, ()))
        >= _CLOSURE_TASK_RECEIVER_QUORUM
        for key in state.active_task_keys
    )
    all_tasks_considered = all(
        key in state.considered_task_keys for key in state.active_task_keys
    )
    all_tasks_energy_infeasible = all(
        key in state.energy_infeasible_task_keys
        for key in state.active_task_keys
    )
    if (
        age_frames >= _CLOSURE_WAVE_SETTLE_FRAMES
        and all_tasks_energy_infeasible
    ):
        return True
    if (
        age_frames >= _CLOSURE_WAVE_TIMEOUT_FRAMES
        and all_tasks_disseminated
        and all_tasks_considered
    ):
        return True
    return (
        age_frames >= _CLOSURE_ACTIVE_GRACE_FRAMES
        and (all_tasks_disseminated or all_tasks_considered)
    )


def _closure_sync_ready(
    state,
    frame_index,
    pending_coverage,
    *,
    leader_covered_count,
    rendezvous_complete,
    pending_tolerance_count=_CLOSURE_WAVE_TASK_LIMIT * 6,
):
    if frame_index < state.sync_minimum_frame:
        return False
    pending_count = sum(len(queue) for queue in pending_coverage.values())
    if pending_count == 0 or frame_index >= state.sync_until_frame:
        return True
    if pending_count > max(0, int(pending_tolerance_count)):
        return False
    if not rendezvous_complete:
        return False
    if leader_covered_count != state.sync_last_covered_count:
        state.sync_last_covered_count = leader_covered_count
        state.sync_stable_frame_count = 0
        return False
    state.sync_stable_frame_count += 1
    return state.sync_stable_frame_count >= _CLOSURE_SYNC_STABLE_FRAMES


def _closure_recently_connected_vehicle_ids(views, leader_id):
    adjacency = {vehicle_id: set() for vehicle_id in views}
    for vehicle_id, view in views.items():
        for neighbor_id, neighbor in view.neighbors.items():
            if (
                neighbor.state is None
                or float(getattr(neighbor, "information_age_s", math.inf))
                > _CLOSURE_NEIGHBOR_FRESHNESS_S
            ):
                continue
            adjacency.setdefault(vehicle_id, set()).add(neighbor_id)
            adjacency.setdefault(neighbor_id, set()).add(vehicle_id)
    connected = {leader_id}
    frontier = [leader_id]
    while frontier:
        vehicle_id = frontier.pop()
        for neighbor_id in adjacency.get(vehicle_id, ()):
            if neighbor_id in connected:
                continue
            connected.add(neighbor_id)
            frontier.append(neighbor_id)
    return connected


def _closure_rendezvous_has_information_value(
    pending_count,
    scenario,
    *,
    sync_completed,
    missing_task_count=0,
):
    """Always establish initial contact; value-gate later information returns."""
    if not sync_completed:
        return True
    if int(missing_task_count) > 0:
        return True
    wave_capacity = (
        _CLOSURE_WAVE_TASK_LIMIT
        * scenario.coverage_planner.exact_cell_limit
    )
    return int(pending_count) > wave_capacity


def _closure_rendezvous_candidates(
    grid,
    leader_position,
    holder_position,
    vehicle,
    energy_wh,
    max_range_m,
    *,
    free_space=None,
):
    rendezvous_range_m = (
        _CLOSURE_RENDEZVOUS_RANGE_FRACTION * max_range_m
    )
    usable_energy_wh = max(
        energy_wh - vehicle.reserve_energy_wh,
        1e-9,
    )
    candidates = []
    for raw_row, raw_column in zip(*grid.navigable_mask.nonzero()):
        cell = (int(raw_row), int(raw_column))
        target = grid.cell_center(*cell)
        leader_distance_m = math.hypot(
            target.x - leader_position.x,
            target.y - leader_position.y,
        )
        if leader_distance_m > rendezvous_range_m + 1e-9:
            continue
        holder_distance_m = math.hypot(
            target.x - holder_position.x,
            target.y - holder_position.y,
        )
        recovery_distance_m = math.hypot(
            target.x - vehicle.recovery.x,
            target.y - vehicle.recovery.y,
        )
        recovery_cycle_distance_m = (
            holder_distance_m + recovery_distance_m
        )
        travel_energy_fraction = (
            recovery_cycle_distance_m
            * vehicle.distance_energy_wh_per_m
            / usable_energy_wh
        )
        direct_path_blocked = False
        if free_space is not None:
            direct_path_blocked = not free_space.navigable.covers(
                LineString(
                    (
                        (holder_position.x, holder_position.y),
                        (target.x, target.y),
                    )
                )
            )
        candidates.append(
            (
                direct_path_blocked,
                travel_energy_fraction,
                recovery_cycle_distance_m,
                holder_distance_m,
                leader_distance_m,
                cell,
            )
        )
    return tuple(
        item[-1]
        for item in sorted(candidates)[
            :_CLOSURE_RENDEZVOUS_CANDIDATE_LIMIT
        ]
    )


def _rendezvous_hold_command(
    command,
    target,
    leader_position,
    max_range_m,
):
    """Stop at the outbound rendezvous and retain the certified return leg."""
    if not command.waypoints:
        return None
    first_unexecuted = min(
        max(0, int(command.executed_prefix_length)),
        len(command.waypoints) - 1,
    )
    candidates = []
    for index in range(first_unexecuted, len(command.waypoints)):
        waypoint = command.waypoints[index]
        leader_distance_m = math.hypot(
            waypoint.x - leader_position.x,
            waypoint.y - leader_position.y,
        )
        if leader_distance_m > max_range_m + 1e-9:
            continue
        target_distance_m = math.hypot(
            waypoint.x - target.x,
            waypoint.y - target.y,
        )
        candidates.append((target_distance_m, index))
    if not candidates:
        return None
    rendezvous_index = min(candidates)[1]
    active_waypoints = tuple(command.waypoints[: rendezvous_index + 1])
    recovery_waypoints = (
        _deduplicate_local_path(
            tuple(command.waypoints[rendezvous_index:])
            + tuple(command.recovery_waypoints)
        )
        if command.require_recovery
        else ()
    )
    return replace(
        command,
        waypoints=active_waypoints,
        assigned_cells=(),
        recovery_waypoints=recovery_waypoints,
        coverage_critical_waypoints=(),
    )


def _direct_rendezvous_plan(
    scenario,
    now_s,
    current_mps,
    vehicle,
    evaluation,
    route,
    target,
    free_space,
    grid,
):
    """Build a lightweight safe rendezvous after the full planner times out."""
    start = evaluation.estimated_position
    try:
        inbound_suffix = _safe_connector(
            start,
            target,
            free_space,
            grid,
            {},
        )
    except SimulationError:
        return None
    inbound = _deduplicate_local_path((start,) + tuple(inbound_suffix))
    try:
        cost = evaluate_path_cost(
            inbound,
            vehicle,
            current_mps,
            0.0,
            initial_heading_rad=evaluation.heading_rad,
        )
    except (SimulationError, ValueError):
        return None
    required_energy_wh = (
        cost.total_energy_wh
        + vehicle.reserve_energy_wh
        + _execution_energy_allowance_wh(scenario, vehicle, now_s)
    )
    if evaluation.energy_wh + 1e-9 < required_energy_wh:
        return None
    prefix_length = min(
        max(0, int(evaluation.waypoint_index)),
        len(route.waypoints),
    )
    waypoints = _deduplicate_local_path(
        tuple(route.waypoints[:prefix_length]) + inbound
    )
    command = PathCommand(
        vehicle.id,
        int(evaluation.route_revision) + 1,
        waypoints,
        (),
        prefix_length,
        (),
        (),
        False,
    )
    return _DirectRendezvousPlan(
        command=command,
        incremental_cost=cost.duration_s + cost.total_energy_wh,
        modified_path_length_m=cost.distance_m,
    )


def _hold_connected_sync_participants(
    scenario,
    now_s,
    runtimes,
    views,
    evaluations,
    pending_coverage,
    route_books,
    leader_id,
    record,
):
    """Keep informed peers in range while closure summaries are exchanged."""
    connected_vehicle_ids = _closure_recently_connected_vehicle_ids(
        views,
        leader_id,
    )
    held = []
    for vehicle_id in sorted(connected_vehicle_ids):
        if vehicle_id == leader_id or not pending_coverage.get(vehicle_id):
            continue
        evaluation = evaluations.get(vehicle_id)
        runtime = runtimes.get(vehicle_id)
        route = route_books.get(vehicle_id)
        if (
            evaluation is None
            or runtime is None
            or route is None
            or evaluation.status not in {"ACTIVE", "HOLDING"}
            or not bool(getattr(runtime, "initial_route_finished", False))
        ):
            continue
        prefix_length = min(
            max(0, int(evaluation.waypoint_index)),
            len(route.waypoints),
        )
        hold_waypoints = _deduplicate_local_path(
            tuple(route.waypoints[:prefix_length])
            + (evaluation.estimated_position,)
        )
        command = PathCommand(
            vehicle_id,
            int(evaluation.route_revision) + 1,
            hold_waypoints,
            (),
            prefix_length,
            (),
            (),
            False,
        )
        if not runtime.apply_path_command(command):
            continue
        route_books[vehicle_id] = route_after_command(route, command)
        held.append(vehicle_id)
        record(
            now_s,
            "CLOSURE_SYNC_PARTICIPANT_HELD",
            vehicle_id=vehicle_id,
            success=True,
            details={
                "leader_id": leader_id,
                "pending_summary_count": len(pending_coverage[vehicle_id]),
                "route_revision": command.route_revision,
            },
        )
    return tuple(held)


def _start_isolated_sync_returns(
    scenario,
    now_s,
    current_mps,
    runtimes,
    beliefs,
    views,
    evaluations,
    pending_coverage,
    route_books,
    policy,
    free_space,
    grid,
    record,
    state,
    replan_accounting,
    *,
    lattice_registry=None,
    reverse_adjacency_registry=None,
):
    if not state.active:
        return ()
    leader_id = state.leader_id
    leader_evaluation = evaluations.get(leader_id)
    if leader_id is None or leader_evaluation is None:
        return ()
    connected_vehicle_ids = _closure_recently_connected_vehicle_ids(
        views,
        leader_id,
    )
    specs = {vehicle.id: vehicle for vehicle in scenario.vehicles}
    frame_index = int(
        round(now_s / scenario.acoustic_protocol.superframe_s)
    )
    started = []
    for vehicle_id in sorted(pending_coverage):
        if vehicle_id == leader_id:
            continue
        pending_summary_count = len(pending_coverage[vehicle_id])
        vehicle_tasks = getattr(views.get(vehicle_id), "tasks", {})
        missing_task_count = sum(
            key not in vehicle_tasks for key in state.active_task_keys
        )
        if not _closure_rendezvous_has_information_value(
            pending_summary_count,
            scenario,
            sync_completed=state.sync_completed,
            missing_task_count=missing_task_count,
        ):
            continue
        evaluation = evaluations.get(vehicle_id)
        view = views.get(vehicle_id)
        if (
            evaluation is None
            or evaluation.status != "COMPLETED"
            or view is None
        ):
            continue
        route_revision = getattr(evaluation, "route_revision", None)
        if route_revision is None:
            continue
        attempt_key = (
            vehicle_id,
            route_revision,
            leader_id,
        )
        if attempt_key in state.sync_return_attempted_routes:
            continue
        if vehicle_id in connected_vehicle_ids:
            continue
        state.sync_return_attempted_routes.add(attempt_key)
        planning_started = time.perf_counter()
        failure_code = "NO_RENDEZVOUS_CELL"
        selected_cell = None
        selected_plan = None
        selected_direct_fallback = False
        vehicle = specs[vehicle_id]
        candidates = _closure_rendezvous_candidates(
            grid,
            leader_evaluation.estimated_position,
            evaluation.estimated_position,
            vehicle,
            evaluation.energy_wh,
            scenario.acoustic_protocol.max_range_m,
            free_space=free_space,
        )
        planning_deadline = (
            time.monotonic()
            + scenario.coverage_planner.local_replan_budget_s
        )
        for candidate_index, cell in enumerate(candidates):
            task = _task_from_cells(
                leader_id,
                leader_evaluation.route_revision,
                frame_index * _CLOSURE_RENDEZVOUS_CANDIDATE_LIMIT
                + candidate_index,
                (cell,),
                grid,
                0.0,
                "COMPLETED",
                now_s,
            )
            replan_accounting["local_replan_request_count"] += 1
            rejected_codes = []
            plan = None
            direct_fallback = False
            try:
                plan = build_bid_plan(
                    task,
                    (cell,),
                    vehicle,
                    evaluation,
                    route_books[vehicle_id],
                    beliefs[vehicle_id],
                    scenario,
                    free_space,
                    grid,
                    policy,
                    frame_index,
                    on_replan_rejected=rejected_codes.append,
                    lattice_registry=lattice_registry,
                    reverse_adjacency_registry=(
                        reverse_adjacency_registry
                    ),
                    physical_current_version=_physical_current_version(
                        scenario, now_s
                    ),
                    ranking_current_version=(
                        _physical_current_version(scenario, now_s)
                        if scenario.coverage_planner.use_current_cost
                        else 0
                    ),
                    deadline_monotonic_s=planning_deadline,
                    force_fast_sweep=True,
                    allow_certified_recovery_rejoin=True,
                    allow_hybrid_connector=False,
                )
            except SimulationError as error:
                failure_code = error.code
                if error.code == "LOCAL_REPLAN_DEADLINE_EXHAUSTED":
                    replan_accounting[
                        "local_replan_deadline_exhaustion_count"
                    ] += 1
                    target = grid.cell_center(*cell)
                    plan = _direct_rendezvous_plan(
                        scenario,
                        now_s,
                        current_mps,
                        vehicle,
                        evaluation,
                        route_books[vehicle_id],
                        target,
                        free_space,
                        grid,
                    )
                    direct_fallback = plan is not None
                if plan is None:
                    if time.monotonic() >= planning_deadline:
                        break
                    continue
            if plan is None:
                failure_code = (
                    rejected_codes[-1]
                    if rejected_codes
                    else "NO_FEASIBLE_RENDEZVOUS_PLAN"
                )
                continue
            target = grid.cell_center(*cell)
            hold_command = _rendezvous_hold_command(
                plan.command,
                target,
                leader_evaluation.estimated_position,
                scenario.acoustic_protocol.max_range_m,
            )
            if hold_command is None:
                failure_code = "RENDEZVOUS_TERMINAL_OUT_OF_RANGE"
                continue
            if not runtimes[vehicle_id].apply_path_command(hold_command):
                failure_code = "RENDEZVOUS_COMMAND_REJECTED"
                continue
            route_books[vehicle_id] = route_after_command(
                route_books[vehicle_id],
                hold_command,
            )
            selected_cell = cell
            selected_plan = replace(plan, command=hold_command)
            selected_direct_fallback = direct_fallback
            break

        planning_runtime_s = time.perf_counter() - planning_started
        if selected_plan is not None:
            target = grid.cell_center(*selected_cell)
            terminal = selected_plan.command.waypoints[-1]
            state.sync_return_attempted_routes.add((
                vehicle_id,
                selected_plan.command.route_revision,
                leader_id,
            ))
            state.sync_return_vehicle_ids.add(vehicle_id)
            started.append(vehicle_id)
            record(
                now_s,
                "CLOSURE_SYNC_RENDEZVOUS_STARTED",
                frame_index=frame_index,
                vehicle_id=vehicle_id,
                success=True,
                details={
                    "leader_id": leader_id,
                    "pending_summary_count": pending_summary_count,
                    "missing_task_count": missing_task_count,
                    "target_cell": selected_cell,
                    "target_x_m": target.x,
                    "target_y_m": target.y,
                    "leader_distance_m": math.hypot(
                        terminal.x
                        - leader_evaluation.estimated_position.x,
                        terminal.y
                        - leader_evaluation.estimated_position.y,
                    ),
                    "planning_runtime_s": planning_runtime_s,
                    "remaining_energy_wh": evaluation.energy_wh,
                    "incremental_cost": selected_plan.incremental_cost,
                    "modified_path_length_m": (
                        selected_plan.modified_path_length_m
                    ),
                    "direct_deadline_fallback": selected_direct_fallback,
                },
            )
            continue

        record(
            now_s,
            "CLOSURE_SYNC_RENDEZVOUS_REJECTED",
            frame_index=frame_index,
            vehicle_id=vehicle_id,
            success=False,
            details={
                "leader_id": leader_id,
                "pending_summary_count": pending_summary_count,
                "missing_task_count": missing_task_count,
                "failure_code": failure_code,
                "candidate_count": len(candidates),
                "planning_runtime_s": planning_runtime_s,
                "remaining_energy_wh": evaluation.energy_wh,
            },
        )
        accepted = runtimes[vehicle_id].begin_communication_return(current_mps)
        record(
            now_s,
            (
                "CLOSURE_SYNC_RETURN_STARTED"
                if accepted
                else "CLOSURE_SYNC_RETURN_REJECTED"
            ),
            vehicle_id=vehicle_id,
            success=accepted,
            details={"pending_summary_count": pending_summary_count},
        )
        if accepted:
            state.sync_return_vehicle_ids.add(vehicle_id)
            started.append(vehicle_id)
    return tuple(started)


def _retire_closure_wave(
    state,
    pending_tasks,
    task_receipts,
    leases,
    lease_execution_cells,
    lease_motion_state,
    frame_index,
    *,
    reissue=False,
):
    for key in state.active_task_keys:
        state.terminal_hold_task_keys.discard(key)
        state.considered_task_keys.discard(key)
        state.energy_infeasible_task_keys.discard(key)
        if reissue:
            for cells, cached_key in tuple(state.task_keys_by_cells.items()):
                if cached_key == key:
                    state.task_keys_by_cells.pop(cells, None)
        state.quarantined_task_keys.add(key)
        state.disseminated_task_keys.discard(key)
        state.task_receiver_ids.pop(key, None)
        for queue in pending_tasks.values():
            queue.pop(key, None)
        for receipts in task_receipts.values():
            receipts.pop(key, None)
        for sender_id in tuple(task_receipts):
            if not task_receipts[sender_id]:
                task_receipts.pop(sender_id, None)
        lease_execution_cells.pop(key, None)
        lease_motion_state.pop(key, None)
        lease = leases.get(key)
        if lease is not None and lease.status != "COMPLETED":
            leases[key] = replace(
                lease,
                winner_id=None,
                score=0.0,
                revision=lease.revision + 1,
                updated_frame=frame_index,
                expires_frame=frame_index,
                status="RETIRED",
            )
    state.active_task_keys = ()


def _closure_task_source_vehicle_id(
    block_cells,
    task_cells,
    evaluations,
    leader_id,
):
    block_cell_set = set(block_cells)
    fault_cells_by_source = {}
    for key, cells in task_cells.items():
        evaluation = evaluations.get(key.source_vehicle_id)
        if evaluation is None or evaluation.status != "FAULTED":
            continue
        fault_cells_by_source.setdefault(
            key.source_vehicle_id, set()
        ).update(cells)
    contained_sources = sorted(
        source_id
        for source_id, cells in fault_cells_by_source.items()
        if block_cell_set <= cells
    )
    return contained_sources[0] if contained_sources else leader_id


def _closure_tail_can_aggregate(residual_cells, grid):
    cells = {tuple(cell) for cell in residual_cells}
    if not cells or any(not bool(grid.navigable_mask[cell]) for cell in cells):
        return False
    reachable = {min(cells)}
    frontier = list(reachable)
    while frontier:
        row, column = frontier.pop()
        for neighbor in (
            (row - 1, column),
            (row, column - 1),
            (row, column + 1),
            (row + 1, column),
        ):
            if neighbor in cells and neighbor not in reachable:
                reachable.add(neighbor)
                frontier.append(neighbor)
    return reachable == cells


def _publish_closure_wave(
    scenario,
    now_s,
    evaluations,
    beliefs,
    task_cells,
    route_books,
    pending_tasks,
    block_sequences,
    grid,
    record,
    state,
    *,
    free_space=None,
):
    leader_id = state.leader_id
    if leader_id is None:
        return
    views = {
        vehicle_id: belief.snapshot(now_s)
        for vehicle_id, belief in beliefs.items()
    }
    leader_view = views[leader_id]
    residual_cells = tuple(
        tuple(int(value) for value in cell)
        for cell in zip(*(
            grid.free_mask
            & (
                leader_view.coverage_confidence
                < scenario.environment.confidence_threshold
            )
        ).nonzero())
    )
    if not residual_cells:
        return
    candidate_cells = tuple(
        cell for cell in residual_cells if cell not in state.deferred_cells
    )
    deferred_cycle_exhausted = not candidate_cells
    if not candidate_cells:
        state.deferred_cells.clear()
        candidate_cells = residual_cells
    free_cell_count = int(grid.free_mask.sum())
    local_coverage_ratio = 1.0 - len(residual_cells) / free_cell_count
    connected_vehicle_ids = _closure_recently_connected_vehicle_ids(
        views,
        leader_id,
    )
    connected_evaluations = {
        vehicle_id: evaluation
        for vehicle_id, evaluation in evaluations.items()
        if vehicle_id in connected_vehicle_ids
    }
    aggregate_tail = (
        deferred_cycle_exhausted
        and len(residual_cells)
        <= 2 * scenario.coverage_planner.exact_cell_limit
        and _closure_tail_can_aggregate(residual_cells, grid)
    )
    if aggregate_tail:
        blocks = (tuple(sorted(residual_cells)),)
    else:
        blocks = _closure_wave_blocks(
            candidate_cells,
            scenario,
            grid,
            route_books[leader_id],
            connected_evaluations,
            now_s,
            reserve_urgent=(
                local_coverage_ratio >= _TAIL_CLOSURE_COVERAGE_GATE
            ),
            free_space=free_space,
        )
    tasks = []
    for block in blocks:
        block_cells = tuple(sorted(block))
        source_vehicle_id = _closure_task_source_vehicle_id(
            block_cells,
            task_cells,
            evaluations,
            leader_id,
        )
        source_evaluation = evaluations[source_vehicle_id]
        task_key = state.task_keys_by_cells.get(block_cells)
        if (
            task_key is None
            or task_key.source_vehicle_id != source_vehicle_id
        ):
            task = _task_from_cells(
                source_vehicle_id,
                source_evaluation.route_revision,
                block_sequences[source_vehicle_id],
                block_cells,
                grid,
                0.0,
                source_evaluation.status,
                now_s,
            )
            block_sequences[source_vehicle_id] += 1
            state.task_keys_by_cells[block_cells] = task.key
        else:
            task = _task_from_cells(
                task_key.source_vehicle_id,
                task_key.source_route_revision,
                task_key.block_sequence,
                block_cells,
                grid,
                0.0,
                source_evaluation.status,
                now_s,
            )
            state.quarantined_task_keys.discard(task.key)
        pending_tasks[leader_id][task.key] = task
        task_cells[task.key] = block_cells
        tasks.append(task)
        record(
            now_s,
            "TASK_BLOCK_CREATED",
            vehicle_id=leader_id,
            details={
                "task_key": (
                    f"{task.key.source_vehicle_id}:"
                    f"{task.key.source_route_revision}:"
                    f"{task.key.block_sequence}"
                ),
                "cell_count": len(block),
                "closure_wave": state.wave_index + 1,
            },
        )
    if not tasks:
        return
    state.deferred_cells.update(
        cell for task in tasks for cell in task_cells[task.key]
    )
    beliefs[leader_id].observe_local(
        LocalObservation(
            owner_id=leader_id,
            sampled_at_s=now_s,
            coverage_delta=(),
            state_delta=None,
            task_deltas=tuple(tasks),
        )
    )
    state.wave_index += 1
    state.wave_created_frame = int(
        round(now_s / scenario.acoustic_protocol.superframe_s)
    )
    state.wave_last_covered_count = free_cell_count - len(residual_cells)
    state.wave_last_progress_frame = state.wave_created_frame
    state.active_task_keys = tuple(task.key for task in tasks)
    state.terminal_hold_task_keys.difference_update(state.active_task_keys)
    if (
        len(tasks) == 1
        and set(task_cells[tasks[0].key]) == set(residual_cells)
    ):
        state.terminal_hold_task_keys.add(tasks[0].key)
    record(
        now_s,
        "CLOSURE_WAVE_PUBLISHED",
        frame_index=state.wave_created_frame,
        vehicle_id=leader_id,
        success=True,
        details={
            "wave_index": state.wave_index,
            "task_count": len(tasks),
            "cell_count": sum(len(task_cells[task.key]) for task in tasks),
            "local_residual_cell_count": len(residual_cells),
            "candidate_residual_cell_count": len(candidate_cells),
            "aggregate_tail": aggregate_tail,
        },
    )


def _dispatch_terminal_closure_plan(
    scenario,
    *,
    now_s,
    runtimes,
    route_books,
    leader_view,
    free_space,
    grid,
    record,
    state,
):
    """Build and apply one continuous terminal route per selected AUV."""
    frame_index = int(round(now_s / scenario.acoustic_protocol.superframe_s))
    confidence_threshold = scenario.environment.confidence_threshold
    covered = grid.free_mask & (
        leader_view.coverage_confidence >= confidence_threshold
    )
    covered_count = int(covered.sum())
    residual_cells = tuple(
        tuple(int(value) for value in raw_cell)
        for raw_cell in zip(*(grid.free_mask & ~covered).nonzero())
    )
    if not residual_cells:
        return False

    evaluations = {
        vehicle_id: runtime.snapshot_for_evaluation()
        for vehicle_id, runtime in runtimes.items()
    }
    if state.terminal_assignee_ids:
        status_ids = state.terminal_assignee_ids
    else:
        status_ids = tuple(
            vehicle_id
            for vehicle_id in sorted(evaluations)
            if evaluations[vehicle_id].status
            in {"ACTIVE", "HOLDING", "COMPLETED"}
        )
    statuses = tuple(
        (vehicle_id, evaluations[vehicle_id].status)
        for vehicle_id in status_ids
        if vehicle_id in evaluations
    )
    reason = state.terminal_gate.trigger_reason(
        frame_index=frame_index,
        covered_count=covered_count,
        assignee_statuses=statuses,
        stagnation_frames=_CLOSURE_NO_PROGRESS_FRAMES,
    )
    if reason is None:
        return False

    eligible_vehicle_ids = tuple(
        vehicle_id
        for vehicle_id in sorted(runtimes)
        if _terminal_closure_vehicle_eligible(
            runtimes[vehicle_id], evaluations[vehicle_id]
        )
        and vehicle_id in route_books
    )
    vehicles = {vehicle.id: vehicle for vehicle in scenario.vehicles}
    plan = plan_terminal_closure(
        residual_cells=residual_cells,
        vehicles=vehicles,
        evaluations=evaluations,
        eligible_vehicle_ids=eligible_vehicle_ids,
        free_space=free_space,
        grid=grid,
        localization_sigma_m=scenario.environment.localization_sigma_m,
        current_mps=_current_at(scenario, now_s),
    )
    if plan.unresolved_cells:
        raise SimulationError(
            "TERMINAL_CLOSURE_INFEASIBLE",
            "No completed healthy AUV can cover every terminal residual cell",
            {"unresolved_cells": plan.unresolved_cells},
        )

    applied = []
    maximum_duration_s = 0.0
    for assignment in plan.assignments:
        vehicle_id = assignment.vehicle_id
        evaluation = evaluations[vehicle_id]
        route = route_books[vehicle_id]
        prefix_length = min(
            max(0, int(evaluation.waypoint_index)),
            len(route.waypoints),
        )
        waypoints = _deduplicate_local_path(
            tuple(route.waypoints[:prefix_length])
            + tuple(assignment.waypoints)
        )
        command = PathCommand(
            vehicle_id=vehicle_id,
            route_revision=int(evaluation.route_revision) + 1,
            waypoints=waypoints,
            assigned_cells=assignment.residual_cells,
            executed_prefix_length=prefix_length,
            recovery_waypoints=(),
            coverage_critical_waypoints=assignment.observation_points,
            require_recovery=False,
        )
        if not runtimes[vehicle_id].apply_path_command(command):
            raise SimulationError(
                "TERMINAL_CLOSURE_COMMAND_REJECTED",
                "AUV rejected its one-shot terminal closure route",
                {"vehicle_id": vehicle_id},
            )
        route_books[vehicle_id] = route_after_command(route, command)
        applied.append(assignment)
        maximum_duration_s = max(
            maximum_duration_s,
            assignment.estimated_duration_s,
        )

    if not applied:
        raise SimulationError(
            "TERMINAL_CLOSURE_INFEASIBLE",
            "Terminal residuals exist but no closure route was dispatched",
            {"residual_cell_count": len(residual_cells)},
        )
    state.active_task_keys = ()
    state.terminal_assignee_ids = tuple(
        sorted(assignment.vehicle_id for assignment in applied)
    )
    post_dispatch_statuses = tuple(
        (
            vehicle_id,
            runtimes[vehicle_id].snapshot_for_evaluation().status,
        )
        for vehicle_id in state.terminal_assignee_ids
    )
    expected_frames = int(
        math.ceil(
            maximum_duration_s
            / max(scenario.acoustic_protocol.superframe_s, 1e-9)
        )
    )
    deadline_frame = (
        frame_index + expected_frames + _CLOSURE_NO_PROGRESS_FRAMES
    )
    state.terminal_gate.note_dispatched(
        frame_index=frame_index,
        covered_count=covered_count,
        assignee_statuses=post_dispatch_statuses,
        deadline_frame=deadline_frame,
    )
    record(
        now_s,
        "TERMINAL_CLOSURE_DISPATCHED",
        frame_index=frame_index,
        vehicle_id=state.leader_id,
        success=True,
        details={
            "trigger_reason": reason,
            "residual_cell_count": len(residual_cells),
            "observation_target_count": plan.observation_target_count,
            "assigned_vehicle_count": len(applied),
            "assigned_vehicle_ids": state.terminal_assignee_ids,
            "estimated_completion_s": maximum_duration_s,
            "deadline_frame": deadline_frame,
            "route_distance_m": sum(
                assignment.estimated_distance_m for assignment in applied
            ),
            "estimated_energy_wh": sum(
                assignment.estimated_energy_wh for assignment in applied
            ),
        },
    )
    return True


def _terminal_closure_mode_ready(state, leader_view, grid, confidence_threshold):
    if state.active and state.sync_completed:
        return True
    if state.terminal_gate.dispatched:
        return True
    covered_count = int(
        (
            leader_view.coverage_confidence[grid.free_mask]
            >= confidence_threshold
        ).sum()
    )
    return covered_count / max(int(grid.free_mask.sum()), 1) >= (
        _TAIL_CLOSURE_COVERAGE_GATE
    )


def _terminal_entry_reason(
    state,
    views,
    grid,
    *,
    confidence_threshold,
    initial_regions_complete,
    frame_index,
):
    """Open terminal closure once every healthy AUV finishes its own region."""
    if not initial_regions_complete or not views:
        return None
    return "INITIAL_REGIONS_COMPLETE"


def _advance_distributed_closure_phase(
    scenario,
    now_s,
    runtimes,
    beliefs,
    task_cells,
    route_books,
    leases,
    pending_coverage,
    pending_tasks,
    task_receipts,
    lease_execution_cells,
    lease_motion_state,
    block_sequences,
    grid,
    record,
    state,
    *,
    policy=None,
    free_space=None,
    lattice_registry=None,
    reverse_adjacency_registry=None,
    replan_accounting=None,
    allocation_strategy,
):
    if allocation_strategy != "optimize":
        return
    frame_index = int(round(now_s / scenario.acoustic_protocol.superframe_s))
    views = {
        vehicle_id: belief.snapshot(now_s)
        for vehicle_id, belief in beliefs.items()
    }
    evaluations = {
        vehicle_id: runtime.snapshot_for_evaluation()
        for vehicle_id, runtime in runtimes.items()
    }
    initial_regions_complete = _operational_initial_regions_complete(
        runtimes,
        views,
        evaluations,
        scenario.environment.confidence_threshold,
    )
    entry_reason = None
    if not state.active:
        entry_reason = _terminal_entry_reason(
            state,
            views,
            grid,
            confidence_threshold=scenario.environment.confidence_threshold,
            initial_regions_complete=initial_regions_complete,
            frame_index=frame_index,
        )
        if entry_reason is None:
            return

    if not state.active:
        leader_id = _closure_leader_id(
            views,
            evaluations,
            grid,
            confidence_threshold=scenario.environment.confidence_threshold,
        )
        if leader_id is None:
            state.candidate_leader_id = None
            state.last_covered_count = -1
            state.stable_frame_count = 0
            return
        covered_count = int(
            (
                views[leader_id].coverage_confidence[grid.free_mask]
                >= scenario.environment.confidence_threshold
            ).sum()
        )
        free_count = int(grid.free_mask.sum())
        state.candidate_leader_id = leader_id
        if covered_count == state.last_covered_count:
            state.stable_frame_count += 1
        else:
            state.last_covered_count = covered_count
            state.stable_frame_count = 0
        local_ratio = covered_count / max(free_count, 1)
        if frame_index % 30 == 0:
            record(
                now_s,
                "CLOSURE_PHASE_CANDIDATE",
                frame_index=frame_index,
                vehicle_id=leader_id,
                details={
                    "local_coverage_ratio": local_ratio,
                    "local_residual_cell_count": free_count - covered_count,
                    "stable_frame_count": state.stable_frame_count,
                    "coverage_gate": _CLOSURE_ENTRY_COVERAGE_GATE,
                    "initial_regions_complete": initial_regions_complete,
                },
            )
        state.stable_frame_count = max(
            state.stable_frame_count,
            _CLOSURE_STABLE_FRAMES,
        )

        stale_keys = set(task_cells).union(leases)
        for view in views.values():
            stale_keys.update(view.tasks)
        for queue in pending_tasks.values():
            stale_keys.update(queue)
        state.quarantined_task_keys.update(stale_keys)
        for key, lease in tuple(leases.items()):
            if lease.status == "COMPLETED":
                continue
            leases[key] = replace(
                lease,
                winner_id=None,
                score=0.0,
                revision=lease.revision + 1,
                updated_frame=frame_index,
                expires_frame=frame_index,
                status="RETIRED",
            )
        for queue in pending_tasks.values():
            queue.clear()
        task_receipts.clear()
        lease_execution_cells.clear()
        lease_motion_state.clear()
        state.active = True
        state.leader_id = leader_id
        state.sync_minimum_frame = frame_index + _CLOSURE_SYNC_MIN_FRAMES
        state.sync_until_frame = frame_index + _CLOSURE_SYNC_FRAMES
        state.sync_last_covered_count = -1
        state.sync_stable_frame_count = 0
        state.sync_completed = False
        certified_vehicle_ids, certified_cell_count = (
            _merge_completed_initial_region_certificates(
                leader_id,
                beliefs[leader_id],
                runtimes,
                evaluations,
                views,
                scenario.environment.confidence_threshold,
                now_s,
            )
        )
        views[leader_id] = beliefs[leader_id].snapshot(now_s)
        leader_confirmed = grid.free_mask & (
            views[leader_id].coverage_confidence
            >= scenario.environment.confidence_threshold
        )
        covered_count = int(leader_confirmed.sum())
        local_ratio = covered_count / max(free_count, 1)
        queued_coverage_count = 0
        for vehicle_id, view in views.items():
            queue = pending_coverage[vehicle_id]
            queue.clear()
            confirmed = grid.free_mask & (
                view.coverage_confidence
                >= scenario.environment.confidence_threshold
            ) & ~leader_confirmed
            for raw_cell in zip(*confirmed.nonzero()):
                cell = tuple(int(value) for value in raw_cell)
                queue[cell] = CoverageDelta(
                    cell,
                    float(view.coverage_confidence[cell]),
                    1.0,
                    now_s,
                )
            queued_coverage_count += len(queue)
        held_vehicle_ids = _hold_connected_sync_participants(
            scenario,
            now_s,
            runtimes,
            views,
            evaluations,
            pending_coverage,
            route_books,
            leader_id,
            record,
        )
        state.sync_return_vehicle_ids.update(held_vehicle_ids)
        record(
            now_s,
            "CLOSURE_PHASE_ENTERED",
            frame_index=frame_index,
            vehicle_id=leader_id,
            success=True,
            details={
                "local_coverage_ratio": local_ratio,
                "local_residual_cell_count": free_count - covered_count,
                "quarantined_task_count": len(stale_keys),
                "entry_reason": entry_reason,
                "certified_vehicle_count": len(certified_vehicle_ids),
                "certified_cell_count": certified_cell_count,
            },
        )
        record(
            now_s,
            "CLOSURE_SYNC_STARTED",
            frame_index=frame_index,
            vehicle_id=leader_id,
            success=True,
            details={
                "sync_until_frame": state.sync_until_frame,
                "minimum_sync_frame_count": _CLOSURE_SYNC_MIN_FRAMES,
                "maximum_sync_frame_count": _CLOSURE_SYNC_FRAMES,
                "queued_coverage_count": queued_coverage_count,
                "certified_vehicle_count": len(certified_vehicle_ids),
                "certified_cell_count": certified_cell_count,
            },
        )
        return

    for queue in pending_tasks.values():
        for key in tuple(queue):
            if key in state.quarantined_task_keys:
                queue.pop(key, None)

    if replan_accounting is None:
        replan_accounting = {
            "local_replan_request_count": 0,
            "local_replan_deadline_exhaustion_count": 0,
        }
    _start_isolated_sync_returns(
        scenario,
        now_s,
        _current_at(scenario, now_s),
        runtimes,
        beliefs,
        views,
        evaluations,
        pending_coverage,
        route_books,
        policy or RuleCommunicationPolicy(),
        free_space,
        grid,
        record,
        state,
        replan_accounting,
        lattice_registry=lattice_registry,
        reverse_adjacency_registry=reverse_adjacency_registry,
    )

    if not state.sync_completed:
        sync_leader_view = views.get(state.leader_id)
        sync_leader_covered_count = (
            int(
                (
                    sync_leader_view.coverage_confidence[grid.free_mask]
                    >= scenario.environment.confidence_threshold
                ).sum()
            )
            if sync_leader_view is not None
            else 0
        )
        rendezvous_complete = all(
            evaluations.get(vehicle_id) is not None
            and evaluations[vehicle_id].status == "COMPLETED"
            for vehicle_id in state.sync_return_vehicle_ids
        )
        if not _closure_sync_ready(
            state,
            frame_index,
            pending_coverage,
            leader_covered_count=sync_leader_covered_count,
            rendezvous_complete=rendezvous_complete,
            pending_tolerance_count=(
                _CLOSURE_WAVE_TASK_LIMIT
                * scenario.coverage_planner.exact_cell_limit
            ),
        ):
            return
        leader_id = _closure_sync_leader_id(
            state.leader_id,
            views,
            evaluations,
            grid,
            confidence_threshold=scenario.environment.confidence_threshold,
        )
        if leader_id is None:
            return
        state.leader_id = leader_id
        state.sync_completed = True
        leader_view = views[leader_id]
        covered_count = int(
            (
                leader_view.coverage_confidence[grid.free_mask]
                >= scenario.environment.confidence_threshold
            ).sum()
        )
        free_count = int(grid.free_mask.sum())
        pending_summary_count = sum(
            len(queue) for queue in pending_coverage.values()
        )
        record(
            now_s,
            "CLOSURE_SYNC_COMPLETED",
            frame_index=frame_index,
            vehicle_id=leader_id,
            success=True,
            details={
                "local_coverage_ratio": covered_count / max(free_count, 1),
                "local_residual_cell_count": free_count - covered_count,
                "pending_summary_count": pending_summary_count,
                "sync_deadline_reached": (
                    frame_index >= state.sync_until_frame
                    and pending_summary_count > 0
                ),
            },
        )
        if (
            free_space is not None
            and _terminal_closure_mode_ready(
                state,
                leader_view,
                grid,
                scenario.environment.confidence_threshold,
            )
        ):
            _dispatch_terminal_closure_plan(
                scenario,
                now_s=now_s,
                runtimes=runtimes,
                route_books=route_books,
                leader_view=leader_view,
                free_space=free_space,
                grid=grid,
                record=record,
                state=state,
            )
            return
        _publish_closure_wave(
            scenario,
            now_s,
            evaluations,
            beliefs,
            task_cells,
            route_books,
            pending_tasks,
            block_sequences,
            grid,
            record,
            state,
            free_space=free_space,
        )
        return

    if not state.active_task_keys:
        previous_leader_id = state.leader_id
        previous_evaluation = evaluations.get(previous_leader_id)
        if (
            previous_evaluation is not None
            and previous_evaluation.status
            in {"ACTIVE", "HOLDING", "RETURNING", "COMPLETED"}
        ):
            next_leader_id = previous_leader_id
        else:
            next_leader_id = _closure_leader_id(
                views,
                evaluations,
                grid,
                confidence_threshold=(
                    scenario.environment.confidence_threshold
                ),
            )
        if next_leader_id is None:
            return
        if next_leader_id != previous_leader_id:
            deferred_cell_count = len(state.deferred_cells)
            state.leader_id = next_leader_id
            state.deferred_cells.clear()
            record(
                now_s,
                "CLOSURE_LEADER_HANDOFF",
                frame_index=frame_index,
                vehicle_id=next_leader_id,
                success=True,
                details={
                    "previous_leader_id": previous_leader_id,
                    "next_leader_id": next_leader_id,
                    "cleared_deferred_cell_count": deferred_cell_count,
                    "wave_index": state.wave_index,
                },
            )

    leader_view = views[state.leader_id]
    if (
        free_space is not None
        and _terminal_closure_mode_ready(
            state,
            leader_view,
            grid,
            scenario.environment.confidence_threshold,
        )
    ):
        _dispatch_terminal_closure_plan(
            scenario,
            now_s=now_s,
            runtimes=runtimes,
            route_books=route_books,
            leader_view=leader_view,
            free_space=free_space,
            grid=grid,
            record=record,
            state=state,
        )
        return
    leader_covered_count = int(
        (
            leader_view.coverage_confidence[grid.free_mask]
            >= scenario.environment.confidence_threshold
        ).sum()
    )
    wave_locally_covered = bool(state.active_task_keys) and all(
        all(
            float(leader_view.coverage_confidence[cell])
            >= scenario.environment.confidence_threshold
            for cell in task_cells.get(key, ())
        )
        for key in state.active_task_keys
    )
    wave_leases_completed = bool(state.active_task_keys) and all(
        key in leases and leases[key].status == "COMPLETED"
        for key in state.active_task_keys
    )
    wave_timed_out = _closure_wave_timed_out(
        state,
        leases,
        frame_index,
        pending_tasks=pending_tasks,
        covered_count=leader_covered_count,
    )
    wave_no_coverage_progress = (
        bool(state.active_task_keys)
        and state.wave_last_progress_frame >= 0
        and frame_index - state.wave_last_progress_frame
        >= _CLOSURE_NO_PROGRESS_FRAMES
    )
    if state.active_task_keys and not (
        wave_locally_covered or wave_leases_completed or wave_timed_out
    ):
        return
    if state.active_task_keys:
        retired_count = len(state.active_task_keys)
        reason = (
            "LOCAL_COVERAGE"
            if wave_locally_covered
            else "LEASE_COMPLETION"
            if wave_leases_completed
            else "NO_COVERAGE_PROGRESS"
            if wave_no_coverage_progress
            else "WAVE_TIMEOUT"
        )
        _retire_closure_wave(
            state,
            pending_tasks,
            task_receipts,
            leases,
            lease_execution_cells,
            lease_motion_state,
            frame_index,
            reissue=reason in {"WAVE_TIMEOUT", "NO_COVERAGE_PROGRESS"},
        )
        state.next_wave_frame = frame_index + _CLOSURE_WAVE_SETTLE_FRAMES
        record(
            now_s,
            "CLOSURE_WAVE_RETIRED",
            frame_index=frame_index,
            vehicle_id=state.leader_id,
            success=reason not in {"WAVE_TIMEOUT", "NO_COVERAGE_PROGRESS"},
            details={"reason": reason, "task_count": retired_count},
        )
    if frame_index < state.next_wave_frame:
        return
    _publish_closure_wave(
        scenario,
        now_s,
        evaluations,
        beliefs,
        task_cells,
        route_books,
        pending_tasks,
        block_sequences,
        grid,
        record,
        state,
        free_space=free_space,
    )


def _own_region_ready_for_takeover(runtime, view, status, confidence_threshold):
    """Initial ownership stays fixed when subsequent task commands add cells."""
    if status not in {"ACTIVE", "HOLDING", "COMPLETED"}:
        return False
    if bool(getattr(runtime, "initial_route_finished", False)):
        return True
    cells = getattr(runtime, "initial_assigned_cells", ())
    if not cells:
        return status == "COMPLETED"
    completed = sum(
        float(view.coverage_confidence[cell]) >= confidence_threshold
        for cell in cells
    )
    return completed == len(cells)


def _completed_initial_region_coverage_deltas(
    runtimes,
    evaluations,
    views,
    confidence_threshold,
    now_s,
):
    """Certify only assigned cells observed by a completed route owner."""
    certificates = {}
    for vehicle_id in sorted(runtimes):
        evaluation = evaluations.get(vehicle_id)
        runtime = runtimes[vehicle_id]
        view = views.get(vehicle_id)
        if (
            evaluation is None
            or view is None
            or evaluation.status == "FAULTED"
            or not bool(getattr(runtime, "initial_route_finished", False))
        ):
            continue
        cells = tuple(
            cell
            for cell in sorted(
                set(getattr(runtime, "initial_assigned_cells", ()))
            )
            if float(view.coverage_confidence[cell]) >= confidence_threshold
        )
        if not cells:
            continue
        certificates[vehicle_id] = tuple(
            CoverageDelta(
                cell,
                float(view.coverage_confidence[cell]),
                1.0,
                now_s,
            )
            for cell in cells
        )
    return MappingProxyType(certificates)


def _merge_completed_initial_region_certificates(
    leader_id,
    leader_belief,
    runtimes,
    evaluations,
    views,
    confidence_threshold,
    now_s,
):
    certificates = _completed_initial_region_coverage_deltas(
        runtimes,
        evaluations,
        views,
        confidence_threshold,
        now_s,
    )
    deltas_by_cell = {
        delta.cell: delta
        for vehicle_id in certificates
        for delta in certificates[vehicle_id]
    }
    if deltas_by_cell:
        leader_belief.observe_local(
            LocalObservation(
                owner_id=leader_id,
                sampled_at_s=now_s,
                coverage_delta=tuple(
                    deltas_by_cell[cell] for cell in sorted(deltas_by_cell)
                ),
                state_delta=None,
                task_deltas=(),
            )
        )
    return tuple(certificates), len(deltas_by_cell)


def _operational_initial_regions_complete(
    runtimes,
    views,
    evaluations,
    confidence_threshold,
):
    """Return whether every operational AUV has finished or released its route."""
    operational_ids = tuple(
        vehicle_id
        for vehicle_id, evaluation in evaluations.items()
        if evaluation.status in {"ACTIVE", "HOLDING", "COMPLETED"}
    )
    return bool(operational_ids) and all(
        _terminal_closure_vehicle_eligible(
            runtimes[vehicle_id], evaluations[vehicle_id]
        )
        or (
            getattr(runtimes[vehicle_id], "initial_route_finished", None) is None
            and _own_region_ready_for_takeover(
                runtimes[vehicle_id],
                views[vehicle_id],
                evaluations[vehicle_id].status,
                confidence_threshold,
            )
        )
        for vehicle_id in operational_ids
    )


def _terminal_closure_vehicle_eligible(runtime, evaluation):
    """Accept completed initial work or a route already released for replanning."""
    if evaluation.status not in {"ACTIVE", "HOLDING", "COMPLETED"}:
        return False
    if bool(getattr(runtime, "initial_route_finished", False)):
        return True
    if evaluation.status in {"HOLDING", "COMPLETED"}:
        return True
    route_waypoints = getattr(runtime, "route_waypoints", None)
    waypoint_index = getattr(evaluation, "waypoint_index", None)
    if route_waypoints is None or waypoint_index is None:
        return False
    return int(waypoint_index) >= len(route_waypoints)


def _closure_entry_ready(
    views,
    grid,
    *,
    confidence_threshold,
    initial_regions_complete,
    time_gate_ready,
):
    del time_gate_ready
    if not initial_regions_complete:
        return False
    return any(
        float(
            (
                view.coverage_confidence[grid.free_mask]
                >= confidence_threshold
            ).mean()
        )
        >= _TAIL_CLOSURE_COVERAGE_GATE
        for view in views.values()
    )


def _future_task_insertion_cost_s(task, evaluation, route, vehicle, grid):
    """Estimate earliest task completion from an actual insertion anchor."""
    position = getattr(evaluation, "estimated_position", vehicle.start)
    waypoint_index = min(
        max(0, int(getattr(evaluation, "waypoint_index", 0))),
        len(route.waypoints),
    )
    task_center = type(position)(task.centroid_x, task.centroid_y)

    def distance(first, second):
        return math.hypot(second.x - first.x, second.y - first.y)

    completion_distances = [distance(position, task_center)]
    distance_to_anchor = 0.0
    previous = position
    for anchor in route.waypoints[waypoint_index:]:
        distance_to_anchor += distance(previous, anchor)
        completion_distances.append(
            distance_to_anchor + distance(anchor, task_center)
        )
        previous = anchor
    scan_distance_m = float(task.area_m2) / max(
        vehicle.sonar_swath_m,
        grid.resolution_m,
    )
    return (min(completion_distances) + scan_distance_m) / vehicle.speed_mps


def _task_recovery_energy_lower_bound_wh(
    cells,
    evaluation,
    vehicle,
    scenario,
    grid,
    now_s,
    *,
    require_recovery=None,
):
    """Return a cheap lower bound for visiting the task terminal."""
    position = evaluation.estimated_position
    recovery = vehicle.recovery
    if require_recovery is None:
        require_recovery = bool(
            getattr(evaluation, "require_recovery", True)
        )

    def distance(first, second):
        return math.hypot(second.x - first.x, second.y - first.y)

    minimum_distance_m = (
        distance(position, recovery) if require_recovery else 0.0
    )
    observation_radius_m = vehicle.sonar_swath_m / 2.0
    for cell in cells:
        center = grid.cell_center(*cell)
        through_observation_disk_m = max(
            0.0,
            (
                distance(position, center)
                + distance(center, recovery)
                - 2.0 * observation_radius_m
                if require_recovery
                else distance(position, center) - observation_radius_m
            ),
        )
        minimum_distance_m = max(
            minimum_distance_m,
            through_observation_disk_m,
        )
    current = _current_at(scenario, now_s)
    maximum_ground_speed_mps = vehicle.speed_mps + math.hypot(
        current.x,
        current.y,
    )
    minimum_propulsion_wh = (
        minimum_distance_m
        * vehicle.distance_energy_wh_per_m
        * vehicle.speed_mps
        / maximum_ground_speed_mps
    )
    return (
        minimum_propulsion_wh
        + vehicle.reserve_energy_wh
        + _execution_energy_allowance_wh(scenario, vehicle, now_s)
    )


def _task_access_signature(cells, evaluation, vehicle, free_space, grid):
    """Classify cheap direct access so cached failures retry only after improvement."""
    if not cells or free_space is None:
        return False, False, False
    centers = tuple(grid.cell_center(*cell) for cell in cells)
    target = Point(
        sum(center.x for center in centers) / len(centers),
        sum(center.y for center in centers) / len(centers),
    )
    approach = nearest_points(free_space.navigable, target)[0]
    observation_allowance_m = (
        vehicle.sonar_swath_m / 2.0
        + math.sqrt(2.0) * grid.resolution_m / 2.0
    )
    observable = target.distance(approach) <= observation_allowance_m + 1e-9

    def direct_path_clear(start, end):
        if not observable:
            return False
        if math.hypot(start.x - end.x, start.y - end.y) <= 1e-9:
            return bool(free_space.navigable.covers(Point(start.x, start.y)))
        return bool(
            free_space.navigable.covers(
                LineString(((start.x, start.y), (end.x, end.y)))
            )
        )

    position = evaluation.estimated_position
    recovery = vehicle.recovery
    return (
        observable,
        direct_path_clear(position, approach),
        direct_path_clear(approach, recovery),
    )


def _ordered_partial_residual_chunks(
    task,
    cells,
    evaluation,
    route,
    vehicle,
    scenario,
    grid,
):
    """Split a failed residual into exact-planner units ranked by coverage rate."""
    boundary_cells = tuple(
        cell for cell in cells if not bool(grid.navigable_mask[cell])
    )
    boundary_set = set(boundary_cells)
    interior_cells = tuple(cell for cell in cells if cell not in boundary_set)
    groups = []
    if boundary_cells:
        remaining_boundary = set(boundary_cells)
        while remaining_boundary:
            pending = [min(remaining_boundary)]
            component = []
            remaining_boundary.remove(pending[0])
            while pending:
                cell = pending.pop()
                component.append(cell)
                for neighbor in grid.neighbors4(*cell):
                    if neighbor in remaining_boundary:
                        remaining_boundary.remove(neighbor)
                        pending.append(neighbor)
            component = tuple(sorted(component))
            rows, columns = zip(*component)
            row_span = max(rows) - min(rows)
            column_span = max(columns) - min(columns)
            boundary_angle_deg = route.sweep_angle_deg
            if row_span > column_span:
                boundary_angle_deg = 90.0
            elif column_span > row_span:
                boundary_angle_deg = 0.0
            groups.append((component, boundary_angle_deg))
    if interior_cells:
        groups.append((interior_cells, route.sweep_angle_deg))
    strip_blocks = []
    for group_cells, sweep_angle_deg in groups:
        vertical = abs(math.sin(math.radians(sweep_angle_deg))) > abs(
            math.cos(math.radians(sweep_angle_deg))
        )
        for strip in partition_task_strips(
            group_cells,
            grid.resolution_m,
            vehicle.sonar_swath_m,
            scenario.acoustic_protocol.long_page_bytes - 40,
            sweep_angle_deg,
            maximum_cells=scenario.coverage_planner.exact_cell_limit,
        ):
            strip_blocks.append((strip, vertical))
    blocks = []
    for strip, vertical in strip_blocks:
        grouped = {}
        for row, column in strip:
            cross_track = column if vertical else row
            along_track = row if vertical else column
            grouped.setdefault(cross_track, []).append((along_track, row, column))
        for cross_track in sorted(grouped):
            run = []
            previous = None
            for along_track, row, column in sorted(grouped[cross_track]):
                if (
                    run
                    and (
                        along_track != previous + 1
                        or len(run) >= scenario.coverage_planner.exact_cell_limit
                    )
                ):
                    blocks.append(tuple(run))
                    run = []
                run.append((row, column))
                previous = along_track
            if run:
                blocks.append(tuple(run))
    ranked = []
    for block in blocks:
        centers = tuple(grid.cell_center(*cell) for cell in block)
        block_task = replace(
            task,
            centroid_x=sum(point.x for point in centers) / len(centers),
            centroid_y=sum(point.y for point in centers) / len(centers),
            area_m2=len(block) * grid.resolution_m**2,
            cell_bitmap_hex=encode_task_cells(block),
        )
        cost_s = _future_task_insertion_cost_s(
            block_task,
            evaluation,
            route,
            vehicle,
            grid,
        )
        coverage_rate = block_task.area_m2 / max(cost_s, 1e-9)
        boundary_priority = int(
            any(bool(grid.navigable_mask[cell]) for cell in block)
        )
        ranked.append(
            (
                boundary_priority,
                -len(block),
                -coverage_rate,
                cost_s,
                tuple(block),
            )
        )
    return tuple(item[-1] for item in sorted(ranked))


def _ordered_task_keys(
    known,
    frame_index,
    estimated_cost_s=None,
    *,
    prioritize_micro_residuals=False,
    last_considered_frames=None,
):
    if last_considered_frames is None:
        last_considered_frames = {}
    priority_groups = {}
    for key, task in known.items():
        cell_count = (
            len(decode_task_cells(task.cell_bitmap_hex))
            if task.cell_bitmap_hex
            else math.inf
        )
        coverage_rate = None
        if estimated_cost_s is not None:
            cost_s = float(estimated_cost_s.get(key, math.inf))
            coverage_rate = (
                float(task.area_m2) / cost_s
                if math.isfinite(cost_s) and cost_s > 0.0
                else 0.0
            )
        priority = (
            0 if prioritize_micro_residuals and cell_count <= 2 else 1,
            int(last_considered_frames.get(key, -1)),
            -float(task.information_value),
            -int(task.severity),
            -(coverage_rate if coverage_rate is not None else float(task.area_m2)),
            -float(task.area_m2),
            -float(task.age_s),
        )
        priority_groups.setdefault(priority, []).append(key)
    ordered = []
    for priority in sorted(priority_groups):
        keys = sorted(priority_groups[priority])
        if keys:
            rotation = frame_index % len(keys)
            keys = keys[rotation:] + keys[:rotation]
        ordered.extend(keys)
    return ordered


def _force_sweep_for_triggered_task(policy, *, fault_takeover, closure_task):
    return (
        closure_task
        or fault_takeover
        or getattr(policy, "allocation_strategy", "") == "optimize"
    )


def _closure_deep_retry_ready(
    closure_fast_timeout,
    *,
    terminal_hold_task,
    planning_cells,
):
    return (
        closure_fast_timeout is not None
        and terminal_hold_task
        and 0 < len(planning_cells) <= 2
    )


def _resolve_known_tasks(
    scenario,
    now_s,
    runtimes,
    beliefs,
    task_cells,
    route_books,
    leases,
    policy,
    fallback,
    free_space,
    grid,
    record,
    replan_accounting=None,
    replan_rejection_cache=None,
    *,
    lease_execution_cells=None,
    lattice_registry=None,
    reverse_adjacency_registry=None,
    blocked_task_keys=None,
    closure_task_keys=None,
    closure_terminal_hold_task_keys=None,
    closure_considered_task_keys=None,
    closure_energy_infeasible_task_keys=None,
    closure_publisher_id=None,
):
    if replan_accounting is None:
        replan_accounting = {
            "local_replan_request_count": 0,
            "local_replan_deadline_exhaustion_count": 0,
        }
    if replan_rejection_cache is None:
        replan_rejection_cache = {}
    if lease_execution_cells is None:
        lease_execution_cells = {}
    if blocked_task_keys is None:
        blocked_task_keys = set()
    if closure_task_keys is None:
        closure_task_keys = set()
    if closure_terminal_hold_task_keys is None:
        closure_terminal_hold_task_keys = set()
    if closure_considered_task_keys is None:
        closure_considered_task_keys = set()
    if closure_energy_infeasible_task_keys is None:
        closure_energy_infeasible_task_keys = set()
    frame_index = int(round(now_s / scenario.acoustic_protocol.superframe_s))
    auction_deadline_monotonic_s = (
        time.monotonic() + scenario.coverage_planner.local_replan_budget_s
    )
    minimum_attempt_budget_s = (
        _MIN_ATTEMPT_BUDGET_FRACTION
        * scenario.coverage_planner.local_replan_budget_s
    )

    def has_attempt_budget():
        return (
            auction_deadline_monotonic_s - time.monotonic()
            >= minimum_attempt_budget_s
        )

    known = {}
    views = {
        vehicle_id: belief.snapshot(now_s)
        for vehicle_id, belief in beliefs.items()
    }
    tail_closure_ready = any(
        float(
            (
                view.coverage_confidence[grid.free_mask]
                >= scenario.environment.confidence_threshold
            ).mean()
        )
        >= _TAIL_CLOSURE_COVERAGE_GATE
        for view in views.values()
    )
    for vehicle_id, view in views.items():
        for key, task in view.tasks.items():
            known.setdefault(key, task)
    added = 0
    fallbacks = 0
    commanded_bidders = set()
    hybrid_attempt_available = True
    specs = {vehicle.id: vehicle for vehicle in scenario.vehicles}
    bounds = free_space.navigable.bounds
    mission_diagonal_m = max(
        1e-9,
        math.hypot(bounds[2] - bounds[0], bounds[3] - bounds[1]),
    )
    task_evaluations = {
        vehicle_id: runtime.snapshot_for_evaluation()
        for vehicle_id, runtime in runtimes.items()
    }
    trigger_snapshot = _capture_replan_trigger_snapshot(
        views,
        leases,
        runtimes,
        task_evaluations,
        blocked_task_keys,
        closure_task_keys,
    )
    should_replan, trigger_reasons = _schedule_event_replan(
        replan_rejection_cache,
        trigger_snapshot,
        frame_index,
    )
    if not should_replan:
        return 0, 0
    if trigger_reasons != ("BOUNDED_AUCTION_RETRY",):
        record(
            now_s,
            "REPLAN_TRIGGERED",
            frame_index=frame_index,
            success=True,
            details={
                "trigger_reasons": trigger_reasons,
                "known_task_count": len(known),
                "blocked_task_count": len(blocked_task_keys),
                "retry_window_frames": _event_replan_retry_frames(
                    trigger_snapshot
                ),
            },
        )

    def must_propagate_bid_error(error):
        return isinstance(error, SimulationError) and (
            error.code
            in {
                "HYBRID_TIMEOUT",
                "INITIAL_PLAN_DEADLINE_EXHAUSTED",
            }
            or error.details.get("stage") == "reverse_adjacency_lookup"
        )

    def estimated_task_cost_s(key):
        task = known[key]
        estimates = []
        for vehicle_id, evaluation in task_evaluations.items():
            if evaluation.status not in {"ACTIVE", "HOLDING", "COMPLETED"}:
                continue
            vehicle = specs[vehicle_id]
            route = route_books[vehicle_id]
            estimates.append(
                _future_task_insertion_cost_s(
                    task,
                    evaluation,
                    route,
                    vehicle,
                    grid,
                )
            )
        return min(estimates, default=math.inf)

    task_costs = {key: estimated_task_cost_s(key) for key in known}
    ordered_keys = _ordered_task_keys(
        known,
        frame_index,
        estimated_cost_s=task_costs,
        prioritize_micro_residuals=tail_closure_ready,
        last_considered_frames={
            key: replan_rejection_cache.get(
                ("last_task_considered_frame", key),
                -1,
            )
            for key in known
        },
    )
    for key in ordered_keys:
        if not has_attempt_budget():
            break
        closure_task = key in closure_task_keys
        terminal_hold_task = key in closure_terminal_hold_task_keys
        if key in blocked_task_keys and not closure_task:
            continue
        if key in leases and leases[key].status in {"ACTIVE", "COMPLETED"}:
            continue
        replan_rejection_cache[("last_task_considered_frame", key)] = frame_index
        packet_geometry_required = getattr(policy, "allocation_strategy", "own-region-first") == "optimize"
        cells = None if packet_geometry_required else task_cells.get(key)
        if not packet_geometry_required and not cells:
            continue
        plans = []
        plan_distances = {}
        plan_energy_margins = {}
        source_runtime = runtimes.get(key.source_vehicle_id)
        source_evaluation = (
            task_evaluations[key.source_vehicle_id]
            if source_runtime is not None
            else None
        )
        fault_takeover = (
            getattr(known[key], "source_health", "") == "FAULTED"
            or (
                source_evaluation is not None
                and source_evaluation.status == "FAULTED"
            )
        )
        one_shot_takeover = (
            getattr(policy, "allocation_strategy", "") == "optimize"
            and (fault_takeover or closure_task)
        )

        bidder_previews = {}

        def bidder_preview(vehicle_id):
            cached = bidder_previews.get(vehicle_id)
            if cached is not None:
                return cached
            evaluation = task_evaluations[vehicle_id]
            vehicle = specs[vehicle_id]
            planning_cells = cells
            if packet_geometry_required:
                received_task = views[vehicle_id].tasks.get(key)
                planning_cells = (
                    decode_task_cells(received_task.cell_bitmap_hex)
                    if received_task is not None
                    else ()
                )
            uncovered_cells = tuple(
                cell
                for cell in (planning_cells or ())
                if float(views[vehicle_id].coverage_confidence[cell])
                < scenario.environment.confidence_threshold
            )
            available_energy_wh = getattr(evaluation, "energy_wh", None)
            energy_lower_bound_wh = None
            energy_margin_wh = None
            energy_risk = 0.0
            if (
                uncovered_cells
                and available_energy_wh is not None
                and math.isfinite(float(available_energy_wh))
            ):
                available_energy_wh = float(available_energy_wh)
                energy_lower_bound_wh = _task_recovery_energy_lower_bound_wh(
                    uncovered_cells,
                    evaluation,
                    vehicle,
                    scenario,
                    grid,
                    now_s,
                    require_recovery=not closure_task,
                )
                energy_margin_wh = available_energy_wh - energy_lower_bound_wh
                energy_risk = (
                    1.0
                    if available_energy_wh <= 0.0
                    else max(
                        0.0,
                        min(1.0, energy_lower_bound_wh / available_energy_wh),
                    )
                )
            preview = {
                "cells": uncovered_cells,
                "available_energy_wh": available_energy_wh,
                "energy_lower_bound_wh": energy_lower_bound_wh,
                "energy_margin_wh": energy_margin_wh,
                "energy_risk": energy_risk,
                "access_signature": (
                    _task_access_signature(
                        uncovered_cells,
                        evaluation,
                        vehicle,
                        free_space,
                        grid,
                    )
                    if one_shot_takeover
                    else (False, False, False)
                ),
                "energy_feasible": (
                    energy_margin_wh is None or energy_margin_wh >= -1e-9
                ),
            }
            bidder_previews[vehicle_id] = preview
            return preview

        def bidder_order_key(vehicle_id):
            evaluation = task_evaluations[vehicle_id]
            vehicle = specs[vehicle_id]
            route = route_books[vehicle_id]
            preview = bidder_preview(vehicle_id)
            estimated_position = getattr(
                evaluation,
                "estimated_position",
                vehicle.start,
            )
            available_takeover_s = _future_task_insertion_cost_s(
                known[key],
                evaluation,
                route,
                vehicle,
                grid,
            )
            previous_award_count = sum(
                lease.winner_id == vehicle_id
                and lease.status in {"ACTIVE", "COMPLETED", "EXPIRED"}
                for lease in leases.values()
            )
            distance_to_task_m = math.hypot(
                estimated_position.x - known[key].centroid_x,
                estimated_position.y - known[key].centroid_y,
            )
            if one_shot_takeover:
                objective_components = {
                    "finish_time": min(
                        1.0,
                        available_takeover_s
                        / max(scenario.environment.max_time_s, 1e-9),
                    ),
                    "energy": preview["energy_risk"],
                    "distance": min(1.0, distance_to_task_m / mission_diagonal_m),
                    "workload": min(
                        1.0,
                        previous_award_count / max(1, len(leases)),
                    ),
                }
                objective = sum(
                    _TAKEOVER_OBJECTIVE_WEIGHTS[name] * value
                    for name, value in objective_components.items()
                )
                preview["one_shot_objective"] = objective
                preview["one_shot_objective_components"] = objective_components
                observable, inbound_clear, recovery_clear = preview[
                    "access_signature"
                ]
                access_rank = (
                    0
                    if observable and inbound_clear and recovery_clear
                    else 1
                    if observable and inbound_clear
                    else 2
                    if observable
                    else 3
                )
                return (
                    not preview["energy_feasible"],
                    access_rank,
                    objective,
                    available_takeover_s,
                    distance_to_task_m,
                    vehicle_id,
                )
            rank = (
                available_takeover_s
                + 0.1
                * scenario.environment.max_time_s
                * preview["energy_risk"]
                + scenario.acoustic_protocol.superframe_s
                * previous_award_count
            )
            last_attempt_frame = replan_rejection_cache.get(
                ("last_bidder_attempt_frame", key, vehicle_id),
                -1,
            )
            if closure_task:
                observable, inbound_clear, recovery_clear = preview[
                    "access_signature"
                ]
                access_rank = (
                    0
                    if observable and inbound_clear and recovery_clear
                    else 1
                    if observable and inbound_clear
                    else 2
                    if observable
                    else 3
                )
                return (
                    not preview["energy_feasible"],
                    access_rank,
                    last_attempt_frame,
                    rank,
                    available_takeover_s,
                    preview["energy_risk"],
                    vehicle_id,
                )
            return (
                last_attempt_frame,
                not preview["energy_feasible"],
                rank,
                available_takeover_s,
                preview["energy_risk"],
                vehicle_id,
            )

        one_shot_order_key = ("one_shot_bidder_order", key)
        cached_bidder_order = replan_rejection_cache.get(one_shot_order_key)
        base_bidder_order = tuple(sorted(runtimes, key=bidder_order_key))
        bidder_order = base_bidder_order
        if one_shot_takeover:
            one_shot_cursor_key = ("one_shot_bidder_cursor", key)
            if cached_bidder_order != base_bidder_order:
                replan_rejection_cache[one_shot_order_key] = base_bidder_order
                replan_rejection_cache[one_shot_cursor_key] = 0
            cursor = int(replan_rejection_cache.get(one_shot_cursor_key, 0))
            if bidder_order:
                cursor %= len(bidder_order)
                bidder_order = bidder_order[cursor:] + bidder_order[:cursor]
            failed_signatures = dict(
                replan_rejection_cache.get(
                    ("one_shot_failed_signatures", key),
                    {},
                )
            )

            def one_shot_failure_signature(vehicle_id):
                evaluation = task_evaluations[vehicle_id]
                vehicle = specs[vehicle_id]
                position = getattr(evaluation, "estimated_position", vehicle.start)
                pose_bin_m = max(
                    vehicle.min_turn_radius_m,
                    4.0 * grid.resolution_m,
                    1e-9,
                )
                return (
                    getattr(evaluation, "status", ""),
                    int(getattr(evaluation, "route_revision", 0)),
                    int(getattr(evaluation, "waypoint_index", 0)),
                    int(round(position.x / pose_bin_m)),
                    int(round(position.y / pose_bin_m)),
                    tuple(bidder_preview(vehicle_id)["access_signature"]),
                )
        own_first_baseline = getattr(policy, "allocation_strategy", "own-region-first") == "own-region-first"
        for bidder_rank, bidder_id in enumerate(bidder_order):
            if not has_attempt_budget():
                break
            if (
                closure_task
                and key in blocked_task_keys
                and bidder_id not in {
                    key.source_vehicle_id,
                    closure_publisher_id,
                }
            ):
                continue
            # This experiment delegates failed-vehicle work only. Healthy
            # vehicles finish their own cleanup instead of recruiting helpers.
            if own_first_baseline and bidder_id != key.source_vehicle_id and not fault_takeover:
                continue
            active_bidder_lease = any(
                lease.status == "ACTIVE" and lease.winner_id == bidder_id
                for lease in leases.values()
            )
            if bidder_id in commanded_bidders or active_bidder_lease:
                continue
            if key not in views[bidder_id].tasks:
                continue
            evaluation = task_evaluations[bidder_id]
            bidder_initial_cells = getattr(
                runtimes[bidder_id], "initial_assigned_cells", ()
            )
            own_region_ready = (
                not bidder_initial_cells
                or _own_region_ready_for_takeover(
                    runtimes[bidder_id],
                    views[bidder_id],
                    evaluation.status,
                    scenario.environment.confidence_threshold,
                )
            )
            if (
                own_first_baseline
                and bidder_id != key.source_vehicle_id
                and bidder_initial_cells
                and not own_region_ready
            ):
                continue
            if (
                not own_first_baseline
                and fault_takeover
                and bidder_id != key.source_vehicle_id
                and not own_region_ready
            ):
                continue
            if fault_takeover:
                source_state = views[bidder_id].neighbors.get(
                    key.source_vehicle_id
                )
                source_health = (
                    source_state.state.health
                    if source_state is not None and source_state.state is not None
                    else None
                )
                if source_health != "FAULTED":
                    received_task = views[bidder_id].tasks.get(key)
                    if (
                        received_task is not None
                        and getattr(received_task, "source_health", "")
                        == "FAULTED"
                    ):
                        source_health = "FAULTED"
                if source_health != "FAULTED":
                    # The local runtime knows the fault, but a distributed
                    # bidder must wait for the source's post-fault long page.
                    continue
            closure_source_can_chain = (
                closure_task
                and own_region_ready
                and evaluation.status in {"ACTIVE", "HOLDING"}
            )
            if (
                bidder_id == key.source_vehicle_id
                and evaluation.status != "COMPLETED"
                and not closure_source_can_chain
            ):
                continue
            preview = bidder_preview(bidder_id)
            if one_shot_takeover and "one_shot_objective" not in preview:
                # A cached one-shot order deliberately skips sorting. Rebuild
                # only this winner's diagnostics without evaluating a new
                # fleet auction.
                bidder_order_key(bidder_id)
            if (
                one_shot_takeover
                and failed_signatures.get(bidder_id)
                == one_shot_failure_signature(bidder_id)
            ):
                continue
            candidate_cells = preview["cells"]
            if not candidate_cells:
                # Local observations/received coverage pages already certify
                # this task. An old task announcement is not evidence that
                # the area became uncovered again.
                continue
            available_energy_wh = preview["available_energy_wh"]
            energy_lower_bound_wh = preview["energy_lower_bound_wh"]
            if not preview["energy_feasible"]:
                if closure_task:
                    closure_energy_infeasible_task_keys.add(key)
                record(
                    now_s,
                    "BID_SKIPPED_ENERGY_LOWER_BOUND",
                    frame_index=frame_index,
                    vehicle_id=bidder_id,
                    success=False,
                    details={
                        "task_key": (
                            f"{key.source_vehicle_id}:"
                            f"{key.source_route_revision}:"
                            f"{key.block_sequence}"
                        ),
                        "available_energy_wh": available_energy_wh,
                        "energy_lower_bound_wh": energy_lower_bound_wh,
                        "predicted_energy_margin_wh": preview[
                            "energy_margin_wh"
                        ],
                    },
                )
                continue
            bidder_policy = policy
            closure_energy_infeasible_task_keys.discard(key)
            if not hasattr(bidder_policy, "task_bid"):
                bidder_policy = fallback
                fallbacks += 1

            task_id = (
                f"{key.source_vehicle_id}:{key.source_route_revision}:"
                f"{key.block_sequence}"
            )

            def attempt_bid_plan(
                candidate_policy,
                planning_cells,
                *,
                force_fast_sweep=False,
            ):
                nonlocal hybrid_attempt_available
                attempt_started = None
                attempt_connector_accounting = None
                candidate_plan = None
                rejection_code = None
                deadline_cooldown_key = (
                    "deadline_cooldown",
                    key,
                    bidder_id,
                )
                failed_frame = replan_rejection_cache.get(
                    deadline_cooldown_key
                )
                if failed_frame is not None:
                    if frame_index <= failed_frame:
                        return None, None
                    replan_rejection_cache.pop(deadline_cooldown_key, None)
                    # Yield this task's next actual auction appearance even
                    # when other tasks rotate ahead of it for several frames.
                    return None, None
                status = getattr(evaluation, "status", "")
                physical_current_version = _physical_current_version(
                    scenario, now_s
                )
                ranking_current_version = (
                    physical_current_version
                    if scenario.coverage_planner.use_current_cost
                    else 0
                )
                access_signature = _task_access_signature(
                    planning_cells,
                    evaluation,
                    specs[bidder_id],
                    free_space,
                    grid,
                )
                closure_geometry_suffix = (
                    key,
                    bidder_id,
                    getattr(candidate_policy, "allocation_strategy", ""),
                    status,
                    int(getattr(evaluation, "route_revision", 0)),
                    tuple(planning_cells),
                    bool(force_fast_sweep),
                    physical_current_version,
                    ranking_current_version,
                )
                closure_structural_rejection_key = (
                    ("closure_structural_bid_failure",)
                    + closure_geometry_suffix
                    if closure_task
                    else None
                )
                closure_fast_timeout_key = (
                    ("closure_fast_timeout",) + closure_geometry_suffix
                    if closure_task
                    else None
                )

                def access_improved_since(previous_access_signature):
                    return any(
                        current and not previous
                        for previous, current in zip(
                            previous_access_signature,
                            access_signature,
                        )
                    )

                if closure_structural_rejection_key is not None:
                    cached_closure_failure = replan_rejection_cache.get(
                        closure_structural_rejection_key
                    )
                    if cached_closure_failure is not None:
                        cached_code, cached_access_signature = (
                            cached_closure_failure
                        )
                        if not access_improved_since(
                            cached_access_signature
                        ):
                            return None, cached_code
                        replan_rejection_cache.pop(
                            closure_structural_rejection_key,
                            None,
                        )

                closure_fast_timeout = (
                    replan_rejection_cache.get(closure_fast_timeout_key)
                    if closure_fast_timeout_key is not None
                    else None
                )
                if (
                    closure_fast_timeout is not None
                    and access_improved_since(closure_fast_timeout[0])
                ):
                    replan_rejection_cache.pop(
                        closure_fast_timeout_key,
                        None,
                    )
                    closure_fast_timeout = None
                closure_deep_retry = _closure_deep_retry_ready(
                    closure_fast_timeout,
                    terminal_hold_task=terminal_hold_task,
                    planning_cells=planning_cells,
                )
                effective_force_fast_sweep = (
                    force_fast_sweep and not closure_deep_retry
                )
                structural_rejection_key = (
                    "structural_bid_failure",
                    key,
                    bidder_id,
                    getattr(candidate_policy, "allocation_strategy", ""),
                    status,
                    int(getattr(evaluation, "route_revision", 0)),
                    tuple(planning_cells),
                    bool(force_fast_sweep),
                    physical_current_version,
                    ranking_current_version,
                )
                cached_structural_failure = replan_rejection_cache.get(
                    structural_rejection_key
                )
                if cached_structural_failure is not None:
                    cached_code, cached_access_signature = (
                        cached_structural_failure
                    )
                    if not access_improved_since(cached_access_signature):
                        return None, cached_code
                    replan_rejection_cache.pop(structural_rejection_key, None)

                def remember_structural_failure(code):
                    replan_rejection_cache[structural_rejection_key] = (
                        code,
                        access_signature,
                    )
                    if closure_structural_rejection_key is not None:
                        replan_rejection_cache[
                            closure_structural_rejection_key
                        ] = (code, access_signature)
                        replan_rejection_cache.pop(
                            closure_fast_timeout_key,
                            None,
                        )

                rejection_key = (
                    key,
                    bidder_id,
                    getattr(candidate_policy, "allocation_strategy", ""),
                    status,
                    int(getattr(evaluation, "route_revision", 0)),
                    0,
                    tuple(planning_cells),
                    bool(force_fast_sweep),
                    physical_current_version,
                    ranking_current_version,
                    access_signature,
                )
                if rejection_key in replan_rejection_cache:
                    return None, replan_rejection_cache[rejection_key]

                hybrid_attempt_key = (
                    "hybrid_connector_attempted",
                    key,
                    bidder_id,
                    tuple(planning_cells),
                    bool(force_fast_sweep),
                )
                hybrid_pose_signature = (
                    getattr(evaluation, "status", ""),
                    int(getattr(evaluation, "route_revision", 0)),
                    _physical_current_version(scenario, now_s),
                )
                previous_hybrid_attempt = replan_rejection_cache.get(
                    hybrid_attempt_key
                )
                full_hybrid_attempt_key = (
                    "hybrid_connector_full_attempted",
                    key,
                    bidder_id,
                )
                previous_full_hybrid_attempt = replan_rejection_cache.get(
                    full_hybrid_attempt_key
                )
                hybrid_retry_ready = (
                    previous_hybrid_attempt is None
                    or (
                        isinstance(previous_hybrid_attempt, tuple)
                        and len(previous_hybrid_attempt) == 2
                        and previous_hybrid_attempt[0] != hybrid_pose_signature
                        and frame_index - int(previous_hybrid_attempt[1])
                        >= _HYBRID_RETRY_COOLDOWN_FRAMES
                    )
                )
                remote_task = key.source_vehicle_id != bidder_id
                micro_residual = len(planning_cells) <= 2
                hybrid_eligible = (
                    force_fast_sweep
                    or (
                        remote_task
                        and (
                            micro_residual
                            or len(planning_cells)
                            > scenario.coverage_planner.exact_cell_limit
                        )
                    )
                )
                if (
                    force_fast_sweep
                    and isinstance(previous_full_hybrid_attempt, tuple)
                    and len(previous_full_hybrid_attempt) == 2
                    and frame_index - int(previous_full_hybrid_attempt[1])
                    < _HYBRID_RETRY_COOLDOWN_FRAMES
                ):
                    return None, None
                if (
                    hybrid_eligible
                    and hybrid_attempt_available is False
                    and hybrid_retry_ready
                ):
                    # The shared frame budget is temporary.  Defer an untried
                    # bidder instead of caching a direct-only geometry failure.
                    return None, None
                allow_hybrid_connector = (
                    hybrid_eligible
                    and hybrid_attempt_available
                    and hybrid_retry_ready
                )

                def acquire_hybrid_attempt():
                    nonlocal hybrid_attempt_available
                    if (
                        not allow_hybrid_connector
                        or not hybrid_attempt_available
                        or not hybrid_retry_ready
                    ):
                        return False
                    hybrid_attempt_available = False
                    replan_rejection_cache[
                        ("last_bidder_attempt_frame", key, bidder_id)
                    ] = frame_index
                    replan_rejection_cache[hybrid_attempt_key] = (
                        hybrid_pose_signature,
                        frame_index,
                    )
                    if not force_fast_sweep:
                        replan_rejection_cache[full_hybrid_attempt_key] = (
                            hybrid_pose_signature,
                            frame_index,
                        )
                    return True

                def note_replan_started():
                    nonlocal attempt_started, attempt_connector_accounting
                    attempt_started = time.perf_counter()
                    attempt_connector_accounting = online_connector_accounting(
                        lattice_registry
                    )
                    if closure_task:
                        closure_considered_task_keys.add(key)
                    replan_rejection_cache[
                        ("last_bidder_attempt_frame", key, bidder_id)
                    ] = frame_index
                    replan_accounting["local_replan_request_count"] += 1
                    record(
                        now_s,
                        "LOCAL_REPLAN_REQUESTED",
                        frame_index=frame_index,
                        vehicle_id=bidder_id,
                        details={
                            "task_key": task_id,
                            "trigger_reasons": trigger_reasons,
                        },
                    )

                def note_replan_rejected(code):
                    nonlocal rejection_code
                    rejection_code = code
                    record(
                        now_s,
                        "LOCAL_REPLAN_REJECTED",
                        frame_index=frame_index,
                        vehicle_id=bidder_id,
                        success=False,
                        details={"task_key": task_id, "failure_code": code},
                    )

                search_deadline_monotonic_s = (
                    auction_deadline_monotonic_s - _SEARCH_DEADLINE_GUARD_S
                )
                closure_fast_limited = False
                if closure_task and not closure_deep_retry:
                    closure_fast_deadline_monotonic_s = (
                        time.monotonic() + _CLOSURE_REPLAN_BUDGET_S
                    )
                    if (
                        closure_fast_deadline_monotonic_s
                        < search_deadline_monotonic_s - 1e-9
                    ):
                        search_deadline_monotonic_s = (
                            closure_fast_deadline_monotonic_s
                        )
                        closure_fast_limited = True
                try:
                    candidate_plan = build_bid_plan(
                        known[key],
                        planning_cells,
                        specs[bidder_id],
                        evaluation,
                        route_books[bidder_id],
                        beliefs[bidder_id],
                        scenario,
                        free_space,
                        grid,
                        candidate_policy,
                        frame_index,
                        on_replan_started=note_replan_started,
                        on_replan_rejected=note_replan_rejected,
                        lattice_registry=lattice_registry,
                        reverse_adjacency_registry=reverse_adjacency_registry,
                        physical_current_version=_physical_current_version(
                            scenario, now_s
                        ),
                        ranking_current_version=(
                            _physical_current_version(scenario, now_s)
                            if scenario.coverage_planner.use_current_cost
                            else 0
                        ),
                        deadline_monotonic_s=search_deadline_monotonic_s,
                        force_fast_sweep=effective_force_fast_sweep,
                        allow_certified_recovery_rejoin=closure_task,
                        allow_hybrid_connector=allow_hybrid_connector,
                        acquire_hybrid_attempt=acquire_hybrid_attempt,
                        allow_active_source=closure_source_can_chain,
                        require_recovery=not closure_task,
                        allow_terminal_hold=terminal_hold_task,
                    )
                    if candidate_plan is None:
                        rejection_code = rejection_code or "NO_BID"
                        replan_rejection_cache[rejection_key] = (
                            rejection_code
                        )
                        if (
                            rejection_code
                            in _STRUCTURAL_GEOMETRY_FAILURE_CODES
                            or closure_deep_retry
                        ):
                            remember_structural_failure(rejection_code)
                    elif closure_fast_timeout_key is not None:
                        replan_rejection_cache.pop(
                            closure_fast_timeout_key,
                            None,
                        )
                    return candidate_plan, rejection_code
                except SimulationError as error:
                    error.details.setdefault("task_key", task_id)
                    error.details.setdefault("bidder_id", bidder_id)
                    error.details.setdefault(
                        "candidate_cell_count", len(planning_cells)
                    )
                    attempt_elapsed_s = (
                        time.perf_counter() - attempt_started
                        if attempt_started is not None
                        else math.inf
                    )
                    if (
                        error.code == "LOCAL_REPLAN_DEADLINE_EXHAUSTED"
                        and closure_fast_limited
                    ):
                        rejection_code = (
                            _CLOSURE_FAST_BUDGET_FAILURE_CODE
                        )
                        replan_rejection_cache[
                            closure_fast_timeout_key
                        ] = (access_signature, frame_index)
                        closure_considered_task_keys.discard(key)
                        note_replan_rejected(rejection_code)
                        return None, rejection_code
                    if (
                        error.code == "LOCAL_REPLAN_DEADLINE_EXHAUSTED"
                        and (
                            time.monotonic() < auction_deadline_monotonic_s
                            or attempt_elapsed_s
                            < scenario.coverage_planner.local_replan_budget_s
                        )
                    ):
                        rejection_code = "LOCAL_REPLAN_NO_FEASIBLE_CANDIDATE"
                        replan_rejection_cache[rejection_key] = rejection_code
                        if closure_task:
                            remember_structural_failure(rejection_code)
                        replan_rejection_cache[deadline_cooldown_key] = frame_index
                        note_replan_rejected(rejection_code)
                        return None, rejection_code
                    if error.code in _STRUCTURAL_GEOMETRY_FAILURE_CODES:
                        replan_rejection_cache[rejection_key] = error.code
                        remember_structural_failure(error.code)
                    if error.code == "LOCAL_REPLAN_DEADLINE_EXHAUSTED":
                        replan_rejection_cache[deadline_cooldown_key] = frame_index
                        replan_accounting[
                            "local_replan_deadline_exhaustion_count"
                        ] += 1
                        record(
                            now_s,
                            "LOCAL_REPLAN_DEADLINE_EXHAUSTED",
                            frame_index=frame_index,
                            vehicle_id=bidder_id,
                            success=False,
                            details={"task_key": task_id},
                        )
                    if error.code in {
                        "HYBRID_TIMEOUT",
                        "INITIAL_PLAN_DEADLINE_EXHAUSTED",
                        "LOCAL_REPLAN_DEADLINE_EXHAUSTED",
                    }:
                        error.details.update(replan_accounting)
                    raise
                finally:
                    if attempt_started is not None:
                        connector_details = _connector_accounting_details(
                            lattice_registry,
                            attempt_connector_accounting,
                        )
                        record(now_s, "LOCAL_REPLAN_FINISHED", frame_index=frame_index,
                            vehicle_id=bidder_id, success=candidate_plan is not None,
                            details={"task_key": task_id,
                                     "replan_latency_s": time.perf_counter() - attempt_started,
                                     **connector_details})

            partial_residual_ready = (
                evaluation.status == "COMPLETED"
                or _own_region_ready_for_takeover(
                    runtimes[bidder_id],
                    views[bidder_id],
                    evaluation.status,
                    scenario.environment.confidence_threshold,
                )
            )
            whole_task_failure_key = (
                "whole_task_structural_failure",
                key,
                bidder_id,
                getattr(bidder_policy, "allocation_strategy", ""),
                getattr(evaluation, "status", ""),
                int(getattr(evaluation, "route_revision", 0)),
                _physical_current_version(scenario, now_s),
            )
            rejection_code = (
                replan_rejection_cache.get(whole_task_failure_key)
                if partial_residual_ready
                and len(candidate_cells)
                > scenario.coverage_planner.exact_cell_limit
                else None
            )
            stop_bidders = False
            plan = None
            if rejection_code is None:
                try:
                    triggered_force_fast_sweep = (
                        _force_sweep_for_triggered_task(
                            bidder_policy,
                            fault_takeover=fault_takeover,
                            closure_task=closure_task,
                        )
                    )
                    plan, rejection_code = attempt_bid_plan(
                        bidder_policy,
                        candidate_cells,
                        force_fast_sweep=triggered_force_fast_sweep,
                    )
                    if (
                        plan is None
                        and rejection_code
                        == _CLOSURE_FAST_BUDGET_FAILURE_CODE
                        and terminal_hold_task
                        and 0 < len(candidate_cells) <= 2
                        and has_attempt_budget()
                    ):
                        plan, rejection_code = attempt_bid_plan(
                            bidder_policy,
                            candidate_cells,
                            force_fast_sweep=triggered_force_fast_sweep,
                        )
                except Exception as error:
                    rejection_code = getattr(error, "code", None)
                    if (
                        isinstance(error, SimulationError)
                        and error.code == "LOCAL_REPLAN_DEADLINE_EXHAUSTED"
                    ):
                        if plans:
                            stop_bidders = True
                        plan = None
                    elif must_propagate_bid_error(error):
                        if plans:
                            stop_bidders = True
                            plan = None
                        else:
                            raise
                    elif bidder_policy is fallback or one_shot_takeover:
                        plan = None
                    else:
                        fallbacks += 1
                        try:
                            plan, rejection_code = attempt_bid_plan(
                                fallback,
                                candidate_cells,
                                force_fast_sweep=_force_sweep_for_triggered_task(
                                    fallback,
                                    fault_takeover=fault_takeover,
                                    closure_task=closure_task,
                                ),
                            )
                        except Exception as fallback_error:
                            rejection_code = getattr(
                                fallback_error, "code", rejection_code
                            )
                            if must_propagate_bid_error(fallback_error):
                                if plans:
                                    stop_bidders = True
                                    plan = None
                                else:
                                    raise
                            else:
                                plan = None

            if (
                plan is None
                and partial_residual_ready
                and len(candidate_cells)
                > scenario.coverage_planner.exact_cell_limit
                and rejection_code in _STRUCTURAL_GEOMETRY_FAILURE_CODES
            ):
                replan_rejection_cache[whole_task_failure_key] = rejection_code

            if (
                plan is None
                and not stop_bidders
                and (not one_shot_takeover or fault_takeover)
                and partial_residual_ready
                and candidate_cells
                and rejection_code in _STRUCTURAL_GEOMETRY_FAILURE_CODES
            ):
                partial_chunks = _ordered_partial_residual_chunks(
                    known[key],
                    candidate_cells,
                    evaluation,
                    route_books[bidder_id],
                    specs[bidder_id],
                    scenario,
                    grid,
                )
                if partial_chunks:
                    rotation = (
                        frame_index
                        + bidder_rank * _MAX_PARTIAL_ATTEMPTS_PER_BIDDER
                    ) % len(partial_chunks)
                    partial_chunks = (
                        partial_chunks[rotation:] + partial_chunks[:rotation]
                    )
                for partial_cells in partial_chunks[
                    :_MAX_PARTIAL_ATTEMPTS_PER_BIDDER
                ]:
                    if not has_attempt_budget():
                        break
                    try:
                        partial_plan, partial_rejection = attempt_bid_plan(
                            bidder_policy,
                            partial_cells,
                            force_fast_sweep=True,
                        )
                    except Exception as partial_error:
                        partial_rejection = getattr(partial_error, "code", None)
                        if must_propagate_bid_error(partial_error):
                            if plans:
                                stop_bidders = True
                                break
                            raise
                        partial_plan = None
                    if partial_plan is None:
                        if (
                            partial_rejection
                            not in _STRUCTURAL_GEOMETRY_FAILURE_CODES
                        ):
                            break
                        continue
                    plan = partial_plan
                    record(
                        now_s,
                        "LOCAL_REPLAN_PARTIAL_RESIDUAL",
                        frame_index=frame_index,
                        vehicle_id=bidder_id,
                        success=True,
                        details={
                            "task_key": task_id,
                            "failure_code": rejection_code,
                            "original_cell_count": len(candidate_cells),
                            "issued_cell_count": len(partial_cells),
                        },
                    )
                    break
            if stop_bidders:
                break
            if one_shot_takeover and plan is None:
                _request_event_replan_after_outcome(
                    replan_rejection_cache,
                    frame_index,
                )
                if rejection_code is None:
                    break
                if rejection_code == _CLOSURE_FAST_BUDGET_FAILURE_CODE:
                    break
                failed_signatures[bidder_id] = one_shot_failure_signature(
                    bidder_id
                )
                replan_rejection_cache[
                    ("one_shot_failed_signatures", key)
                ] = dict(failed_signatures)
                replan_rejection_cache[one_shot_cursor_key] = (
                    base_bidder_order.index(bidder_id) + 1
                ) % max(1, len(base_bidder_order))
                break
            if plan is not None:
                if one_shot_takeover:
                    failed_signatures.pop(bidder_id, None)
                    replan_rejection_cache[
                        ("one_shot_failed_signatures", key)
                    ] = dict(failed_signatures)
                    objective = preview["one_shot_objective"]
                    plan = replace(
                        plan,
                        bid=replace(plan.bid, score=1.0 / (1.0 + objective)),
                    )
                plans.append(plan)
                plan_distances[plan.bid.bidder_id] = math.hypot(
                    evaluation.estimated_position.x - known[key].centroid_x,
                    evaluation.estimated_position.y - known[key].centroid_y,
                )
                plan_energy_margins[plan.bid.bidder_id] = preview[
                    "energy_margin_wh"
                ]
                if closure_task or one_shot_takeover:
                    break
        lease = choose_lease(
            key,
            tuple(plan.bid for plan in plans),
            deadline_frame=frame_index,
            ttl_superframes=scenario.acoustic_protocol.lease_ttl_superframes,
        )
        if lease is None:
            continue
        winning_plan = next(
            plan for plan in plans if plan.bid.bidder_id == lease.winner_id
        )
        applied = runtimes[lease.winner_id].apply_path_command(
            winning_plan.command
        )
        if not applied:
            continue
        commanded_bidders.add(lease.winner_id)
        route_books[lease.winner_id] = route_after_command(
            route_books[lease.winner_id],
            winning_plan.command,
        )
        leases[key] = lease
        lease_execution_cells[key] = tuple(winning_plan.command.assigned_cells)
        added += 1
        task_id = (
            f"{key.source_vehicle_id}:{key.source_route_revision}:"
            f"{key.block_sequence}"
        )
        screened_candidates = tuple(
            bidder_id
            for bidder_id in bidder_order
            if (
                task_evaluations[bidder_id].status
                in {"ACTIVE", "HOLDING", "COMPLETED"}
                and key in views[bidder_id].tasks
                and bidder_preview(bidder_id)["cells"]
                and bidder_preview(bidder_id)["energy_feasible"]
            )
        )
        winner_preview = bidder_preview(lease.winner_id)

        def finite_diagnostic(value):
            return (
                float(value)
                if value is not None and math.isfinite(float(value))
                else None
            )

        record(
            now_s,
            "LEASE_AWARDED",
            frame_index=frame_index,
            vehicle_id=key.source_vehicle_id,
            success=True,
            details={
                "task_key": task_id,
                "winner_id": lease.winner_id,
                "score": lease.score,
                "lease_revision": lease.revision,
                "selection_mode": (
                    "one_shot_weighted_objective"
                    if one_shot_takeover
                    else "policy_score_auction"
                ),
                "winner_distance_to_task_m": plan_distances.get(
                    lease.winner_id, None
                ),
                "candidate_count": len(screened_candidates),
                "screened_candidate_ids": screened_candidates,
                "winner_available_energy_wh": finite_diagnostic(
                    winner_preview["available_energy_wh"]
                ),
                "winner_energy_lower_bound_wh": finite_diagnostic(
                    winner_preview["energy_lower_bound_wh"]
                ),
                "winner_predicted_energy_margin_wh": finite_diagnostic(
                    plan_energy_margins.get(lease.winner_id)
                ),
                "assigned_cell_count": len(
                    winning_plan.command.assigned_cells
                ),
                "assigned_cells_hex": encode_task_cells(
                    winning_plan.command.assigned_cells
                ),
                "selection_reason": (
                    "fleet_preflight_then_single_winner_plan"
                    if one_shot_takeover
                    else "policy_score"
                ),
                "objective_weights": (
                    dict(_TAKEOVER_OBJECTIVE_WEIGHTS)
                    if one_shot_takeover
                    else None
                ),
                "winner_objective_components": (
                    winner_preview.get("one_shot_objective_components")
                    if one_shot_takeover
                    else None
                ),
            },
        )
        if fault_takeover:
            record(
                now_s,
                "FAULT_TAKEOVER_ASSIGNED",
                frame_index=frame_index,
                vehicle_id=lease.winner_id,
                success=True,
                details={
                    "source_vehicle_id": key.source_vehicle_id,
                    "task_key": task_id,
                    "winner_id": lease.winner_id,
                    "winner_distance_to_task_m": plan_distances.get(
                        lease.winner_id, None
                    ),
                },
            )
        record(
            now_s,
            "PATH_COMMAND_APPLIED",
            frame_index=frame_index,
            vehicle_id=lease.winner_id,
            success=True,
            details={
                "task_key": task_id,
                "route_revision": winning_plan.command.route_revision,
                "incremental_cost": winning_plan.incremental_cost,
                "modified_path_length_m": winning_plan.modified_path_length_m,
                "original_remaining_path_length_m": winning_plan.original_remaining_path_length_m,
                "replan_latency_s": winning_plan.replan_latency_s,
                "dstar_reused_expansion_count": (
                    winning_plan.dstar_reused_expansion_count
                ),
                "dstar_new_expansion_count": winning_plan.dstar_new_expansion_count,
                "exact_cache_hit_count": winning_plan.exact_cache_hit_count,
                "connector_call_count": winning_plan.connector_call_count,
            },
        )
    final_evaluations = {
        vehicle_id: runtime.snapshot_for_evaluation()
        for vehicle_id, runtime in runtimes.items()
    }
    replan_rejection_cache[_REPLAN_TRIGGER_SNAPSHOT_KEY] = (
        _capture_replan_trigger_snapshot(
            views,
            leases,
            runtimes,
            final_evaluations,
            blocked_task_keys,
            closure_task_keys,
        )
    )
    actionable_task_exists = any(
        key not in blocked_task_keys
        and (
            key not in leases
            or leases[key].status not in {"ACTIVE", "COMPLETED"}
        )
        for key in known
    )
    if not actionable_task_exists:
        replan_rejection_cache[_REPLAN_RETRY_UNTIL_KEY] = -1
    return added, fallbacks


def _adjacency_artifact_hashes(setup) -> Tuple[str, ...]:
    registry = getattr(setup, "reverse_adjacency_registry", None)
    return () if registry is None else tuple(registry.artifact_hashes)
