"""Immutable types shared by the distributed acoustic protocol."""

import hashlib
import json
from dataclasses import asdict, dataclass
from enum import IntEnum
from typing import Optional, Tuple

from .errors import SimulationError


class SafeEnduranceLevel(IntEnum):
    CRITICAL = 0
    LOW = 1
    NORMAL = 2
    AMPLE = 3


class OperationState(IntEnum):
    COVERAGE = 0
    REPLANNING = 1
    RETURNING = 2
    FAULTED_OR_RESTRICTED = 3


class LongRequest(IntEnum):
    NONE = 0
    STATE_UPDATE = 1
    COVERAGE_OR_TASK = 2
    SAFETY = 3


class DeadlineLevel(IntEnum):
    OVERDUE = 0
    WITHIN_ONE = 1
    WITHIN_THREE = 2
    WITHIN_SIX = 3
    LATER = 4
    NO_DEADLINE = 5


@dataclass(frozen=True)
class AckAuthorizationFields:
    deadline_level: int
    utility_level: int

    def __post_init__(self):
        if (
            type(self.deadline_level) not in (int, DeadlineLevel)
            or not 0 <= int(self.deadline_level) <= 5
            or type(self.utility_level) is not int
            or not 0 <= self.utility_level <= 15
        ):
            raise SimulationError("PROTOCOL_INVALID", "ACK authorization fields are invalid")


@dataclass(frozen=True)
class CompactProbePayload:
    safe_endurance_level: SafeEnduranceLevel
    operation_state: OperationState
    long_request: LongRequest
    rolling_sequence: int


@dataclass(frozen=True)
class SafeEnduranceEstimate:
    safe_time_s: float
    ratio: float
    level: SafeEnduranceLevel
    return_feasible: bool


@dataclass(frozen=True)
class SafeEnduranceQuantizationConfig:
    low_max_ratio: float = 0.5
    normal_max_ratio: float = 1.25


SAFE_ENDURANCE_QUANTIZATION_CONFIG = SafeEnduranceQuantizationConfig()


def safe_endurance_quantization_hash(
    config: SafeEnduranceQuantizationConfig = SAFE_ENDURANCE_QUANTIZATION_CONFIG,
) -> str:
    payload = json.dumps(
        asdict(config), sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


class ProbeAction(IntEnum):
    SILENT = 0
    PROBE_ONLY = 1
    PROBE_AND_BID = 2


class LongAction(IntEnum):
    CANCEL_LONG = 0
    SEND_DELTA_PAGE = 1
    SEND_STATE_PAGE = 2


@dataclass(frozen=True)
class AcousticProtocolSpec:
    superframe_s: float
    probe_bytes: int
    ack_bytes: int
    long_page_bytes: int
    probe_slot_s: float
    ack_slot_s: float
    long_slot_s: float
    max_long_slots: int
    max_range_m: float
    sound_speed_mps: float
    rate_bps: float
    snr_threshold_db: float
    noise_sigma_db: float
    ack_max_age_s: float
    lease_ttl_superframes: int
    propagation_delay_scale: float = 1.0
    attenuation_db_per_m: float = 0.0
    background_noise_db: float = 0.0
    burst_loss_probability: float = 0.0
    ack_loss_probability: float = 0.0
    clock_drift_ppm: float = 0.0
    compact_probe_enabled: bool = False
    long_loss_probability: float = 0.0
    outage_period_frames: int = 0
    outage_frames: int = 0
    reference_snr_margin_db: float = 12.0

    @property
    def fixed_phase_s(self) -> float:
        return self.fixed_phase_s_for(5)

    def fixed_phase_s_for(self, vehicle_count: int) -> float:
        if type(vehicle_count) is not int or vehicle_count <= 0:
            raise ValueError("vehicle_count must be a positive integer")
        return vehicle_count * (self.probe_slot_s + self.ack_slot_s) + (
            self.max_long_slots * self.long_slot_s
        )


@dataclass(frozen=True)
class AcousticLink:
    sender_id: str
    receiver_id: str
    frame_index: int
    distance_m: float
    snr_db: float
    propagation_s: float
    success_probability: float
    in_range: bool
    burst_loss_probability: float = 0.0
    ack_loss_probability: float = 0.0
    long_loss_probability: float = 0.0


@dataclass(frozen=True)
class ProtocolInterval:
    stage: str
    vehicle_id: str
    start_s: float
    end_s: float


@dataclass(frozen=True)
class ProbePacket:
    protocol_version: int
    sender_id: str
    sequence: int
    sampled_at_s: float
    urgency: int
    anomaly: int
    bid_requested: bool
    energy_level: int
    route_revision: int
    long_age_level: int
    application_payload: Optional[int] = None


@dataclass(frozen=True)
class AckPacket:
    sender_id: str
    sequence: int
    sampled_at_s: float
    received_probe_ids: Tuple[str, ...]
    quantized_snr: Tuple[Tuple[str, int], ...]
    echoed_rolling_sequences: Tuple[Tuple[str, int], ...] = ()
    deadline_level: int = 5
    utility_level: int = 0

    def __post_init__(self):
        AckAuthorizationFields(self.deadline_level, self.utility_level)


@dataclass(frozen=True)
class AcousticPacketOutcome:
    packet_kind: str
    sender_id: str
    receiver_id: str
    sequence: int
    sent_at_s: float
    arrived_at_s: float
    propagation_s: float
    snr_db: float
    success: bool
    relative_range_m: Optional[float] = None
    relative_bearing_rad: Optional[float] = None


@dataclass(frozen=True)
class ProbeAckResult:
    frame_index: int
    start_s: float
    end_s: float
    intervals: Tuple[ProtocolInterval, ...]
    probes: Tuple[ProbePacket, ...]
    acks: Tuple[AckPacket, ...]
    probe_outcomes: Tuple[AcousticPacketOutcome, ...]
    ack_outcomes: Tuple[AcousticPacketOutcome, ...]


CellIndex = Tuple[int, int]


@dataclass(frozen=True, order=True)
class TaskKey:
    source_vehicle_id: str
    source_route_revision: int
    block_sequence: int


@dataclass(frozen=True)
class CoverageDelta:
    cell: CellIndex
    confidence: float
    information_value: float
    sampled_at_s: float


@dataclass(frozen=True)
class TaskDelta:
    key: TaskKey
    centroid_x: float
    centroid_y: float
    area_m2: float
    age_s: float
    severity: int
    information_value: float
    cell_bitmap_hex: str = ""
    source_health: str = ""
    source_sampled_at_s: float = 0.0


@dataclass(frozen=True)
class StateDelta:
    position_x: float
    position_y: float
    heading_rad: float
    energy_wh: float
    health: str
    sampled_at_s: float


@dataclass(frozen=True)
class SafetyStatusDelta:
    safe_time_s: float
    recovery_energy_wh: float
    reserve_energy_wh: float
    conservative_power_w: float
    sampled_at_s: float


@dataclass(frozen=True)
class TaskLeaseDelta:
    task_key: TaskKey
    owner_id: str
    lease_revision: int
    expires_frame: int
    status: str


@dataclass(frozen=True)
class LongPage:
    source_id: str
    sequence: int
    route_revision: int
    page_index: int
    page_count: int
    kind: LongAction
    sampled_at_s: float
    coverage_delta: Tuple[CoverageDelta, ...]
    task_deltas: Tuple[TaskDelta, ...]
    state_delta: Optional[StateDelta]
    safety_delta: Optional[SafetyStatusDelta] = None
    lease_deltas: Tuple[TaskLeaseDelta, ...] = ()


@dataclass(frozen=True)
class LongProposal:
    sender_id: str
    action: LongAction
    priority: int
    page: Optional[LongPage]


@dataclass(frozen=True)
class LongReservation:
    sender_id: str
    slot_index: int
    action: LongAction
    priority: int
    recipients: Tuple[str, ...]
    page: LongPage


@dataclass(frozen=True)
class ReservationResult:
    reservations: Tuple[LongReservation, ...]
    rejected: Tuple[Tuple[str, str], ...]


@dataclass(frozen=True)
class LongDelivery:
    receiver_id: str
    page: LongPage
    arrived_at_s: float
    snr_db: float


@dataclass(frozen=True)
class LongPhaseResult:
    start_s: float
    end_s: float
    intervals: Tuple[ProtocolInterval, ...]
    outcomes: Tuple[AcousticPacketOutcome, ...]
    deliveries: Tuple[LongDelivery, ...]
    collision_count: int
