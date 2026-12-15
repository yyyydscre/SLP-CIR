"""Shared immutable configuration models."""

from dataclasses import dataclass, field
from typing import Optional, Tuple

from .distributed_models import AcousticProtocolSpec


@dataclass(frozen=True)
class Point2D:
    x: float
    y: float


PolygonPoints = Tuple[Point2D, ...]


@dataclass(frozen=True)
class EnvironmentSpec:
    boundary: PolygonPoints
    obstacles: Tuple[PolygonPoints, ...]
    grid_resolution_m: float
    safety_clearance_m: float
    operating_depth_m: float
    coordinator: Point2D
    dt_s: float
    max_time_s: float
    base_current_mps: Point2D
    localization_sigma_m: float
    confidence_threshold: float
    lane_overlap_fraction: float


@dataclass(frozen=True)
class VehicleSpec:
    id: str
    start: Point2D
    recovery: Point2D
    speed_mps: float
    sonar_swath_m: float
    min_turn_radius_m: float
    initial_energy_wh: float
    distance_energy_wh_per_m: float
    turn_energy_wh_per_rad: float
    sonar_power_w: float
    transmit_power_w: float
    reserve_energy_wh: float


@dataclass(frozen=True)
class CommunicationSpec:
    period_s: float
    window_s: float
    rate_bps: float
    sound_speed_mps: float
    guard_s: float
    request_bytes: int
    grant_bytes: int
    state_base_bytes: int
    state_anomaly_bytes: int
    command_bytes: int
    attenuation_per_m: float


@dataclass(frozen=True)
class PlannerWeights:
    initial: Tuple[float, float, float, float, float]
    replan: Tuple[float, float, float, float, float, float]


@dataclass(frozen=True)
class SchedulerWeights:
    information_value: Tuple[float, float, float, float, float, float]


@dataclass(frozen=True)
class CoveragePlannerSpec:
    method: str = "multi-angle-grid"
    heading_bins: int = 24
    max_expansions: int = 50000
    connector_timeout_s: float = 1.0
    initial_plan_budget_s: float = 3600.0
    local_replan_budget_s: float = 10.0
    exact_cell_limit: int = 12
    beam_width: int = 64
    use_current_cost: bool = True
    use_dubins_shot: bool = True
    use_cell_order: bool = True
    require_precomputed_adjacency: bool = True


@dataclass(frozen=True)
class EventSpec:
    kind: str
    start_s: float
    end_s: Optional[float] = None
    vehicle_id: Optional[str] = None
    energy_delta_wh: float = 0.0
    energy_target_initial_fraction: Optional[float] = None
    current_mps: Point2D = Point2D(0.0, 0.0)


@dataclass(frozen=True)
class Scenario:
    name: str
    environment: EnvironmentSpec
    vehicle_catalog: Tuple[VehicleSpec, ...]
    active_vehicle_ids: Tuple[str, ...]
    communication: CommunicationSpec
    planner_weights: PlannerWeights
    scheduler_weights: SchedulerWeights
    events: Tuple[EventSpec, ...]
    acoustic_protocol: Optional[AcousticProtocolSpec] = None
    coverage_planner: CoveragePlannerSpec = field(default_factory=CoveragePlannerSpec)

    @property
    def vehicles(self) -> Tuple[VehicleSpec, ...]:
        catalog = {vehicle.id: vehicle for vehicle in self.vehicle_catalog}
        return tuple(catalog[vehicle_id] for vehicle_id in self.active_vehicle_ids)


CellIndex = Tuple[int, int]


@dataclass(frozen=True)
class SlotRequest:
    vehicle_id: str
    health: str
    health_severity: float
    energy_risk: float
    remaining_task_fraction: float
    coverage_anomaly_fraction: float
    information_age_s: float
    replan_benefit: float
    last_success_sequence: int
    payload_bytes: int
    estimated_position: Point2D
    distance_m: float = 0.0
    slot_duration_s: float = 0.0
    information_value: float = 0.0


@dataclass(frozen=True)
class StatePacket:
    vehicle_id: str
    sequence: int
    timestamp_s: float
    estimated_position: Point2D
    energy_wh: float
    health: str
    health_severity: float
    route_revision: int
    waypoint_index: int
    remaining_task_fraction: float
    cell_confidence: Tuple[Tuple[CellIndex, float], ...]
    released_cells: Tuple[CellIndex, ...]
    more_anomalies: bool
    payload_bytes: int


@dataclass(frozen=True)
class PathCommand:
    vehicle_id: str
    route_revision: int
    waypoints: Tuple[Point2D, ...]
    assigned_cells: Tuple[CellIndex, ...]
    executed_prefix_length: int
    recovery_waypoints: Tuple[Point2D, ...] = ()
    coverage_critical_waypoints: Tuple[Point2D, ...] = ()
    require_recovery: bool = True


@dataclass(frozen=True)
class VehicleEvaluation:
    vehicle_id: str
    truth_position: Point2D
    estimated_position: Point2D
    heading_rad: float
    energy_wh: float
    status: str
    route_revision: int
    waypoint_index: int
    distance_m: float
    transit_distance_m: float
    turn_count: int
    released_cells: Tuple[CellIndex, ...]
    require_recovery: bool = True
