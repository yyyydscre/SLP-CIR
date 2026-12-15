"""Independent per-vehicle belief updated only by local sensing and received packets."""

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Optional, Sequence, Tuple

import numpy as np

from .coverage_map import BeliefCoverage, CoverageReport
from .communication import decode_compact_probe
from .distributed_models import (
    AcousticPacketOutcome,
    CoverageDelta,
    LongPage,
    ProbePacket,
    StateDelta,
    TaskDelta,
    TaskKey,
)
from .errors import SimulationError
from .geometry import GridGeometry
from .models import Scenario
from .task_geometry import decode_task_cells


@dataclass(frozen=True)
class LocalObservation:
    owner_id: str
    sampled_at_s: float
    coverage_delta: Tuple[CoverageDelta, ...]
    state_delta: Optional[StateDelta]
    task_deltas: Tuple[TaskDelta, ...]


@dataclass(frozen=True)
class MergeResult:
    applied: bool
    reason: str
    updated_cells: Tuple[Tuple[int, int], ...] = ()
    updated_tasks: Tuple[TaskKey, ...] = ()
    updated_state: bool = False


@dataclass(frozen=True)
class NeighborBeliefView:
    vehicle_id: str
    probe_sequence: int
    route_revision: int
    received_at_s: float
    sampled_at_s: float
    information_age_s: float
    snr_db: float
    state: Optional[StateDelta]
    safe_endurance_level: Optional[int] = None
    operation_state: Optional[int] = None
    long_request: Optional[int] = None
    compact_sequence: Optional[int] = None
    relative_range_m: Optional[float] = None
    relative_bearing_rad: Optional[float] = None
    propagation_s: Optional[float] = None
    success_ewma: Optional[float] = None
    probe_age_s: Optional[float] = None
    long_age_s: Optional[float] = None
    state_update_age_s: Optional[float] = None
    pending_sync: Optional[bool] = None


@dataclass(frozen=True)
class LocalBeliefView:
    owner_id: str
    now_s: float
    coverage_confidence: np.ndarray
    coverage_known_mask: np.ndarray
    neighbors: Mapping[str, NeighborBeliefView]
    tasks: Mapping[TaskKey, TaskDelta]
    local_state: Optional[StateDelta]


@dataclass
class _NeighborRecord:
    vehicle_id: str
    probe_sequence: int = -1
    route_revision: int = -1
    received_at_s: float = 0.0
    sampled_at_s: float = 0.0
    snr_db: float = 0.0
    state: Optional[StateDelta] = None
    safe_endurance_level: Optional[int] = None
    operation_state: Optional[int] = None
    long_request: Optional[int] = None
    compact_sequence: Optional[int] = None
    relative_range_m: Optional[float] = None
    relative_bearing_rad: Optional[float] = None
    propagation_s: Optional[float] = None
    success_ewma: Optional[float] = None
    last_probe_sample_s: Optional[float] = None
    last_long_sample_s: Optional[float] = None
    last_state_sample_s: Optional[float] = None
    pending_sync: Optional[bool] = None


class LocalBelief:
    def __init__(
        self,
        owner_id: str,
        scenario: Scenario,
        grid: GridGeometry,
        routes: Mapping[str, object],
    ) -> None:
        vehicle_ids = {vehicle.id for vehicle in scenario.vehicles}
        if owner_id not in vehicle_ids:
            raise SimulationError(
                "BELIEF_INVALID",
                "Local belief owner is not an active vehicle",
                {"vehicle_id": owner_id},
            )
        self.owner_id = owner_id
        self.grid = grid
        self.coverage = BeliefCoverage.empty(
            grid,
            scenario.environment.confidence_threshold,
        )
        self._known_mask = np.zeros(grid.free_mask.shape, dtype=np.bool_)
        self._vehicle_ids = vehicle_ids
        self._neighbors = {}
        self._tasks = {}
        self._page_versions = {}
        self._source_revisions = {}
        self._cell_versions = {}
        self._local_state = None
        self._last_local_sample_s = -math.inf
        self._link_sequences = {}
        for owner_index, vehicle_id in enumerate(sorted(routes)):
            self.coverage.mark_assigned(
                tuple(routes[vehicle_id].assigned_cells),
                owner_index,
            )

    @classmethod
    def from_initial_plan(
        cls,
        owner_id: str,
        scenario: Scenario,
        grid: GridGeometry,
        routes: Mapping[str, object],
    ) -> "LocalBelief":
        return cls(owner_id, scenario, grid, routes)

    def observe_local(self, sample: LocalObservation) -> None:
        if sample.owner_id != self.owner_id:
            raise SimulationError(
                "BELIEF_INVALID",
                "Local observation owner does not match the belief owner",
            )
        if (
            not math.isfinite(sample.sampled_at_s)
            or sample.sampled_at_s < self._last_local_sample_s - 1e-9
        ):
            raise SimulationError(
                "BELIEF_INVALID",
                "Local observation time regressed or is invalid",
            )
        self._validate_deltas(
            sample.coverage_delta,
            sample.task_deltas,
            sample.state_delta,
            sample.sampled_at_s,
        )
        self._apply_coverage(sample.coverage_delta, source_revision=0, sequence=0)
        for task in sample.task_deltas:
            self._tasks[task.key] = task
        self._local_state = sample.state_delta or self._local_state
        self._last_local_sample_s = sample.sampled_at_s

    def receive_probe(
        self,
        packet: ProbePacket,
        received_at_s: float,
        snr_db: float,
    ) -> None:
        self._validate_source_and_time(
            packet.sender_id,
            packet.sampled_at_s,
            received_at_s,
        )
        if not math.isfinite(snr_db):
            raise SimulationError("PACKET_INVALID", "Probe SNR is invalid")
        decoded = None
        if packet.protocol_version == 2:
            decoded = decode_compact_probe(packet.application_payload)
            if (type(packet.sequence) is not int or packet.sequence < 0
                    or decoded.rolling_sequence != packet.sequence % 4):
                raise SimulationError("PACKET_INVALID", "Probe rolling sequence is invalid")
        record = self._neighbors.get(packet.sender_id)
        if record is not None and packet.sequence <= record.probe_sequence:
            return
        if record is None:
            record = _NeighborRecord(packet.sender_id)
            self._neighbors[packet.sender_id] = record
        record.probe_sequence = packet.sequence
        if decoded is None:
            record.route_revision = max(record.route_revision, packet.route_revision)
        else:
            record.safe_endurance_level = int(decoded.safe_endurance_level)
            record.operation_state = int(decoded.operation_state)
            record.long_request = int(decoded.long_request)
            record.compact_sequence = decoded.rolling_sequence
            record.pending_sync = bool(decoded.long_request)
        record.last_probe_sample_s = float(packet.sampled_at_s)
        record.received_at_s = float(received_at_s)
        record.sampled_at_s = float(packet.sampled_at_s)
        record.snr_db = float(snr_db)

    def observe_link_attempt(self, outcome: AcousticPacketOutcome) -> None:
        """Consume one scheduled arrival/timeout, never another receiver's link."""
        if outcome.receiver_id != self.owner_id:
            return
        self._validate_source_and_time(outcome.sender_id, outcome.sent_at_s, outcome.arrived_at_s)
        record = self._neighbors.setdefault(outcome.sender_id, _NeighborRecord(outcome.sender_id))
        value = float(outcome.success)
        record.success_ewma = (value if record.success_ewma is None
                               else .8 * record.success_ewma + .2 * value)
        key = (outcome.sender_id, outcome.packet_kind)
        previous = self._link_sequences.get(key, -1)
        if (not outcome.success or outcome.sequence <= previous or
                (outcome.packet_kind == "probe" and outcome.sequence < record.probe_sequence)):
            return
        self._link_sequences[key] = outcome.sequence
        record.relative_range_m = outcome.relative_range_m
        record.relative_bearing_rad = outcome.relative_bearing_rad
        record.propagation_s = outcome.propagation_s
        record.snr_db = outcome.snr_db

    def receive_page(self, page: LongPage, received_at_s: float) -> MergeResult:
        self._validate_source_and_time(
            page.source_id,
            page.sampled_at_s,
            received_at_s,
        )
        self._validate_page_shape(page)
        self._validate_deltas(
            page.coverage_delta,
            page.task_deltas,
            page.state_delta,
            page.sampled_at_s,
        )
        latest_revision = self._source_revisions.get(page.source_id, -1)
        if page.route_revision < latest_revision:
            return MergeResult(False, "STALE_REVISION")
        page_key = (page.source_id, page.route_revision, page.page_index)
        previous_sequence = self._page_versions.get(page_key)
        if previous_sequence is not None and page.sequence <= previous_sequence:
            return MergeResult(False, "DUPLICATE_PAGE")

        updated_cells = self._apply_coverage(
            page.coverage_delta,
            page.route_revision,
            page.sequence,
        )
        updated_tasks = []
        for task in page.task_deltas:
            current = self._tasks.get(task.key)
            if current is None or (
                task.age_s,
                task.severity,
                task.information_value,
            ) >= (
                current.age_s,
                current.severity,
                current.information_value,
            ) and task != current:
                self._tasks[task.key] = task
                updated_tasks.append(task.key)

        record = self._neighbors.get(page.source_id)
        if record is None:
            record = _NeighborRecord(page.source_id)
            self._neighbors[page.source_id] = record
        updated_state = False
        if page.state_delta is not None and (
            record.state is None
            or page.state_delta.sampled_at_s >= record.state.sampled_at_s
        ):
            record.state = page.state_delta
            record.last_state_sample_s = page.state_delta.sampled_at_s
            updated_state = True
        record.route_revision = max(record.route_revision, page.route_revision)
        record.last_long_sample_s = max(record.last_long_sample_s or 0., page.sampled_at_s)
        if record.pending_sync is not None:
            record.pending_sync = False
        record.received_at_s = max(record.received_at_s, float(received_at_s))
        record.sampled_at_s = max(record.sampled_at_s, float(page.sampled_at_s))
        self._source_revisions[page.source_id] = max(
            latest_revision,
            page.route_revision,
        )
        self._page_versions[page_key] = page.sequence
        return MergeResult(
            True,
            "APPLIED",
            tuple(updated_cells),
            tuple(updated_tasks),
            updated_state,
        )

    def snapshot(self, now_s: float) -> LocalBeliefView:
        if not math.isfinite(now_s) or now_s < 0:
            raise SimulationError("BELIEF_INVALID", "Belief view time is invalid")
        confidence = self.coverage.confidence.copy()
        known = self._known_mask.copy()
        confidence.flags.writeable = False
        known.flags.writeable = False
        neighbors = {
            vehicle_id: NeighborBeliefView(
                vehicle_id=vehicle_id,
                probe_sequence=record.probe_sequence,
                route_revision=record.route_revision,
                received_at_s=record.received_at_s,
                sampled_at_s=record.sampled_at_s,
                information_age_s=max(0.0, now_s - record.sampled_at_s),
                snr_db=record.snr_db,
                state=record.state,
                safe_endurance_level=record.safe_endurance_level,
                operation_state=record.operation_state,
                long_request=record.long_request,
                compact_sequence=record.compact_sequence,
                relative_range_m=record.relative_range_m,
                relative_bearing_rad=record.relative_bearing_rad,
                propagation_s=record.propagation_s,
                success_ewma=record.success_ewma,
                probe_age_s=(None if record.last_probe_sample_s is None else max(0., now_s - record.last_probe_sample_s)),
                long_age_s=(None if record.last_long_sample_s is None else max(0., now_s - record.last_long_sample_s)),
                state_update_age_s=(None if record.last_state_sample_s is None else max(0., now_s - record.last_state_sample_s)),
                pending_sync=record.pending_sync,
            )
            for vehicle_id, record in sorted(self._neighbors.items())
        }
        return LocalBeliefView(
            owner_id=self.owner_id,
            now_s=float(now_s),
            coverage_confidence=confidence,
            coverage_known_mask=known,
            neighbors=MappingProxyType(neighbors),
            tasks=MappingProxyType(dict(sorted(self._tasks.items()))),
            local_state=self._local_state,
        )

    def _apply_coverage(
        self,
        deltas: Sequence[CoverageDelta],
        source_revision: int,
        sequence: int,
    ) -> Tuple[Tuple[int, int], ...]:
        accepted = []
        for delta in deltas:
            # Route revisions belong to individual vehicles. They cannot outrank
            # a fresher scan made by another source (local scans use revision 0).
            version = (delta.sampled_at_s, source_revision, sequence)
            if version < self._cell_versions.get(delta.cell, (-math.inf, -1, -1)):
                continue
            self._cell_versions[delta.cell] = version
            accepted.append(delta)
        if accepted:
            self.coverage.apply_report(
                CoverageReport(
                    cell_confidence=tuple(
                        (item.cell, max(float(self.coverage.confidence[item.cell]), item.confidence))
                        for item in accepted
                    ),
                    released_cells=(),
                    timestamp_s=max(item.sampled_at_s for item in accepted),
                )
            )
            for item in accepted:
                self._known_mask[item.cell] = True
        return tuple(item.cell for item in accepted)

    def _validate_source_and_time(
        self,
        source_id: str,
        sampled_at_s: float,
        received_at_s: float,
    ) -> None:
        if source_id not in self._vehicle_ids or source_id == self.owner_id:
            raise SimulationError(
                "PACKET_INVALID",
                "Packet source is not a remote active vehicle",
                {"vehicle_id": source_id},
            )
        if (
            not math.isfinite(sampled_at_s)
            or not math.isfinite(received_at_s)
            or sampled_at_s < 0
            or received_at_s + 1e-9 < sampled_at_s
        ):
            raise SimulationError(
                "PACKET_INVALID",
                "Packet sample or receive time is invalid",
            )

    @staticmethod
    def _validate_page_shape(page: LongPage) -> None:
        if (
            page.sequence < 0
            or page.route_revision < 0
            or page.page_count <= 0
            or page.page_index not in range(page.page_count)
        ):
            raise SimulationError("PACKET_INVALID", "Long page metadata is invalid")

    def _validate_deltas(
        self,
        coverage_delta: Sequence[CoverageDelta],
        task_deltas: Sequence[TaskDelta],
        state_delta: Optional[StateDelta],
        sampled_at_s: float,
    ) -> None:
        for item in coverage_delta:
            row, col = item.cell
            if (
                not 0 <= row < self.grid.height
                or not 0 <= col < self.grid.width
                or not self.grid.free_mask[item.cell]
                or not math.isfinite(item.confidence)
                or not 0.0 <= item.confidence <= 1.0
                or not math.isfinite(item.information_value)
                or not 0.0 <= item.information_value <= 1.0
                or not math.isfinite(item.sampled_at_s)
                or item.sampled_at_s > sampled_at_s + 1e-9
            ):
                raise SimulationError("PACKET_INVALID", "Coverage delta is invalid")
        for item in task_deltas:
            try:
                cells = decode_task_cells(item.cell_bitmap_hex)
            except (ValueError, TypeError) as error:
                raise SimulationError("PACKET_INVALID", "Task geometry is invalid") from error
            if any(not (0 <= r < self.grid.height and 0 <= c < self.grid.width)
                   or not self.grid.free_mask[r, c] for r, c in cells):
                raise SimulationError("PACKET_INVALID", "Task geometry leaves the map")
            values = (
                item.centroid_x,
                item.centroid_y,
                item.area_m2,
                item.age_s,
                item.information_value,
                item.source_sampled_at_s,
            )
            if (
                not all(math.isfinite(value) for value in values)
                or item.area_m2 <= 0
                or item.age_s < 0
                or item.source_sampled_at_s < 0
                or item.source_sampled_at_s > sampled_at_s + 1e-9
                or item.source_health not in {
                    "",
                    "ACTIVE",
                    "HOLDING",
                    "COMPLETED",
                    "RETURNING",
                    "FAULTED",
                }
                or item.severity not in range(4)
                or not 0.0 <= item.information_value <= 1.0
            ):
                raise SimulationError("PACKET_INVALID", "Task delta is invalid")
        if state_delta is not None:
            numeric = (
                state_delta.position_x,
                state_delta.position_y,
                state_delta.heading_rad,
                state_delta.energy_wh,
                state_delta.sampled_at_s,
            )
            if (
                not all(math.isfinite(value) for value in numeric)
                or state_delta.energy_wh < 0
                or state_delta.sampled_at_s > sampled_at_s + 1e-9
                or not state_delta.health
            ):
                raise SimulationError("PACKET_INVALID", "State delta is invalid")
