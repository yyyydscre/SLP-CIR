"""Intermittent single-channel acoustic TDMA communication."""

import math
from dataclasses import dataclass, replace
from typing import Callable, Dict, Mapping, Optional, Sequence, Tuple

from .errors import SimulationError
from .distributed_models import (
    CompactProbePayload,
    LongRequest,
    OperationState,
    SAFE_ENDURANCE_QUANTIZATION_CONFIG,
    SafeEnduranceEstimate,
    SafeEnduranceLevel,
)
from .models import (
    CommunicationSpec,
    SchedulerWeights,
    SlotRequest,
    StatePacket,
)
from .randomness import RandomOracle


def encode_compact_probe(payload: CompactProbePayload) -> int:
    if not isinstance(payload, CompactProbePayload):
        raise SimulationError("PACKET_INVALID", "Compact probe type is invalid")
    enum_fields = (
        (payload.safe_endurance_level, SafeEnduranceLevel),
        (payload.operation_state, OperationState),
        (payload.long_request, LongRequest),
    )
    if any(not isinstance(value, expected) for value, expected in enum_fields):
        raise SimulationError("PACKET_INVALID", "Compact probe enum is not two-bit")
    if type(payload.rolling_sequence) is not int or not 0 <= payload.rolling_sequence < 4:
        raise SimulationError("PACKET_INVALID", "Compact probe sequence is not two-bit")
    return (
        int(payload.safe_endurance_level) << 6
        | int(payload.operation_state) << 4
        | int(payload.long_request) << 2
        | payload.rolling_sequence
    )


def decode_compact_probe(value: int) -> CompactProbePayload:
    if type(value) is not int or not 0 <= value <= 0xFF:
        raise SimulationError("PACKET_INVALID", "Compact probe must be one byte")
    return CompactProbePayload(
        SafeEnduranceLevel((value >> 6) & 0x03),
        OperationState((value >> 4) & 0x03),
        LongRequest((value >> 2) & 0x03),
        value & 0x03,
    )


def estimate_safe_endurance(
    remaining_energy_wh: float,
    recovery_energy_wh: float,
    reserve_energy_wh: float,
    conservative_power_w: float,
    remaining_task_s: Optional[float],
    superframe_s: float,
    minimum_power_w: float = 1e-6,
    return_feasible: bool = True,
) -> SafeEnduranceEstimate:
    values = (
        remaining_energy_wh, recovery_energy_wh, reserve_energy_wh,
        conservative_power_w, remaining_task_s, superframe_s, minimum_power_w,
    )
    try:
        finite_inputs = all(
            type(value) in (int, float) and math.isfinite(float(value))
            for value in values
        )
    except OverflowError:
        finite_inputs = False
    valid = (
        finite_inputs
        and remaining_energy_wh >= 0.0
        and recovery_energy_wh >= 0.0
        and reserve_energy_wh >= 0.0
        and conservative_power_w > 0.0
        and remaining_task_s >= 0.0
        and superframe_s > 0.0
        and minimum_power_w > 0.0
        and type(return_feasible) is bool
        and return_feasible
    )
    if not valid:
        return SafeEnduranceEstimate(0.0, 0.0, SafeEnduranceLevel.CRITICAL, False)
    numerator = remaining_energy_wh - recovery_energy_wh - reserve_energy_wh
    if not math.isfinite(numerator) or numerator <= 0.0:
        return SafeEnduranceEstimate(0.0, 0.0, SafeEnduranceLevel.CRITICAL, False)
    safe_time_s = (numerator / max(conservative_power_w, minimum_power_w)) * 3600.0
    if not math.isfinite(safe_time_s):
        return SafeEnduranceEstimate(0.0, 0.0, SafeEnduranceLevel.CRITICAL, False)
    ratio = safe_time_s / max(remaining_task_s, superframe_s)
    if not math.isfinite(ratio):
        return SafeEnduranceEstimate(0.0, 0.0, SafeEnduranceLevel.CRITICAL, False)
    level = (
        SafeEnduranceLevel.LOW
        if ratio <= SAFE_ENDURANCE_QUANTIZATION_CONFIG.low_max_ratio
        else SafeEnduranceLevel.NORMAL
        if ratio <= SAFE_ENDURANCE_QUANTIZATION_CONFIG.normal_max_ratio
        else SafeEnduranceLevel.AMPLE
    )
    return SafeEnduranceEstimate(safe_time_s, ratio, level, True)


@dataclass(frozen=True)
class StageInterval:
    stage: str
    start_s: float
    end_s: float
    vehicle_id: Optional[str] = None
    success: Optional[bool] = None

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass(frozen=True)
class TransmissionOutcome:
    vehicle_id: str
    success: bool
    duration_s: float
    reason: str = ""


@dataclass(frozen=True)
class WindowResult:
    window_index: int
    start_s: float
    end_s: float
    request_outcomes: Tuple[TransmissionOutcome, ...]
    selected_order: Tuple[str, ...]
    grant_outcomes: Tuple[TransmissionOutcome, ...]
    packet_outcomes: Tuple[TransmissionOutcome, ...]
    intervals: Tuple[StageInterval, ...]
    remaining_s: float
    received_packets: Tuple[StatePacket, ...]
    request_information_values: Tuple[Tuple[str, float], ...]

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


def slot_duration_s(
    payload_bytes: int,
    rate_bps: float,
    distance_m: float,
    sound_speed_mps: float,
    guard_s: float,
) -> float:
    values = (rate_bps, distance_m, sound_speed_mps, guard_s)
    if (
        isinstance(payload_bytes, bool)
        or int(payload_bytes) != payload_bytes
        or payload_bytes <= 0
        or not all(math.isfinite(float(value)) for value in values)
        or rate_bps <= 0
        or distance_m < 0
        or sound_speed_mps <= 0
        or guard_s < 0
    ):
        raise SimulationError("PACKET_INVALID", "Slot timing inputs are invalid")
    return payload_bytes * 8.0 / rate_bps + distance_m / sound_speed_mps + guard_s


class _Scheduler:
    def order(
        self,
        requests: Sequence[SlotRequest],
        data_budget_s: float,
        history: Mapping[str, object],
        oracle: RandomOracle,
        window_index: int,
    ) -> Tuple[str, ...]:
        raise NotImplementedError


class FixedIdScheduler(_Scheduler):
    def order(self, requests, data_budget_s, history, oracle, window_index):
        return _greedy_pack(
            sorted(requests, key=lambda request: request.vehicle_id),
            data_budget_s,
        )


class RoundRobinScheduler(_Scheduler):
    def order(self, requests, data_budget_s, history, oracle, window_index):
        ordered = sorted(requests, key=lambda request: request.vehicle_id)
        if ordered:
            offset = int(window_index) % len(ordered)
            ordered = ordered[offset:] + ordered[:offset]
        return _greedy_pack(ordered, data_budget_s)


class RandomScheduler(_Scheduler):
    def order(self, requests, data_budget_s, history, oracle, window_index):
        ordered = sorted(
            requests,
            key=lambda request: (
                oracle.uniform(
                    "scheduler_random", window_index, request.vehicle_id
                ),
                request.vehicle_id,
            ),
        )
        return _greedy_pack(ordered, data_budget_s)


class AgeOnlyScheduler(_Scheduler):
    def order(self, requests, data_budget_s, history, oracle, window_index):
        ordered = sorted(
            requests,
            key=lambda request: (
                -request.information_age_s,
                request.slot_duration_s,
                request.vehicle_id,
            ),
        )
        return _greedy_pack(ordered, data_budget_s)


class ProposedScheduler(_Scheduler):
    def __init__(self, quantum_s: float = 0.01) -> None:
        if not math.isfinite(quantum_s) or quantum_s <= 0:
            raise ValueError("Scheduler quantum must be positive")
        self.quantum_s = float(quantum_s)

    def order(self, requests, data_budget_s, history, oracle, window_index):
        _validate_scheduler_inputs(requests, data_budget_s)
        capacity = max(0, int(math.floor(data_budget_s / self.quantum_s + 1e-12)))
        states = [None] * (capacity + 1)
        states[0] = (0.0, 0, ())
        by_id = {request.vehicle_id: request for request in requests}
        for request in sorted(requests, key=lambda item: item.vehicle_id):
            weight = int(math.ceil(request.slot_duration_s / self.quantum_s - 1e-12))
            if weight > capacity:
                continue
            for current_capacity in range(capacity, weight - 1, -1):
                previous = states[current_capacity - weight]
                if previous is None:
                    continue
                candidate = (
                    previous[0] + request.information_value,
                    previous[1] + weight,
                    previous[2] + (request.vehicle_id,),
                )
                if _better_knapsack_state(candidate, states[current_capacity]):
                    states[current_capacity] = candidate
        best = None
        for state in states:
            if _better_knapsack_state(state, best):
                best = state
        selected = () if best is None else best[2]
        return tuple(
            request.vehicle_id
            for request in sorted(
                (by_id[vehicle_id] for vehicle_id in selected),
                key=lambda request: (
                    -request.information_value / request.slot_duration_s,
                    -request.information_age_s,
                    request.slot_duration_s,
                    request.vehicle_id,
                ),
            )
        )


SCHEDULERS = {
    "fixed-id": FixedIdScheduler,
    "round-robin": RoundRobinScheduler,
    "random": RandomScheduler,
    "age-only": AgeOnlyScheduler,
    "proposed": ProposedScheduler,
}


class CommunicationEngine:
    def __init__(
        self,
        spec: CommunicationSpec,
        scheduler: _Scheduler,
        weights: SchedulerWeights,
    ) -> None:
        self.spec = spec
        self.scheduler = scheduler
        self.weights = weights

    def run_uplink(
        self,
        window_index: int,
        now_s: float,
        local_requests: Sequence[SlotRequest],
        packet_builders: Mapping[str, Callable[[], StatePacket]],
        belief_history: Mapping[str, object],
        oracle: RandomOracle,
        reserved_downlink_s: float = 0.0,
    ) -> WindowResult:
        if (
            not math.isfinite(reserved_downlink_s)
            or reserved_downlink_s < 0
            or reserved_downlink_s >= self.spec.window_s
        ):
            raise SimulationError(
                "COMM_WINDOW_INFEASIBLE", "Reserved downlink time is invalid"
            )
        request_by_id = {}
        for request in local_requests:
            if request.vehicle_id in request_by_id:
                raise SimulationError("PACKET_INVALID", "Duplicate slot request")
            request_by_id[request.vehicle_id] = request

        window_end = now_s + self.spec.window_s
        cursor = float(now_s)
        intervals = []
        request_outcomes = []
        successful = []
        for request in sorted(local_requests, key=lambda item: item.vehicle_id):
            distance = _request_distance(request)
            duration = slot_duration_s(
                self.spec.request_bytes,
                self.spec.rate_bps,
                distance,
                self.spec.sound_speed_mps,
                self.spec.guard_s,
            )
            cursor = self._reserve(cursor, duration, window_end)
            success = _link_success(
                self.spec,
                distance,
                oracle.uniform("request_link", window_index, request.vehicle_id),
            )
            intervals.append(
                StageInterval(
                    "request",
                    cursor - duration,
                    cursor,
                    request.vehicle_id,
                    success,
                )
            )
            request_outcomes.append(
                TransmissionOutcome(request.vehicle_id, success, duration)
            )
            if success:
                successful.append(request)

        farthest = max((_request_distance(item) for item in successful), default=0.0)
        grant_duration = slot_duration_s(
            self.spec.grant_bytes,
            self.spec.rate_bps,
            farthest,
            self.spec.sound_speed_mps,
            self.spec.guard_s,
        )
        cursor = self._reserve(cursor, grant_duration, window_end)
        intervals.append(StageInterval("grant", cursor - grant_duration, cursor))

        normalized = tuple(self._normalize_request(request) for request in successful)
        budget = max(0.0, window_end - cursor - reserved_downlink_s)
        selected_order = tuple(
            self.scheduler.order(
                normalized,
                budget,
                belief_history,
                oracle,
                window_index,
            )
        )
        normalized_by_id = {request.vehicle_id: request for request in normalized}
        if len(selected_order) != len(set(selected_order)) or any(
            vehicle_id not in normalized_by_id for vehicle_id in selected_order
        ):
            raise SimulationError("PACKET_INVALID", "Scheduler returned invalid IDs")

        grant_outcomes = []
        packet_outcomes = []
        received_packets = []
        for vehicle_id in selected_order:
            request = normalized_by_id[vehicle_id]
            duration = request.slot_duration_s
            cursor = self._reserve(cursor, duration, window_end)
            grant_success = _link_success(
                self.spec,
                request.distance_m,
                oracle.uniform("grant_link", window_index, vehicle_id),
            )
            grant_outcomes.append(
                TransmissionOutcome(vehicle_id, grant_success, grant_duration)
            )
            if not grant_success:
                intervals.append(
                    StageInterval(
                        "data_idle",
                        cursor - duration,
                        cursor,
                        vehicle_id,
                        False,
                    )
                )
                packet_outcomes.append(
                    TransmissionOutcome(vehicle_id, False, duration, "GRANT_LOST")
                )
                continue

            builder = packet_builders.get(vehicle_id)
            if builder is None:
                raise SimulationError(
                    "PACKET_INVALID", "Selected request has no packet builder"
                )
            packet = builder()
            self._validate_packet(packet, request)
            data_success = _link_success(
                self.spec,
                request.distance_m,
                oracle.uniform("data_link", window_index, vehicle_id),
            )
            intervals.append(
                StageInterval(
                    "data",
                    cursor - duration,
                    cursor,
                    vehicle_id,
                    data_success,
                )
            )
            packet_outcomes.append(
                TransmissionOutcome(
                    vehicle_id,
                    data_success,
                    duration,
                    "" if data_success else "DATA_LOST",
                )
            )
            if data_success:
                received_packets.append(packet)

        remaining = max(0.0, window_end - cursor)
        if remaining > 1e-12:
            intervals.append(StageInterval("unused", cursor, window_end))
        return WindowResult(
            window_index=int(window_index),
            start_s=float(now_s),
            end_s=window_end,
            request_outcomes=tuple(request_outcomes),
            selected_order=selected_order,
            grant_outcomes=tuple(grant_outcomes),
            packet_outcomes=tuple(packet_outcomes),
            intervals=tuple(intervals),
            remaining_s=remaining,
            received_packets=tuple(received_packets),
            request_information_values=tuple(
                (request.vehicle_id, request.information_value)
                for request in normalized
            ),
        )

    def _normalize_request(self, request: SlotRequest) -> SlotRequest:
        components = (
            request.health_severity,
            request.energy_risk,
            request.remaining_task_fraction,
            request.coverage_anomaly_fraction,
            min(1.0, request.information_age_s / (5.0 * self.spec.period_s)),
            request.replan_benefit,
        )
        if any(
            not math.isfinite(value) or not 0.0 <= value <= 1.0
            for value in components
        ):
            raise SimulationError(
                "PACKET_INVALID", "Information value component is invalid"
            )
        distance = _request_distance(request)
        duration = slot_duration_s(
            request.payload_bytes,
            self.spec.rate_bps,
            distance,
            self.spec.sound_speed_mps,
            self.spec.guard_s,
        )
        value = sum(
            weight * component
            for weight, component in zip(self.weights.information_value, components)
        )
        return replace(
            request,
            distance_m=distance,
            slot_duration_s=duration,
            information_value=value,
        )

    def _validate_packet(self, packet: StatePacket, request: SlotRequest) -> None:
        if (
            not isinstance(packet, StatePacket)
            or packet.vehicle_id != request.vehicle_id
            or packet.payload_bytes < self.spec.state_base_bytes
            or packet.payload_bytes > request.payload_bytes
            or packet.payload_bytes > self.spec.state_anomaly_bytes
        ):
            raise SimulationError(
                "PACKET_INVALID", "State packet does not match its slot request"
            )

    @staticmethod
    def _reserve(cursor: float, duration: float, window_end: float) -> float:
        end = cursor + duration
        if end > window_end + 1e-9:
            raise SimulationError(
                "COMM_WINDOW_INFEASIBLE",
                "Communication stages exceed the configured window",
            )
        return min(end, window_end)


def _request_distance(request: SlotRequest) -> float:
    distance = request.distance_m
    if distance <= 0:
        distance = math.hypot(
            request.estimated_position.x, request.estimated_position.y
        )
    if not math.isfinite(distance) or distance < 0:
        raise SimulationError("PACKET_INVALID", "Request distance is invalid")
    return float(distance)


def _link_success(
    spec: CommunicationSpec, distance_m: float, uniform_value: float
) -> bool:
    probability = math.exp(-spec.attenuation_per_m * distance_m)
    return float(uniform_value) < probability


def _validate_scheduler_inputs(
    requests: Sequence[SlotRequest], data_budget_s: float
) -> None:
    if not math.isfinite(data_budget_s) or data_budget_s < 0:
        raise SimulationError("PACKET_INVALID", "Data budget is invalid")
    ids = set()
    for request in requests:
        if request.vehicle_id in ids:
            raise SimulationError("PACKET_INVALID", "Duplicate scheduler request")
        ids.add(request.vehicle_id)
        if (
            not math.isfinite(request.slot_duration_s)
            or request.slot_duration_s <= 0
            or not math.isfinite(request.information_value)
            or not 0 <= request.information_value <= 1
            or not math.isfinite(request.information_age_s)
            or request.information_age_s < 0
        ):
            raise SimulationError("PACKET_INVALID", "Scheduler request is invalid")


def _greedy_pack(
    requests: Sequence[SlotRequest], data_budget_s: float
) -> Tuple[str, ...]:
    _validate_scheduler_inputs(requests, data_budget_s)
    selected = []
    remaining = data_budget_s
    for request in requests:
        if request.slot_duration_s <= remaining + 1e-12:
            selected.append(request.vehicle_id)
            remaining -= request.slot_duration_s
    return tuple(selected)


def _better_knapsack_state(candidate, current) -> bool:
    if candidate is None:
        return False
    if current is None:
        return True
    if candidate[0] > current[0] + 1e-12:
        return True
    if current[0] > candidate[0] + 1e-12:
        return False
    if candidate[1] != current[1]:
        return candidate[1] < current[1]
    return candidate[2] < current[2]


def scheduler_from_name(name: str) -> _Scheduler:
    constructor = SCHEDULERS.get(name)
    if constructor is None:
        raise SimulationError(
            "SCENARIO_INVALID", "Unknown scheduler", {"scheduler": name}
        )
    return constructor()
