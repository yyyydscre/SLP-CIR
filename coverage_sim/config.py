"""Scenario loading, normalization, and validation."""

import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence, Tuple

import yaml

from .errors import SimulationError
from .distributed_models import AcousticProtocolSpec
from .models import (
    CommunicationSpec,
    CoveragePlannerSpec,
    EnvironmentSpec,
    EventSpec,
    PlannerWeights,
    Point2D,
    Scenario,
    SchedulerWeights,
    VehicleSpec,
)


EVENT_KINDS = {"current_pulse", "low_energy", "mission_fault"}
_COVERAGE_PLANNER_METHODS = {
    "multi-angle-grid",
    "fixed-sweep-grid",
    "multi-angle-hybrid",
    "hierarchical-hybrid",
    "coverage-closure-lattice",
    "coverage-closure-incremental",
    "coverage-closure-ara-replan",
}
_COVERAGE_PLANNER_KEYS = {
    "method",
    "heading_bins",
    "max_expansions",
    "connector_timeout_s",
    "initial_plan_budget_s",
    "local_replan_budget_s",
    "exact_cell_limit",
    "beam_width",
    "use_current_cost",
    "use_dubins_shot",
    "use_cell_order",
    "require_precomputed_adjacency",
}


def load_scenario(path: Path) -> Scenario:
    scenario_path = Path(path)
    try:
        raw = yaml.safe_load(scenario_path.read_text(encoding="utf-8"))
        root = _mapping(raw, "scenario")
        environment = _environment(_mapping(root.get("environment"), "environment"))
        vehicles_root = _mapping(root.get("vehicles"), "vehicles")
        catalog = tuple(
            _vehicle(_mapping(item, "vehicle"))
            for item in _sequence(vehicles_root.get("catalog"), "vehicles.catalog")
        )
        active_ids = tuple(
            _text(value, "vehicles.active_ids")
            for value in _sequence(vehicles_root.get("active_ids"), "vehicles.active_ids")
        )
        communication = _communication(
            _mapping(root.get("communication"), "communication")
        )
        weights = _mapping(root.get("weights"), "weights")
        planner_weights = PlannerWeights(
            initial=_weights(weights.get("initial"), 5, "weights.initial"),
            replan=_weights(weights.get("replan"), 6, "weights.replan"),
        )
        scheduler_weights = SchedulerWeights(
            information_value=_weights(
                weights.get("information_value"),
                6,
                "weights.information_value",
            )
        )
        events = tuple(
            _event(_mapping(item, "event"))
            for item in _sequence(root.get("events", ()), "events")
        )
        protocol_raw = root.get("acoustic_protocol")
        acoustic_protocol = (
            _acoustic_protocol(_mapping(protocol_raw, "acoustic_protocol"))
            if protocol_raw is not None
            else None
        )
        planner_raw = root.get("coverage_planner")
        coverage_planner = (
            _coverage_planner(_mapping(planner_raw, "coverage_planner"))
            if planner_raw is not None
            else CoveragePlannerSpec()
        )
        scenario = Scenario(
            name=_text(root.get("name"), "name"),
            environment=environment,
            vehicle_catalog=catalog,
            active_vehicle_ids=active_ids,
            communication=communication,
            planner_weights=planner_weights,
            scheduler_weights=scheduler_weights,
            events=events,
            acoustic_protocol=acoustic_protocol,
            coverage_planner=coverage_planner,
        )
        _validate_scenario(scenario)
        return scenario
    except SimulationError:
        raise
    except (OSError, UnicodeError, yaml.YAMLError, TypeError, ValueError) as error:
        raise SimulationError(
            "SCENARIO_INVALID",
            "Scenario could not be loaded",
            {"path": str(scenario_path), "cause": str(error)},
        ) from error


def scenario_hash(scenario: Scenario) -> str:
    payload = json.dumps(
        asdict(scenario),
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _environment(raw: Mapping[str, Any]) -> EnvironmentSpec:
    return EnvironmentSpec(
        boundary=_polygon(raw.get("boundary"), "environment.boundary"),
        obstacles=tuple(
            _polygon(value, "environment.obstacles")
            for value in _sequence(raw.get("obstacles", ()), "environment.obstacles")
        ),
        grid_resolution_m=_positive(raw.get("grid_resolution_m"), "grid_resolution_m"),
        safety_clearance_m=_nonnegative(
            raw.get("safety_clearance_m"), "safety_clearance_m"
        ),
        operating_depth_m=_positive(raw.get("operating_depth_m"), "operating_depth_m"),
        coordinator=_point(raw.get("coordinator"), "coordinator"),
        dt_s=_positive(raw.get("dt_s"), "dt_s"),
        max_time_s=_positive(raw.get("max_time_s"), "max_time_s"),
        base_current_mps=_point(raw.get("base_current_mps"), "base_current_mps"),
        localization_sigma_m=_nonnegative(
            raw.get("localization_sigma_m"), "localization_sigma_m"
        ),
        confidence_threshold=_bounded_fraction(
            raw.get("confidence_threshold"), "confidence_threshold", inclusive_zero=False
        ),
        lane_overlap_fraction=_bounded_fraction(
            raw.get("lane_overlap_fraction"), "lane_overlap_fraction"
        ),
    )


def _vehicle(raw: Mapping[str, Any]) -> VehicleSpec:
    return VehicleSpec(
        id=_text(raw.get("id"), "vehicle.id"),
        start=_point(raw.get("start"), "vehicle.start"),
        recovery=_point(raw.get("recovery"), "vehicle.recovery"),
        speed_mps=_positive(raw.get("speed_mps"), "vehicle.speed_mps"),
        sonar_swath_m=_positive(raw.get("sonar_swath_m"), "vehicle.sonar_swath_m"),
        min_turn_radius_m=_positive(
            raw.get("min_turn_radius_m"), "vehicle.min_turn_radius_m"
        ),
        initial_energy_wh=_positive(
            raw.get("initial_energy_wh"), "vehicle.initial_energy_wh"
        ),
        distance_energy_wh_per_m=_positive(
            raw.get("distance_energy_wh_per_m"),
            "vehicle.distance_energy_wh_per_m",
        ),
        turn_energy_wh_per_rad=_positive(
            raw.get("turn_energy_wh_per_rad"),
            "vehicle.turn_energy_wh_per_rad",
        ),
        sonar_power_w=_positive(raw.get("sonar_power_w"), "vehicle.sonar_power_w"),
        transmit_power_w=_positive(
            raw.get("transmit_power_w"), "vehicle.transmit_power_w"
        ),
        reserve_energy_wh=_nonnegative(
            raw.get("reserve_energy_wh"), "vehicle.reserve_energy_wh"
        ),
    )


def _communication(raw: Mapping[str, Any]) -> CommunicationSpec:
    result = CommunicationSpec(
        period_s=_positive(raw.get("period_s"), "communication.period_s"),
        window_s=_positive(raw.get("window_s"), "communication.window_s"),
        rate_bps=_positive(raw.get("rate_bps"), "communication.rate_bps"),
        sound_speed_mps=_positive(
            raw.get("sound_speed_mps"), "communication.sound_speed_mps"
        ),
        guard_s=_nonnegative(raw.get("guard_s"), "communication.guard_s"),
        request_bytes=_positive_int(
            raw.get("request_bytes"), "communication.request_bytes"
        ),
        grant_bytes=_positive_int(
            raw.get("grant_bytes"), "communication.grant_bytes"
        ),
        state_base_bytes=_positive_int(
            raw.get("state_base_bytes"), "communication.state_base_bytes"
        ),
        state_anomaly_bytes=_positive_int(
            raw.get("state_anomaly_bytes"), "communication.state_anomaly_bytes"
        ),
        command_bytes=_positive_int(
            raw.get("command_bytes"), "communication.command_bytes"
        ),
        attenuation_per_m=_nonnegative(
            raw.get("attenuation_per_m"), "communication.attenuation_per_m"
        ),
    )
    if result.window_s >= result.period_s:
        _invalid("Communication window must be shorter than its period")
    if result.state_anomaly_bytes < result.state_base_bytes:
        _invalid("Anomaly packet bound must not be below base packet size")
    return result


def _acoustic_protocol(raw: Mapping[str, Any]) -> AcousticProtocolSpec:
    result = AcousticProtocolSpec(
        superframe_s=_positive(
            raw.get("superframe_s"), "acoustic_protocol.superframe_s"
        ),
        probe_bytes=_positive_int(
            raw.get("probe_bytes"), "acoustic_protocol.probe_bytes"
        ),
        ack_bytes=_positive_int(raw.get("ack_bytes"), "acoustic_protocol.ack_bytes"),
        long_page_bytes=_positive_int(
            raw.get("long_page_bytes"), "acoustic_protocol.long_page_bytes"
        ),
        probe_slot_s=_positive(
            raw.get("probe_slot_s"), "acoustic_protocol.probe_slot_s"
        ),
        ack_slot_s=_positive(
            raw.get("ack_slot_s"), "acoustic_protocol.ack_slot_s"
        ),
        long_slot_s=_positive(
            raw.get("long_slot_s"), "acoustic_protocol.long_slot_s"
        ),
        max_long_slots=_positive_int(
            raw.get("max_long_slots"), "acoustic_protocol.max_long_slots"
        ),
        max_range_m=_positive(
            raw.get("max_range_m"), "acoustic_protocol.max_range_m"
        ),
        sound_speed_mps=_positive(
            raw.get("sound_speed_mps"), "acoustic_protocol.sound_speed_mps"
        ),
        rate_bps=_positive(raw.get("rate_bps"), "acoustic_protocol.rate_bps"),
        snr_threshold_db=_finite(
            raw.get("snr_threshold_db"), "acoustic_protocol.snr_threshold_db"
        ),
        noise_sigma_db=_nonnegative(
            raw.get("noise_sigma_db"), "acoustic_protocol.noise_sigma_db"
        ),
        ack_max_age_s=_positive(
            raw.get("ack_max_age_s"), "acoustic_protocol.ack_max_age_s"
        ),
        lease_ttl_superframes=_positive_int(
            raw.get("lease_ttl_superframes"),
            "acoustic_protocol.lease_ttl_superframes",
        ),
        propagation_delay_scale=_positive(
            raw.get("propagation_delay_scale", 1.0),
            "acoustic_protocol.propagation_delay_scale",
        ),
        attenuation_db_per_m=_nonnegative(
            raw.get("attenuation_db_per_m", 0.0),
            "acoustic_protocol.attenuation_db_per_m",
        ),
        reference_snr_margin_db=_finite(
            raw.get("reference_snr_margin_db", 12.0),
            "acoustic_protocol.reference_snr_margin_db",
        ),
        background_noise_db=_nonnegative(
            raw.get("background_noise_db", 0.0),
            "acoustic_protocol.background_noise_db",
        ),
        burst_loss_probability=_bounded_probability(
            raw.get("burst_loss_probability", 0.0),
            "acoustic_protocol.burst_loss_probability",
        ),
        ack_loss_probability=_bounded_probability(
            raw.get("ack_loss_probability", 0.0),
            "acoustic_protocol.ack_loss_probability",
        ),
        clock_drift_ppm=_finite(
            raw.get("clock_drift_ppm", 0.0),
            "acoustic_protocol.clock_drift_ppm",
        ),
        compact_probe_enabled=_boolean(
            raw.get("compact_probe_enabled", False),
            "acoustic_protocol.compact_probe_enabled",
        ),
        long_loss_probability=_bounded_probability(
            raw.get("long_loss_probability", 0.0),
            "acoustic_protocol.long_loss_probability",
        ),
        outage_period_frames=_nonnegative_integer(
            raw.get("outage_period_frames", 0), "acoustic_protocol.outage_period_frames"),
        outage_frames=_nonnegative_integer(
            raw.get("outage_frames", 0), "acoustic_protocol.outage_frames"),
    )
    if result.outage_frames > result.outage_period_frames or (
        result.outage_period_frames > 0 and result.outage_frames == result.outage_period_frames
    ):
        _invalid("Periodic outage must leave at least one available frame")
    if not math.isclose(result.superframe_s, 10.0, abs_tol=1e-9):
        _invalid("Distributed protocol superframe must be exactly 10 seconds")
    if result.fixed_phase_s > result.superframe_s + 1e-9:
        _invalid("Distributed protocol phases must fit within the superframe")
    propagation_s = result.max_range_m / result.sound_speed_mps
    required_slots = (
        ("probe", result.probe_bytes, result.probe_slot_s),
        ("ack", result.ack_bytes, result.ack_slot_s),
        ("long", result.long_page_bytes, result.long_slot_s),
    )
    for label, payload_bytes, slot_s in required_slots:
        required_s = payload_bytes * 8.0 / result.rate_bps + propagation_s
        if slot_s + 1e-9 < required_s:
            _invalid(
                f"Distributed {label} slot cannot fit serialization and propagation"
            )
    return result


def _coverage_planner(raw: Mapping[str, Any]) -> CoveragePlannerSpec:
    unknown_keys = sorted(set(raw) - _COVERAGE_PLANNER_KEYS)
    if unknown_keys:
        _invalid(
            "Unsupported coverage planner option",
            {"keys": unknown_keys},
        )
    defaults = CoveragePlannerSpec()
    method = _text(raw.get("method", defaults.method), "coverage_planner.method")
    if method not in _COVERAGE_PLANNER_METHODS:
        _invalid("Unsupported coverage planner method", {"method": method})
    heading_bins = _planner_int(
        raw.get("heading_bins", defaults.heading_bins),
        "coverage_planner.heading_bins",
    )
    if heading_bins < 8:
        _invalid("coverage_planner.heading_bins must be at least 8")
    if method in {
        "coverage-closure-lattice",
        "coverage-closure-incremental",
        "coverage-closure-ara-replan",
    } and heading_bins != 24:
        _invalid("coverage-closure lattice planners require exactly 24 heading bins")
    exact_cell_limit = _planner_int(
        raw.get("exact_cell_limit", defaults.exact_cell_limit),
        "coverage_planner.exact_cell_limit",
    )
    if exact_cell_limit > 20:
        _invalid("coverage_planner.exact_cell_limit must be at most 20")
    return CoveragePlannerSpec(
        method=method,
        heading_bins=heading_bins,
        max_expansions=_planner_int(
            raw.get("max_expansions", defaults.max_expansions),
            "coverage_planner.max_expansions",
        ),
        connector_timeout_s=_positive(
            raw.get("connector_timeout_s", defaults.connector_timeout_s),
            "coverage_planner.connector_timeout_s",
        ),
        initial_plan_budget_s=_positive(
            raw.get("initial_plan_budget_s", defaults.initial_plan_budget_s),
            "coverage_planner.initial_plan_budget_s",
        ),
        local_replan_budget_s=_positive(
            raw.get("local_replan_budget_s", defaults.local_replan_budget_s),
            "coverage_planner.local_replan_budget_s",
        ),
        exact_cell_limit=exact_cell_limit,
        beam_width=_planner_int(
            raw.get("beam_width", defaults.beam_width),
            "coverage_planner.beam_width",
        ),
        use_current_cost=_boolean(
            raw.get("use_current_cost", defaults.use_current_cost),
            "coverage_planner.use_current_cost",
        ),
        use_dubins_shot=_boolean(
            raw.get("use_dubins_shot", defaults.use_dubins_shot),
            "coverage_planner.use_dubins_shot",
        ),
        use_cell_order=_boolean(
            raw.get("use_cell_order", defaults.use_cell_order),
            "coverage_planner.use_cell_order",
        ),
        require_precomputed_adjacency=_boolean(
            raw.get(
                "require_precomputed_adjacency",
                defaults.require_precomputed_adjacency,
            ),
            "coverage_planner.require_precomputed_adjacency",
        ),
    )


def _event(raw: Mapping[str, Any]) -> EventSpec:
    kind = _text(raw.get("kind"), "event.kind")
    if kind not in EVENT_KINDS:
        _invalid("Unsupported event kind", {"kind": kind})
    start_s = _nonnegative(raw.get("start_s"), "event.start_s")
    if kind == "current_pulse":
        end_s = _positive(raw.get("end_s"), "event.end_s")
        if end_s <= start_s:
            _invalid("Current pulse end must be after its start")
        return EventSpec(
            kind=kind,
            start_s=start_s,
            end_s=end_s,
            current_mps=_point(raw.get("current_mps"), "event.current_mps"),
        )
    vehicle_id = _text(raw.get("vehicle_id"), "event.vehicle_id")
    if kind == "low_energy":
        delta_raw = raw.get("energy_delta_wh")
        target_raw = raw.get("energy_target_initial_fraction")
        if delta_raw is not None and target_raw is not None:
            _invalid(
                "Low-energy event must use either a delta or target fraction"
            )
        if target_raw is not None:
            return EventSpec(
                kind=kind,
                start_s=start_s,
                vehicle_id=vehicle_id,
                energy_target_initial_fraction=_bounded_fraction(
                    target_raw,
                    "event.energy_target_initial_fraction",
                ),
            )
        return EventSpec(
            kind=kind,
            start_s=start_s,
            vehicle_id=vehicle_id,
            energy_delta_wh=_positive(
                delta_raw,
                "event.energy_delta_wh",
            ),
        )
    return EventSpec(
        kind=kind,
        start_s=start_s,
        vehicle_id=vehicle_id,
    )


def _validate_scenario(scenario: Scenario) -> None:
    if not 1 <= len(scenario.active_vehicle_ids) <= 6:
        _invalid("Active vehicle count must be between one and six")
    if (
        scenario.acoustic_protocol is not None
        and not 3 <= len(scenario.active_vehicle_ids) <= 6
    ):
        _invalid("Distributed protocol requires three to six active vehicles")
    if (
        scenario.acoustic_protocol is not None
        and scenario.acoustic_protocol.fixed_phase_s_for(
            len(scenario.active_vehicle_ids)
        )
        > scenario.acoustic_protocol.superframe_s + 1e-9
    ):
        _invalid("Distributed protocol phases must fit within the superframe")
    catalog_ids = [vehicle.id for vehicle in scenario.vehicle_catalog]
    if len(catalog_ids) != len(set(catalog_ids)):
        _invalid("Vehicle IDs must be unique")
    if len(scenario.active_vehicle_ids) != len(set(scenario.active_vehicle_ids)):
        _invalid("Active vehicle IDs must be unique")
    unknown = sorted(set(scenario.active_vehicle_ids) - set(catalog_ids))
    if unknown:
        _invalid("Active vehicle is missing from catalog", {"vehicle_ids": unknown})
    for vehicle in scenario.vehicle_catalog:
        if vehicle.reserve_energy_wh >= vehicle.initial_energy_wh:
            _invalid(
                "Vehicle reserve must be below initial energy",
                {"vehicle_id": vehicle.id},
            )
    for event in scenario.events:
        if event.vehicle_id is not None and event.vehicle_id not in catalog_ids:
            _invalid("Event vehicle is missing from catalog", {"vehicle_id": event.vehicle_id})


def _weights(value: Any, size: int, label: str) -> Tuple[float, ...]:
    values = tuple(_nonnegative(item, label) for item in _sequence(value, label))
    if len(values) != size or not math.isclose(sum(values), 1.0, abs_tol=1e-9):
        _invalid(f"{label} must contain {size} values summing to one")
    return values


def _polygon(value: Any, label: str) -> Tuple[Point2D, ...]:
    points = tuple(_point(item, label) for item in _sequence(value, label))
    if len(points) < 3:
        _invalid(f"{label} must contain at least three points")
    return points


def _point(value: Any, label: str) -> Point2D:
    items = _sequence(value, label)
    if len(items) != 2:
        _invalid(f"{label} must contain exactly two coordinates")
    return Point2D(_finite(items[0], label), _finite(items[1], label))


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _invalid(f"{label} must be an object")
    return value


def _sequence(value: Any, label: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        _invalid(f"{label} must be an array")
    return value


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _invalid(f"{label} must be non-empty text")
    return value.strip()


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool):
        _invalid(f"{label} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError):
        _invalid(f"{label} must be numeric")
    if not math.isfinite(result):
        _invalid(f"{label} must be finite")
    return result


def _positive(value: Any, label: str) -> float:
    result = _finite(value, label)
    if result <= 0:
        _invalid(f"{label} must be positive")
    return result


def _nonnegative(value: Any, label: str) -> float:
    result = _finite(value, label)
    if result < 0:
        _invalid(f"{label} must be non-negative")
    return result


def _positive_int(value: Any, label: str) -> int:
    result = _positive(value, label)
    if not result.is_integer():
        _invalid(f"{label} must be an integer")
    return int(result)


def _nonnegative_integer(value: Any, label: str) -> int:
    result = _nonnegative(value, label)
    if not result.is_integer():
        _invalid(f"{label} must be an integer")
    return int(result)


def _planner_int(value: Any, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        _invalid(f"{label} must be a positive integer")
    return value


def _boolean(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        _invalid(f"{label} must be a boolean")
    return value


def _bounded_fraction(value: Any, label: str, inclusive_zero: bool = True) -> float:
    result = _finite(value, label)
    lower_valid = result >= 0 if inclusive_zero else result > 0
    if not lower_valid or result >= 1:
        _invalid(f"{label} must be between zero and one")
    return result


def _bounded_probability(value: Any, label: str) -> float:
    result = _finite(value, label)
    if not 0.0 <= result < 1.0:
        _invalid(f"{label} must be at least zero and below one")
    return result


def _invalid(message: str, details: Mapping[str, object] = None) -> None:
    raise SimulationError("SCENARIO_INVALID", message, details)
