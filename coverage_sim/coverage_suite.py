"""Frozen three-map coverage suite and derived mission parameters."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Tuple

from .config import load_scenario
from .geometry import build_free_space
from .models import Point2D, Scenario


FIXED_MAP_FILES = (
    "coverage_m1_open.yaml",
    "coverage_m2_irregular.yaml",
    "coverage_m3_corridors.yaml",
)
_TIME_FACTORS = {
    "coverage_m1_open": 4.0,
    "coverage_m2_irregular": 5.5,
    "coverage_m3_corridors": 5.5,
}
_INITIAL_PLAN_BUDGETS_S = {
    "coverage_m1_open": 180.0,
}


@dataclass(frozen=True)
class FixedMapDerivation:
    scenario_name: str
    geometry_hash: str
    free_area_m2: float
    fleet_coverage_rate_m2ps: float
    t_lower_s: float
    max_time_s: float
    fault_time_s: float
    low_energy_time_s: float
    initial_plan_budget_s: float


def align_to_step(value_s: float, dt_s: float) -> float:
    if not math.isfinite(value_s) or value_s < 0.0:
        raise ValueError("value_s must be finite and nonnegative")
    if not math.isfinite(dt_s) or dt_s <= 0.0:
        raise ValueError("dt_s must be finite and positive")
    return math.ceil((value_s - 1e-12) / dt_s) * dt_s


def normalized_geometry_hash(scenario: Scenario) -> str:
    payload = {
        "boundary": _canonical_ring(scenario.environment.boundary),
        "obstacles": sorted(
            _canonical_ring(obstacle)
            for obstacle in scenario.environment.obstacles
        ),
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def derive_fixed_map(
    scenario: Scenario,
    *,
    validate_configured: bool = False,
) -> FixedMapDerivation:
    try:
        time_factor = _TIME_FACTORS[scenario.name]
    except KeyError as error:
        raise ValueError(f"Unknown fixed map: {scenario.name}") from error
    free_space = build_free_space(scenario)
    free_area_m2 = float(free_space.coverage_area.area)
    fleet_rate = sum(
        vehicle.speed_mps
        * vehicle.sonar_swath_m
        * (1.0 - scenario.environment.lane_overlap_fraction)
        for vehicle in scenario.vehicles
    )
    t_lower_s = free_area_m2 / fleet_rate
    result = FixedMapDerivation(
        scenario_name=scenario.name,
        geometry_hash=normalized_geometry_hash(scenario),
        free_area_m2=free_area_m2,
        fleet_coverage_rate_m2ps=fleet_rate,
        t_lower_s=t_lower_s,
        max_time_s=math.ceil(time_factor * t_lower_s / 60.0) * 60.0,
        fault_time_s=align_to_step(
            0.35 * t_lower_s,
            scenario.environment.dt_s,
        ),
        low_energy_time_s=align_to_step(
            0.55 * t_lower_s,
            scenario.environment.dt_s,
        ),
        initial_plan_budget_s=_INITIAL_PLAN_BUDGETS_S.get(
            scenario.name,
            math.ceil(7200.0 * free_area_m2 / 41790.0 / 60.0) * 60.0,
        ),
    )
    if validate_configured:
        _validate_configured_values(scenario, result)
    return result


def load_fixed_suite(scenario_dir: Path) -> Tuple[Scenario, ...]:
    root = Path(scenario_dir)
    scenarios = tuple(load_scenario(root / name) for name in FIXED_MAP_FILES)
    for scenario in scenarios:
        derive_fixed_map(scenario, validate_configured=True)
    return scenarios


def _canonical_ring(points: Iterable[Point2D]) -> Tuple[Tuple[str, str], ...]:
    values = tuple((float(point.x).hex(), float(point.y).hex()) for point in points)
    if len(values) < 3:
        raise ValueError("Geometry ring must contain at least three points")
    if values[0] == values[-1]:
        values = values[:-1]
    forward = tuple(values[index:] + values[:index] for index in range(len(values)))
    reversed_values = tuple(reversed(values))
    backward = tuple(
        reversed_values[index:] + reversed_values[:index]
        for index in range(len(reversed_values))
    )
    return min(forward + backward)


def _validate_configured_values(
    scenario: Scenario,
    derived: FixedMapDerivation,
) -> None:
    checks = (
        ("max_time_s", scenario.environment.max_time_s, derived.max_time_s),
        (
            "initial_plan_budget_s",
            scenario.coverage_planner.initial_plan_budget_s,
            derived.initial_plan_budget_s,
        ),
    )
    for label, observed, expected in checks:
        if not math.isclose(observed, expected, abs_tol=1e-9):
            raise ValueError(
                f"{scenario.name} {label} is {observed}, expected {expected}"
            )

    faults = tuple(
        event
        for event in scenario.events
        if event.kind == "mission_fault" and event.vehicle_id == "auv-02"
    )
    low_energy = tuple(
        event
        for event in scenario.events
        if event.kind == "low_energy" and event.vehicle_id == "auv-03"
    )
    if len(faults) != 1 or not math.isclose(
        faults[0].start_s,
        derived.fault_time_s,
        abs_tol=1e-9,
    ):
        raise ValueError(f"{scenario.name} mission_fault timing does not match")
    if len(low_energy) != 1 or not math.isclose(
        low_energy[0].start_s,
        derived.low_energy_time_s,
        abs_tol=1e-9,
    ):
        raise ValueError(f"{scenario.name} low_energy timing does not match")
    if low_energy[0].energy_target_initial_fraction != 0.05:
        raise ValueError(f"{scenario.name} low_energy target fraction must be 0.05")
