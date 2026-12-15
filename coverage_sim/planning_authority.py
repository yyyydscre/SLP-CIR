"""Stable authority signatures for planning caches and artifacts."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, is_dataclass
from typing import Iterable

from .coverage_suite import normalized_geometry_hash
from .dubins import Pose2D
from .geometry import GridGeometry
from .models import CoveragePlannerSpec, Scenario, VehicleSpec


_ENDPOINT_COMPATIBILITY_AUTHORITY = {
    "version": 3,
    "max_offset_cells": 1.0,
    "max_adjusted_candidates": 16,
    "boundary_risk_turn_radius_fraction": 1.0,
    "minimum_split_budget_s": 2.0,
    "original_attempt_cap_s": 0.5,
    "original_attempt_budget_fraction": 0.1,
    "adjusted_attempt_budget_fraction": 0.8,
    "adjusted_candidate_order": "both-endpoints-then-boundary-clearance",
}


@dataclass(frozen=True)
class PlanningAuthority:
    normalized_geometry_hash: str
    grid_fingerprint: str
    vehicle_motion_signature: str
    physical_current_version: int
    ranking_current_version: int
    planner_configuration_hash: str


@dataclass(frozen=True)
class ExactCandidateKey:
    task_block_revision: str
    vehicle_id: str
    start_x_hex: str
    start_y_hex: str
    start_heading_hex: str
    insertion_index: int
    physical_current_version: int
    ranking_current_version: int
    route_revision: int

    @classmethod
    def from_request(
        cls,
        *,
        task_block_revision: str,
        vehicle_id: str,
        start_pose: Pose2D,
        insertion_index: int,
        physical_current_version: int,
        ranking_current_version: int,
        route_revision: int,
    ) -> "ExactCandidateKey":
        if not isinstance(task_block_revision, str) or not task_block_revision:
            raise ValueError("task_block_revision must be nonempty text")
        if not isinstance(vehicle_id, str) or not vehicle_id:
            raise ValueError("vehicle_id must be nonempty text")
        revisions = {
            "insertion_index": insertion_index,
            "physical_current_version": physical_current_version,
            "ranking_current_version": ranking_current_version,
            "route_revision": route_revision,
        }
        for label, value in revisions.items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{label} must be a nonnegative integer")
        pose_values = (
            start_pose.point.x,
            start_pose.point.y,
            start_pose.heading_rad,
        )
        if not all(math.isfinite(float(value)) for value in pose_values):
            raise ValueError("start_pose must contain finite values")
        return cls(
            task_block_revision=task_block_revision,
            vehicle_id=vehicle_id,
            start_x_hex=float(start_pose.point.x).hex(),
            start_y_hex=float(start_pose.point.y).hex(),
            start_heading_hex=float(start_pose.heading_rad).hex(),
            insertion_index=insertion_index,
            physical_current_version=physical_current_version,
            ranking_current_version=ranking_current_version,
            route_revision=route_revision,
        )


def planning_authority(
    scenario: Scenario,
    grid: GridGeometry,
    vehicle: VehicleSpec,
    physical_current_version: int,
    ranking_current_version: int,
) -> PlanningAuthority:
    for label, value in (
        ("physical_current_version", physical_current_version),
        ("ranking_current_version", ranking_current_version),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{label} must be a nonnegative integer")
    return PlanningAuthority(
        normalized_geometry_hash=normalized_geometry_hash(scenario),
        grid_fingerprint=grid_fingerprint(grid),
        vehicle_motion_signature=vehicle_motion_signature(vehicle),
        physical_current_version=physical_current_version,
        ranking_current_version=ranking_current_version,
        planner_configuration_hash=planner_configuration_hash(
            scenario.coverage_planner
        ),
    )


def grid_fingerprint(grid: GridGeometry) -> str:
    payload = {
        "origin_x": float(grid.origin_x).hex(),
        "origin_y": float(grid.origin_y).hex(),
        "resolution_m": float(grid.resolution_m).hex(),
        "free_mask_shape": tuple(int(value) for value in grid.free_mask.shape),
        "free_mask": grid.free_mask.tobytes(order="C").hex(),
        "navigable_mask_shape": tuple(
            int(value) for value in grid.navigable_mask.shape
        ),
        "navigable_mask": grid.navigable_mask.tobytes(order="C").hex(),
        "navigable_wkb": grid.navigable_geometry.wkb_hex,
    }
    return _digest(payload)


def vehicle_motion_signature(vehicle: VehicleSpec) -> str:
    payload = {
        "id": vehicle.id,
        "speed_mps": float(vehicle.speed_mps).hex(),
        "minimum_turn_radius_m": float(vehicle.min_turn_radius_m).hex(),
        "distance_energy_wh_per_m": float(
            vehicle.distance_energy_wh_per_m
        ).hex(),
        "turn_energy_wh_per_rad": float(vehicle.turn_energy_wh_per_rad).hex(),
    }
    return _digest(payload)


def vehicle_motion_signature_without_id(vehicle: VehicleSpec) -> str:
    """Share immutable lattice geometry only when physical motion is identical."""
    payload = {
        "speed_mps": float(vehicle.speed_mps).hex(),
        "minimum_turn_radius_m": float(vehicle.min_turn_radius_m).hex(),
        "distance_energy_wh_per_m": float(vehicle.distance_energy_wh_per_m).hex(),
        "turn_energy_wh_per_rad": float(vehicle.turn_energy_wh_per_rad).hex(),
    }
    return _digest(payload)


def planner_configuration_hash(planner: CoveragePlannerSpec) -> str:
    values = asdict(planner)
    # Whether to require the offline reverse graph is an execution policy;
    # it must not invalidate geometry or route authorities.
    values.pop("require_precomputed_adjacency", None)
    return _digest(_canonical_value(values))


def initial_route_configuration_hash(scenario: Scenario) -> str:
    """Hash every non-geometric input that changes initial sweep routes."""
    planner = asdict(scenario.coverage_planner)
    planner.pop("require_precomputed_adjacency", None)
    return _digest(
        {
            "initial_sweep_target_version": 2,
            "planner": _canonical_value(planner),
            "lane_overlap_fraction": float(
                scenario.environment.lane_overlap_fraction
            ).hex(),
        }
    )


def online_replanner_configuration_hash(planner: CoveragePlannerSpec) -> str:
    return _digest(
        {
            "planner": _canonical_value(planner),
            "endpoint_compatibility": _canonical_value(
                _ENDPOINT_COMPATIBILITY_AUTHORITY
            ),
        }
    )


def fleet_signature(vehicles: Iterable[VehicleSpec]) -> str:
    ordered = tuple(vehicles)
    if not ordered:
        raise ValueError("fleet must contain at least one vehicle")
    return _digest(tuple(_canonical_value(vehicle) for vehicle in ordered))


def _canonical_value(value):
    if is_dataclass(value):
        return _canonical_value(asdict(value))
    if isinstance(value, dict):
        return {
            str(key): _canonical_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (tuple, list)):
        return tuple(_canonical_value(item) for item in value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Authority values must be finite")
        return value.hex()
    if value is None or isinstance(value, (str, int, bool)):
        return value
    raise TypeError(f"Unsupported authority value: {type(value).__name__}")


def _digest(payload) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()
