"""Immutable, content-addressed initial-route planning artifacts."""

import hashlib
import errno
import json
import logging
import math
import os
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Mapping, Optional

import numpy as np
from shapely.geometry import LineString, Point, box
from shapely.errors import GEOSException
from shapely.ops import unary_union

from .coverage_suite import normalized_geometry_hash
from .coverage_cells import Segment2D, SweepCell, build_cell_variants
from .coverage_closure import coverage_footprint, coverage_ratio
from .errors import SimulationError
from .initial_planner import RoutePlan, polyline_min_turn_radius
from .models import Point2D, Scenario
from .partition import PartitionResult
from .planning_authority import fleet_signature, initial_route_configuration_hash
from .planning_cost import current_at, validate_motion_path


_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class InitialRouteArtifactKey:
    """Seed-independent authority for a complete initial fleet route."""

    geometry_hash: str
    planner_configuration_hash: str
    fleet_signature: str

    @classmethod
    def from_scenario(cls, scenario: Scenario) -> "InitialRouteArtifactKey":
        vehicles = tuple(scenario.vehicles)
        if not 3 <= len(vehicles) <= 6:
            raise ValueError("Initial route artifacts require three to six vehicles")
        return cls(
            geometry_hash=normalized_geometry_hash(scenario),
            planner_configuration_hash=initial_route_configuration_hash(scenario),
            fleet_signature=fleet_signature(vehicles),
        )


@dataclass(frozen=True)
class InitialRouteArtifact:
    """Fully typed artifact restored only after its planning authority validates."""

    key: InitialRouteArtifactKey
    routes: Mapping[str, RoutePlan]
    partition: PartitionResult
    planning_runtime_s: float
    source_hash: str
    artifact_hash: str


def artifact_path(root: Path, key: InitialRouteArtifactKey) -> Path:
    """Return the immutable location determined solely by planning authority."""
    return (
        Path(root)
        / key.geometry_hash
        / key.planner_configuration_hash
        / (key.fleet_signature + ".json")
    )


def file_sha256(path: Path, *, deadline_check=None) -> str:
    """Hash exact stored bytes rather than a reconstructed JSON value."""
    check_deadline = deadline_check or (lambda: None)
    digest = hashlib.sha256()
    check_deadline()
    with Path(path).open("rb") as stream:
        while True:
            check_deadline()
            block = stream.read(64 * 1024)
            check_deadline()
            if not block:
                break
            digest.update(block)
    check_deadline()
    return digest.hexdigest()


def save_initial_route_artifact(
    root: Path,
    key: InitialRouteArtifactKey,
    routes,
    partition: Optional[PartitionResult] = None,
    planning_runtime_s: Optional[float] = None,
) -> InitialRouteArtifact:
    """Write one complete artifact once; an existing authority path is immutable."""
    if not isinstance(key, InitialRouteArtifactKey):
        raise ValueError("key must be an InitialRouteArtifactKey")
    if partition is None and hasattr(routes, "routes"):
        setup = routes
        routes = setup.routes
        partition = setup.partition
        planning_runtime_s = getattr(setup, "planning_runtime_s", planning_runtime_s)
    if not isinstance(partition, PartitionResult):
        raise ValueError("partition must be a PartitionResult")
    if planning_runtime_s is None:
        planning_runtime_s = 0.0
    if not math.isfinite(float(planning_runtime_s)) or planning_runtime_s < 0.0:
        raise ValueError("planning_runtime_s must be finite and nonnegative")
    typed_routes = _typed_routes(routes)
    payload = {
        "schema_version": 1,
        "key": asdict(key),
        "routes": {
            vehicle_id: _encode_route(route)
            for vehicle_id, route in sorted(typed_routes.items())
        },
        "partition": _encode_partition(partition),
        "planning_runtime_s": float(planning_runtime_s),
    }
    source_hash = _canonical_hash(payload)
    document = dict(payload, source_hash=source_hash)
    encoded = _canonical_json(document)
    path = artifact_path(root, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with immutable_artifact_lock(path):
        if path.exists():
            return _decode_artifact(
                json.loads(path.read_text(encoding="utf-8")), file_sha256(path)
            )
        temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
        try:
            with temporary.open("xb") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            # The authority lock guarantees this target is absent; never replace it otherwise.
            if path.exists():
                return _decode_artifact(
                    json.loads(path.read_text(encoding="utf-8")), file_sha256(path)
                )
            temporary.replace(path)
        finally:
            if temporary.exists():
                temporary.unlink()
        stored_hash = file_sha256(path)
        return InitialRouteArtifact(
            key=key,
            routes=typed_routes,
            partition=partition,
            planning_runtime_s=float(planning_runtime_s),
            source_hash=source_hash,
            artifact_hash=stored_hash,
        )


@contextmanager
def immutable_artifact_lock(
    path: Path, timeout_s: float = 30.0, *, deadline_check=None
):
    """Serialize immutable publication using a crash-released OS file lock."""
    if not math.isfinite(float(timeout_s)) or timeout_s <= 0.0:
        raise ValueError("timeout_s must be finite and positive")
    check_deadline = deadline_check or (lambda: None)
    check_deadline()
    path = Path(path)
    lock_path = path.with_name(path.name + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_s
    with lock_path.open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
            os.fsync(stream.fileno())
        while not _try_acquire_os_lock(stream):
            check_deadline()
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out acquiring artifact lock: {path}")
            time.sleep(0.01)
        try:
            check_deadline()
            yield
        finally:
            _release_os_lock(stream)


# Retain the Task 7 private name for subprocess and downstream compatibility.
_publish_lock = immutable_artifact_lock


def _try_acquire_os_lock(stream) -> bool:
    stream.seek(0)
    if os.name == "nt":
        import msvcrt

        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            if error.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                raise
            return False
        return True

    import fcntl

    try:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def _release_os_lock(stream) -> None:
    stream.seek(0)
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        return

    import fcntl

    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def load_validated_initial_route_artifact(
    root: Path,
    key: InitialRouteArtifactKey,
    scenario: Scenario,
    geometry,
) -> Optional[InitialRouteArtifact]:
    """Load only an artifact whose complete authority and hard gates still hold."""
    path = artifact_path(root, key)
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        artifact = _decode_artifact(raw, file_sha256(path))
        _validate_authority_and_hard_gates(artifact, key, scenario, geometry)
        return artifact
    except (OSError, UnicodeError, TypeError, ValueError, KeyError, IndexError, GEOSException,
            AttributeError, json.JSONDecodeError) as error:
        _cache_authority_miss(path, str(error))
    return None


def load_or_build_initial_route_artifact(
    root: Path,
    scenario: Scenario,
    geometry,
    builder,
) -> InitialRouteArtifact:
    """Reuse a valid initial plan or invoke its builder exactly once on a miss."""
    if not callable(builder):
        raise ValueError("builder must be callable")
    key = InitialRouteArtifactKey.from_scenario(scenario)
    existing = load_validated_initial_route_artifact(root, key, scenario, geometry)
    if existing is not None:
        return existing
    built = builder(scenario, geometry)
    routes, partition, runtime = _coerce_builder_output(built)
    typed_routes = _typed_routes(routes)
    candidate = InitialRouteArtifact(
        key=key,
        routes=typed_routes,
        partition=partition,
        planning_runtime_s=float(runtime),
        source_hash="",
        artifact_hash="",
    )
    try:
        _validate_authority_and_hard_gates(
            candidate, key, scenario, geometry
        )
    except SimulationError:
        raise
    except (TypeError, ValueError, KeyError, IndexError, GEOSException, AttributeError) as error:
        raise SimulationError(
            "INITIAL_ROUTE_INFEASIBLE",
            "Initial route failed artifact hard-gate validation",
            {"reason": str(error)},
        ) from error
    save_initial_route_artifact(root, key, typed_routes, partition, runtime)
    loaded = load_validated_initial_route_artifact(root, key, scenario, geometry)
    if loaded is None:
        raise ValueError("initial route artifact could not be validated after writing")
    return loaded


def _typed_routes(routes) -> Mapping[str, RoutePlan]:
    if not isinstance(routes, Mapping):
        raise ValueError("routes must be a mapping")
    result = dict(routes)
    if not all(isinstance(vehicle_id, str) and isinstance(route, RoutePlan)
               for vehicle_id, route in result.items()):
        raise ValueError("routes must map vehicle ids to RoutePlan values")
    return result


def _coerce_builder_output(built):
    if hasattr(built, "routes") and hasattr(built, "partition"):
        return (
            built.routes,
            built.partition,
            float(getattr(built, "planning_runtime_s", 0.0)),
        )
    if isinstance(built, tuple) and len(built) == 3:
        return built
    raise ValueError(
        "builder must return setup with routes and partition, or (routes, partition, runtime)"
    )


def _encode_route(route: RoutePlan) -> Mapping[str, object]:
    return {
        "vehicle_id": route.vehicle_id,
        "assigned_cells": [[int(row), int(column)] for row, column in route.assigned_cells],
        "waypoints": [[point.x, point.y] for point in route.waypoints],
        "sweep_angle_deg": route.sweep_angle_deg,
        "lane_spacing_m": route.lane_spacing_m,
        "distance_m": route.distance_m,
        "transit_distance_m": route.transit_distance_m,
        "turn_count": route.turn_count,
        "estimated_energy_wh": route.estimated_energy_wh,
        "planner_name": route.planner_name,
        "assigned_coverage_ratio": route.assigned_coverage_ratio,
        "heading_change_rad": route.heading_change_rad,
        "connector_expansions": route.connector_expansions,
        "cell_order": [[cell_id, orientation] for cell_id, orientation in route.cell_order],
        "estimated_duration_s": route.estimated_duration_s,
        "route_energy_wh": route.route_energy_wh,
        "recovery_duration_s": route.recovery_duration_s,
        "recovery_energy_wh": route.recovery_energy_wh,
        "raw_coverage_cell_count": route.raw_coverage_cell_count,
        "cleanup_coverage_cell_count": route.cleanup_coverage_cell_count,
        "coverage_closure_rounds": route.coverage_closure_rounds,
        "residual_area_m2": route.residual_area_m2,
        "lattice_cache_hits": route.lattice_cache_hits,
        "lattice_cache_misses": route.lattice_cache_misses,
        "first_incumbent_latency_s": route.first_incumbent_latency_s,
        "final_planning_latency_s": route.final_planning_latency_s,
        "recovery_waypoints": [[point.x, point.y] for point in route.recovery_waypoints],
        "coverage_cells": [
            {
                "cell_id": cell.cell_id,
                "segments": [
                    [[segment.start.x, segment.start.y], [segment.end.x, segment.end.y]]
                    for segment in cell.segments
                ],
            }
            for cell in route.coverage_cells
        ],
    }


def _decode_route(raw: Mapping[str, object]) -> RoutePlan:
    required = {field.name for field in fields(RoutePlan)}
    if set(raw) != required:
        raise ValueError("route fields do not match the typed artifact schema")
    return RoutePlan(
        vehicle_id=str(raw["vehicle_id"]),
        assigned_cells=tuple((int(cell[0]), int(cell[1])) for cell in raw["assigned_cells"]),
        waypoints=tuple(Point2D(float(point[0]), float(point[1])) for point in raw["waypoints"]),
        sweep_angle_deg=int(raw["sweep_angle_deg"]),
        lane_spacing_m=float(raw["lane_spacing_m"]),
        distance_m=float(raw["distance_m"]),
        transit_distance_m=float(raw["transit_distance_m"]),
        turn_count=int(raw["turn_count"]),
        estimated_energy_wh=float(raw["estimated_energy_wh"]),
        planner_name=str(raw["planner_name"]),
        assigned_coverage_ratio=float(raw["assigned_coverage_ratio"]),
        heading_change_rad=float(raw["heading_change_rad"]),
        connector_expansions=int(raw["connector_expansions"]),
        cell_order=tuple((str(item[0]), int(item[1])) for item in raw["cell_order"]),
        estimated_duration_s=float(raw["estimated_duration_s"]),
        route_energy_wh=float(raw["route_energy_wh"]),
        recovery_duration_s=float(raw["recovery_duration_s"]),
        recovery_energy_wh=float(raw["recovery_energy_wh"]),
        raw_coverage_cell_count=int(raw["raw_coverage_cell_count"]),
        cleanup_coverage_cell_count=int(raw["cleanup_coverage_cell_count"]),
        coverage_closure_rounds=int(raw["coverage_closure_rounds"]),
        residual_area_m2=float(raw["residual_area_m2"]),
        lattice_cache_hits=int(raw["lattice_cache_hits"]),
        lattice_cache_misses=int(raw["lattice_cache_misses"]),
        first_incumbent_latency_s=float(raw["first_incumbent_latency_s"]),
        final_planning_latency_s=float(raw["final_planning_latency_s"]),
        recovery_waypoints=tuple(
            Point2D(float(point[0]), float(point[1])) for point in raw["recovery_waypoints"]
        ),
        coverage_cells=tuple(
            SweepCell(
                str(cell["cell_id"]),
                tuple(
                    Segment2D(
                        Point2D(float(segment[0][0]), float(segment[0][1])),
                        Point2D(float(segment[1][0]), float(segment[1][1])),
                    )
                    for segment in cell["segments"]
                ),
            )
            for cell in raw["coverage_cells"]
        ),
    )


def _encode_partition(partition: PartitionResult) -> Mapping[str, object]:
    return {
        "owner": partition.owner.astype(np.int16, copy=False).tolist(),
        "cells_by_vehicle": {
            vehicle_id: [[int(row), int(column)] for row, column in cells]
            for vehicle_id, cells in sorted(partition.cells_by_vehicle.items())
        },
        "target_load": dict(sorted(partition.target_load.items())),
        "actual_load": dict(sorted(partition.actual_load.items())),
    }


def _decode_partition(raw: Mapping[str, object]) -> PartitionResult:
    if set(raw) != {"owner", "cells_by_vehicle", "target_load", "actual_load"}:
        raise ValueError("partition fields do not match the typed artifact schema")
    return PartitionResult(
        owner=np.asarray(raw["owner"], dtype=np.int16),
        cells_by_vehicle={
            str(vehicle_id): tuple((int(cell[0]), int(cell[1])) for cell in cells)
            for vehicle_id, cells in raw["cells_by_vehicle"].items()
        },
        target_load={str(vehicle_id): float(value) for vehicle_id, value in raw["target_load"].items()},
        actual_load={str(vehicle_id): float(value) for vehicle_id, value in raw["actual_load"].items()},
    )


def _decode_artifact(raw: Mapping[str, object], artifact_hash: str) -> InitialRouteArtifact:
    if set(raw) != {
        "schema_version", "key", "routes", "partition", "planning_runtime_s", "source_hash"
    } or raw["schema_version"] != 1:
        raise ValueError("artifact document schema is invalid")
    key = InitialRouteArtifactKey(**raw["key"])
    payload = {name: raw[name] for name in raw if name != "source_hash"}
    source_hash = str(raw["source_hash"])
    if source_hash != _canonical_hash(payload):
        raise ValueError("artifact source hash does not match its content")
    runtime = float(raw["planning_runtime_s"])
    if not math.isfinite(runtime) or runtime < 0.0:
        raise ValueError("artifact planning runtime is invalid")
    return InitialRouteArtifact(
        key=key,
        routes={str(vehicle_id): _decode_route(route) for vehicle_id, route in raw["routes"].items()},
        partition=_decode_partition(raw["partition"]),
        planning_runtime_s=runtime,
        source_hash=source_hash,
        artifact_hash=artifact_hash,
    )


def _validate_authority_and_hard_gates(artifact, key, scenario, geometry) -> None:
    if artifact.key != key or InitialRouteArtifactKey.from_scenario(scenario) != key:
        raise ValueError("artifact key does not match scenario authority")
    vehicles = tuple(scenario.vehicles)
    expected_ids = tuple(sorted(vehicle.id for vehicle in vehicles))
    if not 3 <= len(expected_ids) <= 6 or tuple(sorted(artifact.routes)) != expected_ids:
        raise ValueError("artifact route identifiers do not match the active fleet")
    expected_partition = geometry.partition
    if not _partitions_match(artifact.partition, expected_partition):
        raise ValueError("artifact partition ownership does not match geometry authority")
    by_id = {vehicle.id: vehicle for vehicle in vehicles}
    for vehicle_id in expected_ids:
        route = artifact.routes[vehicle_id]
        vehicle = by_id[vehicle_id]
        if route.vehicle_id != vehicle_id or route.assigned_cells != expected_partition.cells_by_vehicle[vehicle_id]:
            raise ValueError("artifact route assignment does not match partition ownership")
        _validate_route_hard_gates(route, vehicle, geometry, scenario)


def _partitions_match(first: PartitionResult, second: PartitionResult) -> bool:
    first_targets = dict(first.target_load)
    second_targets = dict(second.target_load)
    return (
        np.array_equal(first.owner, second.owner)
        and dict(first.cells_by_vehicle) == dict(second.cells_by_vehicle)
        and first_targets.keys() == second_targets.keys()
        and all(
            math.isclose(
                first_targets[vehicle_id],
                second_targets[vehicle_id],
                rel_tol=1e-12,
                abs_tol=1e-9,
            )
            for vehicle_id in first_targets
        )
        and dict(first.actual_load) == dict(second.actual_load)
    )


def _validate_route_hard_gates(route: RoutePlan, vehicle, geometry, scenario) -> None:
    numeric = (
        route.lane_spacing_m, route.distance_m, route.transit_distance_m,
        route.estimated_energy_wh, route.assigned_coverage_ratio,
        route.heading_change_rad, route.estimated_duration_s, route.route_energy_wh,
        route.recovery_duration_s, route.recovery_energy_wh,
        route.residual_area_m2, route.first_incumbent_latency_s,
        route.final_planning_latency_s,
    )
    counts = (
        route.turn_count, route.connector_expansions, route.raw_coverage_cell_count,
        route.cleanup_coverage_cell_count, route.coverage_closure_rounds,
        route.lattice_cache_hits, route.lattice_cache_misses,
    )
    if (len(route.waypoints) < 2 or not route.recovery_waypoints
            or not all(math.isfinite(value) and value >= 0.0 for value in numeric)
            or not all(isinstance(value, int) and not isinstance(value, bool) and value >= 0 for value in counts)):
        raise ValueError("artifact route contains non-finite diagnostics")
    exact_assigned_coverage = route.planner_name in {
        "coverage-closure-lattice",
        "coverage-closure-incremental",
    }
    minimum_coverage_ratio = 1.0 if exact_assigned_coverage else 0.995
    if (
        route.assigned_coverage_ratio < minimum_coverage_ratio
        or route.lane_spacing_m <= 0.0
    ):
        raise ValueError("artifact route does not meet the coverage hard gate")
    expected_lane_spacing_m = vehicle.sonar_swath_m * (
        1.0 - scenario.environment.lane_overlap_fraction
    )
    if not math.isclose(
        route.lane_spacing_m,
        expected_lane_spacing_m,
        rel_tol=1e-9,
        abs_tol=1e-9,
    ):
        raise ValueError("artifact route lane spacing does not match scenario")
    if route.estimated_energy_wh + vehicle.reserve_energy_wh > vehicle.initial_energy_wh + 1e-9:
        raise ValueError("artifact route violates its reserve energy hard gate")
    path = LineString(tuple((point.x, point.y) for point in route.waypoints))
    if not geometry.free_space.navigable.covers(path):
        raise ValueError("artifact route leaves safe navigable geometry")
    recovery_path = (
        Point(route.recovery_waypoints[0].x, route.recovery_waypoints[0].y)
        if len(route.recovery_waypoints) == 1
        else LineString(tuple((point.x, point.y) for point in route.recovery_waypoints))
    )
    if (route.recovery_waypoints[-1] != vehicle.recovery
            or not geometry.free_space.navigable.covers(recovery_path)):
        raise ValueError("artifact route recovery does not reach its exact safe endpoint")
    executed_segments = _verified_executed_coverage_segments(route)
    executed_footprint = coverage_footprint(
        (SweepCell("verified-executed-coverage", executed_segments),),
        vehicle.sonar_swath_m,
    )
    covered_centres = sum(
        executed_footprint.covers(
            Point(*geometry.grid.centers[row, column])
        )
        for row, column in route.assigned_cells
    )
    actual_ratio = covered_centres / max(1, len(route.assigned_cells))
    if (
        covered_centres != len(route.assigned_cells)
        if exact_assigned_coverage
        else actual_ratio + 1e-9 < 0.995
    ):
        raise ValueError("artifact explicit coverage lanes do not close assigned coverage")
    coverage_distance_m = sum(segment.length_m for segment in executed_segments)
    cost = validate_motion_path(
        route.waypoints, vehicle, geometry.free_space, vehicle.initial_energy_wh,
        current_mps=current_at(scenario, 0.0),
        coverage_distance_m=coverage_distance_m,
        recovery_points=route.recovery_waypoints,
    )
    expected = (
        (route.distance_m, cost.distance_m),
        (route.estimated_duration_s, cost.mission_duration_s),
        (route.estimated_energy_wh, cost.mission_total_energy_wh),
        (route.route_energy_wh, cost.total_energy_wh),
        (route.recovery_duration_s, cost.recovery_duration_s),
        (route.recovery_energy_wh, cost.recovery_energy_wh),
        (route.heading_change_rad, cost.heading_change_rad),
    )
    if any(not math.isclose(actual, observed, rel_tol=1e-9, abs_tol=1e-9)
           for actual, observed in expected):
        raise ValueError("artifact diagnostics do not match physical route and recovery")


def _verified_executed_coverage_segments(route: RoutePlan):
    if not route.coverage_cells:
        raise ValueError("artifact has no explicit coverage lanes")
    cells_by_id = {cell.cell_id: cell for cell in route.coverage_cells}
    if len(cells_by_id) != len(route.coverage_cells):
        raise ValueError("artifact coverage cell identifiers are not unique")
    ordered_ids = tuple(cell_id for cell_id, _ in route.cell_order)
    if len(ordered_ids) != len(cells_by_id) or set(ordered_ids) != set(cells_by_id):
        raise ValueError("artifact cell order does not match explicit coverage cells")

    expected = []
    for cell_id, orientation in route.cell_order:
        if orientation not in (0, 1):
            raise ValueError("artifact coverage orientation is invalid")
        variant = build_cell_variants(cells_by_id[cell_id])[orientation]
        expected.extend(
            Segment2D(start, end)
            for start, end in zip(variant.points[::2], variant.points[1::2])
        )

    executed = []
    cursor = 0
    for segment in expected:
        match = next(
            (
                index
                for index in range(cursor, len(route.waypoints) - 1)
                if route.waypoints[index] == segment.start
                and route.waypoints[index + 1] == segment.end
            ),
            None,
        )
        if match is None:
            raise ValueError("artifact coverage lane is detached from executed waypoints")
        executed.append(
            Segment2D(route.waypoints[match], route.waypoints[match + 1])
        )
        cursor = match + 1
    return tuple(executed)


def _canonical_json(value: Mapping[str, object]) -> bytes:
    return json.dumps(
        value, allow_nan=False, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("ascii")


def _canonical_hash(value: Mapping[str, object]) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _cache_authority_miss(path: Path, reason: str) -> None:
    _LOG.warning("CACHE_AUTHORITY_MISS path=%s reason=%s", path, reason)
