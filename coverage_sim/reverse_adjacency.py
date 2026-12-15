"""Immutable, typed reverse-adjacency artifacts for offline lattice builds."""

import hashlib
import json
import logging
import math
import os
import shutil
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Mapping, Optional

import numpy as np
from shapely.errors import GEOSException
from shapely.geometry import LineString, Point

from .coverage_suite import normalized_geometry_hash
from .dubins import Pose2D, shortest_dubins_path
from .errors import SimulationError
from .geometry import FreeSpaceModel, GridGeometry
from .models import Point2D, VehicleSpec
from .planning_artifacts import file_sha256, immutable_artifact_lock
from .planning_authority import (
    grid_fingerprint,
    planner_configuration_hash,
    vehicle_motion_signature_without_id,
)
from .state_lattice import GeometryTemplate, LatticeState, LazyForwardLattice


REVERSE_ADJACENCY_SCHEMA_VERSION = 1
REVERSE_ADJACENCY_BUILDER_VERSION = "reverse-adjacency-v1"
VALIDATION_MARKER_SCHEMA_VERSION = 1
VALIDATION_MARKER_SUFFIX = ".validated.json"
_VALIDATED_ARTIFACT_SEAL = object()

CORE_DTYPE = np.dtype(
    [("row", "<i4"), ("col", "<i4"), ("heading_bin", "<i2")]
)
EDGE_DTYPE = np.dtype(
    [
        ("source_core", "<i8"),
        ("target_core", "<i8"),
        ("primitive", "u1"),
        ("target_last", "u1"),
        ("point_start", "<i8"),
        ("point_count", "<i4"),
        ("control_start", "<i8"),
        ("control_count", "<i2"),
        ("length_m", "<f8"),
        ("heading_change_rad", "<f8"),
        ("radius_m", "<f8"),
        ("maximum_sample_spacing_m", "<f8"),
    ]
)
POINT_DTYPE = np.dtype([("x", "<f8"), ("y", "<f8")])
CONTROL_DTYPE = np.dtype(
    [("kind", "u1"), ("radius_m", "<f8"), ("length_m", "<f8")]
)
OFFSET_DTYPE = np.dtype([("start", "<i8"), ("count", "<i4")])
EDGE_ID_DTYPE = np.dtype("<i8")

ARRAY_FILENAMES = (
    "cores.npy",
    "edges.npy",
    "source_offsets.npy",
    "reverse_edge_ids.npy",
    "target_offsets.npy",
    "points.npy",
    "controls.npy",
)

STRAIGHT = 0
LEFT = 1
RIGHT = 2

_DTYPES = {
    "cores.npy": CORE_DTYPE,
    "edges.npy": EDGE_DTYPE,
    "source_offsets.npy": OFFSET_DTYPE,
    "reverse_edge_ids.npy": EDGE_ID_DTYPE,
    "target_offsets.npy": OFFSET_DTYPE,
    "points.npy": POINT_DTYPE,
    "controls.npy": CONTROL_DTYPE,
}
_MANIFEST_KEYS = {
    "schema_version",
    "key",
    "arrays",
    "build_diagnostics",
    "core_count",
    "edge_count",
    "point_count",
    "target_index_count",
    "build_runtime_s",
    "builder_version",
    "complete",
    "source_hash",
    "artifact_hash",
}
_CACHE_LOG = logging.getLogger("coverage_sim.cache")
_ARTIFACT_VALIDATION_ERRORS = (
    OSError,
    UnicodeError,
    TypeError,
    ValueError,
    KeyError,
    IndexError,
    AttributeError,
    json.JSONDecodeError,
    GEOSException,
)


def _no_deadline_check() -> None:
    pass


@dataclass(frozen=True)
class ReverseAdjacencyArtifactKey:
    schema_version: int
    geometry_hash: str
    grid_fingerprint: str
    vehicle_motion_signature: str
    planner_configuration_hash: str
    heading_bins: int
    sample_step_hex: str

    def digest(self) -> str:
        return hashlib.sha256(_canonical_json(asdict(self))).hexdigest()

    @classmethod
    def from_inputs(
        cls,
        scenario,
        grid,
        vehicle,
        *,
        heading_bins,
        sample_step_m,
    ) -> "ReverseAdjacencyArtifactKey":
        _validate_formal_parameters(heading_bins, sample_step_m)
        return cls(
            REVERSE_ADJACENCY_SCHEMA_VERSION,
            normalized_geometry_hash(scenario),
            grid_fingerprint(grid),
            vehicle_motion_signature_without_id(vehicle),
            planner_configuration_hash(scenario.coverage_planner),
            heading_bins,
            float(sample_step_m).hex(),
        )


@dataclass(frozen=True)
class ReverseAdjacencyArtifact:
    key: ReverseAdjacencyArtifactKey
    path: Path
    manifest_hash: str
    core_count: int
    edge_count: int
    point_count: int
    build_runtime_s: float
    peak_memory_bytes: int
    _validation_seal: object = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class ReverseAdjacencyResolution:
    artifact: ReverseAdjacencyArtifact
    cache_hit: bool


@dataclass(frozen=True)
class ReverseAdjacencyBuildDiagnostics:
    build_runtime_s: float
    core_count: int
    edge_count: int
    point_count: int
    peak_memory_bytes: int


class MappedReverseAdjacency:
    """Read-only runtime view of one fully validated adjacency artifact."""

    def __init__(
        self,
        artifact,
        *,
        free_space,
        grid,
        vehicle,
        _deadline_check=None,
        _validated_artifact=False,
    ) -> None:
        check_deadline = _deadline_check or _no_deadline_check
        check_deadline()
        if not isinstance(artifact, ReverseAdjacencyArtifact):
            raise ValueError("artifact must be a ReverseAdjacencyArtifact")
        validated = _load_artifact_at(
            artifact.path,
            artifact.key,
            free_space=free_space,
            grid=grid,
            vehicle=vehicle,
            _deadline_check=check_deadline,
            _validate_semantics=not (
                _validated_artifact
                and artifact._validation_seal is _VALIDATED_ARTIFACT_SEAL
            ),
        )
        check_deadline()
        if validated != artifact:
            raise ValueError("artifact metadata does not match validated bytes")
        arrays = {}
        try:
            for name in ARRAY_FILENAMES:
                check_deadline()
                array = _load_numpy_array(
                    artifact.path / name,
                    mmap_mode="r",
                )
                arrays[name] = array
                check_deadline()
                _validate_array_schema(name, array)
                array.setflags(write=False)
                check_deadline()
            check_deadline()
        except Exception:
            _close_arrays(arrays)
            raise
        self.artifact = artifact
        self.free_space = free_space
        self.grid = grid
        self.vehicle = vehicle
        self._arrays = arrays
        self._cores = arrays["cores.npy"]
        self._edges = arrays["edges.npy"]
        self._source_offsets = arrays["source_offsets.npy"]
        self._reverse_edge_ids = arrays["reverse_edge_ids.npy"]
        self._target_offsets = arrays["target_offsets.npy"]
        self._points = arrays["points.npy"]
        self._controls = arrays["controls.npy"]
        self._closed = False

    @classmethod
    def open(
        cls,
        artifact,
        *,
        free_space,
        grid,
        vehicle,
        _deadline_check=None,
        _validated_artifact=False,
    ):
        path = getattr(artifact, "path", None)
        try:
            return cls(
                artifact,
                free_space=free_space,
                grid=grid,
                vehicle=vehicle,
                _deadline_check=_deadline_check,
                _validated_artifact=_validated_artifact,
            )
        except _ARTIFACT_VALIDATION_ERRORS as error:
            _CACHE_LOG.warning(
                "CACHE_AUTHORITY_MISS path=%s reason=%s", path, error
            )
            raise

    @staticmethod
    def _offset_slice(offset):
        start = int(offset["start"])
        return slice(start, start + int(offset["count"]))

    def _core_id(self, row, col, heading_bin):
        target = (row, col, heading_bin)
        start = 0
        stop = len(self._cores)
        while start < stop:
            middle = (start + stop) // 2
            core = self._cores[middle]
            identity = (
                int(core["row"]),
                int(core["col"]),
                int(core["heading_bin"]),
            )
            if identity < target:
                start = middle + 1
            else:
                stop = middle
        if start >= len(self._cores):
            raise ValueError("state core is outside the mapped lattice")
        core = self._cores[start]
        if (
            int(core["row"]),
            int(core["col"]),
            int(core["heading_bin"]),
        ) != target:
            raise ValueError("state core is outside the mapped lattice")
        return start

    def _target_id(self, row, col, heading_bin, last_primitive):
        if last_primitive == "start":
            return None
        try:
            primitive = {"straight": STRAIGHT, "left": LEFT, "right": RIGHT}[
                last_primitive
            ]
        except KeyError as error:
            raise ValueError("target steering history is invalid") from error
        return self._core_id(row, col, heading_bin) * 3 + primitive

    def forward_templates(self, row, col, heading_bin):
        self._require_open()
        core_id = self._core_id(row, col, heading_bin)
        edge_slice = self._offset_slice(self._source_offsets[core_id])
        return tuple(
            self._decode_edge(edge_id)
            for edge_id in range(edge_slice.start, edge_slice.stop)
        )

    def reverse_templates(self, state):
        self._require_open()
        target_id = self._target_id(
            state.row, state.col, state.heading_bin, state.last_primitive
        )
        if target_id is None:
            return ()
        reverse_slice = self._offset_slice(self._target_offsets[target_id])
        edge_ids = self._reverse_edge_ids[reverse_slice]
        return tuple(self._decode_edge(int(edge_id)) for edge_id in edge_ids)

    def matches_lattice(self, lattice):
        """Return whether this artifact is authoritative for the lattice."""
        if self._closed or not isinstance(lattice, LazyForwardLattice):
            return False
        key = self.artifact.key
        authority = lattice.authority
        return (
            key.geometry_hash == authority.normalized_geometry_hash
            and key.grid_fingerprint == authority.grid_fingerprint
            and key.vehicle_motion_signature
            == vehicle_motion_signature_without_id(lattice.vehicle)
            and key.planner_configuration_hash
            == authority.planner_configuration_hash
            and key.heading_bins == lattice.heading_bins
            and key.sample_step_hex == float(lattice.sample_step_m).hex()
        )

    def close(self):
        """Release the read-only file mappings held by this provider."""
        if not self._closed:
            _close_arrays(self._arrays)
            self._closed = True

    def _require_open(self):
        if self._closed:
            raise SimulationError(
                "LATTICE_CONNECTOR_INFEASIBLE",
                "Validated reverse adjacency is closed",
                {
                    "stage": "reverse_adjacency_lookup",
                    "key": self.artifact.key.digest(),
                },
            )

    def _decode_edge(self, edge_id):
        edge = self._edges[edge_id]
        source = self._cores[int(edge["source_core"])]
        target = self._cores[int(edge["target_core"])]
        point_start = int(edge["point_start"])
        point_stop = point_start + int(edge["point_count"])
        control_start = int(edge["control_start"])
        control_stop = control_start + int(edge["control_count"])
        controls = self._controls[control_start:control_stop]
        names = ("straight", "left", "right")
        actual_controls = tuple(names[int(control["kind"])] for control in controls)
        control_radii = tuple(
            math.inf
            if int(control["kind"]) == STRAIGHT
            else float(control["radius_m"])
            for control in controls
        )
        radius_m = float(edge["radius_m"])
        return GeometryTemplate(
            int(source["row"]),
            int(source["col"]),
            int(source["heading_bin"]),
            int(target["row"]),
            int(target["col"]),
            int(target["heading_bin"]),
            names[int(edge["primitive"])],
            tuple(
                Point2D(float(point["x"]), float(point["y"]))
                for point in self._points[point_start:point_stop]
            ),
            float(edge["length_m"]),
            float(edge["heading_change_rad"]),
            math.inf if radius_m == 0.0 else radius_m,
            float(edge["maximum_sample_spacing_m"]),
            actual_controls,
            control_radii,
            tuple(float(control["length_m"]) for control in controls),
        )


@dataclass(frozen=True)
class ReverseAdjacencyBinding:
    artifact: ReverseAdjacencyArtifact
    free_space: FreeSpaceModel
    grid: GridGeometry
    vehicle: VehicleSpec


class ReverseAdjacencyRegistry:
    """Authority-keyed runtime providers over validated immutable artifacts."""

    def __init__(self, artifacts=(), *, _deadline_check=None) -> None:
        check_deadline = _deadline_check or _no_deadline_check
        self._by_key = {}
        self._hashes = {}
        self._closed = False
        try:
            check_deadline()
            for item in artifacts:
                check_deadline()
                key = item.artifact.key
                if key in self._by_key:
                    raise ValueError("reverse-adjacency binding authority is duplicated")
                provider = MappedReverseAdjacency.open(
                    item.artifact,
                    free_space=item.free_space,
                    grid=item.grid,
                    vehicle=item.vehicle,
                    _deadline_check=check_deadline,
                    _validated_artifact=True,
                )
                self._by_key[key] = provider
                self._hashes[key] = item.artifact.manifest_hash
                check_deadline()
            check_deadline()
        except Exception:
            for provider in self._by_key.values():
                provider.close()
            self._closed = True
            raise

    def provider_for(self, key):
        if self._closed:
            raise SimulationError(
                "LATTICE_CONNECTOR_INFEASIBLE",
                "Validated reverse-adjacency registry is closed",
                {"stage": "reverse_adjacency_lookup", "key": key.digest()},
            )
        try:
            return self._by_key[key]
        except KeyError as error:
            raise SimulationError(
                "LATTICE_CONNECTOR_INFEASIBLE",
                "Validated reverse adjacency is unavailable",
                {"stage": "reverse_adjacency_lookup", "key": key.digest()},
            ) from error

    @property
    def artifact_hashes(self):
        return tuple(sorted(self._hashes.values()))

    def close(self):
        """Release every authority provider owned by this registry."""
        if not self._closed:
            for provider in self._by_key.values():
                provider.close()
            self._closed = True


def reverse_adjacency_path(
    root: Path, key: ReverseAdjacencyArtifactKey
) -> Path:
    """Return the immutable directory determined by complete graph authority."""
    if not isinstance(key, ReverseAdjacencyArtifactKey):
        raise ValueError("key must be a ReverseAdjacencyArtifactKey")
    return (
        Path(root)
        / key.geometry_hash
        / key.grid_fingerprint
        / key.vehicle_motion_signature
        / (key.digest() + ".adjacency")
    )


def authority_build_directory(
    root: Path, key: ReverseAdjacencyArtifactKey
) -> Path:
    """Return the private resumable-build directory for one authority."""
    return reverse_adjacency_path(root, key).with_suffix(".build")


def build_reverse_adjacency_artifact(
    root,
    key,
    lattice,
    *,
    deadline_monotonic_s,
    _return_resolution=False,
    _deadline_check=None,
):
    """Build the complete canonical graph offline and publish it once."""
    started = time.monotonic()
    check_deadline = _resolve_deadline_checker(
        deadline_monotonic_s, _deadline_check
    )
    check_deadline()
    _validate_builder_authority(key, lattice)
    prototype_bank = lattice.build_geometry_prototype_bank(check_deadline)
    check_deadline()
    build_dir = authority_build_directory(root, key)
    chunks = build_or_resume_core_chunks(
        lattice,
        build_dir,
        core_chunk_size=4096,
        deadline_monotonic_s=deadline_monotonic_s,
        prototype_bank=prototype_bank,
        _deadline_check=check_deadline,
    )
    check_deadline()
    arrays = merge_chunks_to_memory_mapped_arrays(
        chunks,
        build_dir,
        deadline_monotonic_s=deadline_monotonic_s,
        _deadline_check=check_deadline,
    )
    try:
        prove_bidirectional_equivalence(
            arrays,
            deadline_monotonic_s=deadline_monotonic_s,
            _deadline_check=check_deadline,
        )
        check_deadline()
        diagnostics = ReverseAdjacencyBuildDiagnostics(
            build_runtime_s=time.monotonic() - started,
            core_count=len(arrays["cores.npy"]),
            edge_count=len(arrays["edges.npy"]),
            point_count=len(arrays["points.npy"]),
            peak_memory_bytes=_process_peak_memory_bytes(),
        )
        check_deadline()
        save_kwargs = {
            "free_space": lattice.free_space,
            "grid": lattice.grid,
            "vehicle": lattice.vehicle,
            "_deadline_check": check_deadline,
        }
        if _return_resolution:
            save_kwargs["_return_resolution"] = True
        return save_reverse_adjacency_artifact(
            root, key, arrays, diagnostics, **save_kwargs
        )
    finally:
        _close_arrays(arrays)


def load_or_build_reverse_adjacency_artifact(
    root,
    key,
    lattice,
    *,
    deadline_monotonic_s,
    return_resolution=False,
    _deadline_check=None,
):
    """Reuse a complete immutable artifact or perform the offline build."""
    check_deadline = _resolve_deadline_checker(
        deadline_monotonic_s, _deadline_check
    )
    check_deadline()
    _validate_builder_authority(key, lattice)
    loaded = load_validated_reverse_adjacency_artifact(
        root,
        key,
        free_space=lattice.free_space,
        grid=lattice.grid,
        vehicle=lattice.vehicle,
        _deadline_check=check_deadline,
    )
    check_deadline()
    if loaded is not None:
        if return_resolution:
            return ReverseAdjacencyResolution(loaded, True)
        return loaded
    destination = reverse_adjacency_path(root, key)
    if destination.exists():
        with immutable_artifact_lock(
            destination, deadline_check=check_deadline
        ):
            check_deadline()
            if destination.exists():
                try:
                    winner = _load_artifact_at(
                        destination,
                        key,
                        free_space=lattice.free_space,
                        grid=lattice.grid,
                        vehicle=lattice.vehicle,
                        _deadline_check=check_deadline,
                    )
                except _ARTIFACT_VALIDATION_ERRORS:
                    quarantine = destination.with_name(
                        destination.name + "." + uuid.uuid4().hex + ".invalid"
                    )
                    check_deadline()
                    destination.rename(quarantine)
                    check_deadline()
                else:
                    check_deadline()
                    if return_resolution:
                        return ReverseAdjacencyResolution(winner, True)
                    return winner
    build_kwargs = {
        "deadline_monotonic_s": deadline_monotonic_s,
        "_deadline_check": check_deadline,
    }
    if return_resolution:
        build_kwargs["_return_resolution"] = True
    return build_reverse_adjacency_artifact(root, key, lattice, **build_kwargs)


def build_or_resume_core_chunks(
    lattice,
    build_dir,
    *,
    core_chunk_size=4096,
    deadline_monotonic_s,
    prototype_bank=None,
    _deadline_check=None,
):
    """Create or validate complete contiguous core-range checkpoints."""
    check_deadline = _resolve_deadline_checker(
        deadline_monotonic_s, _deadline_check
    )
    check_deadline()
    if (
        not isinstance(core_chunk_size, int)
        or isinstance(core_chunk_size, bool)
        or core_chunk_size <= 0
    ):
        raise ValueError("core_chunk_size must be a positive integer")
    key = _key_from_lattice(lattice)
    core_identities = _core_identities(lattice, check_deadline)
    build_dir = Path(build_dir)
    expected_state = {
        "schema_version": REVERSE_ADJACENCY_SCHEMA_VERSION,
        "key": asdict(key),
        "core_chunk_size": core_chunk_size,
        "core_count": len(core_identities),
        "core_identities_hash": _canonical_hash(core_identities),
    }
    with immutable_artifact_lock(build_dir, deadline_check=check_deadline):
        check_deadline()
        build_dir.mkdir(parents=True, exist_ok=True)
        state_path = build_dir / "build.json"
        if state_path.exists():
            try:
                stored_state = _read_canonical_json(state_path, check_deadline)
                if stored_state != expected_state:
                    raise ValueError("build checkpoint authority does not match")
            except (OSError, UnicodeError, TypeError, ValueError, KeyError) as error:
                _raise_build_failure(error, state_path)
        else:
            _write_canonical_checkpoint_file(
                state_path, expected_state, check_deadline
            )
        if prototype_bank is None:
            prototype_bank = lattice.build_geometry_prototype_bank(check_deadline)
        core_ids = {}
        for index, identity in enumerate(core_identities):
            check_deadline()
            core_ids[identity] = index
            check_deadline()
        chunks = []
        for start in range(0, len(core_identities), core_chunk_size):
            stop = min(len(core_identities), start + core_chunk_size)
            check_deadline()
            chunk_path = build_dir / f"chunk-{start:012d}-{stop:012d}"
            if chunk_path.exists():
                checkpoint_arrays = {}
                try:
                    _, checkpoint_arrays = _load_chunk_checkpoint(
                        chunk_path,
                        key,
                        start,
                        stop,
                        core_identities[start:stop],
                        check_deadline,
                    )
                except (OSError, UnicodeError, TypeError, ValueError, KeyError) as error:
                    _raise_build_failure(error, chunk_path)
                finally:
                    _close_arrays(checkpoint_arrays)
            else:
                arrays = _generate_core_chunk(
                    lattice,
                    prototype_bank,
                    core_identities,
                    core_ids,
                    start,
                    stop,
                    check_deadline,
                )
                _publish_chunk_checkpoint(
                    chunk_path,
                    key,
                    start,
                    stop,
                    arrays,
                    check_deadline,
                )
            chunks.append(chunk_path)
            check_deadline()
    return tuple(chunks)


def merge_chunks_to_memory_mapped_arrays(
    chunks,
    build_dir,
    *,
    deadline_monotonic_s,
    _deadline_check=None,
):
    """Merge validated chunks in core order into deterministic memory maps."""
    check_deadline = _resolve_deadline_checker(
        deadline_monotonic_s, _deadline_check
    )
    build_dir = Path(build_dir)
    with immutable_artifact_lock(build_dir, deadline_check=check_deadline):
        check_deadline()
        state = _read_canonical_json(build_dir / "build.json", check_deadline)
        key = _decode_key(state["key"])
        core_count = _exact_nonnegative_int(state["core_count"], "core_count")
        ordered_chunks = []
        edge_count = point_count = control_count = 0
        for chunk_path in chunks:
            arrays = {}
            check_deadline()
            try:
                manifest, arrays = _load_chunk_checkpoint(
                    Path(chunk_path), key, None, None, None, check_deadline
                )
                start = _exact_nonnegative_int(
                    manifest["core_start"], "core_start"
                )
                stop = _exact_nonnegative_int(manifest["core_stop"], "core_stop")
                ordered_chunks.append((start, stop, Path(chunk_path)))
                edge_count += len(arrays["edges.npy"])
                point_count += len(arrays["points.npy"])
                control_count += len(arrays["controls.npy"])
            finally:
                _close_arrays(arrays)
            check_deadline()
        ordered_chunks.sort(key=lambda item: item[0])
        check_deadline()
        cursor = 0
        for start, stop, _ in ordered_chunks:
            if start != cursor or stop < start:
                raise ValueError("chunk intervals are not contiguous")
            cursor = stop
        if cursor != core_count:
            raise ValueError("chunk intervals do not cover every core")
        merged_dir = build_dir / "merged"
        merged_dir.mkdir(exist_ok=True)
        shapes = {
            "cores.npy": core_count,
            "edges.npy": edge_count,
            "source_offsets.npy": core_count,
            "reverse_edge_ids.npy": edge_count,
            "target_offsets.npy": core_count * 3,
            "points.npy": point_count,
            "controls.npy": control_count,
        }
        result = {}
        fill_cursors = None
        fill_cursor_path = merged_dir / (
            ".reverse-fill-cursors." + uuid.uuid4().hex + ".npy"
        )
        try:
            for name in ARRAY_FILENAMES:
                check_deadline()
                result[name] = np.lib.format.open_memmap(
                    merged_dir / name,
                    mode="w+",
                    dtype=_DTYPES[name],
                    shape=(shapes[name],),
                )
                check_deadline()
            core_cursor = edge_cursor = point_cursor = control_cursor = 0
            for _, _, chunk_path in ordered_chunks:
                arrays = {}
                try:
                    check_deadline()
                    _, arrays = _load_chunk_checkpoint(
                        chunk_path, key, None, None, None, check_deadline
                    )
                    chunk_cores = arrays["cores.npy"]
                    chunk_edges = arrays["edges.npy"]
                    chunk_points = arrays["points.npy"]
                    chunk_controls = arrays["controls.npy"]
                    for name, start, values in (
                        ("cores.npy", core_cursor, chunk_cores),
                        ("edges.npy", edge_cursor, chunk_edges),
                        ("points.npy", point_cursor, chunk_points),
                        ("controls.npy", control_cursor, chunk_controls),
                    ):
                        check_deadline()
                        result[name][start : start + len(values)] = values
                        check_deadline()
                    edge_slice = slice(edge_cursor, edge_cursor + len(chunk_edges))
                    result["edges.npy"]["point_start"][edge_slice] += point_cursor
                    result["edges.npy"]["control_start"][edge_slice] += control_cursor
                    core_cursor += len(chunk_cores)
                    edge_cursor += len(chunk_edges)
                    point_cursor += len(chunk_points)
                    control_cursor += len(chunk_controls)
                finally:
                    _close_arrays(arrays)
                    check_deadline()
            edge_cursor = 0
            for core_id in range(core_count):
                check_deadline()
                start = edge_cursor
                while (
                    edge_cursor < edge_count
                    and int(result["edges.npy"][edge_cursor]["source_core"])
                    == core_id
                ):
                    edge_cursor += 1
                result["source_offsets.npy"][core_id] = (
                    start,
                    edge_cursor - start,
                )
                check_deadline()
            if edge_cursor != edge_count:
                raise ValueError("merged edges are not ordered by source core")
            check_deadline()
            result["target_offsets.npy"]["start"][:] = 0
            result["target_offsets.npy"]["count"][:] = 0
            for edge in result["edges.npy"]:
                check_deadline()
                target_id = int(edge["target_core"]) * 3 + int(
                    edge["target_last"]
                )
                result["target_offsets.npy"]["count"][target_id] += 1
                check_deadline()
            reverse_cursor = 0
            for target_id in range(core_count * 3):
                check_deadline()
                count = int(result["target_offsets.npy"][target_id]["count"])
                result["target_offsets.npy"]["start"][target_id] = reverse_cursor
                reverse_cursor += count
                check_deadline()
            if reverse_cursor != edge_count:
                raise ValueError("merged reverse edges do not cover every target")
            fill_cursors = np.lib.format.open_memmap(
                fill_cursor_path,
                mode="w+",
                dtype=np.dtype("<u8"),
                shape=(core_count * 3,),
            )
            fill_cursors[:] = result["target_offsets.npy"]["start"]
            check_deadline()
            for edge_id, edge in enumerate(result["edges.npy"]):
                check_deadline()
                target_id = int(edge["target_core"]) * 3 + int(
                    edge["target_last"]
                )
                reverse_index = int(fill_cursors[target_id])
                result["reverse_edge_ids.npy"][reverse_index] = edge_id
                fill_cursors[target_id] = reverse_index + 1
                check_deadline()
            for target_id, offset in enumerate(result["target_offsets.npy"]):
                check_deadline()
                expected_stop = int(offset["start"]) + int(offset["count"])
                if int(fill_cursors[target_id]) != expected_stop:
                    raise ValueError("reverse fill did not cover every target slice")
                check_deadline()
            for array in result.values():
                check_deadline()
                array.flush()
                check_deadline()
            fill_cursors.flush()
            _close_arrays({"fill_cursors": fill_cursors})
            fill_cursors = None
            fill_cursor_path.unlink()
            return result
        except Exception:
            if fill_cursors is not None:
                _close_arrays({"fill_cursors": fill_cursors})
            _close_arrays(result)
            raise
        finally:
            if fill_cursor_path.exists():
                fill_cursor_path.unlink()


def prove_bidirectional_equivalence(
    arrays, *, deadline_monotonic_s, _deadline_check=None
) -> None:
    """Prove each forward edge appears once in its exact reverse slice."""
    check_deadline = _resolve_deadline_checker(
        deadline_monotonic_s, _deadline_check
    )
    check_deadline()
    edges = arrays["edges.npy"]
    source_offsets = arrays["source_offsets.npy"]
    reverse_ids = arrays["reverse_edge_ids.npy"]
    target_offsets = arrays["target_offsets.npy"]
    if len(edges) != len(reverse_ids):
        _raise_build_failure(ValueError("reverse edge count differs"), None)
    check_deadline()
    reverse_count = 0
    for target_id, target in enumerate(target_offsets):
        check_deadline()
        start = int(target["start"])
        stop = start + int(target["count"])
        previous_edge_id = -1
        target_core, target_last = divmod(target_id, 3)
        for value in reverse_ids[start:stop]:
            check_deadline()
            edge_id = int(value)
            if not 0 <= edge_id < len(edges):
                _raise_build_failure(
                    ValueError("reverse edge ID is outside the edge array"), None
                )
            if edge_id <= previous_edge_id:
                _raise_build_failure(
                    ValueError("reverse edge IDs are not uniquely ordered"), None
                )
            edge = edges[edge_id]
            if (
                int(edge["target_core"]),
                int(edge["target_last"]),
            ) != (target_core, target_last):
                _raise_build_failure(
                    ValueError("reverse edge is in the wrong target slice"), None
                )
            previous_edge_id = edge_id
            reverse_count += 1
            check_deadline()
    if reverse_count != len(edges):
        _raise_build_failure(ValueError("reverse IDs are not a permutation"), None)
    for edge_id, edge in enumerate(edges):
        check_deadline()
        source_core = int(edge["source_core"])
        source = source_offsets[source_core]
        source_ids = range(
            int(source["start"]), int(source["start"]) + int(source["count"])
        )
        if edge_id not in source_ids:
            _raise_build_failure(
                ValueError("forward edge is absent from its source slice"), None
            )
        check_deadline()
    check_deadline()


def _validate_builder_authority(key, lattice) -> None:
    if not isinstance(lattice, LazyForwardLattice):
        raise ValueError("lattice must be a LazyForwardLattice")
    if key != _key_from_lattice(lattice):
        raise ValueError("reverse-adjacency key does not match lattice authority")


def _key_from_lattice(lattice) -> ReverseAdjacencyArtifactKey:
    return ReverseAdjacencyArtifactKey(
        REVERSE_ADJACENCY_SCHEMA_VERSION,
        lattice.authority.normalized_geometry_hash,
        lattice.authority.grid_fingerprint,
        vehicle_motion_signature_without_id(lattice.vehicle),
        lattice.authority.planner_configuration_hash,
        lattice.heading_bins,
        float(lattice.sample_step_m).hex(),
    )


def _core_identities(lattice, check_deadline=_no_deadline_check):
    identities = []
    for row, col in zip(*np.nonzero(lattice.grid.navigable_mask)):
        for heading_bin in range(lattice.heading_bins):
            check_deadline()
            identities.append((int(row), int(col), heading_bin))
            check_deadline()
    return tuple(identities)


def _generate_core_chunk(
    lattice,
    prototype_bank,
    core_identities,
    core_ids,
    start,
    stop,
    check_deadline,
):
    primitive_codes = {"straight": STRAIGHT, "left": LEFT, "right": RIGHT}
    cores = []
    edges = []
    points = []
    controls = []
    for core_id in range(start, stop):
        check_deadline()
        row, col, heading_bin = core_identities[core_id]
        _deadline_append(cores, (row, col, heading_bin), check_deadline)
        state = LatticeState(row, col, heading_bin, "start")
        for primitive in ("straight", "left", "right"):
            check_deadline()
            template = lattice.geometry_template_for_storage(
                state, primitive, prototype_bank
            )
            check_deadline()
            if template is None:
                continue
            if not isinstance(template, GeometryTemplate):
                _raise_build_failure(
                    ValueError("storage template has the wrong type"), None
                )
            target_identity = (
                template.target_row,
                template.target_col,
                template.target_heading_bin,
            )
            try:
                target_core = core_ids[target_identity]
            except KeyError as error:
                _raise_build_failure(error, None)
            point_start = len(points)
            for point in template.points:
                _deadline_append(points, (point.x, point.y), check_deadline)
            control_start = len(controls)
            for kind, radius_m, length_m in zip(
                template.actual_controls,
                template.control_radii_m,
                template.control_lengths_m,
            ):
                _deadline_append(
                    controls,
                    (
                        primitive_codes[kind],
                        0.0 if math.isinf(radius_m) else radius_m,
                        length_m,
                    ),
                    check_deadline,
                )
            _deadline_append(
                edges,
                (
                    core_id,
                    target_core,
                    primitive_codes[primitive],
                    primitive_codes[template.actual_controls[-1]],
                    point_start,
                    len(template.points),
                    control_start,
                    len(template.actual_controls),
                    template.length_m,
                    template.heading_change_rad,
                    0.0 if math.isinf(template.radius_m) else template.radius_m,
                    template.maximum_sample_spacing_m,
                ),
                check_deadline,
            )
        check_deadline()
    return {
        "cores.npy": np.array(cores, dtype=CORE_DTYPE),
        "edges.npy": np.array(edges, dtype=EDGE_DTYPE),
        "points.npy": np.array(points, dtype=POINT_DTYPE),
        "controls.npy": np.array(controls, dtype=CONTROL_DTYPE),
    }


def _deadline_append(values, value, check_deadline) -> None:
    check_deadline()
    values.append(value)
    check_deadline()


def _publish_chunk_checkpoint(
    path, key, start, stop, arrays, check_deadline
) -> None:
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    check_deadline()
    temporary.mkdir()
    try:
        for name in ("cores.npy", "edges.npy", "points.npy", "controls.npy"):
            check_deadline()
            _write_npy(temporary / name, arrays[name])
            check_deadline()
        metadata = {}
        for name in ("cores.npy", "edges.npy", "points.npy", "controls.npy"):
            check_deadline()
            file_path = temporary / name
            byte_length = file_path.stat().st_size
            check_deadline()
            sha256 = file_sha256(file_path, deadline_check=check_deadline)
            check_deadline()
            metadata[name] = {
                "dtype": _dtype_descriptor(arrays[name].dtype),
                "shape": list(arrays[name].shape),
                "count": len(arrays[name]),
                "byte_length": byte_length,
                "sha256": sha256,
            }
        manifest = {
            "schema_version": REVERSE_ADJACENCY_SCHEMA_VERSION,
            "key": asdict(key),
            "core_start": start,
            "core_stop": stop,
            "core_count": len(arrays["cores.npy"]),
            "edge_count": len(arrays["edges.npy"]),
            "point_count": len(arrays["points.npy"]),
            "control_count": len(arrays["controls.npy"]),
            "arrays": metadata,
            "complete": True,
        }
        check_deadline()
        _write_bytes(temporary / "checkpoint.json", _canonical_json(manifest))
        check_deadline()
        checkpoint_arrays = {}
        try:
            _, checkpoint_arrays = _load_chunk_checkpoint(
                temporary,
                key,
                start,
                stop,
                tuple(
                    (int(value["row"]), int(value["col"]), int(value["heading_bin"]))
                    for value in arrays["cores.npy"]
                ),
                check_deadline,
            )
        finally:
            _close_arrays(checkpoint_arrays)
        check_deadline()
        temporary.rename(path)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def _load_chunk_checkpoint(
    path,
    expected_key,
    expected_start,
    expected_stop,
    expected_cores,
    check_deadline,
):
    path = Path(path)
    check_deadline()
    expected_names = {
        "checkpoint.json",
        "cores.npy",
        "edges.npy",
        "points.npy",
        "controls.npy",
    }
    if not path.is_dir() or {item.name for item in path.iterdir()} != expected_names:
        raise ValueError("chunk checkpoint files do not match the schema")
    manifest = _read_canonical_json(path / "checkpoint.json", check_deadline)
    if set(manifest) != {
        "schema_version",
        "key",
        "core_start",
        "core_stop",
        "core_count",
        "edge_count",
        "point_count",
        "control_count",
        "arrays",
        "complete",
    }:
        raise ValueError("chunk checkpoint fields do not match the schema")
    if manifest["complete"] is not True:
        raise ValueError("chunk checkpoint is incomplete")
    if manifest["schema_version"] != REVERSE_ADJACENCY_SCHEMA_VERSION:
        raise ValueError("chunk checkpoint schema version is unsupported")
    if _decode_key(manifest["key"]) != expected_key:
        raise ValueError("chunk checkpoint key does not match")
    start = _exact_nonnegative_int(manifest["core_start"], "core_start")
    stop = _exact_nonnegative_int(manifest["core_stop"], "core_stop")
    if expected_start is not None and start != expected_start:
        raise ValueError("chunk checkpoint start does not match")
    if expected_stop is not None and stop != expected_stop:
        raise ValueError("chunk checkpoint stop does not match")
    if stop < start:
        raise ValueError("chunk checkpoint interval is invalid")
    metadata = manifest["arrays"]
    names = ("cores.npy", "edges.npy", "points.npy", "controls.npy")
    if not isinstance(metadata, dict) or set(metadata) != set(names):
        raise ValueError("chunk array metadata does not match the schema")
    arrays = {}
    try:
        for name in names:
            check_deadline()
            entry = metadata[name]
            if not isinstance(entry, dict) or set(entry) != {
                "dtype",
                "shape",
                "count",
                "byte_length",
                "sha256",
            }:
                raise ValueError("chunk array metadata fields are invalid")
            file_path = path / name
            if entry["dtype"] != _dtype_descriptor(_DTYPES[name]):
                raise ValueError("chunk array dtype descriptor does not match")
            check_deadline()
            byte_length = file_path.stat().st_size
            check_deadline()
            if (
                _exact_nonnegative_int(entry["byte_length"], "byte_length")
                != byte_length
            ):
                raise ValueError("chunk array byte length does not match")
            if not _is_sha256(entry["sha256"]):
                raise ValueError("chunk array hash does not match")
            check_deadline()
            sha256 = file_sha256(file_path, deadline_check=check_deadline)
            check_deadline()
            if sha256 != entry["sha256"]:
                raise ValueError("chunk array hash does not match")
            check_deadline()
            array = _load_numpy_array(file_path, mmap_mode="r")
            arrays[name] = array
            check_deadline()
            _validate_array_schema(name, array)
            if entry["shape"] != list(array.shape):
                raise ValueError("chunk array shape does not match")
            if _exact_nonnegative_int(entry["count"], "count") != len(array):
                raise ValueError("chunk array count does not match")
            array.setflags(write=False)
            check_deadline()
        counts = {
            "core_count": len(arrays["cores.npy"]),
            "edge_count": len(arrays["edges.npy"]),
            "point_count": len(arrays["points.npy"]),
            "control_count": len(arrays["controls.npy"]),
        }
        for name, value in counts.items():
            if _exact_nonnegative_int(manifest[name], name) != value:
                raise ValueError("chunk checkpoint count does not match")
        if len(arrays["cores.npy"]) != stop - start:
            raise ValueError("chunk core count does not match its interval")
        identities = tuple(
            (int(row["row"]), int(row["col"]), int(row["heading_bin"]))
            for row in arrays["cores.npy"]
        )
        if expected_cores is not None and identities != tuple(expected_cores):
            raise ValueError("chunk core identities do not match")
        for edge in arrays["edges.npy"]:
            if not start <= int(edge["source_core"]) < stop:
                raise ValueError("chunk edge source is outside its interval")
        check_deadline()
        return manifest, arrays
    except Exception:
        _close_arrays(arrays)
        raise


def _read_canonical_json(path, check_deadline):
    check_deadline()
    encoded = Path(path).read_bytes()
    check_deadline()
    value = json.loads(encoded.decode("ascii"))
    if encoded != _canonical_json(value):
        raise ValueError("checkpoint JSON is not canonical ASCII")
    return value


def _write_canonical_checkpoint_file(path, value, check_deadline) -> None:
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        check_deadline()
        _write_bytes(temporary, _canonical_json(value))
        check_deadline()
        temporary.replace(path)
        check_deadline()
    finally:
        if temporary.exists():
            temporary.unlink()


def _build_deadline_checker(deadline_monotonic_s):
    if (
        not isinstance(deadline_monotonic_s, (int, float))
        or isinstance(deadline_monotonic_s, bool)
        or not math.isfinite(float(deadline_monotonic_s))
    ):
        raise ValueError("deadline_monotonic_s must be finite")
    deadline = float(deadline_monotonic_s)

    def check_deadline():
        observed = time.monotonic()
        if observed >= deadline:
            raise SimulationError(
                "INITIAL_PLAN_DEADLINE_EXHAUSTED",
                "Reverse-adjacency build deadline exhausted",
                {
                    "stage": "reverse_adjacency_build",
                    "deadline_monotonic_s": deadline,
                    "observed_monotonic_s": observed,
                },
            )

    return check_deadline


def _resolve_deadline_checker(deadline_monotonic_s, supplied_check):
    default_check = _build_deadline_checker(deadline_monotonic_s)
    return default_check if supplied_check is None else supplied_check


def _raise_build_failure(error, path):
    raise SimulationError(
        "LATTICE_CONNECTOR_INFEASIBLE",
        "Reverse-adjacency build checkpoint is invalid",
        {
            "stage": "reverse_adjacency_build",
            "path": None if path is None else str(path),
            "reason": str(error),
        },
    ) from error


def save_reverse_adjacency_artifact(
    root: Path,
    key: ReverseAdjacencyArtifactKey,
    arrays: Mapping[str, np.ndarray],
    build_diagnostics: Mapping[str, object],
    *,
    free_space,
    grid,
    vehicle,
    _deadline_check=None,
    _return_resolution=False,
):
    """Validate and publish one artifact directory without replacing authority."""
    check_deadline = _deadline_check or _no_deadline_check
    check_deadline()
    _validate_key_authority(key, grid, vehicle)
    typed_arrays = _validate_array_mapping(arrays)
    diagnostics = _normalize_diagnostics(build_diagnostics, typed_arrays)
    destination = reverse_adjacency_path(root, key)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        destination.name + "." + uuid.uuid4().hex + ".tmp"
    )
    temporary.mkdir()
    try:
        for name in ARRAY_FILENAMES:
            check_deadline()
            _write_npy(temporary / name, typed_arrays[name])
            check_deadline()
        manifest = _build_manifest(
            temporary, key, typed_arrays, diagnostics, check_deadline
        )
        check_deadline()
        _write_bytes(temporary / "manifest.json", _canonical_json(manifest))
        check_deadline()
        staged = _load_artifact_at(
            temporary,
            key,
            free_space=free_space,
            grid=grid,
            vehicle=vehicle,
            _deadline_check=check_deadline,
        )
        check_deadline()

        with immutable_artifact_lock(
            destination, deadline_check=check_deadline
        ):
            check_deadline()
            if destination.exists():
                check_deadline()
                winner = _load_artifact_at(
                    destination,
                    key,
                    free_space=free_space,
                    grid=grid,
                    vehicle=vehicle,
                    _deadline_check=check_deadline,
                )
                check_deadline()
                if _return_resolution:
                    return ReverseAdjacencyResolution(winner, True)
                return winner
            check_deadline()
            temporary.rename(destination)
            published = replace(staged, path=destination)
            if _return_resolution:
                return ReverseAdjacencyResolution(published, False)
            return published
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def load_validated_reverse_adjacency_artifact(
    root: Path,
    key: ReverseAdjacencyArtifactKey,
    *,
    free_space,
    grid,
    vehicle,
    _deadline_check=None,
) -> Optional[ReverseAdjacencyArtifact]:
    """Return a fully validated artifact, or record a non-destructive miss."""
    path = reverse_adjacency_path(root, key)
    if not path.exists():
        return None
    try:
        cached = _load_fast_validation_marker(
            path,
            key,
            free_space=free_space,
            grid=grid,
            vehicle=vehicle,
        )
        if cached is not None:
            return cached
        artifact = _load_artifact_at(
            path,
            key,
            free_space=free_space,
            grid=grid,
            vehicle=vehicle,
            _deadline_check=_deadline_check,
        )
        _write_fast_validation_marker(path, artifact)
        return artifact
    except _ARTIFACT_VALIDATION_ERRORS as error:
        _CACHE_LOG.warning("CACHE_AUTHORITY_MISS path=%s reason=%s", path, error)
        return None


def _validation_marker_path(path):
    path = Path(path)
    return path.with_name(path.name + VALIDATION_MARKER_SUFFIX)


def _write_fast_validation_marker(path, artifact):
    """Persist the result of a completed semantic validation scan.

    The marker is a sibling of the immutable artifact, so it cannot change
    the artifact's exact directory schema.  Fast loads still verify the
    canonical manifest hash and every array's size and modification time.
    """
    path = Path(path)
    manifest_path = path / "manifest.json"
    try:
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes.decode("ascii"))
        arrays = {}
        for name in ARRAY_FILENAMES:
            array_path = path / name
            stat = array_path.stat()
            arrays[name] = {
                "byte_length": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        marker = {
            "schema_version": VALIDATION_MARKER_SCHEMA_VERSION,
            "key": asdict(artifact.key),
            "manifest_hash": hashlib.sha256(manifest_bytes).hexdigest(),
            "artifact_hash": manifest["artifact_hash"],
            "arrays": arrays,
        }
        _validation_marker_path(path).write_bytes(_canonical_json(marker))
    except (OSError, UnicodeError, TypeError, ValueError, KeyError):
        _CACHE_LOG.warning("CACHE_VALIDATION_MARKER_WRITE_FAILED path=%s", path)


def _load_fast_validation_marker(path, expected_key, *, free_space, grid, vehicle):
    marker_path = _validation_marker_path(path)
    manifest_path = Path(path) / "manifest.json"
    try:
        marker_bytes = marker_path.read_bytes()
        marker = json.loads(marker_bytes.decode("ascii"))
        if marker_bytes != _canonical_json(marker):
            return None
        if set(marker) != {"schema_version", "key", "manifest_hash", "artifact_hash", "arrays"}:
            return None
        if marker["schema_version"] != VALIDATION_MARKER_SCHEMA_VERSION:
            return None
        if marker["key"] != asdict(expected_key):
            return None
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes.decode("ascii"))
        if manifest_bytes != _canonical_json(manifest):
            return None
        if marker["manifest_hash"] != hashlib.sha256(manifest_bytes).hexdigest():
            return None
        if marker["artifact_hash"] != manifest.get("artifact_hash"):
            return None
        metadata = manifest.get("arrays")
        observed = marker.get("arrays")
        if not isinstance(metadata, dict) or not isinstance(observed, dict):
            return None
        if set(metadata) != set(ARRAY_FILENAMES) or set(observed) != set(ARRAY_FILENAMES):
            return None
        _validate_key_authority(expected_key, grid, vehicle)
        for name in ARRAY_FILENAMES:
            file_path = Path(path) / name
            stat = file_path.stat()
            record = observed[name]
            if (
                record.get("byte_length") != stat.st_size
                or record.get("mtime_ns") != stat.st_mtime_ns
                or metadata[name].get("byte_length") != stat.st_size
            ):
                return None
        counts = {
            name: _exact_nonnegative_int(manifest.get(name), name)
            for name in ("core_count", "edge_count", "point_count", "target_index_count")
        }
        diagnostics = manifest.get("build_diagnostics")
        if not isinstance(diagnostics, dict):
            return None
        runtime = _finite_nonnegative_number(manifest.get("build_runtime_s"), "build_runtime_s")
        peak = _exact_nonnegative_int(diagnostics.get("peak_memory_bytes", 0), "peak_memory_bytes")
        return ReverseAdjacencyArtifact(
            key=expected_key,
            path=Path(path),
            manifest_hash=marker["manifest_hash"],
            core_count=counts["core_count"],
            edge_count=counts["edge_count"],
            point_count=counts["point_count"],
            build_runtime_s=runtime,
            peak_memory_bytes=peak,
            _validation_seal=_VALIDATED_ARTIFACT_SEAL,
        )
    except (OSError, UnicodeError, TypeError, ValueError, KeyError, IndexError, json.JSONDecodeError, GEOSException):
        return None


def _validate_formal_parameters(heading_bins, sample_step_m) -> None:
    if (
        not isinstance(heading_bins, int)
        or isinstance(heading_bins, bool)
        or heading_bins != 24
    ):
        raise ValueError("heading_bins must be exactly 24")
    if (
        not isinstance(sample_step_m, (int, float))
        or isinstance(sample_step_m, bool)
        or not math.isfinite(float(sample_step_m))
        or float(sample_step_m) != 0.5
    ):
        raise ValueError("sample_step_m must be exactly 0.5")


def _validate_key_authority(key, grid, vehicle) -> None:
    if not isinstance(key, ReverseAdjacencyArtifactKey):
        raise ValueError("key must be a ReverseAdjacencyArtifactKey")
    _validate_formal_parameters(key.heading_bins, _float_from_hex(key.sample_step_hex))
    if key.schema_version != REVERSE_ADJACENCY_SCHEMA_VERSION:
        raise ValueError("reverse-adjacency schema version is unsupported")
    for label, value in (
        ("geometry_hash", key.geometry_hash),
        ("grid_fingerprint", key.grid_fingerprint),
        ("vehicle_motion_signature", key.vehicle_motion_signature),
        ("planner_configuration_hash", key.planner_configuration_hash),
    ):
        if not _is_sha256(value):
            raise ValueError(f"{label} must be a SHA-256 digest")
    if key.grid_fingerprint != grid_fingerprint(grid):
        raise ValueError("artifact grid fingerprint does not match the active grid")
    if key.vehicle_motion_signature != vehicle_motion_signature_without_id(vehicle):
        raise ValueError("artifact vehicle motion signature does not match the vehicle")


def _validate_array_mapping(
    arrays: Mapping[str, np.ndarray],
) -> Mapping[str, np.ndarray]:
    if not isinstance(arrays, Mapping) or set(arrays) != set(ARRAY_FILENAMES):
        raise ValueError("arrays must contain exactly the reverse-adjacency files")
    result = {}
    for name in ARRAY_FILENAMES:
        array = arrays[name]
        if not isinstance(array, np.ndarray):
            raise ValueError(f"{name} must be a NumPy array")
        _validate_array_schema(name, array)
        result[name] = array
    return result


def _normalize_diagnostics(build_diagnostics, arrays) -> Mapping[str, object]:
    if isinstance(build_diagnostics, ReverseAdjacencyBuildDiagnostics):
        build_diagnostics = asdict(build_diagnostics)
    if not isinstance(build_diagnostics, Mapping):
        raise ValueError("build_diagnostics must be a mapping or diagnostics object")
    diagnostics = dict(build_diagnostics)
    if not all(isinstance(name, str) for name in diagnostics):
        raise ValueError("build diagnostic names must be text")
    runtime = diagnostics.get("build_runtime_s")
    if (
        not isinstance(runtime, (int, float))
        or isinstance(runtime, bool)
        or not math.isfinite(float(runtime))
        or float(runtime) < 0.0
    ):
        raise ValueError("build_runtime_s must be finite and nonnegative")
    if "peak_memory_bytes" in diagnostics:
        peak = diagnostics["peak_memory_bytes"]
        if not isinstance(peak, int) or isinstance(peak, bool) or peak < 0:
            raise ValueError("peak_memory_bytes must be a nonnegative integer")
    counts = _array_counts(arrays)
    for name, value in counts.items():
        if name in diagnostics:
            if _exact_nonnegative_int(diagnostics[name], name) != value:
                raise ValueError(f"build diagnostic {name} does not match arrays")
        diagnostics[name] = value
    _canonical_json(diagnostics)
    return diagnostics


def _build_manifest(
    path, key, arrays, diagnostics, check_deadline=_no_deadline_check
) -> Mapping[str, object]:
    counts = _array_counts(arrays)
    array_metadata = {}
    for name in ARRAY_FILENAMES:
        check_deadline()
        file_path = path / name
        byte_length = file_path.stat().st_size
        check_deadline()
        sha256 = file_sha256(file_path, deadline_check=check_deadline)
        check_deadline()
        array_metadata[name] = {
            "dtype": _dtype_descriptor(_DTYPES[name]),
            "shape": list(arrays[name].shape),
            "count": len(arrays[name]),
            "byte_length": byte_length,
            "sha256": sha256,
        }
    payload = {
        "schema_version": REVERSE_ADJACENCY_SCHEMA_VERSION,
        "key": asdict(key),
        "arrays": array_metadata,
        "build_diagnostics": diagnostics,
        **counts,
        "build_runtime_s": float(diagnostics["build_runtime_s"]),
        "builder_version": REVERSE_ADJACENCY_BUILDER_VERSION,
        "complete": True,
    }
    source_hash = _canonical_hash(
        {"key": payload["key"], "arrays": array_metadata}
    )
    with_source = dict(payload, source_hash=source_hash)
    return dict(with_source, artifact_hash=_canonical_hash(with_source))


def _load_artifact_at(
    path,
    expected_key,
    *,
    free_space,
    grid,
    vehicle,
    _deadline_check=None,
    _validate_semantics=True,
):
    check_deadline = _deadline_check or _no_deadline_check
    check_deadline()
    path = Path(path)
    _validate_key_authority(expected_key, grid, vehicle)
    if not path.is_dir():
        raise ValueError("artifact authority path is not a directory")
    actual_names = {item.name for item in path.iterdir()}
    expected_names = set(ARRAY_FILENAMES) | {"manifest.json"}
    if actual_names != expected_names:
        raise ValueError("artifact directory contains missing or unexpected files")
    manifest_path = path / "manifest.json"
    check_deadline()
    encoded = manifest_path.read_bytes()
    check_deadline()
    manifest = json.loads(encoded.decode("ascii"))
    if encoded != _canonical_json(manifest):
        raise ValueError("artifact manifest is not canonical ASCII JSON")
    if set(manifest) != _MANIFEST_KEYS:
        raise ValueError("artifact manifest fields do not match the schema")
    if manifest["complete"] is not True:
        raise ValueError("artifact manifest is incomplete")
    if manifest["schema_version"] != REVERSE_ADJACENCY_SCHEMA_VERSION:
        raise ValueError("artifact manifest schema version is unsupported")
    stored_key = _decode_key(manifest["key"])
    if stored_key != expected_key:
        raise ValueError("artifact key does not match requested authority")
    if manifest["builder_version"] != REVERSE_ADJACENCY_BUILDER_VERSION:
        raise ValueError("artifact builder version is unsupported")

    artifact_hash = manifest["artifact_hash"]
    source_hash = manifest["source_hash"]
    if not _is_sha256(source_hash) or not _is_sha256(artifact_hash):
        raise ValueError("artifact hashes are invalid")
    without_hashes = {
        name: value
        for name, value in manifest.items()
        if name not in {"source_hash", "artifact_hash"}
    }
    expected_source_hash = _canonical_hash(
        {"key": manifest["key"], "arrays": manifest["arrays"]}
    )
    if source_hash != expected_source_hash:
        raise ValueError("artifact source hash does not match stored arrays")
    if artifact_hash != _canonical_hash(dict(without_hashes, source_hash=source_hash)):
        raise ValueError("artifact hash does not match the manifest")

    arrays = _load_arrays(path, manifest["arrays"], check_deadline)
    try:
        check_deadline()
        if _validate_semantics:
            _validate_graph(
                arrays,
                expected_key,
                free_space,
                grid,
                vehicle,
                check_deadline,
            )
        check_deadline()
        counts = _array_counts(arrays)
        for name, value in counts.items():
            if _exact_nonnegative_int(manifest[name], name) != value:
                raise ValueError(f"manifest {name} does not match arrays")
        diagnostics = manifest["build_diagnostics"]
        if not isinstance(diagnostics, dict):
            raise ValueError("build_diagnostics must be an object")
        for name, value in counts.items():
            if _exact_nonnegative_int(diagnostics.get(name), name) != value:
                raise ValueError(f"build diagnostic {name} does not match arrays")
        runtime = _finite_nonnegative_number(
            manifest["build_runtime_s"], "build_runtime_s"
        )
        diagnostic_runtime = _finite_nonnegative_number(
            diagnostics.get("build_runtime_s"), "diagnostic build_runtime_s"
        )
        if runtime != diagnostic_runtime:
            raise ValueError("manifest and diagnostic runtimes differ")
        peak_memory_bytes = _exact_nonnegative_int(
            diagnostics.get("peak_memory_bytes", 0), "peak_memory_bytes"
        )
        check_deadline()
        manifest_hash = file_sha256(
            manifest_path, deadline_check=check_deadline
        )
        check_deadline()
        artifact = ReverseAdjacencyArtifact(
            key=stored_key,
            path=path,
            manifest_hash=manifest_hash,
            core_count=counts["core_count"],
            edge_count=counts["edge_count"],
            point_count=counts["point_count"],
            build_runtime_s=runtime,
            peak_memory_bytes=peak_memory_bytes,
            _validation_seal=_VALIDATED_ARTIFACT_SEAL,
        )
    finally:
        _close_arrays(arrays)
    return artifact


def _load_arrays(path, metadata, check_deadline=_no_deadline_check):
    if not isinstance(metadata, dict) or set(metadata) != set(ARRAY_FILENAMES):
        raise ValueError("manifest array entries do not match the schema")
    arrays = {}
    try:
        for name in ARRAY_FILENAMES:
            check_deadline()
            entry = metadata[name]
            if not isinstance(entry, dict) or set(entry) != {
                "dtype",
                "shape",
                "count",
                "byte_length",
                "sha256",
            }:
                raise ValueError(f"manifest metadata for {name} is invalid")
            file_path = path / name
            if not file_path.is_file():
                raise ValueError(f"artifact array {name} is missing")
            check_deadline()
            byte_length = file_path.stat().st_size
            check_deadline()
            if (
                _exact_nonnegative_int(entry["byte_length"], "byte_length")
                != byte_length
            ):
                raise ValueError(f"artifact array {name} byte length does not match")
            if not _is_sha256(entry["sha256"]):
                raise ValueError(f"artifact array {name} hash does not match")
            check_deadline()
            sha256 = file_sha256(file_path, deadline_check=check_deadline)
            check_deadline()
            if sha256 != entry["sha256"]:
                raise ValueError(f"artifact array {name} hash does not match")
            if entry["dtype"] != _dtype_descriptor(_DTYPES[name]):
                raise ValueError(
                    f"artifact array {name} dtype descriptor does not match"
                )
            check_deadline()
            array = _load_numpy_array(file_path, mmap_mode="r")
            arrays[name] = array
            check_deadline()
            array.setflags(write=False)
            _validate_array_schema(name, array)
            if entry["shape"] != list(array.shape):
                raise ValueError(f"artifact array {name} shape does not match")
            if _exact_nonnegative_int(entry["count"], "count") != len(array):
                raise ValueError(f"artifact array {name} count does not match")
            check_deadline()
        return arrays
    except Exception:
        _close_arrays(arrays)
        raise


def _validate_array_schema(name, array) -> None:
    if array.dtype != _DTYPES[name]:
        raise ValueError(f"{name} has the wrong dtype")
    if array.ndim != 1:
        raise ValueError(f"{name} must have rank one")


def _load_numpy_array(path, *, mmap_mode=None):
    try:
        return np.load(path, mmap_mode=mmap_mode, allow_pickle=False)
    except EOFError as error:
        raise ValueError(f"NumPy array could not be decoded: {path}") from error


def _close_arrays(arrays) -> None:
    for array in arrays.values():
        mapping = getattr(array, "_mmap", None)
        if mapping is not None:
            mapping.close()


def _validate_graph(
    arrays,
    key,
    free_space,
    grid,
    vehicle,
    check_deadline=_no_deadline_check,
) -> None:
    check_deadline()
    cores = arrays["cores.npy"]
    edges = arrays["edges.npy"]
    source_offsets = arrays["source_offsets.npy"]
    reverse_ids = arrays["reverse_edge_ids.npy"]
    target_offsets = arrays["target_offsets.npy"]
    points = arrays["points.npy"]
    controls = arrays["controls.npy"]

    core_id = 0
    for row in range(grid.height):
        for col in range(grid.width):
            check_deadline()
            if not bool(grid.navigable_mask[row, col]):
                continue
            for heading_bin in range(key.heading_bins):
                check_deadline()
                if core_id >= len(cores):
                    raise ValueError(
                        "cores do not match the complete navigable lattice"
                    )
                core = cores[core_id]
                if (
                    int(core["row"]),
                    int(core["col"]),
                    int(core["heading_bin"]),
                ) != (row, col, heading_bin):
                    raise ValueError(
                        "cores must be the complete canonical navigable lattice"
                    )
                core_id += 1
                check_deadline()
    if core_id != len(cores):
        raise ValueError("cores do not match the complete navigable lattice")

    if len(source_offsets) != len(cores):
        raise ValueError("source offsets must have one row per core")
    if len(reverse_ids) != len(edges):
        raise ValueError("reverse edge IDs must have one entry per edge")
    if len(target_offsets) != len(cores) * 3:
        raise ValueError("target offsets must cover every core and terminal primitive")
    _validate_finite_fields(
        edges,
        (
            "length_m",
            "heading_change_rad",
            "radius_m",
            "maximum_sample_spacing_m",
        ),
        check_deadline,
    )
    _validate_finite_fields(points, ("x", "y"), check_deadline)
    _validate_finite_fields(
        controls, ("radius_m", "length_m"), check_deadline
    )
    _validate_contiguous_offsets(
        source_offsets, len(edges), "source", check_deadline
    )
    _validate_contiguous_offsets(
        target_offsets, len(reverse_ids), "target", check_deadline
    )

    previous_edge_order = None
    for edge in edges:
        check_deadline()
        edge_order = (int(edge["source_core"]), int(edge["primitive"]))
        if previous_edge_order is not None and previous_edge_order >= edge_order:
            raise ValueError("edges must be ordered uniquely by source and primitive")
        previous_edge_order = edge_order
        check_deadline()

    point_cursor = 0
    control_cursor = 0
    sample_step_m = _float_from_hex(key.sample_step_hex)
    turn_radius_m = _finite_positive_number(
        vehicle.min_turn_radius_m, "vehicle minimum turn radius"
    )
    for edge_id, edge in enumerate(edges):
        check_deadline()
        source_core = int(edge["source_core"])
        target_core = int(edge["target_core"])
        primitive = int(edge["primitive"])
        target_last = int(edge["target_last"])
        if not (0 <= source_core < len(cores) and 0 <= target_core < len(cores)):
            raise ValueError("edge references a core outside the core array")
        if primitive not in (STRAIGHT, LEFT, RIGHT) or target_last not in (STRAIGHT, LEFT, RIGHT):
            raise ValueError("edge primitive code is invalid")
        point_start = int(edge["point_start"])
        point_count = int(edge["point_count"])
        control_start = int(edge["control_start"])
        control_count = int(edge["control_count"])
        if point_start != point_cursor or point_count < 2:
            raise ValueError("edge point slices must be positive and contiguous")
        if control_start != control_cursor or control_count < 1:
            raise ValueError("edge control slices must be positive and contiguous")
        point_stop = point_start + point_count
        control_stop = control_start + control_count
        if point_stop > len(points) or control_stop > len(controls):
            raise ValueError("edge geometry slice exceeds its backing array")
        point_cursor = point_stop
        control_cursor = control_stop
        edge_points = points[point_start:point_stop]
        edge_controls = controls[control_start:control_stop]
        _validate_edge(
            edge_id,
            edge,
            edge_points,
            edge_controls,
            cores[source_core],
            cores[target_core],
            sample_step_m,
            turn_radius_m,
            free_space,
            grid,
            check_deadline,
        )
        check_deadline()
    if point_cursor != len(points) or control_cursor != len(controls):
        raise ValueError("edge geometry slices do not partition backing arrays")

    for source_core, offset in enumerate(source_offsets):
        check_deadline()
        start = int(offset["start"])
        stop = start + int(offset["count"])
        if any(int(edge["source_core"]) != source_core for edge in edges[start:stop]):
            raise ValueError("source offset slice contains an edge from another core")

    reverse_count = 0
    for target_id, offset in enumerate(target_offsets):
        check_deadline()
        start = int(offset["start"])
        stop = start + int(offset["count"])
        target_core, target_last = divmod(target_id, 3)
        previous_edge_id = -1
        for value in reverse_ids[start:stop]:
            check_deadline()
            edge_id = int(value)
            if not 0 <= edge_id < len(edges):
                raise ValueError("reverse edge ID is outside the edge array")
            if edge_id <= previous_edge_id:
                raise ValueError(
                    "reverse edge IDs must be uniquely ordered within each target"
                )
            edge = edges[edge_id]
            if int(edge["target_core"]) != target_core or int(edge["target_last"]) != target_last:
                raise ValueError("target offset slice contains an edge for another target")
            previous_edge_id = edge_id
            reverse_count += 1
            check_deadline()
    if reverse_count != len(edges):
        raise ValueError("reverse edge IDs are not a complete permutation")


def _validate_edge(
    edge_id,
    edge,
    edge_points,
    edge_controls,
    source,
    target,
    sample_step_m,
    turn_radius_m,
    free_space,
    grid,
    check_deadline=_no_deadline_check,
) -> None:
    primitive = int(edge["primitive"])
    expected_heading = {
        STRAIGHT: int(source["heading_bin"]),
        LEFT: (int(source["heading_bin"]) + 1) % 24,
        RIGHT: (int(source["heading_bin"]) - 1) % 24,
    }[primitive]
    if int(target["heading_bin"]) != expected_heading:
        raise ValueError(f"edge {edge_id} target heading is inconsistent with primitive")
    source_center = grid.cell_center(int(source["row"]), int(source["col"]))
    target_center = grid.cell_center(int(target["row"]), int(target["col"]))
    if (float(edge_points[0]["x"]), float(edge_points[0]["y"])) != (
        source_center.x,
        source_center.y,
    ):
        raise ValueError(f"edge {edge_id} does not start at its source core center")
    if (float(edge_points[-1]["x"]), float(edge_points[-1]["y"])) != (
        target_center.x,
        target_center.y,
    ):
        raise ValueError(f"edge {edge_id} does not end at its target core center")

    coordinates = [(float(point["x"]), float(point["y"])) for point in edge_points]
    # A LineString is exactly the union of its closed chords (including all
    # sample points). One covers predicate therefore certifies the same set as
    # separate point/chord predicates, without millions of Python/GEOS calls.
    check_deadline()
    covered = free_space.navigable.covers(LineString(coordinates))
    check_deadline()
    if not covered:
        raise ValueError(f"edge {edge_id} contains an unsafe chord")
    spacings = []
    for first, second in zip(coordinates, coordinates[1:]):
        spacing = math.dist(first, second)
        spacings.append(spacing)
        if spacing > sample_step_m + 1e-12:
            raise ValueError(f"edge {edge_id} exceeds the sample spacing bound")
        check_deadline()
    actual_spacing = max(spacings, default=0.0)
    stored_spacing = _finite_nonnegative_number(
        edge["maximum_sample_spacing_m"], "maximum sample spacing"
    )
    if not math.isclose(stored_spacing, actual_spacing, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f"edge {edge_id} sample spacing metric is inconsistent")

    control_kinds = [int(control["kind"]) for control in edge_controls]
    if any(kind not in (STRAIGHT, LEFT, RIGHT) for kind in control_kinds):
        raise ValueError(f"edge {edge_id} contains an invalid control code")
    if int(edge["target_last"]) != control_kinds[-1]:
        raise ValueError(f"edge {edge_id} terminal control is inconsistent")
    control_lengths = [
        _finite_positive_number(control["length_m"], "control length")
        for control in edge_controls
    ]
    for control in edge_controls:
        kind = int(control["kind"])
        radius = _finite_nonnegative_number(control["radius_m"], "control radius")
        expected_radius = 0.0 if kind == STRAIGHT else turn_radius_m
        if not math.isclose(radius, expected_radius, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"edge {edge_id} control radius is inconsistent")
    length_m = _finite_positive_number(edge["length_m"], "edge length")
    if not math.isclose(length_m, sum(control_lengths), rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"edge {edge_id} length metric is inconsistent")
    turn_indices = [
        index for index, kind in enumerate(control_kinds) if kind != STRAIGHT
    ]
    expected_radius = turn_radius_m if turn_indices else 0.0
    radius_m = _finite_nonnegative_number(edge["radius_m"], "edge radius")
    if not math.isclose(radius_m, expected_radius, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f"edge {edge_id} radius metric is inconsistent")
    expected_heading_change = sum(
        control_lengths[index] / turn_radius_m for index in turn_indices
    )
    heading_change = _finite_nonnegative_number(
        edge["heading_change_rad"], "edge heading change"
    )
    if not math.isclose(
        heading_change, expected_heading_change, rel_tol=1e-8, abs_tol=1e-8
    ):
        raise ValueError(f"edge {edge_id} heading-change metric is inconsistent")
    _validate_exact_forward_geometry(
        edge_id,
        primitive,
        coordinates,
        edge_controls,
        source_center,
        target_center,
        int(source["heading_bin"]),
        int(target["heading_bin"]),
        sample_step_m,
        turn_radius_m,
        check_deadline,
    )


def _validate_exact_forward_geometry(
    edge_id,
    primitive,
    coordinates,
    controls,
    source_center,
    target_center,
    source_heading_bin,
    target_heading_bin,
    sample_step_m,
    turn_radius_m,
    check_deadline=_no_deadline_check,
) -> None:
    check_deadline()
    heading_step_rad = 2.0 * math.pi / 24
    path = shortest_dubins_path(
        Pose2D(source_center, source_heading_bin * heading_step_rad),
        Pose2D(target_center, target_heading_bin * heading_step_rad),
        turn_radius_m,
        sample_step_m,
    )
    check_deadline()
    expected_word = {
        STRAIGHT: "LSL",
        LEFT: "LSL",
        RIGHT: "RSR",
    }[primitive]
    if path.word != expected_word:
        raise ValueError(f"edge {edge_id} does not use its exact primitive word")
    expected_controls = [
        ({"S": STRAIGHT, "L": LEFT, "R": RIGHT}[kind], length_m)
        for kind, length_m in zip(path.word, path.segment_lengths_m)
        if length_m > 0.0
    ]
    if len(controls) != len(expected_controls):
        raise ValueError(f"edge {edge_id} controls do not match exact geometry")
    for control, (expected_kind, expected_length_m) in zip(
        controls, expected_controls
    ):
        check_deadline()
        if int(control["kind"]) != expected_kind or not math.isclose(
            float(control["length_m"]),
            expected_length_m,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError(f"edge {edge_id} controls do not match exact geometry")
        check_deadline()
    expected_points = path.points[:-1] + (target_center,)
    if len(coordinates) != len(expected_points):
        raise ValueError(f"edge {edge_id} samples do not match exact geometry")
    for coordinate, expected_point in zip(coordinates, expected_points):
        check_deadline()
        if not (
            math.isclose(
                coordinate[0], expected_point.x, rel_tol=1e-12, abs_tol=1e-9
            )
            and math.isclose(
                coordinate[1], expected_point.y, rel_tol=1e-12, abs_tol=1e-9
            )
        ):
            raise ValueError(f"edge {edge_id} samples do not match exact geometry")
        check_deadline()


def _validate_contiguous_offsets(
    offsets, item_count, label, check_deadline=_no_deadline_check
) -> None:
    cursor = 0
    for offset in offsets:
        check_deadline()
        start = int(offset["start"])
        count = int(offset["count"])
        if start < 0 or count < 0 or start != cursor:
            raise ValueError(f"{label} offsets must be nonnegative and contiguous")
        cursor = start + count
        if cursor > item_count:
            raise ValueError(f"{label} offset slice exceeds its backing array")
        check_deadline()
    if cursor != item_count:
        raise ValueError(f"{label} offsets do not partition their backing array")


def _validate_finite_fields(
    array, names, check_deadline=_no_deadline_check
) -> None:
    for name in names:
        for start in range(0, len(array), 16 * 1024):
            check_deadline()
            stop = min(len(array), start + 16 * 1024)
            if not np.all(np.isfinite(array[name][start:stop])):
                raise ValueError(f"array field {name} contains a non-finite value")
            check_deadline()


def _array_counts(arrays) -> Mapping[str, int]:
    return {
        "core_count": len(arrays["cores.npy"]),
        "edge_count": len(arrays["edges.npy"]),
        "point_count": len(arrays["points.npy"]),
        "target_index_count": len(arrays["target_offsets.npy"]),
    }


def _decode_key(raw) -> ReverseAdjacencyArtifactKey:
    if not isinstance(raw, dict) or set(raw) != set(ReverseAdjacencyArtifactKey.__dataclass_fields__):
        raise ValueError("artifact key fields do not match the schema")
    key = ReverseAdjacencyArtifactKey(**raw)
    if not isinstance(key.schema_version, int) or isinstance(key.schema_version, bool):
        raise ValueError("artifact key schema version is invalid")
    if not isinstance(key.heading_bins, int) or isinstance(key.heading_bins, bool):
        raise ValueError("artifact key heading count is invalid")
    if not all(
        isinstance(value, str)
        for value in (
            key.geometry_hash,
            key.grid_fingerprint,
            key.vehicle_motion_signature,
            key.planner_configuration_hash,
            key.sample_step_hex,
        )
    ):
        raise ValueError("artifact key text fields are invalid")
    return key


def _dtype_descriptor(dtype):
    if dtype.fields is None:
        return dtype.str
    return [[name, descriptor] for name, descriptor in dtype.descr]


def _write_npy(path, array) -> None:
    with Path(path).open("xb") as stream:
        np.save(stream, array, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())


def _write_bytes(path, encoded) -> None:
    with Path(path).open("xb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())


def _canonical_json(value) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")


def _canonical_hash(value) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _float_from_hex(value) -> float:
    if not isinstance(value, str):
        raise ValueError("sample_step_hex must be text")
    try:
        result = float.fromhex(value)
    except ValueError as error:
        raise ValueError("sample_step_hex is invalid") from error
    if result.hex() != value:
        raise ValueError("sample_step_hex is not canonical")
    return result


def _is_sha256(value) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _exact_nonnegative_int(value, label) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def _finite_nonnegative_number(value, label) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be finite and nonnegative")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be finite and nonnegative") from error
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{label} must be finite and nonnegative")
    return result


def _finite_positive_number(value, label) -> float:
    result = _finite_nonnegative_number(value, label)
    if result <= 0.0:
        raise ValueError(f"{label} must be positive")
    return result


def _process_peak_memory_bytes() -> int:
    """Return the process peak resident set observed by the operating system."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        get_current_process = ctypes.windll.kernel32.GetCurrentProcess
        get_current_process.restype = wintypes.HANDLE
        get_process_memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_process_memory_info.argtypes = (
            wintypes.HANDLE,
            ctypes.POINTER(_ProcessMemoryCounters),
            wintypes.DWORD,
        )
        get_process_memory_info.restype = wintypes.BOOL
        if not get_process_memory_info(
            get_current_process(), ctypes.byref(counters), counters.cb
        ):
            raise ctypes.WinError()
        return int(counters.PeakWorkingSetSize)

    import resource

    scale = 1 if sys.platform == "darwin" else 1024
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale)
