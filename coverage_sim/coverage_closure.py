"""Deterministic residual coverage closure for explicit sweep lanes."""

import math
import time
from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

from shapely import wkb
from shapely.errors import GEOSException
from shapely.geometry import GeometryCollection, LineString
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from .coverage_cells import (
    Segment2D,
    SweepCell,
    centered_fragment_segments,
    fit_segment_to_motion_domain,
    fit_straight_passage_segment,
)
from .errors import SimulationError


@dataclass(frozen=True)
class CoverageClosureConfig:
    target_ratio: float = 0.995
    minimum_ratio_progress: float = 1e-6
    minimum_cell_area_fraction: float = 0.25
    maximum_round_factor: int = 4
    minimum_rounds: int = 32


@dataclass(frozen=True)
class CoverageClosureRequest:
    assigned_navigable: BaseGeometry
    initial_cells: Tuple[SweepCell, ...]
    motion_domain: BaseGeometry
    sweep_angle_deg: int
    lane_spacing_m: float
    sonar_swath_m: float
    grid_cell_area_m2: float
    deadline_monotonic_s: float
    config: CoverageClosureConfig = field(default_factory=CoverageClosureConfig)


@dataclass(frozen=True)
class CoverageClosureRound:
    round_index: int
    coverage_ratio: float
    residual_area_m2: float
    added_cell_id: Optional[str]


@dataclass(frozen=True)
class CoverageClosureResult:
    cells: Tuple[SweepCell, ...]
    footprint: BaseGeometry
    residual: BaseGeometry
    coverage_ratio: float
    rounds: Tuple[CoverageClosureRound, ...]
    raw_cell_count: int
    cleanup_cell_count: int


def coverage_footprint(
    cells: Sequence[SweepCell],
    sonar_swath_m: float,
) -> BaseGeometry:
    """Buffer only explicit coverage lanes; route connectors are never included."""
    footprints = tuple(
        LineString(((segment.start.x, segment.start.y), (segment.end.x, segment.end.y))).buffer(
            sonar_swath_m / 2.0,
            cap_style=1,
            join_style=2,
        )
        for cell in cells
        for segment in cell.segments
        if segment.length_m > 1e-7
    )
    return unary_union(footprints) if footprints else GeometryCollection()


def coverage_ratio(
    assigned_navigable: BaseGeometry,
    footprint: BaseGeometry,
) -> float:
    """Return the bounded fraction of assigned navigable area in a footprint."""
    if assigned_navigable.is_empty or assigned_navigable.area <= 0.0:
        return 1.0
    if footprint.is_empty:
        return 0.0
    ratio = assigned_navigable.intersection(footprint).area / assigned_navigable.area
    return min(1.0, max(0.0, ratio))


def close_coverage(request: CoverageClosureRequest) -> CoverageClosureResult:
    """Add deterministic motion-feasible cleanup lanes until coverage closes."""
    _validate_request(request)
    cells = tuple(request.initial_cells)
    raw_cell_count = len(cells)
    footprint = coverage_footprint(cells, request.sonar_swath_m).intersection(
        request.assigned_navigable
    )
    ratio = coverage_ratio(request.assigned_navigable, footprint)
    residual = request.assigned_navigable.difference(footprint)
    rounds = [CoverageClosureRound(0, ratio, residual.area, None)]
    if ratio >= request.config.target_ratio:
        return _result(cells, footprint, residual, ratio, rounds, raw_cell_count)

    maximum_rounds = max(
        request.config.minimum_rounds,
        request.config.maximum_round_factor * raw_cell_count,
    )
    stalled_rounds = 0
    minimum_area_progress = (
        request.grid_cell_area_m2 * request.config.minimum_cell_area_fraction
    )
    for round_index in range(1, maximum_rounds + 1):
        _check_deadline(request, round_index, stalled_rounds)
        previous_ratio = ratio
        previous_residual_area = residual.area
        cleanup = _first_feasible_cleanup_cell(
            residual,
            cells,
            request,
            round_index,
        )
        if cleanup is not None:
            cells = cells + (cleanup,)
            footprint = coverage_footprint(cells, request.sonar_swath_m).intersection(
                request.assigned_navigable
            )
            ratio = coverage_ratio(request.assigned_navigable, footprint)
            residual = request.assigned_navigable.difference(footprint)

        rounds.append(
            CoverageClosureRound(
                round_index,
                ratio,
                residual.area,
                None if cleanup is None else cleanup.cell_id,
            )
        )
        progressed = (
            ratio - previous_ratio >= request.config.minimum_ratio_progress
            or previous_residual_area - residual.area >= minimum_area_progress
        )
        stalled_rounds = 0 if progressed else stalled_rounds + 1
        if ratio >= request.config.target_ratio:
            return _result(cells, footprint, residual, ratio, rounds, raw_cell_count)
        if stalled_rounds >= 2:
            _raise_stalled(
                request,
                "two consecutive cleanup rounds made no geometric progress",
                round_index,
                stalled_rounds,
                ratio,
                residual,
            )

    _raise_stalled(
        request,
        "deterministic coverage closure bound reached below target",
        maximum_rounds,
        stalled_rounds,
        ratio,
        residual,
    )


def _result(
    cells: Tuple[SweepCell, ...],
    footprint: BaseGeometry,
    residual: BaseGeometry,
    ratio: float,
    rounds: Sequence[CoverageClosureRound],
    raw_cell_count: int,
) -> CoverageClosureResult:
    return CoverageClosureResult(
        cells=cells,
        footprint=footprint,
        residual=residual,
        coverage_ratio=ratio,
        rounds=tuple(rounds),
        raw_cell_count=raw_cell_count,
        cleanup_cell_count=len(cells) - raw_cell_count,
    )


def _first_feasible_cleanup_cell(
    residual: BaseGeometry,
    cells: Sequence[SweepCell],
    request: CoverageClosureRequest,
    round_index: int,
) -> Optional[SweepCell]:
    route = _coverage_route(cells)
    candidates = []
    for component in sorted(
        _polygon_components(residual),
        key=lambda item: (
            -item.area,
            math.inf if route.is_empty else item.distance(route),
            _normalized_wkb_hex(item),
        ),
    ):
        cleanup_angles = (
            request.sweep_angle_deg % 180,
            (request.sweep_angle_deg + 90) % 180,
        )
        for angle_deg in dict.fromkeys(cleanup_angles):
            for target in centered_fragment_segments(
                component,
                angle_deg,
                request.lane_spacing_m,
            ):
                fitted = fit_segment_to_motion_domain(
                    target,
                    request.motion_domain,
                    request.sonar_swath_m / 2.0,
                    component,
                )
                fallback = None
                if fitted is None or not _segment_footprint_covers(
                    fitted, component, request.sonar_swath_m / 2.0
                ):
                    fallback = fit_straight_passage_segment(
                        target,
                        request.motion_domain,
                        request.assigned_navigable.union(request.motion_domain),
                        request.sonar_swath_m / 2.0,
                        component,
                    )
                for candidate in (fitted, fallback):
                    if candidate is None:
                        continue
                    gain = component.intersection(
                        _segment_footprint(candidate, request.sonar_swath_m)
                    ).area
                    if gain > 0.0:
                        candidates.append(
                            (
                                _segment_rank(
                                    candidate, residual, request.sonar_swath_m
                                ),
                                candidate,
                            )
                        )
    if not candidates:
        return None
    selected = min(candidates, key=lambda item: item[0])[-1]
    return SweepCell(f"cleanup-{round_index:04d}", (selected,))


def _coverage_route(cells: Sequence[SweepCell]) -> BaseGeometry:
    lines = tuple(
        LineString(((segment.start.x, segment.start.y), (segment.end.x, segment.end.y)))
        for cell in cells
        for segment in cell.segments
        if segment.length_m > 1e-7
    )
    if not lines:
        return GeometryCollection()
    try:
        return unary_union(lines)
    except GEOSException:
        # Distance ranking does not require noding.  A collection preserves
        # every meaningful lane when GEOS rejects nearly coincident lines.
        return GeometryCollection(lines)


def _segment_footprint(segment: Segment2D, sonar_swath_m: float) -> BaseGeometry:
    return LineString(
        ((segment.start.x, segment.start.y), (segment.end.x, segment.end.y))
    ).buffer(sonar_swath_m / 2.0, cap_style=1, join_style=2)


def _segment_footprint_covers(
    segment: Segment2D,
    target: BaseGeometry,
    sonar_half_swath_m: float,
) -> bool:
    return bool(
        _segment_footprint(segment, sonar_half_swath_m * 2.0)
        .buffer(1e-9)
        .covers(target)
    )


def _segment_rank(
    segment: Segment2D,
    component: BaseGeometry,
    sonar_swath_m: float,
) -> Tuple[float, float, float, float, float, float]:
    footprint = _segment_footprint(segment, sonar_swath_m)
    return (
        -_overlay_area(component, footprint),
        segment.length_m,
        segment.start.x,
        segment.start.y,
        segment.end.x,
        segment.end.y,
    )


def _overlay_area(first: BaseGeometry, second: BaseGeometry) -> float:
    """Return intersection area after deterministically repairing a failed overlay."""
    try:
        return first.intersection(second).area
    except GEOSException as original_error:
        try:
            repaired_first = first.buffer(0)
            repaired_second = second.buffer(0)
            return repaired_first.intersection(
                repaired_second,
                grid_size=1e-8,
            ).area
        except (GEOSException, ValueError):
            raise original_error


def _polygon_components(geometry: BaseGeometry) -> Tuple[BaseGeometry, ...]:
    if geometry.is_empty:
        return ()
    if geometry.geom_type == "Polygon":
        return (geometry,)
    return tuple(
        component
        for item in getattr(geometry, "geoms", ())
        for component in _polygon_components(item)
    )


def _normalized_wkb_hex(geometry: BaseGeometry) -> str:
    normalized = wkb.loads(geometry.wkb)
    normalized = normalized.normalize()
    return normalized.wkb_hex


def _check_deadline(
    request: CoverageClosureRequest,
    round_index: int,
    stalled_rounds: int,
) -> None:
    if time.monotonic() > request.deadline_monotonic_s:
        _raise_stalled(
            request,
            "coverage closure deadline exhausted",
            round_index,
            stalled_rounds,
            0.0,
            request.assigned_navigable,
        )


def _raise_stalled(
    request: CoverageClosureRequest,
    message: str,
    round_index: int,
    stalled_rounds: int,
    ratio: float,
    residual: BaseGeometry,
) -> None:
    raise SimulationError(
        "COVERAGE_CLOSURE_STALLED",
        message,
        {
            "round_index": round_index,
            "consecutive_stalled_rounds": stalled_rounds,
            "coverage_ratio": ratio,
            "residual_area_m2": residual.area,
            "target_ratio": request.config.target_ratio,
        },
    )


def _validate_request(request: CoverageClosureRequest) -> None:
    if not isinstance(request, CoverageClosureRequest):
        raise ValueError("request must be a CoverageClosureRequest")
    if not isinstance(request.config, CoverageClosureConfig):
        raise ValueError("config must be a CoverageClosureConfig")
    if not isinstance(request.assigned_navigable, BaseGeometry):
        raise ValueError("assigned_navigable must be a Shapely geometry")
    if not isinstance(request.motion_domain, BaseGeometry):
        raise ValueError("motion_domain must be a Shapely geometry")
    if not math.isfinite(request.sonar_swath_m) or request.sonar_swath_m <= 0.0:
        raise ValueError("sonar_swath_m must be finite and positive")
    if not math.isfinite(request.lane_spacing_m) or request.lane_spacing_m <= 0.0:
        raise ValueError("lane_spacing_m must be finite and positive")
    if not math.isfinite(request.grid_cell_area_m2) or request.grid_cell_area_m2 <= 0.0:
        raise ValueError("grid_cell_area_m2 must be finite and positive")
    config = request.config
    if not 0.0 <= config.target_ratio <= 1.0:
        raise ValueError("target_ratio must be in [0, 1]")
    if config.minimum_ratio_progress < 0.0 or config.minimum_cell_area_fraction < 0.0:
        raise ValueError("closure progress thresholds must be nonnegative")
    if config.maximum_round_factor <= 0 or config.minimum_rounds <= 0:
        raise ValueError("closure round bounds must be positive")
