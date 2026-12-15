"""Deterministic sweep segments and sweep-connectivity cells."""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from shapely import affinity
from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry
from shapely.errors import GEOSException
from shapely.ops import nearest_points

from .models import Point2D


@dataclass(frozen=True)
class Segment2D:
    start: Point2D
    end: Point2D

    @property
    def length_m(self) -> float:
        return math.hypot(self.end.x - self.start.x, self.end.y - self.start.y)


@dataclass(frozen=True)
class SweepCell:
    cell_id: str
    segments: Tuple[Segment2D, ...]


@dataclass(frozen=True)
class CellVariant:
    cell_id: str
    orientation: int
    points: Tuple[Point2D, ...]
    start_heading_rad: float
    end_heading_rad: float
    coverage_distance_m: float


@dataclass(frozen=True)
class _LaneSegment:
    lane_index: int
    minimum_x: float
    maximum_x: float
    y: float
    segment: Segment2D


def generate_sweep_segments(
    area: BaseGeometry,
    angle_deg: int,
    spacing_m: float,
    *, balance_edges: bool = False,
) -> Tuple[Segment2D, ...]:
    """Return the existing flat serpentine sweep ordering.

    Non-positive and non-finite lane spacing produces no lanes.
    """
    lane_segments, _ = _lane_segments(area, angle_deg, spacing_m, balance_edges=balance_edges)
    return tuple(item.segment for item in lane_segments)


def decompose_sweep_cells(
    area: BaseGeometry,
    angle_deg: int,
    spacing_m: float,
    *,
    balance_edges: bool = False,
) -> Tuple[SweepCell, ...]:
    """Split a sweep into one-to-one connected lane chains."""
    lane_segments, rotated = _lane_segments(
        area,
        angle_deg,
        spacing_m,
        balance_edges=balance_edges,
    )
    if not lane_segments:
        return ()

    preceding: Dict[int, List[int]] = {index: [] for index in range(len(lane_segments))}
    following: Dict[int, List[int]] = {index: [] for index in range(len(lane_segments))}
    by_lane: Dict[int, List[int]] = {}
    for index, item in enumerate(lane_segments):
        by_lane.setdefault(item.lane_index, []).append(index)

    for lane_index in sorted(by_lane):
        current = by_lane[lane_index]
        following_lane = by_lane.get(lane_index + 1, ())
        for first_index in current:
            for second_index in following_lane:
                if _lanes_connect(
                    lane_segments[first_index], lane_segments[second_index], rotated
                ):
                    following[first_index].append(second_index)
                    preceding[second_index].append(first_index)

    parents = list(range(len(lane_segments)))
    for first_index, candidates in following.items():
        if len(candidates) != 1:
            continue
        second_index = candidates[0]
        if len(preceding[second_index]) == 1:
            _union(parents, first_index, second_index)

    groups: Dict[int, List[_LaneSegment]] = {}
    for index, item in enumerate(lane_segments):
        groups.setdefault(_find(parents, index), []).append(item)

    cells = []
    for items in groups.values():
        ordered = tuple(sorted(items, key=lambda item: (item.lane_index, item.minimum_x)))
        minimum_lane = min(item.lane_index for item in ordered)
        minimum_x_millimetres = int(round(min(item.minimum_x for item in ordered) * 1000))
        cells.append(
            SweepCell(
                cell_id=(
                    f"cell-{minimum_lane:04d}-{minimum_x_millimetres:09d}"
                ),
                segments=tuple(item.segment for item in ordered),
            )
        )
    return tuple(sorted(cells, key=lambda cell: cell.cell_id))


def build_cell_variants(cell: SweepCell) -> Tuple[CellVariant, CellVariant]:
    """Return the two endpoint orientations for a sweep-cell route."""
    first_points = tuple(
        point
        for segment in cell.segments
        for point in (segment.start, segment.end)
    )
    second_points = tuple(reversed(first_points))
    coverage_distance = sum(segment.length_m for segment in cell.segments)
    return (
        _cell_variant(cell.cell_id, 0, first_points, coverage_distance),
        _cell_variant(cell.cell_id, 1, second_points, coverage_distance),
    )


def fit_sweep_cells_to_motion_domain(
    cells: Sequence[SweepCell],
    motion_domain: BaseGeometry,
    sonar_swath_m: float,
    navigable: BaseGeometry,
) -> Tuple[SweepCell, ...]:
    """Fit sweep lanes to the motion domain, retaining deterministic fallbacks."""
    result = []
    for cell in cells:
        segments = tuple(
            fitted
            for segment in cell.segments
            for fitted in (
                fit_segment_to_motion_domain(
                    segment, motion_domain, sonar_swath_m / 2.0
                )
                or fit_straight_passage_segment(
                    segment, motion_domain, navigable, sonar_swath_m / 2.0
                ),
            )
            if fitted is not None
        )
        if segments:
            result.append(SweepCell(cell.cell_id, segments))
    return tuple(result)


def fit_segment_to_motion_domain(
    segment: Segment2D,
    motion_domain: BaseGeometry,
    sonar_half_swath_m: float,
    target_geometry: Optional[BaseGeometry] = None,
) -> Optional[Segment2D]:
    """Fit one directed lane to a motion domain or its nearby corridor."""
    motion_domain = _repair_overlay_geometry(motion_domain)
    if motion_domain is None or motion_domain.is_empty:
        return None
    target_line = LineString(
        ((segment.start.x, segment.start.y), (segment.end.x, segment.end.y))
    )
    if motion_domain.covers(target_line):
        return segment

    clipped_parts = _line_parts(target_line.intersection(motion_domain))
    if clipped_parts:
        return _directed_segment(
            min(
                clipped_parts,
                key=lambda line: (-line.length, line.bounds, line.wkb_hex),
            ),
            segment,
        )

    corridor_source = target_line if target_geometry is None else target_geometry
    corridor_source = _repair_overlay_geometry(corridor_source)
    if corridor_source is None or corridor_source.is_empty:
        return None
    try:
        corridor = corridor_source.buffer(
            sonar_half_swath_m, cap_style=1, join_style=1
        ).intersection(motion_domain)
    except GEOSException:
        repaired_domain = _repair_overlay_geometry(motion_domain, force=True)
        repaired_source = _repair_overlay_geometry(corridor_source, force=True)
        if repaired_domain is None or repaired_source is None:
            return None
        try:
            corridor = repaired_source.buffer(
                sonar_half_swath_m, cap_style=1, join_style=1
            ).intersection(repaired_domain)
        except GEOSException:
            return None
    if corridor.is_empty:
        return None
    origin = (float(target_line.centroid.x), float(target_line.centroid.y))
    heading_deg = math.degrees(_heading(segment.start, segment.end))
    rotated_target = affinity.rotate(target_line, -heading_deg, origin=origin)
    rotated_corridor = affinity.rotate(corridor, -heading_deg, origin=origin)
    nearest = nearest_points(rotated_target, rotated_corridor)[1]
    minimum_x, minimum_y, maximum_x, maximum_y = rotated_corridor.bounds
    margin = max(maximum_x - minimum_x, maximum_y - minimum_y) + sonar_half_swath_m
    cross_section = rotated_corridor.intersection(
        LineString(
            (
                (minimum_x - margin, float(nearest.y)),
                (maximum_x + margin, float(nearest.y)),
            )
        )
    )
    parts = _line_parts(cross_section)
    if not parts:
        return None
    selected = min(
        parts,
        key=lambda line: (
            line.distance(rotated_target),
            -line.length,
            line.bounds,
            line.wkb_hex,
        ),
    )
    restored = affinity.rotate(selected, heading_deg, origin=origin)
    return _directed_segment(restored, segment)


def _repair_overlay_geometry(
    geometry: BaseGeometry,
    *,
    force: bool = False,
) -> Optional[BaseGeometry]:
    """Return a valid overlay geometry without letting GEOS abort a route."""
    try:
        if not force and geometry.is_valid:
            return geometry
        repaired = geometry.buffer(0)
        return None if repaired.is_empty else repaired
    except (AttributeError, GEOSException, ValueError):
        return None


def fit_straight_passage_segment(
    target: Segment2D,
    motion_domain: BaseGeometry,
    navigable: BaseGeometry,
    sonar_half_swath_m: float,
    target_geometry: Optional[BaseGeometry] = None,
) -> Optional[Segment2D]:
    """Find a straight, navigable fallback pass that covers the target."""
    length_m = target.length_m
    if length_m <= 0.0:
        return None
    unit_x = (target.end.x - target.start.x) / length_m
    unit_y = (target.end.y - target.start.y) / length_m
    normal_x = -unit_y
    normal_y = unit_x
    minimum_x, minimum_y, maximum_x, maximum_y = navigable.bounds
    margin = math.hypot(maximum_x - minimum_x, maximum_y - minimum_y) + length_m
    target_line = LineString(
        ((target.start.x, target.start.y), (target.end.x, target.end.y))
    )
    coverage_target = target_line if target_geometry is None else target_geometry
    starts = set()
    ends = set()
    for fraction in (-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0):
        offset_m = sonar_half_swath_m * fraction
        offset_x = normal_x * offset_m
        offset_y = normal_y * offset_m
        axis = LineString(
            (
                (
                    target.start.x + offset_x - margin * unit_x,
                    target.start.y + offset_y - margin * unit_y,
                ),
                (
                    target.end.x + offset_x + margin * unit_x,
                    target.end.y + offset_y + margin * unit_y,
                ),
            )
        )
        side_points = []
        for part in _line_parts(axis.intersection(motion_domain)):
            coordinates = list(part.coords)
            for x, y in (coordinates[0], coordinates[-1]):
                projection = (
                    (x - target.start.x) * unit_x
                    + (y - target.start.y) * unit_y
                )
                side_points.append((projection, float(x), float(y)))
        before = tuple(point for point in side_points if point[0] <= 1e-9)
        after = tuple(point for point in side_points if point[0] >= length_m - 1e-9)
        if before:
            for _, x, y in (min(before), max(before)):
                starts.add((x, y))
        if after:
            for _, x, y in (min(after), max(after)):
                ends.add((x, y))

    options = []
    for start_x, start_y in sorted(starts):
        for end_x, end_y in sorted(ends):
            line = LineString(((start_x, start_y), (end_x, end_y)))
            if line.length <= 0.0 or not navigable.covers(line):
                continue
            footprint = line.buffer(
                sonar_half_swath_m,
                cap_style=1,
                join_style=2,
            )
            coverage = (
                coverage_target.intersection(footprint).area
                if coverage_target.area > 0.0
                else coverage_target.intersection(footprint).length
            )
            if coverage <= 0.0:
                continue
            options.append(
                (
                    -coverage,
                    abs(
                        (start_x - target.start.x) * normal_x
                        + (start_y - target.start.y) * normal_y
                    )
                    + abs(
                        (end_x - target.end.x) * normal_x
                        + (end_y - target.end.y) * normal_y
                    ),
                    line.length,
                    start_x,
                    start_y,
                    end_x,
                    end_y,
                    Segment2D(
                        Point2D(start_x, start_y),
                        Point2D(end_x, end_y),
                    ),
                )
            )
    return min(options)[-1] if options else None


def centered_fragment_segments(
    component: BaseGeometry,
    angle_deg: int,
    spacing_m: float,
) -> Tuple[Segment2D, ...]:
    """Return the centered sweep cross-sections for a residual component."""
    if component.is_empty or component.area <= 0.0:
        return ()
    origin = (float(component.centroid.x), float(component.centroid.y))
    rotated = affinity.rotate(component, -angle_deg, origin=origin)
    minimum_x, minimum_y, maximum_x, maximum_y = rotated.bounds
    y = (minimum_y + maximum_y) / 2.0
    margin = max(maximum_x - minimum_x, spacing_m)
    clipped = rotated.intersection(
        LineString(((minimum_x - margin, y), (maximum_x + margin, y)))
    )
    line_parts = tuple(
        sorted(_line_parts(clipped), key=lambda line: (line.bounds, line.wkb_hex))
    )
    result = []
    for line in line_parts:
        coordinates = list(line.coords)
        if len(coordinates) < 2 or line.length <= 0.0:
            continue
        first = affinity.rotate(Point(coordinates[0]), angle_deg, origin=origin)
        last = affinity.rotate(Point(coordinates[-1]), angle_deg, origin=origin)
        segment = Segment2D(
            Point2D(float(first.x), float(first.y)),
            Point2D(float(last.x), float(last.y)),
        )
        if segment.length_m <= 0.0:
            continue
        result.append(segment)
    return tuple(result)


def _lane_segments(
    area: BaseGeometry,
    angle_deg: int,
    spacing_m: float,
    *, balance_edges: bool = False,
) -> Tuple[Tuple[_LaneSegment, ...], BaseGeometry]:
    if area.is_empty or not math.isfinite(spacing_m) or spacing_m <= 0:
        return (), area
    origin = (float(area.centroid.x), float(area.centroid.y))
    rotated = affinity.rotate(area, -angle_deg, origin=origin)
    minimum_x, minimum_y, maximum_x, maximum_y = rotated.bounds
    margin = max(maximum_x - minimum_x, maximum_y - minimum_y) + spacing_m
    result = []
    lane_index = 0
    span = maximum_y - minimum_y
    if balance_edges:
        # Local task drafts distribute a nonintegral final strip evenly.
        lane_count = max(1, int(math.ceil(span / spacing_m)))
        pitch = span / lane_count
        lane_positions = tuple(minimum_y + (i + 0.5) * pitch for i in range(lane_count))
    else:
        # Preserve the phase of existing certified cell-decomposition routes.
        first_y = minimum_y + min(spacing_m, span) / 2
        lane_count = max(1, int(math.floor((maximum_y - first_y + 1e-9) / spacing_m)) + 1)
        lane_positions = tuple(first_y + i * spacing_m for i in range(lane_count))
    for lane_index, y in enumerate(lane_positions):
        line = LineString([(minimum_x - margin, y), (maximum_x + margin, y)])
        parts = sorted(
            _line_parts(rotated.intersection(line)),
            key=lambda part: (part.bounds[0], part.bounds[2]),
        )
        if lane_index % 2:
            parts.reverse()
        for part in parts:
            coordinates = list(part.coords)
            if len(coordinates) < 2 or part.length <= 1e-9:
                continue
            first = Point(coordinates[0])
            last = Point(coordinates[-1])
            if lane_index % 2:
                first, last = last, first
            start = affinity.rotate(first, angle_deg, origin=origin)
            end = affinity.rotate(last, angle_deg, origin=origin)
            result.append(
                _LaneSegment(
                    lane_index=lane_index,
                    minimum_x=float(part.bounds[0]),
                    maximum_x=float(part.bounds[2]),
                    y=y,
                    segment=Segment2D(
                        start=Point2D(float(start.x), float(start.y)),
                        end=Point2D(float(end.x), float(end.y)),
                    ),
                )
            )
    return tuple(result), rotated


def _lanes_connect(
    first: _LaneSegment,
    second: _LaneSegment,
    rotated_area: BaseGeometry,
) -> bool:
    minimum_x = max(first.minimum_x, second.minimum_x)
    maximum_x = min(first.maximum_x, second.maximum_x)
    if maximum_x - minimum_x <= 1e-9:
        return False
    connection_x = (minimum_x + maximum_x) / 2
    return rotated_area.covers(
        LineString([(connection_x, first.y), (connection_x, second.y)])
    )


def _cell_variant(
    cell_id: str,
    orientation: int,
    points: Tuple[Point2D, ...],
    coverage_distance_m: float,
) -> CellVariant:
    if len(points) < 2:
        raise ValueError("Sweep cells require at least one non-empty segment")
    return CellVariant(
        cell_id=cell_id,
        orientation=orientation,
        points=points,
        start_heading_rad=_heading(points[0], points[1]),
        end_heading_rad=_heading(points[-2], points[-1]),
        coverage_distance_m=coverage_distance_m,
    )


def _heading(first: Point2D, second: Point2D) -> float:
    return math.atan2(second.y - first.y, second.x - first.x)


def _directed_segment(line: LineString, target: Segment2D) -> Optional[Segment2D]:
    coordinates = list(line.coords)
    if len(coordinates) < 2 or line.length <= 0.0:
        return None
    first = Point2D(float(coordinates[0][0]), float(coordinates[0][1]))
    last = Point2D(float(coordinates[-1][0]), float(coordinates[-1][1]))
    target_dx = target.end.x - target.start.x
    target_dy = target.end.y - target.start.y
    if (last.x - first.x) * target_dx + (last.y - first.y) * target_dy < 0.0:
        first, last = last, first
    return Segment2D(first, last)


def _line_parts(geometry: BaseGeometry) -> List[LineString]:
    if geometry.is_empty:
        return []
    if geometry.geom_type == "LineString":
        return [geometry] if geometry.length > 1e-7 else []
    parts = []
    for item in getattr(geometry, "geoms", ()):
        parts.extend(_line_parts(item))
    return parts


def _find(parents: List[int], index: int) -> int:
    while parents[index] != index:
        parents[index] = parents[parents[index]]
        index = parents[index]
    return index


def _union(parents: List[int], first: int, second: int) -> None:
    first_root = _find(parents, first)
    second_root = _find(parents, second)
    if first_root != second_root:
        parents[second_root] = first_root
