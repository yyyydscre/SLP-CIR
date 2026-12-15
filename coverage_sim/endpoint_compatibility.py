"""Bounded lattice-compatible endpoint variants for local coverage routes."""

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry

from .dubins import Pose2D
from .geometry import GridGeometry
from .models import Point2D


_TWO_PI = 2.0 * math.pi
_POINT_TOLERANCE_M = 1e-9


@dataclass(frozen=True)
class EndpointRouteCandidate:
    points: Tuple[Point2D, ...]
    entry_pose: Pose2D
    exit_pose: Pose2D
    adjustment_type: str
    entry_offset_m: float
    exit_offset_m: float
    max_adjusted_point_offset_m: float
    entry_lattice_key: Optional[Tuple[int, int, int]]
    exit_lattice_key: Optional[Tuple[int, int, int]]
    stable_key: Tuple


@dataclass(frozen=True)
class _EndpointVariant:
    updates: Tuple[Tuple[int, Point2D], ...]
    pose: Pose2D
    endpoint_offset_m: float
    max_adjusted_point_offset_m: float
    lattice_key: Tuple[int, int, int]


def generate_endpoint_route_candidates(
    points: Sequence[Point2D],
    grid: GridGeometry,
    navigable: BaseGeometry,
    heading_bins: int,
    min_turn_radius_m: float,
    max_candidates: int = 16,
) -> Tuple[EndpointRouteCandidate, ...]:
    """Return the original route followed by deterministic adjusted variants."""
    route = _validated_route_inputs(
        points,
        grid,
        navigable,
        heading_bins,
        min_turn_radius_m,
        max_candidates,
    )
    original = EndpointRouteCandidate(
        points=route,
        entry_pose=Pose2D(route[0], _segment_heading(route[0], route[1])),
        exit_pose=Pose2D(route[-1], _segment_heading(route[-2], route[-1])),
        adjustment_type="original",
        entry_offset_m=0.0,
        exit_offset_m=0.0,
        max_adjusted_point_offset_m=0.0,
        entry_lattice_key=None,
        exit_lattice_key=None,
        stable_key=(0,),
    )

    if len(route) == 2:
        adjusted = _single_segment_variants(
            route, grid, navigable, heading_bins
        )
    else:
        entry = _endpoint_variants(
            route, grid, navigable, heading_bins, at_entry=True
        )
        exit_variants = _endpoint_variants(
            route, grid, navigable, heading_bins, at_entry=False
        )
        adjusted = []
        for variant in entry:
            candidate = _assemble_candidate(
                route, variant, None, navigable, min_turn_radius_m
            )
            if candidate is not None:
                adjusted.append(candidate)
        for variant in exit_variants:
            candidate = _assemble_candidate(
                route, None, variant, navigable, min_turn_radius_m
            )
            if candidate is not None:
                adjusted.append(candidate)
        if len(route) >= 4:
            for entry_variant in entry:
                for exit_variant in exit_variants:
                    candidate = _assemble_candidate(
                        route,
                        entry_variant,
                        exit_variant,
                        navigable,
                        min_turn_radius_m,
                    )
                    if candidate is not None:
                        adjusted.append(candidate)

    unique = {}
    for candidate in adjusted:
        coordinate_key = tuple(
            (point.x.hex(), point.y.hex()) for point in candidate.points
        )
        key = (
            coordinate_key,
            candidate.entry_lattice_key,
            candidate.exit_lattice_key,
        )
        incumbent = unique.get(key)
        if incumbent is None or candidate.stable_key < incumbent.stable_key:
            unique[key] = candidate
    ranked = sorted(unique.values(), key=lambda item: item.stable_key)
    return (original,) + tuple(ranked[:max_candidates])


def _validated_route_inputs(
    points,
    grid,
    navigable,
    heading_bins,
    min_turn_radius_m,
    max_candidates,
):
    route = tuple(points)
    if len(route) < 2:
        raise ValueError("points must contain at least two positions")
    if any(
        not math.isfinite(value)
        for point in route
        for value in (point.x, point.y)
    ):
        raise ValueError("points must be finite")
    if any(_distance(first, second) <= _POINT_TOLERANCE_M for first, second in zip(route, route[1:])):
        raise ValueError("points must not contain zero-length legs")
    if not math.isfinite(grid.resolution_m) or grid.resolution_m <= 0.0:
        raise ValueError("grid resolution must be positive")
    if heading_bins != 24:
        raise ValueError("heading_bins must be exactly 24")
    if not math.isfinite(min_turn_radius_m) or min_turn_radius_m <= 0.0:
        raise ValueError("min_turn_radius_m must be positive")
    if (
        not isinstance(max_candidates, int)
        or isinstance(max_candidates, bool)
        or max_candidates <= 0
    ):
        raise ValueError("max_candidates must be a positive integer")
    if navigable is None or navigable.is_empty:
        raise ValueError("navigable geometry must not be empty")
    return route


def _endpoint_variants(route, grid, navigable, heading_bins, *, at_entry):
    if at_entry:
        endpoint_index, neighbor_index = 0, 1
        first, second = route[0], route[1]
    else:
        endpoint_index, neighbor_index = len(route) - 1, len(route) - 2
        first, second = route[-2], route[-1]
    heading = _segment_heading(first, second)
    heading_bin = _heading_bin(heading, heading_bins)
    exact_heading = heading_bin * _TWO_PI / heading_bins
    length = _distance(first, second)
    variants = []
    for row, col, center in _nearby_centers(route[endpoint_index], grid, navigable):
        if at_entry:
            adjusted_neighbor = Point2D(
                center.x + length * math.cos(exact_heading),
                center.y + length * math.sin(exact_heading),
            )
            updates = ((endpoint_index, center), (neighbor_index, adjusted_neighbor))
        else:
            adjusted_neighbor = Point2D(
                center.x - length * math.cos(exact_heading),
                center.y - length * math.sin(exact_heading),
            )
            updates = ((neighbor_index, adjusted_neighbor), (endpoint_index, center))
        offsets = tuple(_distance(route[index], point) for index, point in updates)
        if max(offsets) > grid.resolution_m + _POINT_TOLERANCE_M:
            continue
        variants.append(
            _EndpointVariant(
                updates=updates,
                pose=Pose2D(center, exact_heading),
                endpoint_offset_m=_distance(route[endpoint_index], center),
                max_adjusted_point_offset_m=max(offsets),
                lattice_key=(row, col, heading_bin),
            )
        )
    return tuple(variants)


def _single_segment_variants(route, grid, navigable, heading_bins):
    variants = []
    entry_centers = _nearby_centers(route[0], grid, navigable)
    exit_centers = _nearby_centers(route[1], grid, navigable)
    heading_step = _TWO_PI / heading_bins
    for entry_row, entry_col, entry in entry_centers:
        for exit_row, exit_col, exit_point in exit_centers:
            if _distance(entry, exit_point) <= _POINT_TOLERANCE_M:
                continue
            heading = _segment_heading(entry, exit_point)
            heading_bin = _heading_bin(heading, heading_bins)
            exact_heading = heading_bin * heading_step
            if _angle_distance(heading, exact_heading) > 1e-9:
                continue
            candidate_points = (entry, exit_point)
            if not _route_is_navigable(candidate_points, navigable):
                continue
            entry_offset = _distance(route[0], entry)
            exit_offset = _distance(route[1], exit_point)
            stable_key = (
                2,
                entry_offset + exit_offset,
                max(entry_offset, exit_offset),
                entry_row,
                entry_col,
                heading_bin,
                exit_row,
                exit_col,
                heading_bin,
            )
            variants.append(
                EndpointRouteCandidate(
                    points=candidate_points,
                    entry_pose=Pose2D(entry, exact_heading),
                    exit_pose=Pose2D(exit_point, exact_heading),
                    adjustment_type="entry_and_exit",
                    entry_offset_m=entry_offset,
                    exit_offset_m=exit_offset,
                    max_adjusted_point_offset_m=max(entry_offset, exit_offset),
                    entry_lattice_key=(entry_row, entry_col, heading_bin),
                    exit_lattice_key=(exit_row, exit_col, heading_bin),
                    stable_key=stable_key,
                )
            )
    return variants


def _assemble_candidate(
    original,
    entry_variant,
    exit_variant,
    navigable,
    min_turn_radius_m,
):
    points = list(original)
    updates: Dict[int, Point2D] = {}
    for variant in (entry_variant, exit_variant):
        if variant is None:
            continue
        for index, point in variant.updates:
            prior = updates.get(index)
            if prior is not None and _distance(prior, point) > _POINT_TOLERANCE_M:
                return None
            updates[index] = point
    for index, point in updates.items():
        points[index] = point
    candidate_points = tuple(points)
    if not _route_is_navigable(candidate_points, navigable):
        return None
    if _has_immediate_reversal(candidate_points):
        return None
    if _polyline_min_turn_radius(candidate_points) < min_turn_radius_m - 0.05:
        return None

    entry_pose = (
        entry_variant.pose
        if entry_variant is not None
        else Pose2D(candidate_points[0], _segment_heading(candidate_points[0], candidate_points[1]))
    )
    exit_pose = (
        exit_variant.pose
        if exit_variant is not None
        else Pose2D(candidate_points[-1], _segment_heading(candidate_points[-2], candidate_points[-1]))
    )
    adjustment_count = int(entry_variant is not None) + int(exit_variant is not None)
    entry_offset = 0.0 if entry_variant is None else entry_variant.endpoint_offset_m
    exit_offset = 0.0 if exit_variant is None else exit_variant.endpoint_offset_m
    max_adjusted = max(
        0.0 if entry_variant is None else entry_variant.max_adjusted_point_offset_m,
        0.0 if exit_variant is None else exit_variant.max_adjusted_point_offset_m,
    )
    entry_key = None if entry_variant is None else entry_variant.lattice_key
    exit_key = None if exit_variant is None else exit_variant.lattice_key
    sentinel = (grid_sentinel := 2**31 - 1, grid_sentinel, grid_sentinel)
    stable_key = (
        adjustment_count,
        entry_offset + exit_offset,
        max(entry_offset, exit_offset),
        entry_key if entry_key is not None else sentinel,
        exit_key if exit_key is not None else sentinel,
    )
    return EndpointRouteCandidate(
        points=candidate_points,
        entry_pose=entry_pose,
        exit_pose=exit_pose,
        adjustment_type=(
            "entry_and_exit"
            if entry_variant is not None and exit_variant is not None
            else "entry"
            if entry_variant is not None
            else "exit"
        ),
        entry_offset_m=entry_offset,
        exit_offset_m=exit_offset,
        max_adjusted_point_offset_m=max_adjusted,
        entry_lattice_key=entry_key,
        exit_lattice_key=exit_key,
        stable_key=stable_key,
    )


def _nearby_centers(endpoint, grid, navigable):
    radius = grid.resolution_m
    min_col = max(0, int(math.floor((endpoint.x - radius - grid.origin_x) / radius)))
    max_col = min(grid.width - 1, int(math.floor((endpoint.x + radius - grid.origin_x) / radius)))
    min_row = max(0, int(math.floor((endpoint.y - radius - grid.origin_y) / radius)))
    max_row = min(grid.height - 1, int(math.floor((endpoint.y + radius - grid.origin_y) / radius)))
    centers = []
    for row in range(min_row, max_row + 1):
        for col in range(min_col, max_col + 1):
            if not grid.navigable_mask[row, col]:
                continue
            center = grid.cell_center(row, col)
            offset = _distance(endpoint, center)
            if offset > radius + _POINT_TOLERANCE_M:
                continue
            if not navigable.covers(Point(center.x, center.y)):
                continue
            centers.append((offset, row, col, center))
    return tuple(
        (row, col, center)
        for _, row, col, center in sorted(centers, key=lambda item: item[:3])
    )


def _route_is_navigable(points, navigable):
    return bool(
        navigable.covers(
            LineString(tuple((point.x, point.y) for point in points))
        )
    )


def _has_immediate_reversal(points):
    for first, middle, last in zip(points, points[1:], points[2:]):
        incoming = (middle.x - first.x, middle.y - first.y)
        outgoing = (last.x - middle.x, last.y - middle.y)
        incoming_length = math.hypot(*incoming)
        outgoing_length = math.hypot(*outgoing)
        if min(incoming_length, outgoing_length) <= _POINT_TOLERANCE_M:
            return True
        cosine = (
            incoming[0] * outgoing[0] + incoming[1] * outgoing[1]
        ) / (incoming_length * outgoing_length)
        if cosine <= -1.0 + 1e-10:
            return True
    return False


def _polyline_min_turn_radius(points):
    minimum = math.inf
    for first, middle, last in zip(points, points[1:], points[2:]):
        side_a = _distance(first, middle)
        side_b = _distance(middle, last)
        side_c = _distance(first, last)
        cross = abs(
            (middle.x - first.x) * (last.y - first.y)
            - (middle.y - first.y) * (last.x - first.x)
        )
        if min(side_a, side_b, side_c) <= _POINT_TOLERANCE_M:
            return 0.0
        if cross <= 1e-8:
            continue
        minimum = min(minimum, side_a * side_b * side_c / (2.0 * cross))
    return minimum


def _segment_heading(first, second):
    return math.atan2(second.y - first.y, second.x - first.x) % _TWO_PI


def _heading_bin(heading_rad, heading_bins):
    step = _TWO_PI / heading_bins
    return int(math.floor((heading_rad % _TWO_PI) / step + 0.5)) % heading_bins


def _angle_distance(first, second):
    return abs((first - second + math.pi) % _TWO_PI - math.pi)


def _distance(first, second):
    return math.hypot(first.x - second.x, first.y - second.y)
