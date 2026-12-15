"""Deterministic hierarchical sweep-cell ordering and route assembly."""

import math
import hashlib
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from shapely import affinity
from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points, unary_union

from .coverage_cells import (
    CellVariant,
    Segment2D,
    SweepCell,
    build_cell_variants,
    decompose_sweep_cells,
    fit_sweep_cells_to_motion_domain,
)
from .coverage_closure import (
    CoverageClosureConfig,
    CoverageClosureRequest,
    close_coverage,
    coverage_footprint,
    coverage_ratio,
)
from .dubins import Pose2D
from .errors import SimulationError
from .geometry import FreeSpaceModel, GridGeometry
from .hybrid_connector import (
    ConnectorResult,
    HybridConnectorConfig,
    plan_hybrid_connector,
)
from .models import Point2D, VehicleSpec
from .planning_cost import (
    PathCost,
    evaluate_mission_cost,
    evaluate_path_cost,
    validate_motion_path,
)


_StateKey = Tuple[int, int, int]
_ConnectorPlanner = Callable[
    [
        Pose2D,
        Pose2D,
        VehicleSpec,
        FreeSpaceModel,
        Point2D,
        HybridConnectorConfig,
    ],
    ConnectorResult,
]


@dataclass(frozen=True)
class HierarchicalPlannerConfig:
    angles_deg: Tuple[int, ...] = tuple(range(0, 180, 15))
    exact_cell_limit: int = 12
    beam_width: int = 64
    assigned_coverage_ratio: float = 0.995
    connector: HybridConnectorConfig = field(
        default_factory=lambda: HybridConnectorConfig(spatial_step_m=2.0)
    )
    use_cell_order: bool = True


@dataclass(frozen=True)
class HierarchicalRouteCandidate:
    points: Tuple[Point2D, ...]
    sweep_angle_deg: int
    cell_order: Tuple[Tuple[str, int], ...]
    assigned_coverage_ratio: float
    coverage_distance_m: float
    transit_distance_m: float
    cost: PathCost
    connector_expansions: int
    motion_valid: bool
    ranking_cost: Optional[PathCost] = None
    recovery_waypoints: Tuple[Point2D, ...] = ()
    coverage_cells: Tuple[SweepCell, ...] = ()
    raw_coverage_cell_count: int = 0
    cleanup_coverage_cell_count: int = 0
    coverage_closure_rounds: int = 0
    residual_area_m2: float = 0.0


@dataclass(frozen=True)
class HierarchicalPlanRequest:
    assigned_area: BaseGeometry
    start_pose: Pose2D
    vehicle: VehicleSpec
    free_space: FreeSpaceModel
    grid: GridGeometry
    current_mps: Point2D
    available_energy_wh: float
    lane_spacing_m: Optional[float] = None
    config: HierarchicalPlannerConfig = field(default_factory=HierarchicalPlannerConfig)
    ranking_current_mps: Optional[Point2D] = None


@dataclass(frozen=True)
class _ExactState:
    cost: float
    order_key: Tuple[Tuple[str, int], ...]
    predecessor: Optional[_StateKey]


@dataclass(frozen=True)
class _BeamState:
    mask: int
    cost: float
    variants: Tuple[CellVariant, ...]


class _ConnectorCache:
    """Memoize connector outcomes without crossing geometry authorities."""

    def __init__(self, planner: _ConnectorPlanner = plan_hybrid_connector) -> None:
        self._planner = planner
        self._values: Dict[
            Tuple[object, ...],
            Dict[Tuple[Pose2D, Pose2D], Optional[ConnectorResult]],
        ] = {}
        self.hits = 0
        self.misses = 0

    def get(
        self,
        start: Pose2D,
        goal: Pose2D,
        vehicle: VehicleSpec,
        free_space: FreeSpaceModel,
        grid: GridGeometry,
        current_mps: Point2D,
        config: HybridConnectorConfig,
    ) -> Optional[ConnectorResult]:
        key = self._key(
            start, goal, vehicle, free_space, grid, current_mps, config
        )
        exact_poses = (start, goal)
        bucket = self._values.get(key)
        if bucket is not None and exact_poses in bucket:
            self.hits += 1
            return bucket[exact_poses]
        self.misses += 1
        try:
            result = self._planner(
                start, goal, vehicle, free_space, current_mps, config
            )
        except SimulationError as error:
            if _is_connector_resource_exhaustion(error):
                raise
            result = None
        self._values.setdefault(key, {})[exact_poses] = result
        return result

    @staticmethod
    def _key(
        start: Pose2D,
        goal: Pose2D,
        vehicle: VehicleSpec,
        free_space: FreeSpaceModel,
        grid: GridGeometry,
        current_mps: Point2D,
        config: HybridConnectorConfig,
    ) -> Tuple[object, ...]:
        geometry_digest = hashlib.sha256(free_space.navigable.wkb).digest()
        return (
            id(free_space),
            id(free_space.navigable),
            geometry_digest,
            id(grid),
            id(grid.navigable_geometry),
            _grid_fingerprint(grid),
            _milliround(start.point.x),
            _milliround(start.point.y),
            _milliround(start.heading_rad),
            _milliround(goal.point.x),
            _milliround(goal.point.y),
            _milliround(goal.heading_rad),
            vehicle,
            float(current_mps.x).hex(),
            float(current_mps.y).hex(),
            config,
        )


def plan_hierarchical_route(
    request: HierarchicalPlanRequest,
) -> HierarchicalRouteCandidate:
    """Return the best hard-feasible hierarchical route for one assigned area."""
    _validate_request(request)
    _check_request_deadline(request)
    if request.assigned_area.is_empty or request.assigned_area.area == 0.0:
        return _empty_candidate(request)
    assigned_navigable = request.assigned_area.intersection(
        request.free_space.navigable
    )
    if assigned_navigable.is_empty or assigned_navigable.area == 0.0:
        raise SimulationError(
            "HIERARCHICAL_ROUTE_INFEASIBLE",
            "Nonempty assigned area has no navigable coverage geometry",
        )

    cache = _ConnectorCache()
    candidates: List[HierarchicalRouteCandidate] = []
    lane_spacing_m = (
        request.vehicle.sonar_swath_m
        if request.lane_spacing_m is None
        else request.lane_spacing_m
    )
    for angle_deg in request.config.angles_deg:
        _check_request_deadline(request)
        raw_cells = _decompose_normal_cells(
            assigned_navigable,
            angle_deg,
            lane_spacing_m,
        )
        motion_domain = request.free_space.navigable.buffer(
            -min(
                request.vehicle.min_turn_radius_m,
                request.vehicle.sonar_swath_m / 2.0,
            )
        )
        if motion_domain.is_empty:
            continue
        cells = _fit_sweep_cells_to_motion_domain(
            raw_cells,
            motion_domain,
            request.vehicle.sonar_swath_m,
            request.free_space.navigable,
        )
        closure = close_coverage(
            CoverageClosureRequest(
                assigned_navigable=assigned_navigable,
                initial_cells=cells,
                motion_domain=motion_domain,
                sweep_angle_deg=angle_deg,
                lane_spacing_m=lane_spacing_m,
                sonar_swath_m=request.vehicle.sonar_swath_m,
                grid_cell_area_m2=request.grid.resolution_m ** 2,
                deadline_monotonic_s=(
                    math.inf
                    if request.config.connector.deadline_monotonic_s is None
                    else request.config.connector.deadline_monotonic_s
                ),
                config=CoverageClosureConfig(
                    target_ratio=request.config.assigned_coverage_ratio
                ),
            )
        )
        cells = closure.cells
        _check_request_deadline(request)
        if not cells:
            continue
        ratio = closure.coverage_ratio
        if ratio < request.config.assigned_coverage_ratio:
            continue

        def connector_cost(pose: Pose2D, variant: CellVariant) -> Optional[float]:
            return _variant_transition_duration(request, cache, pose, variant)

        def terminal_cost(pose: Pose2D) -> Optional[float]:
            recovery = _recovery_connector(request, cache, pose)
            if recovery is None:
                return None
            return evaluate_path_cost(
                recovery.points,
                request.vehicle,
                _ranking_current(request),
                0.0,
                initial_heading_rad=pose.heading_rad,
            ).duration_s

        try:
            ordered = (
                order_cell_variants(
                    cells,
                    request.start_pose,
                    connector_cost,
                    request.config.exact_cell_limit,
                    request.config.beam_width,
                    terminal_cost,
                )
                if request.config.use_cell_order
                else _canonical_cell_variants(
                    cells, request.start_pose, connector_cost, terminal_cost
                )
            )
            candidate = _assemble_candidate(
                request, cache, angle_deg, ratio, ordered, closure
            )
        except SimulationError as error:
            if _is_connector_resource_exhaustion(error):
                raise
            continue
        _check_request_deadline(request)
        candidates.append(candidate)

    if not candidates:
        raise SimulationError(
            "HIERARCHICAL_ROUTE_INFEASIBLE",
            "No sweep angle passes every hierarchical route hard gate",
            {"angle_count": len(request.config.angles_deg)},
        )
    return min(candidates, key=_candidate_rank)


def _empty_candidate(request: HierarchicalPlanRequest) -> HierarchicalRouteCandidate:
    cache = _ConnectorCache()
    recovery = _recovery_connector(request, cache, request.start_pose)
    if recovery is None:
        raise SimulationError(
            "HIERARCHICAL_ROUTE_INFEASIBLE",
            "Empty assignment has no safe recovery path",
        )
    points = (request.start_pose.point,)
    cost = validate_motion_path(
        points,
        request.vehicle,
        request.free_space,
        request.available_energy_wh,
        current_mps=request.current_mps,
        coverage_distance_m=0.0,
        recovery_points=recovery.points,
    )
    return HierarchicalRouteCandidate(
        points=points,
        sweep_angle_deg=request.config.angles_deg[0],
        cell_order=(),
        assigned_coverage_ratio=1.0,
        coverage_distance_m=0.0,
        transit_distance_m=0.0,
        cost=cost,
        connector_expansions=recovery.expansions,
        motion_valid=True,
        ranking_cost=evaluate_mission_cost(
            points,
            request.vehicle,
            _ranking_current(request),
            0.0,
            recovery_points=recovery.points,
        ),
    )


def _assemble_candidate(
    request: HierarchicalPlanRequest,
    cache: _ConnectorCache,
    angle_deg: int,
    coverage_ratio: float,
    ordered: Tuple[CellVariant, ...],
    closure,
) -> HierarchicalRouteCandidate:
    route: List[Point2D] = [request.start_pose.point]
    pose = request.start_pose
    coverage_distance_m = 0.0
    transit_distance_m = 0.0
    connector_expansions = 0
    for variant in ordered:
        for segment_start, segment_end in _variant_segments(variant):
            segment_heading = _heading(segment_start, segment_end)
            connector = _get_accepted_connector(
                request,
                cache,
                pose,
                Pose2D(segment_start, segment_heading),
            )
            if connector is None:
                raise SimulationError(
                    "HIERARCHICAL_ROUTE_INFEASIBLE",
                    "A required sweep transition is infeasible",
                    {"cell_id": variant.cell_id},
                )
            _append_exact(route, connector.points)
            transit_distance_m += connector.length_m
            connector_expansions += connector.expansions
            _append_coverage_segment(
                route, segment_start, segment_end, request.free_space
            )
            coverage_distance_m += _distance(segment_start, segment_end)
            pose = Pose2D(segment_end, segment_heading)

    recovery = _recovery_connector(request, cache, pose)
    if recovery is None:
        raise SimulationError(
            "HIERARCHICAL_ROUTE_INFEASIBLE",
            "No safe recovery connector is feasible",
        )
    connector_expansions += recovery.expansions
    cost = validate_motion_path(
        route,
        request.vehicle,
        request.free_space,
        request.available_energy_wh,
        current_mps=request.current_mps,
        coverage_distance_m=coverage_distance_m,
        recovery_points=recovery.points,
    )
    if not all(
        math.isfinite(value)
        for value in (
            coverage_ratio,
            coverage_distance_m,
            transit_distance_m,
            cost.duration_s,
            cost.total_energy_wh,
            cost.mission_duration_s,
            cost.mission_total_energy_wh,
            cost.heading_change_rad,
        )
    ):
        raise SimulationError(
            "HIERARCHICAL_ROUTE_INFEASIBLE", "Candidate metrics are not finite"
        )
    return HierarchicalRouteCandidate(
        points=tuple(route),
        sweep_angle_deg=angle_deg,
        cell_order=tuple((item.cell_id, item.orientation) for item in ordered),
        assigned_coverage_ratio=coverage_ratio,
        coverage_distance_m=coverage_distance_m,
        transit_distance_m=transit_distance_m,
        cost=cost,
        connector_expansions=connector_expansions,
        motion_valid=True,
        ranking_cost=evaluate_mission_cost(
            tuple(route),
            request.vehicle,
            _ranking_current(request),
            coverage_distance_m,
            recovery_points=recovery.points,
        ),
        recovery_waypoints=recovery.points,
        coverage_cells=closure.cells,
        raw_coverage_cell_count=closure.raw_cell_count,
        cleanup_coverage_cell_count=closure.cleanup_cell_count,
        coverage_closure_rounds=len(closure.rounds) - 1,
        residual_area_m2=closure.residual.area,
    )


def _variant_transition_duration(
    request: HierarchicalPlanRequest,
    cache: _ConnectorCache,
    pose: Pose2D,
    variant: CellVariant,
) -> Optional[float]:
    total = 0.0
    current_pose = pose
    for segment_start, segment_end in _variant_segments(variant):
        heading = _heading(segment_start, segment_end)
        connector = _get_accepted_connector(
            request, cache, current_pose, Pose2D(segment_start, heading)
        )
        if connector is None:
            return None
        coverage_cost = evaluate_path_cost(
            (segment_start, segment_end),
            request.vehicle,
            _ranking_current(request),
            _distance(segment_start, segment_end),
        )
        connector_ranking_cost = evaluate_path_cost(
            connector.points,
            request.vehicle,
            _ranking_current(request),
            0.0,
        )
        total += connector_ranking_cost.duration_s + coverage_cost.duration_s
        current_pose = Pose2D(segment_end, heading)
    return total


def _get_accepted_connector(
    request: HierarchicalPlanRequest,
    cache: _ConnectorCache,
    start: Pose2D,
    goal: Pose2D,
) -> Optional[ConnectorResult]:
    result = cache.get(
        start,
        goal,
        request.vehicle,
        request.free_space,
        request.grid,
        request.current_mps,
        request.config.connector,
    )
    if result is None or not result.points:
        return None
    if result.points[0] != start.point or result.points[-1] != goal.point:
        return None
    numeric = (
        result.length_m,
        result.duration_s,
        result.propulsion_energy_wh,
        result.heading_change_rad,
    )
    if not all(math.isfinite(value) and value >= 0.0 for value in numeric):
        return None
    if (
        not isinstance(result.expansions, int)
        or isinstance(result.expansions, bool)
        or result.expansions < 0
    ):
        return None
    for first, second in zip(result.points, result.points[1:]):
        if not request.free_space.navigable.covers(
            LineString(((first.x, first.y), (second.x, second.y)))
        ):
            return None
    return result


def _recovery_connector(
    request: HierarchicalPlanRequest,
    cache: _ConnectorCache,
    pose: Pose2D,
) -> Optional[ConnectorResult]:
    if pose.point == request.vehicle.recovery:
        recovery_heading = pose.heading_rad
    else:
        recovery_heading = _heading(pose.point, request.vehicle.recovery)
    return _get_accepted_connector(
        request,
        cache,
        pose,
        Pose2D(request.vehicle.recovery, recovery_heading),
    )


def _coverage_ratio(
    assigned_area: BaseGeometry,
    cells: Tuple[SweepCell, ...],
    sonar_swath_m: float,
) -> float:
    return coverage_ratio(
        assigned_area,
        coverage_footprint(cells, sonar_swath_m),
    )


def _cells_footprint(
    cells: Sequence[SweepCell],
    footprint_width_m: float,
    *,
    cap_style: int = 1,
) -> BaseGeometry:
    footprints = [
        LineString(((segment.start.x, segment.start.y), (segment.end.x, segment.end.y))).buffer(
            footprint_width_m / 2.0,
            cap_style=cap_style,
            join_style=2,
        )
        for cell in cells
        for segment in cell.segments
    ]
    return unary_union(footprints)


def _fit_sweep_cells_to_motion_domain(
    cells: Sequence[SweepCell],
    motion_domain: BaseGeometry,
    sonar_swath_m: float,
    navigable: BaseGeometry,
) -> Tuple[SweepCell, ...]:
    """Compatibility wrapper for legacy private imports."""
    return fit_sweep_cells_to_motion_domain(
        cells,
        motion_domain,
        sonar_swath_m,
        navigable,
    )


def _fit_segment_to_motion_domain(
    segment: Segment2D,
    motion_domain: BaseGeometry,
    sonar_half_swath_m: float,
    target_geometry: Optional[BaseGeometry] = None,
) -> Optional[Segment2D]:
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
    corridor = corridor_source.buffer(
        sonar_half_swath_m, cap_style=1, join_style=1
    ).intersection(motion_domain)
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


def _fit_straight_passage_segment(
    target: Segment2D,
    motion_domain: BaseGeometry,
    navigable: BaseGeometry,
    sonar_half_swath_m: float,
    target_geometry: Optional[BaseGeometry] = None,
) -> Optional[Segment2D]:
    length_m = target.length_m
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
        after = tuple(
            point for point in side_points if point[0] >= length_m - 1e-9
        )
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
            if coverage_target.area > 0.0:
                coverage = coverage_target.intersection(footprint).area
            else:
                coverage = coverage_target.intersection(footprint).length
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


def _add_residual_cleanup_cells(
    assigned_area: BaseGeometry,
    cells: Tuple[SweepCell, ...],
    motion_domain: BaseGeometry,
    angle_deg: int,
    spacing_m: float,
    sonar_swath_m: float,
    required_ratio: float,
    navigable: BaseGeometry,
) -> Tuple[SweepCell, ...]:
    """Compatibility wrapper for legacy private residual-cleanup imports."""
    return _legacy_add_residual_cleanup_cells(
        assigned_area,
        cells,
        motion_domain,
        angle_deg,
        spacing_m,
        sonar_swath_m,
        required_ratio,
        navigable,
    )


def _legacy_add_residual_cleanup_cells(
    assigned_area: BaseGeometry,
    cells: Tuple[SweepCell, ...],
    motion_domain: BaseGeometry,
    angle_deg: int,
    spacing_m: float,
    sonar_swath_m: float,
    required_ratio: float,
    navigable: BaseGeometry,
) -> Tuple[SweepCell, ...]:
    result = list(cells)
    initial_residual = assigned_area.difference(
        _cells_footprint(result, sonar_swath_m)
    )
    maximum_cleanups = _residual_cleanup_bound(
        initial_residual,
        angle_deg,
        spacing_m,
        sonar_swath_m,
    )
    for cleanup_index in range(maximum_cleanups):
        footprint = _cells_footprint(result, sonar_swath_m)
        covered_area = assigned_area.intersection(footprint).area
        ratio = covered_area / assigned_area.area
        if ratio >= required_ratio:
            break
        residual = assigned_area.difference(footprint)
        options = []
        fragments = tuple(
            sorted(
                _polygon_components(residual),
                key=lambda item: (-item.area, item.bounds, item.wkb_hex),
            )
        )
        for fragment_index, fragment in enumerate(fragments):
            for segment_index, target in enumerate(
                _centered_fragment_segments(fragment, angle_deg, spacing_m)
            ):
                fitted = _fit_segment_to_motion_domain(
                    target,
                    motion_domain,
                    sonar_swath_m / 2.0,
                    fragment,
                )
                fallback = None
                if fitted is None or not _segment_footprint_covers(
                    fitted, fragment, sonar_swath_m / 2.0
                ):
                    fallback = _fit_straight_passage_segment(
                        target,
                        motion_domain,
                        navigable,
                        sonar_swath_m / 2.0,
                        fragment,
                    )
                candidates = tuple(
                    candidate
                    for candidate in (fitted, fallback)
                    if candidate is not None
                )
                if not candidates:
                    continue
                fitted = min(
                    candidates,
                    key=lambda candidate: _segment_coverage_rank(
                        candidate,
                        fragment,
                        sonar_swath_m / 2.0,
                    ),
                )
                fitted_footprint = LineString(
                    (
                        (fitted.start.x, fitted.start.y),
                        (fitted.end.x, fitted.end.y),
                    )
                ).buffer(sonar_swath_m / 2.0, cap_style=1, join_style=2)
                gain = residual.intersection(fitted_footprint).area
                if gain <= 0.0:
                    continue
                options.append(
                    (
                        -gain,
                        fragment_index,
                        segment_index,
                        fitted.start.x,
                        fitted.start.y,
                        fitted.end.x,
                        fitted.end.y,
                        fitted,
                    )
                )
        if not options:
            break
        selected = min(options)[-1]
        result.append(
            SweepCell(f"cleanup-{cleanup_index:04d}", (selected,))
        )
    return tuple(result)


def _residual_cleanup_bound(
    residual: BaseGeometry,
    angle_deg: int,
    spacing_m: float,
    sonar_swath_m: float,
) -> int:
    bound = 0
    for fragment in _polygon_components(residual):
        if fragment.area <= 0.0:
            continue
        origin = (float(fragment.centroid.x), float(fragment.centroid.y))
        rotated = affinity.rotate(fragment, -angle_deg, origin=origin)
        perpendicular_span_m = max(0.0, rotated.bounds[3] - rotated.bounds[1])
        swath_layers = max(1, math.ceil(perpendicular_span_m / sonar_swath_m))
        boundary_edges = sum(
            max(0, len(ring.coords) - 1)
            for ring in (fragment.exterior, *fragment.interiors)
        )
        # A sweep cross-section has no more positive-length parts than the
        # polygon has boundary edges, including event lines coincident with an
        # edge.  Multiplying that topology bound by the swath-layer demand is
        # finite and does not depend on one unrepresentative cross-section.
        bound += swath_layers * max(1, boundary_edges)
    return bound


def _segment_footprint_covers(
    segment: Segment2D,
    target_geometry: BaseGeometry,
    sonar_half_swath_m: float,
) -> bool:
    line = LineString(
        ((segment.start.x, segment.start.y), (segment.end.x, segment.end.y))
    )
    return bool(
        line.buffer(sonar_half_swath_m, cap_style=1, join_style=2)
        .buffer(1e-9)
        .covers(target_geometry)
    )


def _segment_coverage_rank(
    segment: Segment2D,
    target_geometry: BaseGeometry,
    sonar_half_swath_m: float,
) -> Tuple[float, float, float, float, float, float]:
    line = LineString(
        ((segment.start.x, segment.start.y), (segment.end.x, segment.end.y))
    )
    footprint = line.buffer(sonar_half_swath_m, cap_style=1, join_style=2)
    return (
        -target_geometry.intersection(footprint).area,
        line.length,
        segment.start.x,
        segment.start.y,
        segment.end.x,
        segment.end.y,
    )


def _decompose_normal_cells(
    assigned_area: BaseGeometry,
    angle_deg: int,
    spacing_m: float,
) -> Tuple[SweepCell, ...]:
    cells = [
        SweepCell(
            f"part-{component_index:04d}-{cell.cell_id}",
            cell.segments,
        )
        for component_index, component in enumerate(_polygon_components(assigned_area))
        for cell in decompose_sweep_cells(component, angle_deg, spacing_m)
    ]
    return tuple(sorted(cells, key=lambda cell: cell.cell_id))


def _decompose_assigned_cells(
    assigned_area: BaseGeometry,
    angle_deg: int,
    spacing_m: float,
    footprint_width_m: Optional[float] = None,
) -> Tuple[SweepCell, ...]:
    if footprint_width_m is None:
        footprint_width_m = spacing_m
    cells: List[SweepCell] = []
    for component_index, component in enumerate(_polygon_components(assigned_area)):
        component_cells = decompose_sweep_cells(component, angle_deg, spacing_m)
        named_component_cells = tuple(
            SweepCell(
                f"part-{component_index:04d}-{cell.cell_id}",
                cell.segments,
            )
            for cell in component_cells
        )
        cells.extend(named_component_cells)
        represented = _cells_footprint(
            named_component_cells, footprint_width_m, cap_style=2
        )
        residual = component if represented.is_empty else component.difference(represented)
        for fragment_index, fragment in enumerate(_polygon_components(residual)):
            if fragment.is_empty or fragment.area <= 0.0:
                continue
            for segment_index, segment in enumerate(
                _centered_fragment_segments(fragment, angle_deg, spacing_m)
            ):
                cells.append(
                    SweepCell(
                        (
                            f"part-{component_index:04d}-fragment-"
                            f"{fragment_index:04d}-{segment_index:04d}"
                        ),
                        (segment,),
                    )
                )
    return tuple(sorted(cells, key=lambda cell: cell.cell_id))


def _polygon_components(geometry: BaseGeometry) -> Tuple[BaseGeometry, ...]:
    if geometry.is_empty:
        return ()
    if geometry.geom_type == "Polygon":
        return (geometry,)
    parts = [
        part
        for item in getattr(geometry, "geoms", ())
        for part in _polygon_components(item)
    ]
    return tuple(sorted(parts, key=lambda item: (item.bounds, item.wkb_hex)))


def _centered_fragment_segments(
    component: BaseGeometry,
    angle_deg: int,
    spacing_m: float,
) -> Tuple[Segment2D, ...]:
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
        result.append(
            Segment2D(
                Point2D(float(first.x), float(first.y)),
                Point2D(float(last.x), float(last.y)),
            )
        )
    return tuple(result)


def _line_parts(geometry: BaseGeometry) -> Tuple[LineString, ...]:
    if geometry.is_empty:
        return ()
    if geometry.geom_type == "LineString":
        return (geometry,)
    return tuple(
        part
        for item in getattr(geometry, "geoms", ())
        for part in _line_parts(item)
    )


def _variant_segments(
    variant: CellVariant,
) -> Tuple[Tuple[Point2D, Point2D], ...]:
    if len(variant.points) < 2 or len(variant.points) % 2:
        raise SimulationError(
            "HIERARCHICAL_ROUTE_INFEASIBLE",
            "Sweep-cell variant does not contain complete coverage segments",
            {"cell_id": variant.cell_id},
        )
    return tuple(zip(variant.points[0::2], variant.points[1::2]))


def _append_exact(route: List[Point2D], subsequence: Sequence[Point2D]) -> None:
    points = tuple(subsequence)
    if not points or route[-1] != points[0]:
        raise SimulationError(
            "HIERARCHICAL_ROUTE_INFEASIBLE",
            "Route subsequences do not share an exact endpoint",
        )
    route.extend(point for point in points[1:] if point != route[-1])


def _append_coverage_segment(
    route: List[Point2D],
    start: Point2D,
    end: Point2D,
    free_space: FreeSpaceModel,
) -> None:
    if route[-1] != start:
        raise SimulationError(
            "HIERARCHICAL_ROUTE_INFEASIBLE",
            "Coverage traversal does not share an exact connector endpoint",
        )
    chord = LineString(((start.x, start.y), (end.x, end.y)))
    if not free_space.navigable.covers(chord):
        raise SimulationError(
            "HIERARCHICAL_ROUTE_INFEASIBLE",
            "Coverage traversal leaves navigable free space",
        )
    if end != route[-1]:
        route.append(end)


def _candidate_rank(candidate: HierarchicalRouteCandidate) -> Tuple[object, ...]:
    point_key = tuple((point.x, point.y) for point in candidate.points)
    ranking_cost = candidate.ranking_cost or candidate.cost
    return (
        ranking_cost.mission_duration_s,
        ranking_cost.mission_total_energy_wh,
        candidate.cost.heading_change_rad,
        candidate.transit_distance_m,
        candidate.sweep_angle_deg,
        candidate.cell_order,
        point_key,
    )


def _validate_request(request: HierarchicalPlanRequest) -> None:
    if not isinstance(request, HierarchicalPlanRequest):
        raise ValueError("request must be a HierarchicalPlanRequest")
    config = request.config
    if not isinstance(config, HierarchicalPlannerConfig):
        raise ValueError("config must be a HierarchicalPlannerConfig")
    if not isinstance(config.use_cell_order, bool):
        raise ValueError("use_cell_order must be a boolean")
    if not config.angles_deg:
        raise ValueError("angles_deg must not be empty")
    if any(
        not isinstance(angle, int) or isinstance(angle, bool)
        for angle in config.angles_deg
    ):
        raise ValueError("sweep angles must be integers")
    if len(set(config.angles_deg)) != len(config.angles_deg):
        raise ValueError("sweep angles must be unique")
    if any(angle < 0 or angle >= 180 for angle in config.angles_deg):
        raise ValueError("sweep angles must be in [0, 180)")
    _validate_ordering_inputs(
        request.start_pose,
        lambda _pose, _variant: 0.0,
        config.exact_cell_limit,
        config.beam_width,
    )
    if (
        not math.isfinite(config.assigned_coverage_ratio)
        or config.assigned_coverage_ratio < 0.995
        or config.assigned_coverage_ratio > 1.0
    ):
        raise ValueError("assigned_coverage_ratio must be finite and in [0.995, 1]")
    if not isinstance(request.assigned_area, BaseGeometry):
        raise ValueError("assigned_area must be a Shapely geometry")
    if not request.assigned_area.is_valid:
        raise ValueError("assigned_area must be valid")
    if not request.free_space.navigable.is_valid:
        raise ValueError("navigable geometry must be valid")
    values = (
        request.vehicle.start.x,
        request.vehicle.start.y,
        request.vehicle.recovery.x,
        request.vehicle.recovery.y,
        request.vehicle.speed_mps,
        request.vehicle.sonar_swath_m,
        request.vehicle.min_turn_radius_m,
        request.vehicle.initial_energy_wh,
        request.vehicle.distance_energy_wh_per_m,
        request.vehicle.turn_energy_wh_per_rad,
        request.vehicle.sonar_power_w,
        request.vehicle.transmit_power_w,
        request.vehicle.reserve_energy_wh,
        request.current_mps.x,
        request.current_mps.y,
        request.available_energy_wh,
        request.grid.origin_x,
        request.grid.origin_y,
        request.grid.resolution_m,
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Hierarchical planner inputs must be finite")
    if (
        request.vehicle.speed_mps <= 0.0
        or request.vehicle.sonar_swath_m <= 0.0
        or request.vehicle.min_turn_radius_m <= 0.0
        or request.grid.resolution_m <= 0.0
    ):
        raise ValueError("Vehicle and grid distances must be positive")
    if request.available_energy_wh < 0.0:
        raise ValueError("available_energy_wh must be nonnegative")
    if request.lane_spacing_m is not None and (
        not math.isfinite(request.lane_spacing_m) or request.lane_spacing_m <= 0.0
    ):
        raise ValueError("lane_spacing_m must be finite and positive when provided")
    if request.free_space.navigable.is_empty:
        raise ValueError("navigable geometry must not be empty")
    if request.ranking_current_mps is not None and not all(
        math.isfinite(value)
        for value in (
            request.ranking_current_mps.x,
            request.ranking_current_mps.y,
        )
    ):
        raise ValueError("ranking current must be finite when provided")
    _validate_connector_config(config.connector)


def _ranking_current(request: HierarchicalPlanRequest) -> Point2D:
    return (
        request.current_mps
        if request.ranking_current_mps is None
        else request.ranking_current_mps
    )


def _validate_connector_config(config: HybridConnectorConfig) -> None:
    values = (
        config.spatial_step_m,
        config.primitive_length_m,
        config.sample_step_m,
        config.goal_tolerance_m,
        config.dubins_trigger_m,
        config.timeout_s,
        config.steering_change_penalty,
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Hybrid connector config must be finite")
    if (
        config.spatial_step_m <= 0.0
        or config.primitive_length_m <= 0.0
        or config.sample_step_m <= 0.0
        or config.goal_tolerance_m < 0.0
        or config.dubins_trigger_m < 0.0
        or config.timeout_s <= 0.0
        or config.steering_change_penalty < 0.0
    ):
        raise ValueError("Hybrid connector config bounds are invalid")
    if (
        not isinstance(config.heading_bins, int)
        or isinstance(config.heading_bins, bool)
        or config.heading_bins < 3
        or not isinstance(config.max_expansions, int)
        or isinstance(config.max_expansions, bool)
        or config.max_expansions <= 0
    ):
        raise ValueError("Hybrid connector integer bounds are invalid")
    if (config.deadline_monotonic_s is None) != (
        config.deadline_error_code is None
    ):
        raise ValueError("Hybrid connector deadline fields must be set together")
    if config.deadline_monotonic_s is not None and (
        not math.isfinite(config.deadline_monotonic_s)
        or config.deadline_error_code
        not in {
            "INITIAL_PLAN_DEADLINE_EXHAUSTED",
            "LOCAL_REPLAN_DEADLINE_EXHAUSTED",
        }
    ):
        raise ValueError("Hybrid connector deadline configuration is invalid")


def _check_request_deadline(request: HierarchicalPlanRequest) -> None:
    connector = request.config.connector
    if connector.deadline_monotonic_s is None:
        return
    observed = time.monotonic()
    if observed < connector.deadline_monotonic_s:
        return
    raise SimulationError(
        connector.deadline_error_code,
        "Whole planning deadline exhausted",
        {
            "deadline_monotonic_s": connector.deadline_monotonic_s,
            "observed_monotonic_s": observed,
        },
    )


def _is_connector_resource_exhaustion(error: SimulationError) -> bool:
    return error.code in {
        "HYBRID_TIMEOUT",
        "INITIAL_PLAN_DEADLINE_EXHAUSTED",
        "LOCAL_REPLAN_DEADLINE_EXHAUSTED",
    }


def order_cell_variants(
    cells: Sequence[SweepCell],
    start_pose: Pose2D,
    connector_cost: Callable[[Pose2D, CellVariant], Optional[float]],
    exact_cell_limit: int,
    beam_width: int,
    terminal_cost: Optional[Callable[[Pose2D], Optional[float]]] = None,
) -> Tuple[CellVariant, ...]:
    """Choose one orientation of every cell with deterministic exact ordering."""
    ordered_cells = _validated_cells(cells)
    _validate_ordering_inputs(
        start_pose,
        connector_cost,
        exact_cell_limit,
        beam_width,
        terminal_cost,
    )
    if not ordered_cells:
        return ()
    terminal = (
        (lambda _pose: 0.0)
        if terminal_cost is None
        else terminal_cost
    )
    if len(ordered_cells) > exact_cell_limit:
        return _order_beam(
            ordered_cells,
            start_pose,
            connector_cost,
            terminal,
            beam_width,
        )
    return _order_exact(ordered_cells, start_pose, connector_cost, terminal)


def _canonical_cell_variants(
    cells: Sequence[SweepCell],
    start_pose: Pose2D,
    connector_cost: Callable[[Pose2D, CellVariant], Optional[float]],
    terminal_cost: Callable[[Pose2D], Optional[float]],
) -> Tuple[CellVariant, ...]:
    """Keep canonical sweep-cell order while choosing only feasible orientations."""
    ordered_cells = _validated_cells(cells)
    if not ordered_cells:
        return ()
    states = []
    for variant in build_cell_variants(ordered_cells[0]):
        cost = _transition_cost(connector_cost, start_pose, variant)
        if cost is not None:
            states.append((cost, (variant,)))
    for cell in ordered_cells[1:]:
        next_states = []
        for prior_cost, sequence in states:
            pose = Pose2D(sequence[-1].points[-1], sequence[-1].end_heading_rad)
            for variant in build_cell_variants(cell):
                cost = _transition_cost(connector_cost, pose, variant)
                if cost is not None:
                    next_states.append((prior_cost + cost, sequence + (variant,)))
        states = _canonical_orientation_states(next_states)
    complete = []
    for cost, sequence in states:
        pose = Pose2D(sequence[-1].points[-1], sequence[-1].end_heading_rad)
        terminal = _terminal_cost(terminal_cost, pose)
        if terminal is not None:
            complete.append((cost + terminal, _variant_order_key(sequence), sequence))
    if not complete:
        raise SimulationError(
            "HIERARCHICAL_ORDER_INFEASIBLE",
            "Canonical sweep-cell order is infeasible",
            {"cell_count": len(ordered_cells)},
        )
    return min(complete)[2]


def _canonical_orientation_states(states):
    best = {}
    for cost, sequence in states:
        orientation = sequence[-1].orientation
        rank = (cost, _variant_order_key(sequence))
        existing = best.get(orientation)
        if existing is None or rank < existing[0]:
            best[orientation] = (rank, (cost, sequence))
    return tuple(best[key][1] for key in sorted(best))


def _variant_order_key(sequence):
    return tuple((item.cell_id, item.orientation) for item in sequence)


def _order_exact(
    cells: Tuple[SweepCell, ...],
    start_pose: Pose2D,
    connector_cost: Callable[[Pose2D, CellVariant], Optional[float]],
    terminal_cost: Callable[[Pose2D], Optional[float]],
) -> Tuple[CellVariant, ...]:
    variants = tuple(build_cell_variants(cell) for cell in cells)
    states: Dict[_StateKey, _ExactState] = {}
    for cell_index, pair in enumerate(variants):
        for variant in pair:
            cost = _transition_cost(connector_cost, start_pose, variant)
            if cost is None:
                continue
            key = (1 << cell_index, cell_index, variant.orientation)
            states[key] = _ExactState(
                cost,
                ((variant.cell_id, variant.orientation),),
                None,
            )

    for visited_count in range(1, len(cells)):
        current_states = tuple(
            (key, state)
            for key, state in states.items()
            if bin(key[0]).count("1") == visited_count
        )
        for state_key, state in current_states:
            mask, last_cell, last_orientation = state_key
            last_variant = variants[last_cell][last_orientation]
            pose = Pose2D(last_variant.points[-1], last_variant.end_heading_rad)
            for cell_index, pair in enumerate(variants):
                if mask & (1 << cell_index):
                    continue
                for variant in pair:
                    transition = _transition_cost(connector_cost, pose, variant)
                    if transition is None:
                        continue
                    next_key = (
                        mask | (1 << cell_index),
                        cell_index,
                        variant.orientation,
                    )
                    next_state = _ExactState(
                        state.cost + transition,
                        state.order_key + ((variant.cell_id, variant.orientation),),
                        state_key,
                    )
                    existing = states.get(next_key)
                    if existing is None or _state_rank(next_state) < _state_rank(existing):
                        states[next_key] = next_state

    full_mask = (1 << len(cells)) - 1
    complete = []
    for key, state in states.items():
        if key[0] != full_mask:
            continue
        _, cell_index, orientation = key
        variant = variants[cell_index][orientation]
        terminal = _terminal_cost(
            terminal_cost,
            Pose2D(variant.points[-1], variant.end_heading_rad),
        )
        if terminal is None:
            continue
        complete.append((state.cost + terminal, state.order_key, key))
    if not complete:
        raise SimulationError(
            "HIERARCHICAL_ORDER_INFEASIBLE",
            "No complete sweep-cell order is feasible",
            {"cell_count": len(cells)},
        )
    _, _, final_key = min(complete)
    reversed_variants = []
    current_key: Optional[_StateKey] = final_key
    while current_key is not None:
        _, cell_index, orientation = current_key
        reversed_variants.append(variants[cell_index][orientation])
        current_key = states[current_key].predecessor
    return tuple(reversed(reversed_variants))


def _order_beam(
    cells: Tuple[SweepCell, ...],
    start_pose: Pose2D,
    connector_cost: Callable[[Pose2D, CellVariant], Optional[float]],
    terminal_cost: Callable[[Pose2D], Optional[float]],
    beam_width: int,
) -> Tuple[CellVariant, ...]:
    variants = tuple(build_cell_variants(cell) for cell in cells)
    seeded = []
    for cell_index, pair in enumerate(variants):
        for variant in pair:
            transition = _transition_cost(connector_cost, start_pose, variant)
            if transition is None:
                continue
            seeded.append(
                _BeamState(
                    1 << cell_index,
                    transition,
                    (variant,),
                )
            )
    if not seeded:
        raise SimulationError(
            "HIERARCHICAL_ORDER_INFEASIBLE",
            "No complete sweep-cell order is feasible",
            {"cell_count": len(cells)},
        )
    blocked_transitions = set()
    blocked_terminals = set()
    full_mask = (1 << len(cells)) - 1
    for attempt in range(beam_width + 1):
        frontier = _prune_beam_states(seeded, beam_width)
        for _ in range(1, len(cells)):
            by_endpoint: Dict[Tuple[str, int, int, int, int], _BeamState] = {}
            for state in frontier:
                last = state.variants[-1]
                pose = Pose2D(last.points[-1], last.end_heading_rad)
                for cell_index, pair in enumerate(variants):
                    if state.mask & (1 << cell_index):
                        continue
                    for variant in pair:
                        terminal_signature = (
                            variant.cell_id,
                            variant.orientation,
                        )
                        if (
                            state.mask | (1 << cell_index) == full_mask
                            and terminal_signature in blocked_terminals
                        ):
                            continue
                        signature = (pose, variant.cell_id, variant.orientation)
                        if signature in blocked_transitions:
                            continue
                        transition = _distance(pose.point, variant.points[0])
                        next_state = _BeamState(
                            state.mask | (1 << cell_index),
                            state.cost + transition,
                            state.variants + (variant,),
                        )
                        endpoint = (
                            next_state.variants[0].cell_id,
                            next_state.variants[0].orientation,
                            next_state.mask,
                            cell_index,
                            variant.orientation,
                        )
                        existing = by_endpoint.get(endpoint)
                        if (
                            existing is None
                            or _beam_rank(next_state) < _beam_rank(existing)
                        ):
                            by_endpoint[endpoint] = next_state
            if not by_endpoint:
                break
            frontier = _prune_beam_states(
                tuple(by_endpoint.values()), beam_width
            )
        else:
            finalist = min(frontier, key=_beam_rank)
            pose = start_pose
            failed_signature = None
            for variant in finalist.variants:
                signature = (pose, variant.cell_id, variant.orientation)
                if _transition_cost(connector_cost, pose, variant) is None:
                    failed_signature = signature
                    break
                pose = Pose2D(variant.points[-1], variant.end_heading_rad)
            if failed_signature is None:
                terminal = _terminal_cost(terminal_cost, pose)
                if terminal is not None:
                    return finalist.variants
                failed_terminal = (
                    finalist.variants[-1].cell_id,
                    finalist.variants[-1].orientation,
                )
                if (
                    attempt < beam_width
                    and failed_terminal not in blocked_terminals
                ):
                    blocked_terminals.add(failed_terminal)
                    continue
                break
            if (
                attempt < beam_width
                and failed_signature not in blocked_transitions
            ):
                blocked_transitions.add(failed_signature)
                continue
        break
    raise SimulationError(
        "HIERARCHICAL_ORDER_INFEASIBLE",
        "No complete sweep-cell order is feasible",
        {"cell_count": len(cells)},
    )


def _prune_beam_states(
    states: Sequence[_BeamState],
    beam_width: int,
) -> Tuple[_BeamState, ...]:
    ranked = tuple(sorted(states, key=_beam_rank))
    best_by_root = {}
    for state in ranked:
        first = state.variants[0]
        root = (first.cell_id, first.orientation)
        best_by_root.setdefault(root, state)
    root_limit = (
        1
        if beam_width == 1
        else min(len(best_by_root), beam_width // 2)
    )
    selected = list(sorted(best_by_root.values(), key=_beam_rank)[:root_limit])
    selected_roots = {
        (state.variants[0].cell_id, state.variants[0].orientation)
        for state in selected
    }
    selected_ids = {id(state) for state in selected}
    for state in ranked:
        if len(selected) >= beam_width:
            break
        first = state.variants[0]
        if (first.cell_id, first.orientation) not in selected_roots:
            continue
        if id(state) in selected_ids:
            continue
        selected.append(state)
        selected_ids.add(id(state))
    return tuple(sorted(selected, key=_beam_rank))


def _validated_cells(cells: Sequence[SweepCell]) -> Tuple[SweepCell, ...]:
    try:
        result = tuple(cells)
    except TypeError as error:
        raise ValueError("cells must be a finite sequence") from error
    identifiers = [cell.cell_id for cell in result]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Sweep cell ids must be unique")
    for cell in result:
        if not isinstance(cell.cell_id, str) or not cell.cell_id:
            raise ValueError("Sweep cell ids must be non-empty strings")
        try:
            variants = build_cell_variants(cell)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Sweep cell {cell.cell_id!r} has no usable variant") from error
        values = tuple(
            value
            for variant in variants
            for point in variant.points
            for value in (point.x, point.y)
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Sweep cell {cell.cell_id!r} has non-finite geometry")
        if not all(
            math.isfinite(variant.coverage_distance_m)
            and variant.coverage_distance_m > 0.0
            for variant in variants
        ):
            raise ValueError(f"Sweep cell {cell.cell_id!r} has no usable variant")
    return tuple(sorted(result, key=lambda cell: cell.cell_id))


def _validate_ordering_inputs(
    start_pose: Pose2D,
    connector_cost: Callable[[Pose2D, CellVariant], Optional[float]],
    exact_cell_limit: int,
    beam_width: int,
    terminal_cost: Optional[Callable[[Pose2D], Optional[float]]] = None,
) -> None:
    if not all(
        math.isfinite(value)
        for value in (start_pose.point.x, start_pose.point.y, start_pose.heading_rad)
    ):
        raise ValueError("start_pose must be finite")
    if not callable(connector_cost):
        raise ValueError("connector_cost must be callable")
    if terminal_cost is not None and not callable(terminal_cost):
        raise ValueError("terminal_cost must be callable when provided")
    if (
        not isinstance(exact_cell_limit, int)
        or isinstance(exact_cell_limit, bool)
        or exact_cell_limit <= 0
    ):
        raise ValueError("exact_cell_limit must be a positive integer")
    if not isinstance(beam_width, int) or isinstance(beam_width, bool) or beam_width <= 0:
        raise ValueError("beam_width must be a positive integer")


def _transition_cost(
    connector_cost: Callable[[Pose2D, CellVariant], Optional[float]],
    pose: Pose2D,
    variant: CellVariant,
) -> Optional[float]:
    try:
        value = connector_cost(pose, variant)
    except SimulationError as error:
        if _is_connector_resource_exhaustion(error):
            raise
        return None
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError("connector_cost must return a number or None")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError("connector_cost must return a finite nonnegative cost")
    return result


def _terminal_cost(
    terminal_cost: Callable[[Pose2D], Optional[float]],
    pose: Pose2D,
) -> Optional[float]:
    try:
        value = terminal_cost(pose)
    except SimulationError as error:
        if _is_connector_resource_exhaustion(error):
            raise
        return None
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError("terminal_cost must return a number or None")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError("terminal_cost must return a finite nonnegative cost")
    return result


def _state_rank(state: _ExactState) -> Tuple[float, Tuple[Tuple[str, int], ...]]:
    return state.cost, state.order_key


def _beam_rank(
    state: _BeamState,
) -> Tuple[float, str, int, Tuple[Tuple[str, int], ...]]:
    # Zero is an admissible deterministic lower bound for nonnegative callbacks.
    last = state.variants[-1]
    order_key = tuple((item.cell_id, item.orientation) for item in state.variants)
    return state.cost + 0.0, last.cell_id, last.orientation, order_key


def _milliround(value: float) -> int:
    return int(round(value * 1000.0))


def _grid_fingerprint(grid: GridGeometry) -> Tuple[object, ...]:
    return (
        float(grid.origin_x).hex(),
        float(grid.origin_y).hex(),
        float(grid.resolution_m).hex(),
        _array_fingerprint(grid.free_mask),
        _array_fingerprint(grid.navigable_mask),
        _array_fingerprint(grid.centers),
        hashlib.sha256(grid.navigable_geometry.wkb).digest(),
    )


def _array_fingerprint(array: object) -> Tuple[object, ...]:
    return (
        tuple(array.shape),
        array.dtype.str,
        hashlib.sha256(array.tobytes(order="C")).digest(),
    )


def _heading(first: Point2D, second: Point2D) -> float:
    return math.atan2(second.y - first.y, second.x - first.x)


def _distance(first: Point2D, second: Point2D) -> float:
    return math.hypot(second.x - first.x, second.y - first.y)
