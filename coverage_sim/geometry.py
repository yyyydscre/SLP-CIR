"""Irregular free-space geometry, rasterization, and safe grid routing."""

import heapq
import math
from dataclasses import dataclass
from typing import Iterator, List, Sequence, Tuple

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.validation import explain_validity

from .errors import SimulationError
from .models import Point2D, Scenario


CellIndex = Tuple[int, int]


@dataclass(frozen=True)
class FreeSpaceModel:
    boundary: Polygon
    obstacles: Tuple[Polygon, ...]
    coverage_area: BaseGeometry
    navigable: BaseGeometry


@dataclass(frozen=True)
class GridGeometry:
    origin_x: float
    origin_y: float
    resolution_m: float
    free_mask: np.ndarray
    navigable_mask: np.ndarray
    centers: np.ndarray
    navigable_geometry: BaseGeometry

    @property
    def height(self) -> int:
        return int(self.free_mask.shape[0])

    @property
    def width(self) -> int:
        return int(self.free_mask.shape[1])

    def cell_center(self, row: int, col: int) -> Point2D:
        if not 0 <= row < self.height or not 0 <= col < self.width:
            raise IndexError("Grid cell is outside the raster")
        return Point2D(float(self.centers[row, col, 0]), float(self.centers[row, col, 1]))

    def cell_at(self, point: Point2D) -> CellIndex:
        col = int(math.floor((point.x - self.origin_x) / self.resolution_m))
        row = int(math.floor((point.y - self.origin_y) / self.resolution_m))
        if not 0 <= row < self.height or not 0 <= col < self.width:
            raise SimulationError(
                "STATE_BOUNDARY_VIOLATION",
                "Point is outside the grid",
                {"x": point.x, "y": point.y},
            )
        return row, col

    def free_indices(self) -> Iterator[CellIndex]:
        for row, col in np.argwhere(self.free_mask):
            yield int(row), int(col)

    def neighbors4(self, row: int, col: int) -> Iterator[CellIndex]:
        for d_row, d_col in ((-1, 0), (0, -1), (0, 1), (1, 0)):
            next_row = row + d_row
            next_col = col + d_col
            if (
                0 <= next_row < self.height
                and 0 <= next_col < self.width
                and self.free_mask[next_row, next_col]
            ):
                yield next_row, next_col


def build_free_space(scenario: Scenario) -> FreeSpaceModel:
    environment = scenario.environment
    boundary = Polygon([(point.x, point.y) for point in environment.boundary])
    if not boundary.is_valid or boundary.is_empty or boundary.area <= 0:
        raise SimulationError(
            "GEOMETRY_INVALID",
            "Task boundary is invalid",
            {"cause": explain_validity(boundary)},
        )

    obstacles: List[Polygon] = []
    for index, points in enumerate(environment.obstacles):
        obstacle = Polygon([(point.x, point.y) for point in points])
        if not obstacle.is_valid or obstacle.is_empty or obstacle.area <= 0:
            raise SimulationError(
                "GEOMETRY_INVALID",
                "Obstacle is invalid",
                {"index": index, "cause": explain_validity(obstacle)},
            )
        if not boundary.covers(obstacle):
            raise SimulationError(
                "GEOMETRY_INVALID",
                "Obstacle is outside the task boundary",
                {"index": index},
            )
        obstacles.append(obstacle)

    obstacle_union = unary_union(obstacles) if obstacles else Polygon()
    coverage_area = boundary.difference(obstacle_union)
    if coverage_area.is_empty or coverage_area.geom_type != "Polygon":
        raise SimulationError(
            "GEOMETRY_INVALID",
            "Free space must be one connected polygon",
            {"geometry_type": coverage_area.geom_type},
        )

    navigable = coverage_area.buffer(
        -environment.safety_clearance_m,
        join_style="mitre",
    )
    if navigable.is_empty or navigable.geom_type not in {"Polygon", "MultiPolygon"}:
        raise SimulationError(
            "GEOMETRY_INVALID",
            "Safety clearance removes all navigable space",
        )

    for vehicle in scenario.vehicle_catalog:
        for label, location in (("start", vehicle.start), ("recovery", vehicle.recovery)):
            if not navigable.covers(Point(location.x, location.y)):
                raise SimulationError(
                    "START_OUTSIDE_FREE_SPACE",
                    f"Vehicle {label} is outside navigable free space",
                    {"vehicle_id": vehicle.id, "location": label},
                )

    shapely.prepare(navigable)
    return FreeSpaceModel(
        boundary=boundary,
        obstacles=tuple(obstacles),
        coverage_area=coverage_area,
        navigable=navigable,
    )


def rasterize_free_space(model: FreeSpaceModel, resolution_m: float) -> GridGeometry:
    if not math.isfinite(resolution_m) or resolution_m <= 0:
        raise SimulationError("SCENARIO_INVALID", "Grid resolution must be positive")
    min_x, min_y, max_x, max_y = model.boundary.bounds
    width = int(math.ceil((max_x - min_x) / resolution_m))
    height = int(math.ceil((max_y - min_y) / resolution_m))
    centers = np.empty((height, width, 2), dtype=np.float64)
    free_mask = np.zeros((height, width), dtype=np.bool_)
    navigable_mask = np.zeros((height, width), dtype=np.bool_)

    for row in range(height):
        y = min_y + (row + 0.5) * resolution_m
        for col in range(width):
            x = min_x + (col + 0.5) * resolution_m
            centers[row, col] = (x, y)
            point = Point(x, y)
            free_mask[row, col] = model.coverage_area.covers(point)
            navigable_mask[row, col] = model.navigable.covers(point)

    if not free_mask.any() or not navigable_mask.any():
        raise SimulationError("GEOMETRY_INVALID", "Rasterized free space is empty")
    return GridGeometry(
        origin_x=float(min_x),
        origin_y=float(min_y),
        resolution_m=float(resolution_m),
        free_mask=free_mask,
        navigable_mask=navigable_mask,
        centers=centers,
        navigable_geometry=model.navigable,
    )


def astar_grid(
    grid: GridGeometry,
    start: CellIndex,
    goal: CellIndex,
    *,
    deadline_check=None,
) -> Tuple[Point2D, ...]:
    if deadline_check is not None and not callable(deadline_check):
        raise ValueError("deadline_check must be callable")
    _require_navigable_cell(grid, start)
    _require_navigable_cell(grid, goal)
    frontier: List[Tuple[float, float, int, int]] = []
    heapq.heappush(frontier, (_heuristic(start, goal), 0.0, start[0], start[1]))
    came_from = {start: None}
    costs = {start: 0.0}

    while frontier:
        if deadline_check is not None:
            deadline_check()
        _, current_cost, row, col = heapq.heappop(frontier)
        current = (row, col)
        if current == goal:
            return _reconstruct_grid_path(grid, came_from, goal)
        if current_cost > costs[current] + 1e-12:
            continue
        for neighbor, edge_cost in _navigation_neighbors(grid, current):
            if deadline_check is not None:
                deadline_check()
            next_cost = current_cost + edge_cost
            if next_cost + 1e-12 >= costs.get(neighbor, math.inf):
                continue
            costs[neighbor] = next_cost
            came_from[neighbor] = current
            priority = next_cost + _heuristic(neighbor, goal)
            heapq.heappush(frontier, (priority, next_cost, neighbor[0], neighbor[1]))

    raise SimulationError(
        "INITIAL_ROUTE_INFEASIBLE",
        "No navigable grid path connects the requested cells",
        {"start": start, "goal": goal},
    )


def validate_polyline(
    points: Sequence[Point2D],
    navigable: BaseGeometry,
    deadline_check=None,
) -> bool:
    if deadline_check is None:
        if not points:
            return False
        if len(points) == 1:
            return bool(navigable.covers(Point(points[0].x, points[0].y)))
        return bool(
            navigable.covers(
                LineString([(point.x, point.y) for point in points])
            )
        )
    if not callable(deadline_check):
        raise ValueError("deadline_check must be callable")
    if not points:
        return False
    coordinates = []
    for point in points:
        deadline_check()
        coordinates.append((point.x, point.y))
        deadline_check()
    deadline_check()
    geometry = Point(coordinates[0]) if len(coordinates) == 1 else LineString(coordinates)
    # The polyline is the union of all closed chords and their endpoints.
    # This certifies the same geometry as separate point/chord predicates.
    covered = bool(navigable.covers(geometry))
    deadline_check()
    return covered


def _navigation_neighbors(
    grid: GridGeometry,
    cell: CellIndex,
) -> Iterator[Tuple[CellIndex, float]]:
    row, col = cell
    for d_row, d_col in (
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    ):
        next_row = row + d_row
        next_col = col + d_col
        if not (
            0 <= next_row < grid.height
            and 0 <= next_col < grid.width
            and grid.navigable_mask[next_row, next_col]
        ):
            continue
        if d_row and d_col:
            if not (
                grid.navigable_mask[row + d_row, col]
                and grid.navigable_mask[row, col + d_col]
            ):
                continue
        start_point = grid.cell_center(row, col)
        end_point = grid.cell_center(next_row, next_col)
        if not grid.navigable_geometry.covers(
            LineString([(start_point.x, start_point.y), (end_point.x, end_point.y)])
        ):
            continue
        yield (next_row, next_col), math.hypot(d_row, d_col) * grid.resolution_m


def _require_navigable_cell(grid: GridGeometry, cell: CellIndex) -> None:
    row, col = cell
    if not (
        0 <= row < grid.height
        and 0 <= col < grid.width
        and grid.navigable_mask[row, col]
    ):
        raise SimulationError(
            "INITIAL_ROUTE_INFEASIBLE",
            "A* endpoint is not navigable",
            {"cell": cell},
        )


def _heuristic(first: CellIndex, second: CellIndex) -> float:
    return math.hypot(first[0] - second[0], first[1] - second[1])


def _reconstruct_grid_path(
    grid: GridGeometry,
    came_from: dict,
    goal: CellIndex,
) -> Tuple[Point2D, ...]:
    cells = []
    current = goal
    while current is not None:
        cells.append(current)
        current = came_from[current]
    cells.reverse()
    return tuple(grid.cell_center(row, col) for row, col in cells)
