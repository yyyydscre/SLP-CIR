"""One-shot terminal coverage planning for sparse residual grid cells.

The terminal planner deliberately works in observation space.  Residual free
cells may be outside the vehicle-center navigation inset, so they are mapped to
safe navigation cells whose sonar footprint certifies the original cells.
"""

import math
from dataclasses import dataclass
from typing import Mapping, Sequence, Tuple

from shapely.geometry import LineString

from .errors import SimulationError
from .geometry import CellIndex, FreeSpaceModel, GridGeometry, validate_polyline
from .initial_planner import _safe_connector
from .models import Point2D, VehicleEvaluation, VehicleSpec
from .planning_cost import evaluate_path_cost


@dataclass(frozen=True)
class ObservationTarget:
    navigation_cell: CellIndex
    point: Point2D
    covered_cells: Tuple[CellIndex, ...]


@dataclass(frozen=True)
class TerminalClosureAssignment:
    vehicle_id: str
    residual_cells: Tuple[CellIndex, ...]
    observation_points: Tuple[Point2D, ...]
    waypoints: Tuple[Point2D, ...]
    estimated_distance_m: float
    estimated_duration_s: float
    estimated_energy_wh: float


@dataclass(frozen=True)
class TerminalClosurePlan:
    assignments: Tuple[TerminalClosureAssignment, ...]
    unresolved_cells: Tuple[CellIndex, ...]
    observation_target_count: int


@dataclass
class TerminalDispatchGate:
    """Permit one dispatch, then reopen only for an event or true stagnation."""

    dispatched: bool = False
    last_covered_count: int = -1
    last_progress_frame: int = -1
    deadline_frame: int = -1
    assignee_statuses: Tuple[Tuple[str, str], ...] = ()

    @staticmethod
    def _normalized_statuses(assignee_statuses):
        def status_class(status):
            if status in {"FAULTED", "RETURNING"}:
                return "UNAVAILABLE"
            if status == "COMPLETED":
                return "DONE"
            return "WORKING"

        return tuple(
            sorted(
                (str(vehicle_id), status_class(str(status)))
                for vehicle_id, status in assignee_statuses
            )
        )

    def trigger_reason(
        self,
        *,
        frame_index: int,
        covered_count: int,
        assignee_statuses: Sequence[Tuple[str, str]],
        stagnation_frames: int,
    ):
        statuses = self._normalized_statuses(assignee_statuses)
        if not self.dispatched:
            return "INITIAL"
        if statuses != self.assignee_statuses:
            if any(status == "UNAVAILABLE" for _, status in statuses):
                return "ASSIGNEE_STATE_CHANGED"
            if statuses and all(status == "DONE" for _, status in statuses):
                return "ROUTE_COMPLETED_WITH_RESIDUAL"
            self.assignee_statuses = statuses
            return None
        if int(covered_count) > self.last_covered_count:
            self.last_covered_count = int(covered_count)
            self.last_progress_frame = int(frame_index)
            return None
        if (
            self.deadline_frame >= 0
            and int(frame_index) >= self.deadline_frame
            and int(frame_index) - self.last_progress_frame >= int(stagnation_frames)
        ):
            return "STAGNATED"
        return None

    def note_dispatched(
        self,
        *,
        frame_index: int,
        covered_count: int,
        assignee_statuses: Sequence[Tuple[str, str]],
        deadline_frame: int,
    ) -> None:
        self.dispatched = True
        self.last_covered_count = int(covered_count)
        self.last_progress_frame = int(frame_index)
        self.deadline_frame = int(deadline_frame)
        self.assignee_statuses = self._normalized_statuses(assignee_statuses)


def point_distance_m(first: Point2D, second: Point2D) -> float:
    return math.hypot(second.x - first.x, second.y - first.y)


def coverage_certification_radius_m(
    vehicle: VehicleSpec,
    localization_sigma_m: float,
) -> float:
    return max(1e-6, vehicle.sonar_swath_m / 2.0 - 3.0 * localization_sigma_m)


def build_reachable_observation_targets(
    residual_cells: Sequence[CellIndex],
    grid: GridGeometry,
    coverage_radius_m: float,
) -> Tuple[ObservationTarget, ...]:
    """Greedily cover residual cell centers with safe navigation-cell centers."""
    radius = float(coverage_radius_m)
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError("coverage_radius_m must be finite and positive")
    residual = tuple(sorted(set(tuple(cell) for cell in residual_cells)))
    if not residual:
        return ()
    for row, col in residual:
        if not (
            0 <= row < grid.height
            and 0 <= col < grid.width
            and bool(grid.free_mask[row, col])
        ):
            raise ValueError(f"residual cell {(row, col)} is not free")

    search_cells = int(math.ceil(radius / grid.resolution_m)) + 1
    candidate_coverage = {}
    for cell in residual:
        center = grid.cell_center(*cell)
        row, col = cell
        found = False
        for nav_row in range(max(0, row - search_cells), min(grid.height, row + search_cells + 1)):
            for nav_col in range(max(0, col - search_cells), min(grid.width, col + search_cells + 1)):
                nav_cell = (nav_row, nav_col)
                if not bool(grid.navigable_mask[nav_cell]):
                    continue
                target = grid.cell_center(*nav_cell)
                if point_distance_m(center, target) <= radius + 1e-9:
                    candidate_coverage.setdefault(nav_cell, set()).add(cell)
                    found = True
        if not found:
            raise SimulationError(
                "TERMINAL_CLOSURE_INFEASIBLE",
                "Residual cell has no sonar-reachable navigable observation point",
                {"cell": cell, "coverage_radius_m": radius},
            )

    # A candidate can cover residuals discovered from other search windows too.
    residual_centers = {cell: grid.cell_center(*cell) for cell in residual}
    for nav_cell in tuple(candidate_coverage):
        target = grid.cell_center(*nav_cell)
        candidate_coverage[nav_cell] = {
            cell
            for cell, center in residual_centers.items()
            if point_distance_m(target, center) <= radius + 1e-9
        }

    uncovered = set(residual)
    selected = []
    while uncovered:
        choices = []
        for nav_cell, covered in candidate_coverage.items():
            newly_covered = covered & uncovered
            if not newly_covered:
                continue
            target = grid.cell_center(*nav_cell)
            distance_sum = sum(
                point_distance_m(target, residual_centers[cell])
                for cell in newly_covered
            )
            choices.append(
                (-len(newly_covered), distance_sum, nav_cell, tuple(sorted(newly_covered)))
            )
        if not choices:
            break
        _, _, nav_cell, newly_covered = min(choices)
        selected.append(
            ObservationTarget(
                navigation_cell=nav_cell,
                point=grid.cell_center(*nav_cell),
                covered_cells=newly_covered,
            )
        )
        uncovered.difference_update(newly_covered)
    if uncovered:
        raise SimulationError(
            "TERMINAL_CLOSURE_INFEASIBLE",
            "Observation target selection did not certify every residual cell",
            {"unresolved_cells": tuple(sorted(uncovered))},
        )
    return tuple(selected)


def certified_residual_cells(
    targets: Sequence[ObservationTarget],
    grid: GridGeometry,
    coverage_radius_m: float,
) -> Tuple[CellIndex, ...]:
    radius = float(coverage_radius_m)
    certified = set()
    for target in targets:
        if not bool(grid.navigable_mask[target.navigation_cell]):
            continue
        for cell in target.covered_cells:
            if point_distance_m(target.point, grid.cell_center(*cell)) <= radius + 1e-9:
                certified.add(cell)
    return tuple(sorted(certified))


def plan_terminal_closure(
    *,
    residual_cells: Sequence[CellIndex],
    vehicles: Mapping[str, VehicleSpec],
    evaluations: Mapping[str, VehicleEvaluation],
    eligible_vehicle_ids: Sequence[str],
    free_space: FreeSpaceModel,
    grid: GridGeometry,
    localization_sigma_m: float,
    current_mps: Point2D,
) -> TerminalClosurePlan:
    """Allocate sparse residual coverage once and build one route per AUV."""
    residual = tuple(sorted(set(tuple(cell) for cell in residual_cells)))
    eligible = tuple(
        vehicle_id
        for vehicle_id in sorted(set(eligible_vehicle_ids))
        if vehicle_id in vehicles
        and vehicle_id in evaluations
        and evaluations[vehicle_id].status in {"ACTIVE", "HOLDING", "COMPLETED"}
    )
    if not residual:
        return TerminalClosurePlan((), (), 0)
    if not eligible:
        return TerminalClosurePlan((), residual, 0)

    radius = min(
        coverage_certification_radius_m(vehicles[vehicle_id], localization_sigma_m)
        for vehicle_id in eligible
    )
    targets = build_reachable_observation_targets(residual, grid, radius)
    chains = _build_target_chains(
        targets,
        maximum_chain_count=min(len(eligible), len(targets)),
        grid=grid,
        link_distance_m=max(2.0 * radius, 2.0 * grid.resolution_m),
    )
    chains_by_vehicle = _allocate_chains(
        chains,
        eligible,
        vehicles,
        evaluations,
    )

    assignments = []
    assigned_cells = set()
    for vehicle_id in eligible:
        vehicle_chains = chains_by_vehicle.get(vehicle_id, ())
        if not vehicle_chains:
            continue
        vehicle = vehicles[vehicle_id]
        evaluation = evaluations[vehicle_id]
        points = [evaluation.estimated_position]
        observations = []
        for chain in vehicle_chains:
            ordered = _orient_chain(chain, points[-1])
            for target in ordered:
                suffix = _safe_connector(
                    points[-1], target.point, free_space, grid, {}
                )
                for point in suffix:
                    if point != points[-1]:
                        points.append(point)
                observations.append(target.point)
        waypoints = tuple(points)
        if not validate_polyline(waypoints, free_space.navigable):
            raise SimulationError(
                "TERMINAL_CLOSURE_INFEASIBLE",
                "Terminal observation route leaves navigable free space",
                {"vehicle_id": vehicle_id},
            )
        distance_m = sum(
            point_distance_m(first, second)
            for first, second in zip(waypoints, waypoints[1:])
        )
        cost = evaluate_path_cost(
            waypoints,
            vehicle,
            current_mps,
            distance_m,
            initial_heading_rad=evaluation.heading_rad,
        )
        if evaluation.energy_wh + 1e-9 < cost.total_energy_wh + vehicle.reserve_energy_wh:
            remaining_eligible = tuple(
                candidate_id
                for candidate_id in eligible
                if candidate_id != vehicle_id
            )
            if remaining_eligible:
                return plan_terminal_closure(
                    residual_cells=residual,
                    vehicles=vehicles,
                    evaluations=evaluations,
                    eligible_vehicle_ids=remaining_eligible,
                    free_space=free_space,
                    grid=grid,
                    localization_sigma_m=localization_sigma_m,
                    current_mps=current_mps,
                )
            raise SimulationError(
                "TERMINAL_CLOSURE_ENERGY_INFEASIBLE",
                "Assigned AUV lacks energy for its terminal observation route",
                {
                    "vehicle_id": vehicle_id,
                    "required_energy_wh": cost.total_energy_wh + vehicle.reserve_energy_wh,
                    "available_energy_wh": evaluation.energy_wh,
                },
            )
        cells = tuple(
            sorted(
                {
                    cell
                    for chain in vehicle_chains
                    for target in chain
                    for cell in target.covered_cells
                }
            )
        )
        assigned_cells.update(cells)
        assignments.append(
            TerminalClosureAssignment(
                vehicle_id=vehicle_id,
                residual_cells=cells,
                observation_points=tuple(dict.fromkeys(observations)),
                waypoints=waypoints,
                estimated_distance_m=cost.distance_m,
                estimated_duration_s=cost.duration_s,
                estimated_energy_wh=cost.total_energy_wh,
            )
        )

    unresolved = tuple(sorted(set(residual) - assigned_cells))
    return TerminalClosurePlan(tuple(assignments), unresolved, len(targets))


def _build_target_chains(
    targets: Sequence[ObservationTarget],
    *,
    maximum_chain_count: int,
    grid: GridGeometry,
    link_distance_m: float,
):
    if not targets:
        return ()
    remaining = set(range(len(targets)))
    components = []
    while remaining:
        root = min(remaining, key=lambda index: targets[index].navigation_cell)
        remaining.remove(root)
        component = {root}
        frontier = [root]
        while frontier:
            current = frontier.pop()
            for candidate in tuple(remaining):
                if point_distance_m(targets[current].point, targets[candidate].point) > link_distance_m + 1e-9:
                    continue
                chord = LineString(
                    (
                        (targets[current].point.x, targets[current].point.y),
                        (targets[candidate].point.x, targets[candidate].point.y),
                    )
                )
                if not grid.navigable_geometry.covers(chord):
                    continue
                remaining.remove(candidate)
                component.add(candidate)
                frontier.append(candidate)
        components.append(_nearest_neighbor_order(tuple(targets[index] for index in component)))

    chains = list(components)
    desired = max(1, int(maximum_chain_count))
    while len(chains) < desired:
        splittable = [
            (len(chain), index)
            for index, chain in enumerate(chains)
            if len(chain) > 1
        ]
        if not splittable:
            break
        _, index = max(splittable)
        chain = chains.pop(index)
        middle = len(chain) // 2
        chains.extend((chain[:middle], chain[middle:]))
    return tuple(
        sorted(
            chains,
            key=lambda chain: (chain[0].navigation_cell, len(chain)),
        )
    )


def _nearest_neighbor_order(targets: Sequence[ObservationTarget]):
    remaining = list(targets)
    first = min(remaining, key=lambda target: target.navigation_cell)
    remaining.remove(first)
    ordered = [first]
    while remaining:
        current = ordered[-1]
        selected = min(
            remaining,
            key=lambda target: (
                point_distance_m(current.point, target.point),
                target.navigation_cell,
            ),
        )
        remaining.remove(selected)
        ordered.append(selected)
    return tuple(ordered)


def _orient_chain(chain: Sequence[ObservationTarget], start: Point2D):
    if not chain:
        return ()
    forward = tuple(chain)
    reverse = tuple(reversed(chain))
    return min(
        (forward, reverse),
        key=lambda item: (
            point_distance_m(start, item[0].point),
            tuple(target.navigation_cell for target in item),
        ),
    )


def _allocate_chains(chains, vehicle_ids, vehicles, evaluations):
    allocations = {vehicle_id: [] for vehicle_id in vehicle_ids}
    endpoints = {
        vehicle_id: evaluations[vehicle_id].estimated_position
        for vehicle_id in vehicle_ids
    }
    workloads_s = {vehicle_id: 0.0 for vehicle_id in vehicle_ids}
    for chain in sorted(chains, key=lambda item: (-len(item), item[0].navigation_cell)):
        choices = []
        for vehicle_id in vehicle_ids:
            vehicle = vehicles[vehicle_id]
            evaluation = evaluations[vehicle_id]
            oriented = _orient_chain(chain, endpoints[vehicle_id])
            travel_m = point_distance_m(endpoints[vehicle_id], oriented[0].point)
            chain_m = sum(
                point_distance_m(first.point, second.point)
                for first, second in zip(oriented, oriented[1:])
            )
            added_m = travel_m + chain_m
            added_duration_s = added_m / vehicle.speed_mps
            usable_energy_wh = max(
                evaluation.energy_wh - vehicle.reserve_energy_wh,
                1e-9,
            )
            energy_fraction = (
                added_m * vehicle.distance_energy_wh_per_m / usable_energy_wh
            )
            projected_finish_s = workloads_s[vehicle_id] + added_duration_s
            # Makespan dominates; distance and endurance break close choices.
            score = projected_finish_s + 0.05 * added_duration_s + 30.0 * energy_fraction
            choices.append(
                (
                    score,
                    projected_finish_s,
                    energy_fraction,
                    travel_m,
                    vehicle_id,
                    oriented,
                )
            )
        _, projected, _, _, selected_id, selected_chain = min(choices)
        allocations[selected_id].append(selected_chain)
        endpoints[selected_id] = selected_chain[-1].point
        workloads_s[selected_id] = projected
    return {
        vehicle_id: tuple(vehicle_chains)
        for vehicle_id, vehicle_chains in allocations.items()
        if vehicle_chains
    }
