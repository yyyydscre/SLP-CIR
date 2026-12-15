"""Capability-weighted contiguous coverage partitioning."""

import heapq
import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .errors import SimulationError
from .geometry import CellIndex, GridGeometry
from .models import VehicleSpec


@dataclass(frozen=True)
class PartitionResult:
    owner: np.ndarray
    cells_by_vehicle: Mapping[str, Tuple[CellIndex, ...]]
    target_load: Mapping[str, float]
    actual_load: Mapping[str, float]


def effective_capacity(vehicle: VehicleSpec) -> float:
    usable_fraction = (
        vehicle.initial_energy_wh - vehicle.reserve_energy_wh
    ) / vehicle.initial_energy_wh
    # A vehicle whose minimum turning diameter exceeds its sonar swath loses
    # productive coverage distance to boundary turnarounds.  Account for that
    # before assigning cells so a fast but weakly manoeuvrable vehicle is not
    # given an energy-infeasible region.
    turn_to_swath_ratio = min(
        1.0,
        (vehicle.sonar_swath_m / 2.0) / vehicle.min_turn_radius_m,
    )
    manoeuvrability = turn_to_swath_ratio**2
    capacity = (
        vehicle.speed_mps
        * vehicle.sonar_swath_m
        * usable_fraction
        * manoeuvrability
    )
    if not math.isfinite(capacity) or capacity <= 0:
        raise SimulationError(
            "INITIAL_PARTITION_INFEASIBLE",
            "Vehicle has no usable coverage capacity",
            {"vehicle_id": vehicle.id},
        )
    return capacity


def partition_free_cells(
    grid: GridGeometry,
    vehicles: Sequence[VehicleSpec],
) -> PartitionResult:
    ordered_vehicles = tuple(sorted(vehicles, key=lambda vehicle: vehicle.id))
    if not ordered_vehicles:
        raise SimulationError(
            "INITIAL_PARTITION_INFEASIBLE",
            "At least one vehicle is required",
        )
    free_cells = tuple(grid.free_indices())
    if len(free_cells) < len(ordered_vehicles):
        raise SimulationError(
            "INITIAL_PARTITION_INFEASIBLE",
            "There are fewer free cells than vehicles",
        )

    capacities = {
        vehicle.id: effective_capacity(vehicle) for vehicle in ordered_vehicles
    }
    total_capacity = sum(capacities.values())
    target_load = {
        vehicle.id: len(free_cells) * capacities[vehicle.id] / total_capacity
        for vehicle in ordered_vehicles
    }
    owner = np.full(grid.free_mask.shape, -1, dtype=np.int16)
    cells: List[List[CellIndex]] = [[] for _ in ordered_vehicles]
    frontiers: List[List[Tuple[float, int, int]]] = [
        [] for _ in ordered_vehicles
    ]
    seeds = _select_unique_seeds(grid, ordered_vehicles, free_cells)

    for index, seed in enumerate(seeds):
        owner[seed] = index
        cells[index].append(seed)
    for index, seed in enumerate(seeds):
        _push_unowned_neighbors(
            grid,
            owner,
            ordered_vehicles[index],
            seed,
            frontiers[index],
        )

    remaining = len(free_cells) - len(seeds)
    while remaining:
        choices = []
        for index, vehicle in enumerate(ordered_vehicles):
            _discard_claimed(frontiers[index], owner)
            if not frontiers[index]:
                continue
            distance, row, col = frontiers[index][0]
            load_ratio = len(cells[index]) / target_load[vehicle.id]
            choices.append(
                (
                    load_ratio,
                    distance / vehicle.speed_mps,
                    vehicle.id,
                    row,
                    col,
                    index,
                )
            )
        if not choices:
            unassigned = int(np.logical_and(grid.free_mask, owner < 0).sum())
            raise SimulationError(
                "INITIAL_PARTITION_INFEASIBLE",
                "Some free cells are disconnected from every vehicle seed",
                {"unassigned_cells": unassigned},
            )

        _, _, _, _, _, index = min(choices)
        _, row, col = heapq.heappop(frontiers[index])
        cell = (row, col)
        if owner[cell] >= 0:
            continue
        owner[cell] = index
        cells[index].append(cell)
        remaining -= 1
        _push_unowned_neighbors(
            grid,
            owner,
            ordered_vehicles[index],
            cell,
            frontiers[index],
        )

    cells_by_vehicle = {
        vehicle.id: tuple(sorted(cells[index]))
        for index, vehicle in enumerate(ordered_vehicles)
    }
    actual_load = {
        vehicle.id: float(len(cells_by_vehicle[vehicle.id]))
        for vehicle in ordered_vehicles
    }
    return PartitionResult(
        owner=owner,
        cells_by_vehicle=cells_by_vehicle,
        target_load=target_load,
        actual_load=actual_load,
    )


def _select_unique_seeds(
    grid: GridGeometry,
    vehicles: Sequence[VehicleSpec],
    free_cells: Sequence[CellIndex],
) -> Tuple[CellIndex, ...]:
    used = set()
    seeds = []
    for vehicle in vehicles:
        ranked = sorted(
            free_cells,
            key=lambda cell: (
                _distance_to_start(grid, vehicle, cell),
                cell[0],
                cell[1],
            ),
        )
        seed = next((cell for cell in ranked if cell not in used), None)
        if seed is None:
            raise SimulationError(
                "INITIAL_PARTITION_INFEASIBLE",
                "Vehicle could not obtain a unique seed cell",
                {"vehicle_id": vehicle.id},
            )
        used.add(seed)
        seeds.append(seed)
    return tuple(seeds)


def _push_unowned_neighbors(
    grid: GridGeometry,
    owner: np.ndarray,
    vehicle: VehicleSpec,
    cell: CellIndex,
    frontier: List[Tuple[float, int, int]],
) -> None:
    for neighbor in grid.neighbors4(*cell):
        if owner[neighbor] >= 0:
            continue
        heapq.heappush(
            frontier,
            (
                _distance_to_start(grid, vehicle, neighbor),
                neighbor[0],
                neighbor[1],
            ),
        )


def _discard_claimed(
    frontier: List[Tuple[float, int, int]],
    owner: np.ndarray,
) -> None:
    while frontier and owner[frontier[0][1], frontier[0][2]] >= 0:
        heapq.heappop(frontier)


def _distance_to_start(
    grid: GridGeometry,
    vehicle: VehicleSpec,
    cell: CellIndex,
) -> float:
    center = grid.cell_center(*cell)
    return math.hypot(center.x - vehicle.start.x, center.y - vehicle.start.y)
