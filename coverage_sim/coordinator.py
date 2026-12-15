"""Coordinator belief updated exclusively from received state packets."""

import math
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Mapping, Optional, Sequence, Tuple

import numpy as np
from shapely.geometry import LineString, Point

from .coverage_map import BeliefCoverage, CellStatus, CoverageReport
from .errors import SimulationError
from .geometry import CellIndex, GridGeometry
from .initial_planner import RoutePlan
from .models import Point2D, StatePacket, VehicleSpec


@dataclass(frozen=True)
class ReportedVehicleState:
    vehicle_id: str
    estimated_position: Point2D
    energy_wh: float
    health: str
    health_severity: float
    route_revision: int
    waypoint_index: int
    remaining_task_fraction: float
    sequence: int
    packet_timestamp_s: float
    received_at_s: float
    released_cells: Tuple[CellIndex, ...]
    heading_rad: Optional[float] = None


@dataclass(frozen=True)
class ReplanTrigger:
    kind: str
    vehicle_id: str
    cells: Tuple[CellIndex, ...]
    received_at_s: float


@dataclass(frozen=True)
class CoordinatorView:
    now_s: float
    vehicles: Mapping[str, ReportedVehicleState]
    belief_coverage: BeliefCoverage
    route_book: Mapping[str, RoutePlan]
    vehicle_specs: Mapping[str, VehicleSpec]
    pending_released_cells: Tuple[CellIndex, ...]


class CoordinatorBelief:
    def __init__(
        self,
        grid: GridGeometry,
        routes: Mapping[str, RoutePlan],
        vehicles: Sequence[VehicleSpec],
        confidence_threshold: float,
    ) -> None:
        self.grid = grid
        self.coverage = BeliefCoverage.empty(grid, confidence_threshold)
        self._routes = dict(routes)
        self._specs = {vehicle.id: vehicle for vehicle in vehicles}
        self._states = {}
        self._last_received = {}
        for owner_index, vehicle_id in enumerate(sorted(self._routes)):
            self.coverage.mark_assigned(
                self._routes[vehicle_id].assigned_cells, owner_index
            )

    @classmethod
    def from_initial_plan(
        cls,
        grid: GridGeometry,
        routes: Mapping[str, RoutePlan],
        vehicles: Sequence[VehicleSpec],
        confidence_threshold: float = 0.8,
    ) -> "CoordinatorBelief":
        return cls(grid, routes, vehicles, confidence_threshold)

    def receive(
        self, packet: StatePacket, received_at_s: float
    ) -> Tuple[ReplanTrigger, ...]:
        self._validate_packet(packet, received_at_s)
        previous = self._states.get(packet.vehicle_id)
        if previous is not None and (
            packet.sequence <= previous.sequence
            or packet.timestamp_s <= previous.packet_timestamp_s
        ):
            return ()

        state = ReportedVehicleState(
            vehicle_id=packet.vehicle_id,
            estimated_position=packet.estimated_position,
            energy_wh=packet.energy_wh,
            health=packet.health,
            health_severity=packet.health_severity,
            route_revision=packet.route_revision,
            waypoint_index=packet.waypoint_index,
            remaining_task_fraction=packet.remaining_task_fraction,
            sequence=packet.sequence,
            packet_timestamp_s=packet.timestamp_s,
            received_at_s=float(received_at_s),
            released_cells=tuple(packet.released_cells),
        )
        self._states[packet.vehicle_id] = state
        self._last_received[packet.vehicle_id] = float(received_at_s)
        progress_confidence = self._reconstruct_progress(packet, previous)
        self.coverage.apply_report(
            CoverageReport(
                cell_confidence=progress_confidence + packet.cell_confidence,
                released_cells=packet.released_cells,
                timestamp_s=packet.timestamp_s,
            )
        )

        triggers = []
        if packet.health == "FAULTED":
            triggers.append(
                ReplanTrigger(
                    "VEHICLE_FAULT",
                    packet.vehicle_id,
                    tuple(packet.released_cells),
                    float(received_at_s),
                )
            )
        elif packet.health == "RETURNING" or (
            packet.energy_wh <= self._specs[packet.vehicle_id].reserve_energy_wh
        ):
            triggers.append(
                ReplanTrigger(
                    "ENERGY_INFEASIBLE",
                    packet.vehicle_id,
                    tuple(packet.released_cells),
                    float(received_at_s),
                )
            )
        low_confidence = tuple(
            cell
            for cell, confidence in packet.cell_confidence
            if confidence < self.coverage.confidence_threshold
        )
        if low_confidence:
            triggers.append(
                ReplanTrigger(
                    "LOW_CONFIDENCE",
                    packet.vehicle_id,
                    low_confidence,
                    float(received_at_s),
                )
            )
        if (
            previous is not None
            and packet.health == "ACTIVE"
            and packet.waypoint_index <= previous.waypoint_index
            and packet.timestamp_s - previous.packet_timestamp_s >= 120.0
        ):
            triggers.append(
                ReplanTrigger(
                    "PROGRESS_STALLED",
                    packet.vehicle_id,
                    tuple(packet.released_cells),
                    float(received_at_s),
                )
            )
        return tuple(triggers)

    def _reconstruct_progress(
        self,
        packet: StatePacket,
        previous: ReportedVehicleState,
    ) -> Tuple[Tuple[CellIndex, float], ...]:
        expected_revision = 0 if previous is None else previous.route_revision
        if packet.route_revision != expected_revision:
            return ()
        if packet.more_anomalies:
            return ()
        route = self._routes[packet.vehicle_id]
        prefix_end = min(packet.waypoint_index, len(route.waypoints))
        points = list(route.waypoints[:prefix_end])
        if not points or points[-1] != packet.estimated_position:
            points.append(packet.estimated_position)
        if len(points) == 1:
            footprint = Point(points[0].x, points[0].y).buffer(
                self._specs[packet.vehicle_id].sonar_swath_m / 2.0
            )
        else:
            footprint = LineString(
                [(point.x, point.y) for point in points]
            ).buffer(self._specs[packet.vehicle_id].sonar_swath_m / 2.0)
        excluded = {
            cell for cell, _ in packet.cell_confidence
        } | set(packet.released_cells)
        reconstructed = []
        for cell in route.assigned_cells:
            if cell in excluded or self.coverage.status[cell] not in {
                CellStatus.PENDING,
                CellStatus.ASSIGNED,
            }:
                continue
            center = self.grid.cell_center(*cell)
            if footprint.covers(Point(center.x, center.y)):
                reconstructed.append((cell, 1.0))
        return tuple(reconstructed)

    def age_s(self, vehicle_id: str, now_s: float) -> float:
        if vehicle_id not in self._specs:
            raise KeyError(vehicle_id)
        return max(0.0, float(now_s) - self._last_received.get(vehicle_id, 0.0))

    def view(self, now_s: float) -> CoordinatorView:
        released = tuple(
            (int(row), int(col))
            for row, col in np.argwhere(
                np.logical_and(
                    self.grid.free_mask,
                    self.coverage.status == CellStatus.RELEASED,
                )
            )
        )
        return CoordinatorView(
            now_s=float(now_s),
            vehicles=MappingProxyType(dict(self._states)),
            belief_coverage=self.coverage,
            route_book=MappingProxyType(dict(self._routes)),
            vehicle_specs=MappingProxyType(dict(self._specs)),
            pending_released_cells=released,
        )

    def apply_commands(self, commands) -> None:
        for command in commands:
            route = self._routes.get(command.vehicle_id)
            if route is None:
                continue
            self._routes[command.vehicle_id] = replace(
                route,
                assigned_cells=tuple(
                    sorted(set(route.assigned_cells) | set(command.assigned_cells))
                ),
                waypoints=tuple(command.waypoints),
                distance_m=_polyline_distance(command.waypoints),
            )
            state = self._states.get(command.vehicle_id)
            if state is not None:
                self._states[command.vehicle_id] = replace(
                    state,
                    health="ACTIVE",
                    health_severity=0.0,
                    route_revision=command.route_revision,
                    waypoint_index=command.executed_prefix_length,
                )

    def _validate_packet(self, packet: StatePacket, received_at_s: float) -> None:
        if not isinstance(packet, StatePacket):
            raise SimulationError("PACKET_INVALID", "Coordinator requires StatePacket")
        if packet.vehicle_id not in self._specs:
            raise SimulationError("PACKET_INVALID", "Packet vehicle is unknown")
        numeric = (
            packet.timestamp_s,
            received_at_s,
            packet.energy_wh,
            packet.health_severity,
            packet.remaining_task_fraction,
        )
        if (
            packet.sequence < 0
            or packet.route_revision < 0
            or packet.waypoint_index < 0
            or not all(math.isfinite(float(value)) for value in numeric)
            or packet.timestamp_s < 0
            or received_at_s < packet.timestamp_s
            or packet.energy_wh < 0
            or not 0 <= packet.health_severity <= 1
            or not 0 <= packet.remaining_task_fraction <= 1
        ):
            raise SimulationError("PACKET_INVALID", "Packet fields are invalid")


def _polyline_distance(points) -> float:
    return sum(
        math.hypot(second.x - first.x, second.y - first.y)
        for first, second in zip(points, points[1:])
    )
