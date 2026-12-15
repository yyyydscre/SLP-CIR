"""Local AUV execution with truth/public-state separation."""

import math
from dataclasses import dataclass
from typing import Dict, Iterable, Set, Tuple

from shapely.geometry import LineString, Point
from shapely.ops import nearest_points

from .coverage_map import GroundTruthCoverage
from .dubins import Pose2D
from .errors import SimulationError
from .geometry import FreeSpaceModel, GridGeometry
from .hybrid_connector import HybridConnectorConfig, plan_hybrid_connector
from .initial_planner import RoutePlan, _safe_connector
from .models import (
    CellIndex,
    CommunicationSpec,
    EventSpec,
    PathCommand,
    Point2D,
    SlotRequest,
    StatePacket,
    VehicleEvaluation,
    VehicleSpec,
)
from .randomness import RandomOracle
from .planning_cost import evaluate_path_cost, validate_motion_path


ACTIVE = "ACTIVE"
HOLDING = "HOLDING"
RETURNING = "RETURNING"
FAULTED = "FAULTED"
COMPLETED = "COMPLETED"


@dataclass(frozen=True)
class VehicleStepResult:
    status: str
    sonar_enabled: bool
    released_cells: Tuple[CellIndex, ...]
    covered_cells: Tuple[CellIndex, ...]
    distance_m: float
    energy_used_wh: float
    observation_quality: float = 0.0


class VehicleRuntime:
    """Owns truth pose while exposing only packet-safe estimated state."""

    def __init__(
        self,
        spec: VehicleSpec,
        route: RoutePlan,
        communication: CommunicationSpec = None,
        grid: GridGeometry = None,
        free_space: FreeSpaceModel = None,
        recovery_connector_timeout_s: float = 1.0,
        require_recovery: bool = True,
    ) -> None:
        if (
            not math.isfinite(float(recovery_connector_timeout_s))
            or recovery_connector_timeout_s <= 0.0
        ):
            raise ValueError("recovery_connector_timeout_s must be finite and positive")
        if type(require_recovery) is not bool:
            raise ValueError("require_recovery must be a bool")
        self.spec = spec
        self._waypoints = tuple(route.waypoints)
        self._recovery_waypoints = tuple(route.recovery_waypoints)
        self._require_recovery = require_recovery
        self.initial_assigned_cells = tuple(sorted(route.assigned_cells))
        self._assigned_cells: Set[CellIndex] = set(route.assigned_cells)
        self._remaining_cells: Set[CellIndex] = set(route.assigned_cells)
        self._local_scan_confidence = {}
        self._released_cells: Set[CellIndex] = set()
        self._anomaly_confidence: Dict[CellIndex, float] = {}
        self._truth_position = spec.start
        self._estimated_position = spec.start
        self._localization_offset = Point2D(0.0, 0.0)
        self._waypoint_index = self._first_target_index(self._waypoints, spec.start)
        self._heading_rad = self._initial_heading()
        self._escape_heading = None
        self._escape_remaining_m = 0.0
        self._coverage_critical_waypoints = set()
        self._progress_target = None
        self._progress_checkpoint_distance_m = math.inf
        self._turn_without_progress_rad = 0.0
        self._awaiting_replan = False
        self._energy_wh = spec.initial_energy_wh
        self._status = ACTIVE
        self._initial_route_finished = False
        self._route_revision = 0
        self._sequence = 0
        self._distance_m = 0.0
        self._transit_distance_m = 0.0
        self._turn_count = 0
        self._state_base_bytes = (
            communication.state_base_bytes if communication is not None else 128
        )
        self._state_anomaly_bytes = (
            communication.state_anomaly_bytes
            if communication is not None
            else 256
        )
        self._grid = grid
        self._free_space = free_space
        self._map_match_cache_source = None
        self._map_match_cache_result = None
        self._recovery_distance_cache: Dict[Point2D, float] = {}
        self._verified_recovery_energy_wh = 0.0
        self._physical_current_version = 0
        self._return_allows_redeployment = False
        self._recovery_connector_timeout_s = float(
            recovery_connector_timeout_s
        )

    @classmethod
    def from_plan(
        cls,
        spec: VehicleSpec,
        route: RoutePlan,
        communication: CommunicationSpec = None,
        grid: GridGeometry = None,
        free_space: FreeSpaceModel = None,
        recovery_connector_timeout_s: float = 1.0,
        require_recovery: bool = True,
    ) -> "VehicleRuntime":
        if spec.id != route.vehicle_id:
            raise ValueError("Vehicle and route IDs must match")
        if not route.waypoints:
            raise ValueError("Vehicle route must contain at least one waypoint")
        return cls(
            spec,
            route,
            communication,
            grid,
            free_space,
            recovery_connector_timeout_s,
            require_recovery,
        )

    def step(
        self,
        step_index: int,
        dt_s: float,
        current: Point2D,
        localization_sigma_m: float,
        oracle: RandomOracle,
        truth_coverage: GroundTruthCoverage,
        free_space: FreeSpaceModel,
        blocked_segments=(),
        minimum_separation_m: float = 0.0,
    ) -> VehicleStepResult:
        before_energy = self._energy_wh
        if self._status == FAULTED:
            return self._step_result(False, (), 0.0, before_energy)

        if self._energy_wh <= 0.0:
            if self._status in {ACTIVE, HOLDING}:
                self._release_remaining()
                if self._require_recovery:
                    self._begin_returning(allow_redeployment=False)
                else:
                    self._stop_without_recovery()
            return self._step_result(False, (), 0.0, before_energy)

        if self._status == ACTIVE and self._energy_is_infeasible(
            current,
            dt_s=dt_s,
            localization_sigma_m=localization_sigma_m,
        ):
            self._release_remaining()
            if self._require_recovery:
                self._begin_returning(allow_redeployment=True)
            else:
                self._stop_without_recovery()

        sonar_enabled = self._status in {ACTIVE, HOLDING}
        target = self._target()
        if target is None:
            if self._status == ACTIVE:
                self._release_remaining()
                self._status = COMPLETED
                self._initial_route_finished = True
            elif (
                self._status == RETURNING
                and self._return_allows_redeployment
                and self._waypoints
                and self._waypoints[-1] == self.spec.recovery
            ):
                # Route exhaustion is determined from the onboard position
                # estimate; ground-truth position is unavailable to the AUV.
                self._status = COMPLETED
            return self._step_result(False, (), 0.0, before_energy)

        target_dx = target.x - self._estimated_position.x
        target_dy = target.y - self._estimated_position.y
        target_distance = max(math.hypot(target_dx, target_dy), 1e-12)
        desired_ground_x = self.spec.speed_mps * target_dx / target_distance
        desired_ground_y = self.spec.speed_mps * target_dy / target_distance
        desired = math.atan2(
            desired_ground_y - current.y,
            desired_ground_x - current.x,
        )
        if self._escape_heading is not None and self._escape_remaining_m > 0.0:
            desired = self._escape_heading
        heading_error = _wrap_angle(desired - self._heading_rad)
        max_heading_delta = self.spec.speed_mps / self.spec.min_turn_radius_m * dt_s
        heading_delta = max(-max_heading_delta, min(max_heading_delta, heading_error))
        next_heading = _wrap_angle(self._heading_rad + heading_delta)
        motion = self._safe_motion_candidate(
            desired,
            next_heading,
            max_heading_delta,
            dt_s,
            current,
            target,
            free_space,
            blocked_segments,
            minimum_separation_m,
        )
        if motion is None:
            # Select a direction only; actual yaw and later translation remain
            # rate-limited and pass the ordinary continuous collision checks.
            escape = self._safe_motion_candidate(
                desired, desired, math.pi, dt_s, current, target, free_space,
                blocked_segments, minimum_separation_m,
            )
            if escape is not None:
                self._escape_heading = escape[0]
                self._escape_remaining_m = 2.0 * self.spec.min_turn_radius_m
                heading_delta = max(-max_heading_delta, min(max_heading_delta,
                    _wrap_angle(self._escape_heading - self._heading_rad)))
                next_heading = _wrap_angle(self._heading_rad + heading_delta)
            self._status = HOLDING if self._status != RETURNING else RETURNING
            self._heading_rad = next_heading
            if abs(heading_delta) > math.radians(5.0):
                self._turn_count += 1
            self._consume_energy(0.0, abs(heading_delta), dt_s, sonar_enabled)
            return self._step_result(sonar_enabled, (), 0.0, before_energy)

        next_heading, truth_candidate = motion
        heading_delta = _wrap_angle(next_heading - self._heading_rad)
        water_dx = self.spec.speed_mps * math.cos(next_heading) * dt_s
        water_dy = self.spec.speed_mps * math.sin(next_heading) * dt_s

        old_truth = self._truth_position
        self._truth_position = truth_candidate
        if self._escape_heading is not None:
            self._escape_remaining_m -= _distance(old_truth, truth_candidate)
            if self._escape_remaining_m <= 0.0:
                self._escape_heading = None
        noise_scale = max(0.0, localization_sigma_m) * math.sqrt(max(dt_s, 0.0))
        raw_offset = Point2D(
            0.85 * self._localization_offset.x
            + noise_scale
            * oracle.normal("localization", self.spec.id, step_index, "x"),
            0.85 * self._localization_offset.y
            + noise_scale
            * oracle.normal("localization", self.spec.id, step_index, "y"),
        )
        maximum_error = 3.0 * max(0.0, localization_sigma_m)
        offset_norm = math.hypot(raw_offset.x, raw_offset.y)
        if maximum_error > 0.0 and offset_norm > maximum_error:
            scale = maximum_error / offset_norm
            raw_offset = Point2D(raw_offset.x * scale, raw_offset.y * scale)
        elif maximum_error == 0.0:
            raw_offset = Point2D(0.0, 0.0)
        self._localization_offset = raw_offset
        self._estimated_position = Point2D(
            self._truth_position.x + raw_offset.x,
            self._truth_position.y + raw_offset.y,
        )
        self._heading_rad = next_heading
        distance_m = _distance(old_truth, self._truth_position)
        self._distance_m += distance_m
        if abs(heading_delta) > math.radians(5.0):
            self._turn_count += 1
        self._consume_energy(
            self.spec.speed_mps * dt_s,
            abs(heading_delta),
            dt_s,
            sonar_enabled,
        )

        covered: Iterable[CellIndex] = ()
        quality = 0.0
        newly_completed = 0
        if sonar_enabled:
            cross_track_error = _distance(
                self._truth_position, self._estimated_position
            )
            current_excess = max(
                0.0,
                math.hypot(current.x, current.y) - 0.1 * self.spec.speed_mps,
            )
            quality = max(
                0.0,
                min(
                    1.0,
                    1.0
                    - cross_track_error / (self.spec.sonar_swath_m / 2.0)
                    - current_excess / self.spec.speed_mps,
                ),
            )
            covered = truth_coverage.observe_track(
                old_truth,
                self._truth_position,
                self.spec.sonar_swath_m,
                quality,
                return_observed=True,
            )
            for cell in covered:
                confidence = max(self._local_scan_confidence.get(cell, 0.0), quality)
                self._local_scan_confidence[cell] = confidence
                if confidence >= truth_coverage.confidence_threshold:
                    if cell in self._remaining_cells:
                        newly_completed += 1
                    self._remaining_cells.discard(cell)
                    self._anomaly_confidence.pop(cell, None)
                elif confidence > 0.0:
                    self._anomaly_confidence[cell] = confidence

        if distance_m > 0.0 and newly_completed == 0:
            self._transit_distance_m += distance_m

        waypoint_index_before_advance = self._waypoint_index
        self._advance_waypoint_if_close(free_space, dt_s)
        if self._waypoint_index != waypoint_index_before_advance:
            self._reset_waypoint_progress()
        elif self._status == ACTIVE and self._waypoint_orbit_detected(
            target,
            abs(heading_delta),
            dt_s,
        ):
            self._hold_for_replan()
        if self._status == HOLDING and not self._awaiting_replan:
            self._status = ACTIVE
        return self._step_result(
            sonar_enabled,
            tuple(sorted(covered)),
            distance_m,
            before_energy,
            observation_quality=quality,
        )

    def apply_event(self, event: EventSpec) -> None:
        if event.vehicle_id not in {None, self.spec.id}:
            return
        if event.kind == "low_energy":
            if event.energy_target_initial_fraction is not None:
                self.apply_low_energy_target(
                    event.energy_target_initial_fraction,
                    current_mps=Point2D(0.0, 0.0),
                )
            else:
                self._energy_wh = max(0.0, self._energy_wh - event.energy_delta_wh)
                self._release_remaining()
                self._begin_returning(allow_redeployment=False)
        elif event.kind == "mission_fault":
            self._release_remaining()
            self._status = FAULTED

    def apply_low_energy_target(
        self,
        target_initial_fraction: float,
        *,
        current_mps: Point2D,
        physical_current_version: int = 0,
    ) -> None:
        """Apply a locally verified recovery-energy target without remote effects."""
        if (
            not math.isfinite(target_initial_fraction)
            or not 0.0 <= target_initial_fraction <= 1.0
        ):
            raise ValueError("target_initial_fraction must be in [0, 1]")
        if (
            not isinstance(physical_current_version, int)
            or isinstance(physical_current_version, bool)
            or physical_current_version < 0
        ):
            raise ValueError("physical_current_version must be a nonnegative integer")
        if not isinstance(current_mps, Point2D) or not all(
            math.isfinite(value) for value in (current_mps.x, current_mps.y)
        ):
            raise ValueError("current_mps must be a finite Point2D")
        try:
            recovery_route = self._verified_recovery_route(current_mps)
            recovery_cost = (
                evaluate_path_cost(
                    recovery_route,
                    self.spec,
                    current_mps,
                    coverage_distance_m=0.0,
                )
                if len(recovery_route) == 1
                else validate_motion_path(
                    recovery_route,
                    self.spec,
                    self._free_space,
                    self._energy_wh,
                    current_mps=current_mps,
                    coverage_distance_m=0.0,
                )
            )
        except (SimulationError, ValueError) as error:
            self._release_remaining()
            self._status = HOLDING
            raise SimulationError(
                "RECOVERY_ROUTE_UNVERIFIED",
                "Low-energy target has no finite current-safe recovery route",
                {"cause": str(error)},
            ) from error
        if not math.isfinite(recovery_cost.total_energy_wh):
            self._release_remaining()
            self._status = HOLDING
            raise SimulationError(
                "RECOVERY_ROUTE_UNVERIFIED",
                "Low-energy target recovery energy is not finite",
            )
        target_energy_wh = (
            recovery_cost.total_energy_wh
            + self.spec.reserve_energy_wh
            + target_initial_fraction * self.spec.initial_energy_wh
        )
        self._release_remaining()
        self._waypoints = recovery_route
        self._recovery_waypoints = (self.spec.recovery,)
        self._waypoint_index = self._first_target_index(
            recovery_route, self._estimated_position
        )
        self._status = RETURNING
        self._return_allows_redeployment = False
        self._verified_recovery_energy_wh = recovery_cost.total_energy_wh
        self._physical_current_version = physical_current_version
        self._energy_wh = min(self._energy_wh, target_energy_wh)

    def prepare_slot_request(self, now_s: float, last_success_s: float) -> SlotRequest:
        remaining_fraction = len(self._remaining_cells) / max(1, len(self._assigned_cells))
        anomaly_count = len(self._anomaly_confidence)
        if self._status == COMPLETED:
            anomaly_count += len(self._remaining_cells - set(self._anomaly_confidence))
        anomaly_fraction = anomaly_count / max(
            1, len(self._assigned_cells)
        )
        health_severity = self._health_severity()
        energy_risk = max(
            0.0,
            min(
                1.0,
                (self.spec.reserve_energy_wh * 2.0 - self._energy_wh)
                / max(self.spec.reserve_energy_wh * 2.0, 1e-9),
            ),
        )
        payload_bytes = self._state_base_bytes + 8 * min(anomaly_count, 4)
        if self._released_cells:
            payload_bytes = max(payload_bytes, self._state_base_bytes + 32)
        payload_bytes = min(payload_bytes, self._state_anomaly_bytes)
        return SlotRequest(
            vehicle_id=self.spec.id,
            health=self._status,
            health_severity=health_severity,
            energy_risk=energy_risk,
            remaining_task_fraction=remaining_fraction,
            coverage_anomaly_fraction=anomaly_fraction,
            information_age_s=max(0.0, now_s - last_success_s),
            replan_benefit=max(anomaly_fraction, remaining_fraction if health_severity else 0.0),
            last_success_sequence=self._sequence,
            payload_bytes=payload_bytes,
            estimated_position=self._map_matched_estimated_position(),
        )

    def build_state_packet(self, now_s: float) -> StatePacket:
        self._sequence += 1
        reportable = dict(self._anomaly_confidence)
        if self._status == COMPLETED:
            for cell in self._remaining_cells:
                reportable.setdefault(cell, 0.0)
        ordered_anomalies = sorted(
            reportable.items(), key=lambda item: (item[1], item[0])
        )
        page_size = 4
        if ordered_anomalies:
            page_count = int(math.ceil(len(ordered_anomalies) / page_size))
            page_index = (self._sequence - 1) % page_count
            start = page_index * page_size
            selected = tuple(ordered_anomalies[start : start + page_size])
        else:
            selected = ()
        has_summary = bool(selected or self._released_cells)
        payload_bytes = min(
            self._state_anomaly_bytes,
            self._state_base_bytes
            + (8 * len(selected) if has_summary else 0),
        )
        if self._released_cells:
            payload_bytes = min(
                self._state_anomaly_bytes,
                max(payload_bytes, self._state_base_bytes + 32),
            )
        return StatePacket(
            vehicle_id=self.spec.id,
            sequence=self._sequence,
            timestamp_s=float(now_s),
            estimated_position=self._map_matched_estimated_position(),
            energy_wh=self._energy_wh,
            health=self._status,
            health_severity=self._health_severity(),
            route_revision=self._route_revision,
            waypoint_index=self._waypoint_index,
            remaining_task_fraction=len(self._remaining_cells)
            / max(1, len(self._assigned_cells)),
            cell_confidence=selected,
            released_cells=tuple(sorted(self._released_cells)),
            more_anomalies=len(ordered_anomalies) > len(selected),
            payload_bytes=payload_bytes,
        )

    def apply_path_command(self, command: PathCommand) -> bool:
        if command.vehicle_id != self.spec.id:
            return False
        if command.route_revision != self._route_revision + 1:
            return False
        if self._status in {RETURNING, FAULTED}:
            return False
        if not command.waypoints:
            return False
        command_prefix = min(
            max(0, command.executed_prefix_length),
            len(self._waypoints),
        )
        current_index = min(self._waypoint_index, len(self._waypoints))
        executed = list(self._waypoints[:current_index])
        suffix = list(command.waypoints[command.executed_prefix_length :])
        for completed in self._waypoints[command_prefix:current_index]:
            try:
                suffix.remove(completed)
            except ValueError:
                pass
        merged = []
        for waypoint in executed + suffix:
            if not merged or merged[-1] != waypoint:
                merged.append(waypoint)
        if not merged:
            return False
        self._waypoints = tuple(merged)
        self._require_recovery = command.require_recovery
        self._recovery_waypoints = (
            tuple(command.recovery_waypoints) if self._require_recovery else ()
        )
        remaining_waypoints = set(self._waypoints[len(executed) :])
        self._coverage_critical_waypoints = {
            point
            for point in command.coverage_critical_waypoints
            if point in remaining_waypoints
        }
        self._assigned_cells.update(command.assigned_cells)
        self._remaining_cells.update(command.assigned_cells)
        self._released_cells.difference_update(command.assigned_cells)
        self._route_revision = command.route_revision
        self._waypoint_index = min(len(executed), len(self._waypoints))
        self._awaiting_replan = False
        self._reset_waypoint_progress()
        if self._status in {RETURNING, COMPLETED, HOLDING}:
            self._status = ACTIVE
        return True

    def consume_transmit_energy(self, duration_s: float) -> bool:
        if duration_s <= 0:
            return True
        used_wh = self.spec.transmit_power_w * duration_s / 3600.0
        if not self.can_transmit_energy(duration_s):
            return False
        self._energy_wh -= used_wh
        return True

    def can_transmit_energy(self, duration_s: float) -> bool:
        if duration_s <= 0:
            return True
        used_wh = self.spec.transmit_power_w * duration_s / 3600.0
        return self._energy_wh - used_wh >= self.spec.reserve_energy_wh - 1e-9

    def begin_communication_return(self, current_mps: Point2D) -> bool:
        """Return a completed AUV along a verified path to restore connectivity."""
        if self._status != COMPLETED:
            return False
        try:
            route = self._verified_recovery_route(current_mps)
            cost = validate_motion_path(
                route,
                self.spec,
                self._free_space,
                self._energy_wh,
                current_mps=current_mps,
                coverage_distance_m=0.0,
                recovery_points=(self.spec.recovery,),
            )
        except (SimulationError, ValueError):
            return False
        self._waypoints = route
        self._recovery_waypoints = (self.spec.recovery,)
        self._coverage_critical_waypoints.clear()
        self._waypoint_index = self._first_target_index(
            route,
            self._estimated_position,
        )
        self._status = RETURNING
        self._return_allows_redeployment = True
        self._verified_recovery_energy_wh = cost.total_energy_wh
        return True

    def snapshot_for_evaluation(self) -> VehicleEvaluation:
        return VehicleEvaluation(
            vehicle_id=self.spec.id,
            truth_position=self._truth_position,
            estimated_position=self._map_matched_estimated_position(),
            heading_rad=self._heading_rad,
            energy_wh=self._energy_wh,
            status=self._status,
            route_revision=self._route_revision,
            waypoint_index=self._waypoint_index,
            distance_m=self._distance_m,
            transit_distance_m=self._transit_distance_m,
            turn_count=self._turn_count,
            released_cells=tuple(sorted(self._released_cells)),
            require_recovery=self._require_recovery,
        )

    @property
    def route_waypoints(self) -> Tuple[Point2D, ...]:
        return self._waypoints

    @property
    def assigned_cells(self) -> Tuple[CellIndex, ...]:
        return tuple(sorted(self._assigned_cells))

    @property
    def energy_wh(self) -> float:
        return self._energy_wh

    @property
    def status(self) -> str:
        return self._status

    @property
    def initial_route_finished(self) -> bool:
        return self._initial_route_finished

    @property
    def verified_recovery_energy_wh(self) -> float:
        return self._verified_recovery_energy_wh

    @property
    def physical_current_version(self) -> int:
        return self._physical_current_version

    def _target(self) -> Point2D:
        if self._waypoint_index >= len(self._waypoints):
            return None
        return self._waypoints[self._waypoint_index]

    def _map_matched_estimated_position(self) -> Point2D:
        if self._free_space is None:
            return self._estimated_position
        estimated = Point(
            self._estimated_position.x,
            self._estimated_position.y,
        )
        if self._free_space.navigable.contains(estimated):
            return self._estimated_position
        if self._map_match_cache_source == self._estimated_position:
            return self._map_match_cache_result

        matched = nearest_points(self._free_space.navigable, estimated)[0]
        result = Point2D(float(matched.x), float(matched.y))
        if self._grid is not None:
            centers = self._grid.centers[self._grid.navigable_mask]
            if len(centers):
                distances = (
                    (centers[:, 0] - self._estimated_position.x) ** 2
                    + (centers[:, 1] - self._estimated_position.y) ** 2
                )
                for index in distances.argsort():
                    candidate = Point(
                        float(centers[index, 0]),
                        float(centers[index, 1]),
                    )
                    if self._free_space.navigable.contains(candidate):
                        result = Point2D(float(candidate.x), float(candidate.y))
                        break

        self._map_match_cache_source = self._estimated_position
        self._map_match_cache_result = result
        return result

    def _begin_returning(self, *, allow_redeployment: bool = True) -> None:
        self._status = RETURNING
        self._return_allows_redeployment = bool(allow_redeployment)
        start = self._map_matched_estimated_position()
        points = [start]
        if self._grid is not None and self._free_space is not None:
            try:
                points.extend(
                    _safe_connector(
                        start,
                        self.spec.recovery,
                        self._free_space,
                        self._grid,
                        {},
                    )
                )
            except SimulationError:
                direct = LineString(
                    (
                        (start.x, start.y),
                        (self.spec.recovery.x, self.spec.recovery.y),
                    )
                )
                if self._free_space.navigable.covers(direct):
                    points.append(self.spec.recovery)
        elif self._estimated_position != self.spec.recovery:
            points.append(self.spec.recovery)
        self._waypoints = tuple(
            point
            for index, point in enumerate(points)
            if index == 0 or point != points[index - 1]
        )
        self._recovery_waypoints = (self.spec.recovery,)
        self._coverage_critical_waypoints.clear()
        self._waypoint_index = self._first_target_index(
            self._waypoints,
            self._estimated_position,
        )

    def _stop_without_recovery(self) -> None:
        terminal = self._map_matched_estimated_position()
        self._waypoints = (terminal,)
        self._waypoint_index = len(self._waypoints)
        self._recovery_waypoints = ()
        self._coverage_critical_waypoints.clear()
        self._return_allows_redeployment = False
        self._verified_recovery_energy_wh = 0.0
        self._status = COMPLETED

    def _verified_recovery_route(
        self, current_mps: Point2D
    ) -> Tuple[Point2D, ...]:
        start = self._map_matched_estimated_position()
        points = [start]
        if start != self.spec.recovery:
            if self._grid is None or self._free_space is None:
                raise SimulationError(
                    "RECOVERY_ROUTE_UNVERIFIED",
                    "Recovery geometry authority is unavailable",
                )
            points.extend(
                _safe_connector(
                    start,
                    self.spec.recovery,
                    self._free_space,
                    self._grid,
                    {},
                )
            )
        route = tuple(
            point
            for index, point in enumerate(points)
            if index == 0 or point != points[index - 1]
        )
        if len(route) > 1:
            recovery_heading = math.atan2(
                route[-1].y - route[-2].y,
                route[-1].x - route[-2].x,
            )
            route = plan_hybrid_connector(
                Pose2D(start, self._heading_rad),
                Pose2D(self.spec.recovery, recovery_heading),
                self.spec,
                self._free_space,
                current_mps,
                HybridConnectorConfig(
                    spatial_step_m=self._grid.resolution_m,
                    timeout_s=self._recovery_connector_timeout_s,
                ),
            ).points
        if not route or route[-1] != self.spec.recovery:
            raise SimulationError(
                "RECOVERY_ROUTE_UNVERIFIED",
                "Recovery route does not terminate at the recovery point",
            )
        if self._free_space is not None and len(route) > 1:
            geometry = LineString(
                tuple((point.x, point.y) for point in route)
            )
            if not self._free_space.navigable.covers(geometry):
                raise SimulationError(
                    "RECOVERY_ROUTE_UNVERIFIED",
                    "Recovery route leaves navigable free space",
                )
        cost = evaluate_path_cost(
            route, self.spec, current_mps, coverage_distance_m=0.0
        )
        if not math.isfinite(cost.total_energy_wh):
            raise SimulationError(
                "RECOVERY_ROUTE_UNVERIFIED",
                "Recovery route cost is not finite",
            )
        return route

    def _safe_motion_candidate(
        self,
        desired_heading: float,
        nominal_heading: float,
        max_heading_delta: float,
        dt_s: float,
        current: Point2D,
        target: Point2D,
        free_space: FreeSpaceModel,
        blocked_segments,
        minimum_separation_m: float,
    ):
        headings = [nominal_heading]
        headings.extend(
            _wrap_angle(
                self._heading_rad
                + max_heading_delta * (index / 10.0)
            )
            for index in range(-10, 11)
        )
        candidates = []
        for heading in headings:
            delta = abs(_wrap_angle(heading - self._heading_rad))
            if delta > max_heading_delta + 1e-12:
                continue
            candidate = Point2D(
                self._truth_position.x
                + self.spec.speed_mps * math.cos(heading) * dt_s
                + current.x * dt_s,
                self._truth_position.y
                + self.spec.speed_mps * math.sin(heading) * dt_s
                + current.y * dt_s,
            )
            movement = LineString(
                [
                    (self._truth_position.x, self._truth_position.y),
                    (candidate.x, candidate.y),
                ]
            )
            if not free_space.navigable.covers(movement):
                continue
            if any(
                not motion_segments_are_separated(
                    self._truth_position,
                    candidate,
                    other_start,
                    other_end,
                    minimum_separation_m,
                )
                for other_start, other_end in blocked_segments
            ):
                continue
            candidates.append(
                (
                    abs(_wrap_angle(heading - desired_heading)),
                    _distance(candidate, target),
                    delta,
                    heading,
                    candidate,
                )
            )
        if not candidates:
            return None
        selected = min(candidates)
        return selected[3], selected[4]

    def _advance_waypoint_if_close(
        self, free_space: FreeSpaceModel, dt_s: float
    ) -> None:
        if self._status not in {ACTIVE, RETURNING}:
            return
        lookahead = max(
            self.spec.min_turn_radius_m,
            self.spec.speed_mps * dt_s,
        )
        while self._waypoint_index < len(self._waypoints):
            target = self._waypoints[self._waypoint_index]
            target_distance = _distance(self._estimated_position, target)
            has_next_target = self._waypoint_index + 1 < len(self._waypoints)
            close_tolerance = max(0.5, self.spec.speed_mps * dt_s)
            coverage_critical = target in self._coverage_critical_waypoints
            critical_cell_covered = (
                coverage_critical
                and self._grid is not None
                and self._grid.cell_at(target) not in self._remaining_cells
            )
            passed_critical_target = False
            if critical_cell_covered and self._waypoint_index > 0:
                previous = self._waypoints[self._waypoint_index - 1]
                incoming_x = target.x - previous.x
                incoming_y = target.y - previous.y
                passed_critical_target = (
                    (self._estimated_position.x - target.x) * incoming_x
                    + (self._estimated_position.y - target.y) * incoming_y
                    > 0.0
                )
            arrival_tolerance = (
                lookahead
                if has_next_target
                and (not coverage_critical or passed_critical_target)
                else close_tolerance
            )
            if target_distance > arrival_tolerance:
                break
            if has_next_target:
                next_target = self._waypoints[self._waypoint_index + 1]
                shortcut = LineString(
                    [
                        (self._truth_position.x, self._truth_position.y),
                        (next_target.x, next_target.y),
                    ]
                )
                if (
                    target_distance > close_tolerance
                    and not free_space.navigable.covers(shortcut)
                ):
                    break
            self._coverage_critical_waypoints.discard(target)
            self._waypoint_index += 1

    def _waypoint_orbit_detected(
        self,
        target: Point2D,
        heading_change_rad: float,
        dt_s: float,
    ) -> bool:
        distance_m = _distance(self._estimated_position, target)
        if self._progress_target != target:
            self._progress_target = target
            self._progress_checkpoint_distance_m = distance_m
            self._turn_without_progress_rad = 0.0
            return False
        progress_threshold_m = max(0.5, self.spec.speed_mps * dt_s)
        if distance_m <= self._progress_checkpoint_distance_m - progress_threshold_m:
            self._progress_checkpoint_distance_m = distance_m
            self._turn_without_progress_rad = 0.0
        else:
            self._turn_without_progress_rad += abs(heading_change_rad)
        return self._turn_without_progress_rad >= 2.0 * math.pi

    def _reset_waypoint_progress(self) -> None:
        self._progress_target = None
        self._progress_checkpoint_distance_m = math.inf
        self._turn_without_progress_rad = 0.0

    def _hold_for_replan(self) -> None:
        self._release_remaining()
        self._waypoints = self._waypoints[: self._waypoint_index]
        self._waypoint_index = len(self._waypoints)
        self._coverage_critical_waypoints.clear()
        self._escape_heading = None
        self._escape_remaining_m = 0.0
        self._awaiting_replan = True
        self._status = HOLDING
        self._reset_waypoint_progress()

    def _initial_heading(self) -> float:
        if self._waypoint_index >= len(self._waypoints):
            return 0.0
        target = self._waypoints[self._waypoint_index]
        return math.atan2(target.y - self.spec.start.y, target.x - self.spec.start.x)

    def _energy_is_infeasible(
        self,
        current_mps: Point2D,
        *,
        dt_s: float = 0.0,
        localization_sigma_m: float = 0.0,
    ) -> bool:
        """Check the complete active route and recovery with execution costs."""
        position = self._map_matched_estimated_position()
        route_points = []
        for point in (position,) + tuple(
            self._waypoints[self._waypoint_index :]
        ):
            if not route_points or route_points[-1] != point:
                route_points.append(point)
        route_points = tuple(route_points)
        route_distance_m = sum(
            _distance(first, second)
            for first, second in zip(route_points, route_points[1:])
        )
        try:
            route_cost = evaluate_path_cost(
                route_points,
                self.spec,
                current_mps,
                coverage_distance_m=route_distance_m,
                initial_heading_rad=self._heading_rad,
            )
        except (SimulationError, ValueError):
            return True

        recovery_cost_wh = 0.0
        if self._require_recovery:
            route_end = route_points[-1]
            recovery_points = tuple(self._recovery_waypoints)
            if (
                recovery_points
                and recovery_points[0] == route_end
                and recovery_points[-1] == self.spec.recovery
            ):
                recovery_heading = self._heading_rad
                for first, second in zip(route_points, route_points[1:]):
                    if first != second:
                        recovery_heading = math.atan2(
                            second.y - first.y,
                            second.x - first.x,
                        )
                try:
                    recovery_cost_wh = evaluate_path_cost(
                        recovery_points,
                        self.spec,
                        current_mps,
                        coverage_distance_m=0.0,
                        initial_heading_rad=recovery_heading,
                    ).total_energy_wh
                except (SimulationError, ValueError):
                    return True
            else:
                recovery_distance_m = self._safe_recovery_distance(route_end)
                minimum_ground_speed_mps = (
                    self.spec.speed_mps
                    - math.hypot(current_mps.x, current_mps.y)
                )
                if minimum_ground_speed_mps <= 1e-9:
                    return True
                recovery_cost_wh = (
                    recovery_distance_m
                    * self.spec.distance_energy_wh_per_m
                    * self.spec.speed_mps
                    / minimum_ground_speed_mps
                    + math.pi * self.spec.turn_energy_wh_per_rad
                )
        control_dt_s = max(0.0, float(dt_s))
        localization_guard_m = 6.0 * max(
            0.0,
            float(localization_sigma_m),
        )
        execution_guard_wh = (
            (
                self.spec.speed_mps * control_dt_s
                + localization_guard_m
            )
            * self.spec.distance_energy_wh_per_m
            + (
                self.spec.speed_mps
                / self.spec.min_turn_radius_m
                * control_dt_s
                * self.spec.turn_energy_wh_per_rad
            )
            + self.spec.sonar_power_w * control_dt_s / 3600.0
        )
        required = (
            route_cost.total_energy_wh
            + recovery_cost_wh
            + self.spec.reserve_energy_wh
            + execution_guard_wh
        )
        return self._energy_wh <= required

    def _safe_recovery_distance(self, start: Point2D) -> float:
        if start == self.spec.recovery:
            return 0.0
        if start in self._recovery_distance_cache:
            return self._recovery_distance_cache[start]
        if self._grid is None or self._free_space is None:
            distance = _distance(start, self.spec.recovery)
        else:
            try:
                connector = _safe_connector(
                    start,
                    self.spec.recovery,
                    self._free_space,
                    self._grid,
                    {},
                )
            except SimulationError:
                distance = math.inf
            else:
                distance = _polyline_remaining_distance(start, connector, 0)
        self._recovery_distance_cache[start] = distance
        return distance

    def _release_remaining(self) -> None:
        self._released_cells.update(self._remaining_cells)
        self._remaining_cells.clear()

    def _health_severity(self) -> float:
        if self._status == FAULTED:
            return 1.0
        if self._status == RETURNING:
            return 0.8
        if self._status == HOLDING:
            return 0.6
        if self._anomaly_confidence:
            return 0.3
        return 0.0

    def _consume_energy(
        self,
        distance_m: float,
        heading_change_rad: float,
        dt_s: float,
        sonar_enabled: bool,
    ) -> None:
        used = (
            distance_m * self.spec.distance_energy_wh_per_m
            + heading_change_rad * self.spec.turn_energy_wh_per_rad
        )
        if sonar_enabled:
            used += self.spec.sonar_power_w * dt_s / 3600.0
        self._energy_wh = max(0.0, self._energy_wh - used)

    def _step_result(
        self,
        sonar_enabled: bool,
        covered_cells: Iterable[CellIndex],
        distance_m: float,
        before_energy: float,
        observation_quality: float = 0.0,
    ) -> VehicleStepResult:
        return VehicleStepResult(
            status=self._status,
            sonar_enabled=sonar_enabled,
            released_cells=tuple(sorted(self._released_cells)),
            covered_cells=tuple(sorted(covered_cells)),
            distance_m=distance_m,
            energy_used_wh=max(0.0, before_energy - self._energy_wh),
            observation_quality=observation_quality,
        )

    @staticmethod
    def _first_target_index(
        waypoints: Tuple[Point2D, ...], start: Point2D
    ) -> int:
        index = 0
        while index < len(waypoints) and _distance(start, waypoints[index]) <= 1e-8:
            index += 1
        return index


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _distance(first: Point2D, second: Point2D) -> float:
    return math.hypot(second.x - first.x, second.y - first.y)


def motion_segments_are_separated(
    first_start: Point2D,
    first_end: Point2D,
    second_start: Point2D,
    second_end: Point2D,
    minimum_separation_m: float,
) -> bool:
    """Return whether synchronized motion segments keep the required clearance."""
    if not math.isfinite(float(minimum_separation_m)) or minimum_separation_m < 0.0:
        raise ValueError("minimum_separation_m must be finite and nonnegative")
    if minimum_separation_m == 0.0:
        return True
    rx, ry = first_start.x-second_start.x, first_start.y-second_start.y
    vx = first_end.x-first_start.x-second_end.x+second_start.x
    vy = first_end.y-first_start.y-second_end.y+second_start.y
    speed_squared = vx*vx + vy*vy
    closest_time = (max(0., min(1., -(rx*vx+ry*vy)/speed_squared))
                    if speed_squared > 0. else 0.)
    return math.hypot(rx+closest_time*vx, ry+closest_time*vy) + 1e-9 >= minimum_separation_m


def _polyline_remaining_distance(
    position: Point2D,
    waypoints: Tuple[Point2D, ...],
    index: int,
) -> float:
    if index >= len(waypoints):
        return 0.0
    total = _distance(position, waypoints[index])
    total += sum(
        _distance(first, second)
        for first, second in zip(waypoints[index:], waypoints[index + 1 :])
    )
    return total


__all__ = [
    "PathCommand",
    "VehicleRuntime",
    "VehicleStepResult",
    "motion_segments_are_separated",
]
