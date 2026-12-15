"""Deterministic, deadline-aware ARA* over the lazy forward lattice."""

import hashlib
import heapq
import json
import math
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

from shapely.geometry import Point

from .dubins import (
    DubinsPath,
    Pose2D,
    collision_checked_dubins,
    shortest_collision_free_dubins,
)
from .errors import SimulationError
from .geometry import validate_polyline
from .models import Point2D
from .planning_cost import evaluate_path_cost
from .state_lattice import LatticeEdge, LatticeState, LazyForwardLattice


_EPSILON = 1e-12
_TWO_PI = 2.0 * math.pi
_DEADLINE = "INITIAL_PLAN_DEADLINE_EXHAUSTED"
_CONTROL = {"start": 0, "right": -1, "straight": 0, "left": 1}
_NAME = {"L": "left", "S": "straight", "R": "right"}


@dataclass(frozen=True)
class SearchPassDiagnostics:
    weight: float
    expansions: int
    has_incumbent: bool
    incumbent_cost: float


@dataclass(frozen=True)
class LatticeConnectorResult:
    points: Tuple[Point2D, ...]
    length_m: float
    duration_s: float
    propulsion_energy_wh: float
    heading_change_rad: float
    passes: Tuple[SearchPassDiagnostics, ...]
    workspace_type: str
    workspace_id: str
    cache_hit: bool
    reused_expansions: int
    new_expansions: int
    first_incumbent_latency_s: float
    final_latency_s: float
    updated_edge_count: int = 0
    km: float = 0.0


@dataclass(frozen=True)
class _Seed:
    points: Tuple[Point2D, ...]
    travel_s: float
    switch_s: float
    start_heading: float
    end_heading: float


@dataclass(frozen=True)
class _Candidate:
    points: Tuple[Point2D, ...]
    length_m: float
    duration_s: float
    propulsion_energy_wh: float
    heading_change_rad: float


@dataclass(frozen=True)
class _Label:
    parent: Optional["_Label"]
    segment_points: Tuple[Point2D, ...]
    g_cost: float
    switch_cost_s: float
    heading_segment: Tuple[float, float]


class AraStarRegistry:
    """Stateless online connector registry backed by a fresh ARA* search."""

    def __init__(self, lattice=None, weights=(2.5, 2.0, 1.5, 1.0)) -> None:
        if lattice is not None and not isinstance(lattice, LazyForwardLattice):
            raise ValueError("lattice must be a LazyForwardLattice")
        self._default_lattice = lattice
        self._weights = tuple(weights)

    def connect(self, request=None, **kwargs):
        values = dict(kwargs)
        if isinstance(request, Mapping):
            values = {**request, **values}
        elif request is not None:
            for name in (
                "lattice",
                "start_pose",
                "goal_pose",
                "current_mps",
                "weights",
                "prefer_direct_analytic",
                "deadline_monotonic_s",
            ):
                if hasattr(request, name) and name not in values:
                    values[name] = getattr(request, name)
        lattice = values.get("lattice") or self._default_lattice
        try:
            return ara_star_connect(
                lattice,
                values.get("start_pose"),
                values.get("goal_pose"),
                values.get("current_mps"),
                values.get("weights", self._weights),
                prefer_direct_analytic=values.get(
                    "prefer_direct_analytic", True
                ),
                deadline_monotonic_s=values.get("deadline_monotonic_s"),
            )
        except SimulationError as error:
            if error.code != _DEADLINE:
                raise
            details = dict(error.details)
            details.setdefault("cause_code", error.code)
            raise SimulationError(
                "LOCAL_REPLAN_DEADLINE_EXHAUSTED",
                "Online ARA* replanning deadline exhausted",
                details,
            ) from error


def ara_star_connect(lattice, start_pose, goal_pose, current_mps,
                     weights=(2.5, 2.0, 1.5, 1.0), *,
                     prefer_direct_analytic=True, deadline_monotonic_s):
    """Connect exact poses with reusable OPEN/CLOSED/INCONS ARA* passes."""
    weights = _validate_request(lattice, start_pose, goal_pose, current_mps, weights, deadline_monotonic_s)
    started = time.monotonic()
    _check(deadline_monotonic_s, 0)
    if not lattice.free_space.navigable.covers(Point(start_pose.point.x, start_pose.point.y)) or not lattice.free_space.navigable.covers(Point(goal_pose.point.x, goal_pose.point.y)):
        raise SimulationError("INITIAL_CONNECTOR_INFEASIBLE", "Connector endpoint is outside navigable free space")
    direct = (
        _direct_candidate(
            lattice,
            start_pose,
            goal_pose,
            current_mps,
            deadline_monotonic_s=deadline_monotonic_s,
        )
        if prefer_direct_analytic and type(lattice) is LazyForwardLattice
        else None
    )
    if direct is not None:
        first = max(0.0, _check(deadline_monotonic_s, 0) - started)
        passes = (SearchPassDiagnostics(weights[0], 0, True, direct.duration_s),)
        return _result(
            direct,
            passes,
            lattice,
            start_pose,
            goal_pose,
            current_mps,
            weights,
            0,
            first,
            started,
            deadline_monotonic_s,
        )
    seeds, g, switches = _seed_paths(lattice, start_pose, current_mps, deadline_monotonic_s=deadline_monotonic_s)
    if not seeds:
        raise SimulationError("INITIAL_CONNECTOR_INFEASIBLE", "No collision-checked lattice entry path is feasible")
    labels = {}
    for state in sorted(seeds):
        _check(deadline_monotonic_s, 0)
        seed = seeds[state]
        labels[state] = _Label(
            None,
            seed.points,
            g[state],
            switches[state],
            (seed.start_heading, seed.end_heading),
        )
        _check(deadline_monotonic_s, 0)
    open_heap = []
    serial = 0
    for state in sorted(seeds):
        _check(deadline_monotonic_s, 0)
        _push(open_heap, state, g[state], weights[0], goal_pose, lattice, current_mps, serial)
        _check(deadline_monotonic_s, 0)
        serial += 1
    closed, incons, passes, incumbent = set(), set(), [], None
    first_latency = None
    expansions = 0
    for pass_index, weight in enumerate(weights):
        if pass_index:
            try:
                _check(deadline_monotonic_s, expansions)
            except SimulationError:
                if incumbent is None:
                    raise
                return _result(incumbent, passes, lattice, start_pose, goal_pose, current_mps, weights, expansions, first_latency, started, deadline_monotonic_s)
            closed.clear()
            states = _live_open(open_heap, g) | incons
            incons.clear()
            open_heap = []
            for state in sorted(states):
                _push(open_heap, state, g[state], weight, goal_pose, lattice, current_mps, serial)
                serial += 1
        before = expansions
        expired = False
        while open_heap:
            try:
                _check(deadline_monotonic_s, expansions)
            except SimulationError:
                expired = True
                break
            if incumbent is not None and open_heap[0][0] + _EPSILON >= incumbent.duration_s:
                break
            _, pushed_g, _, _, _, _, _, state = heapq.heappop(open_heap)
            if pushed_g > g.get(state, math.inf) + _EPSILON or state in closed:
                continue
            closed.add(state)
            expansions += 1
            try:
                candidate = _terminal_candidate(
                    lattice,
                    start_pose,
                    goal_pose,
                    current_mps,
                    state,
                    labels[state],
                    deadline_monotonic_s=deadline_monotonic_s,
                    expansions=expansions,
                )
            except SimulationError as error:
                if error.code != _DEADLINE:
                    raise
                expired = True
                break
            if candidate is not None and (incumbent is None or candidate.duration_s + _EPSILON < incumbent.duration_s):
                try:
                    now = _check(deadline_monotonic_s, expansions)
                except SimulationError:
                    expired = True
                    break
                incumbent = candidate
                if first_latency is None:
                    first_latency = max(0.0, now - started)
            try:
                _check(deadline_monotonic_s, expansions)
                edges = lattice.successors(state)
                _check(deadline_monotonic_s, expansions)
            except SimulationError as error:
                if error.code != _DEADLINE:
                    raise
                expired = True
                break
            for edge in edges:
                try:
                    _check(deadline_monotonic_s, expansions)
                    edge_cost = _edge_cost(edge, lattice, current_mps)
                    _check(deadline_monotonic_s, expansions)
                except SimulationError as error:
                    if error.code != _DEADLINE:
                        raise
                    expired = True
                    break
                if edge_cost is None:
                    continue
                source_label = labels[state]
                next_cost = source_label.g_cost + edge_cost
                if next_cost + _EPSILON >= g.get(edge.target, math.inf):
                    continue
                g[edge.target] = next_cost
                next_switch_cost = (
                    source_label.switch_cost_s + edge.steering_switch_s
                )
                labels[edge.target] = _extend_label(
                    source_label,
                    edge,
                    g_cost=next_cost,
                    switch_cost_s=next_switch_cost,
                    heading_bins=lattice.heading_bins,
                )
                if edge.target in closed:
                    incons.add(edge.target)
                else:
                    _push(open_heap, edge.target, next_cost, weight, goal_pose, lattice, current_mps, serial)
                    serial += 1
            if expired:
                break
        passes.append(SearchPassDiagnostics(weight, expansions - before, incumbent is not None, incumbent.duration_s if incumbent else math.inf))
        if expired:
            if incumbent is None:
                _raise_deadline(deadline_monotonic_s, expansions)
            return _result(incumbent, passes, lattice, start_pose, goal_pose, current_mps, weights, expansions, first_latency, started, deadline_monotonic_s)
    if incumbent is None:
        raise SimulationError("INITIAL_CONNECTOR_INFEASIBLE", "No fully validated forward lattice connector is feasible")
    return _result(incumbent, passes, lattice, start_pose, goal_pose, current_mps, weights, expansions, first_latency, started, deadline_monotonic_s)


def _direct_candidate(
    lattice,
    start_pose,
    goal_pose,
    current_mps,
    *,
    deadline_monotonic_s,
):
    _check(deadline_monotonic_s, 0)
    path = shortest_collision_free_dubins(
        start_pose,
        goal_pose,
        lattice.vehicle.min_turn_radius_m,
        lattice.sample_step_m,
        lattice.free_space.navigable,
    )
    _check(deadline_monotonic_s, 0)
    if path is None:
        return None
    points = (
        (start_pose.point,)
        if len(path.points) == 1
        else (start_pose.point,) + tuple(path.points[1:-1]) + (goal_pose.point,)
    )
    travel = _validated_travel(
        points,
        start_pose,
        goal_pose,
        lattice,
        current_mps,
        ((start_pose.heading_rad, goal_pose.heading_rad),),
        deadline_monotonic_s,
    )
    _check(deadline_monotonic_s, 0)
    if travel is None:
        return None
    return _Candidate(
        travel[0],
        travel[2],
        travel[1] + _switch_duration("start", _dubins_controls(path)),
        travel[3],
        travel[4],
    )


def _seed_paths(lattice, start_pose, current_mps, *, deadline_monotonic_s):
    grid = lattice.grid
    start_row, start_col = grid.cell_at(start_pose.point)
    reach = int(math.ceil((2.0 * lattice.vehicle.min_turn_radius_m + math.sqrt(2.0) * grid.resolution_m) / grid.resolution_m))
    seeds, costs, switches = {}, {}, {}
    step = _TWO_PI / lattice.heading_bins
    for row in range(max(0, start_row - reach), min(grid.height, start_row + reach + 1)):
        for col in range(max(0, start_col - reach), min(grid.width, start_col + reach + 1)):
            if not grid.navigable_mask[row, col]:
                continue
            for heading_bin in range(lattice.heading_bins):
                _check(deadline_monotonic_s, 0)
                end_heading = heading_bin * step
                path = collision_checked_dubins(start_pose, Pose2D(grid.cell_center(row, col), end_heading), lattice.vehicle.min_turn_radius_m, lattice.sample_step_m, lattice.free_space.navigable)
                _check(deadline_monotonic_s, 0)
                if path is None:
                    continue
                controls = _dubins_controls(path)
                state = LatticeState(row, col, heading_bin, controls[-1] if controls else "start")
                _check(deadline_monotonic_s, 0)
                travel = _validated_travel(tuple(path.points), start_pose, None, lattice, current_mps, ((start_pose.heading_rad, end_heading),), deadline_monotonic_s)
                _check(deadline_monotonic_s, 0)
                if travel is None:
                    continue
                switch = _switch_duration("start", controls)
                total = travel[1] + switch
                if total + _EPSILON < costs.get(state, math.inf):
                    seeds[state] = _Seed(travel[0], travel[1], switch, _normalize(start_pose.heading_rad), _dubins_end_heading(start_pose.heading_rad, path, lattice.vehicle.min_turn_radius_m))
                    costs[state], switches[state] = total, switch
    return seeds, costs, switches


def _terminal_candidate(
    lattice,
    start_pose,
    goal_pose,
    current_mps,
    state,
    label,
    *,
    deadline_monotonic_s,
    expansions,
):
    step = _TWO_PI / lattice.heading_bins
    source_heading = state.heading_bin * step
    source = Pose2D(lattice.grid.cell_center(state.row, state.col), source_heading)
    _check(deadline_monotonic_s, expansions)
    path = collision_checked_dubins(source, goal_pose, lattice.vehicle.min_turn_radius_m, lattice.sample_step_m, lattice.free_space.navigable)
    _check(deadline_monotonic_s, expansions)
    if path is None:
        return None
    try:
        terminal_cost = evaluate_path_cost(
            path.points,
            lattice.vehicle,
            current_mps,
            0.0,
            initial_heading_rad=source_heading,
        )
    except SimulationError as error:
        if error.code == "CURRENT_INFEASIBLE":
            return None
        raise
    _check(deadline_monotonic_s, expansions)
    prefix_points, prefix_segments = _materialize_label(
        label,
        deadline_monotonic_s=deadline_monotonic_s,
        expansions=expansions,
    )
    _check(deadline_monotonic_s, expansions)
    points = _join(prefix_points, path.points)
    _check(deadline_monotonic_s, expansions)
    segments = prefix_segments + (
        (
            source_heading,
            _dubins_end_heading(
                source_heading, path, lattice.vehicle.min_turn_radius_m
            ),
        ),
    )
    _check(deadline_monotonic_s, expansions)
    travel = _validated_travel(
        points,
        start_pose,
        goal_pose,
        lattice,
        current_mps,
        segments,
        deadline_monotonic_s,
    )
    _check(deadline_monotonic_s, expansions)
    if travel is None:
        return None
    return _Candidate(
        travel[0],
        travel[2],
        label.g_cost
        + terminal_cost.duration_s
        + _switch_duration(state.last_primitive, _dubins_controls(path)),
        travel[3],
        travel[4],
    )


def _extend_label(parent, edge, *, g_cost, switch_cost_s, heading_bins):
    source_heading = edge.source.heading_bin * _TWO_PI / heading_bins
    return _Label(
        parent,
        edge.points,
        g_cost,
        switch_cost_s,
        (source_heading, _edge_end_heading(source_heading, edge)),
    )


def _materialize_label(label, *, deadline_monotonic_s, expansions):
    lineage = []
    current = label
    while current is not None:
        _check(deadline_monotonic_s, expansions)
        lineage.append(current)
        _check(deadline_monotonic_s, expansions)
        current = current.parent

    _check(deadline_monotonic_s, expansions)
    lineage.reverse()
    _check(deadline_monotonic_s, expansions)

    points = []
    heading_segments = []
    for item in lineage:
        _check(deadline_monotonic_s, expansions)
        segment = item.segment_points
        if points and segment and _distance(points[-1], segment[0]) <= _EPSILON:
            points[-1] = segment[0]
            points.extend(segment[1:])
        else:
            points.extend(segment)
        heading_segments.append(item.heading_segment)
        _check(deadline_monotonic_s, expansions)

    _check(deadline_monotonic_s, expansions)
    materialized_points = tuple(points)
    _check(deadline_monotonic_s, expansions)
    materialized_segments = tuple(heading_segments)
    _check(deadline_monotonic_s, expansions)
    return materialized_points, materialized_segments


def _validated_travel(points, start_pose, goal_pose, lattice, current_mps, segments, deadline):
    _check(deadline, 0)
    if not points or points[0] != start_pose.point or (goal_pose is not None and points[-1] != goal_pose.point):
        return None
    if not _headings_are_continuous(segments, lattice.sample_step_m, lattice.vehicle.min_turn_radius_m):
        return None
    tolerance = _heading_tolerance(lattice.sample_step_m, lattice.vehicle.min_turn_radius_m)
    if _angle_distance(segments[0][0], start_pose.heading_rad) > tolerance or (goal_pose is not None and _angle_distance(segments[-1][1], goal_pose.heading_rad) > tolerance):
        return None
    if not validate_polyline(points, lattice.free_space.navigable) or not _curvature_is_feasible(points, lattice.vehicle.min_turn_radius_m):
        return None
    try:
        cost = evaluate_path_cost(points, lattice.vehicle, current_mps, 0.0, initial_heading_rad=start_pose.heading_rad)
    except SimulationError as error:
        if error.code == "CURRENT_INFEASIBLE":
            return None
        raise
    _check(deadline, 0)
    return points, cost.duration_s, cost.distance_m, cost.distance_energy_wh, cost.heading_change_rad


def _headings_are_continuous(segments, sample_step_m, radius_m):
    return bool(segments) and all(_angle_distance(first[1], second[0]) <= _heading_tolerance(sample_step_m, radius_m) for first, second in zip(segments, segments[1:]))


def _heading_tolerance(sample_step_m, radius_m):
    return math.asin(min(1.0, sample_step_m / (2.0 * radius_m))) + 64.0 * math.ulp(1.0)


def _curvature_is_feasible(points, minimum_radius_m):
    coordinate_scale = max(
        1.0,
        abs(minimum_radius_m),
        *(abs(value) for point in points for value in (point.x, point.y)),
    )
    tolerance = max(
        1024.0 * math.ulp(coordinate_scale),
        abs(minimum_radius_m) * 2e-12,
    )
    for first, second, third in zip(points, points[1:], points[2:]):
        a, b, c = _distance(first, second), _distance(second, third), _distance(first, third)
        area2 = abs((second.x - first.x) * (third.y - first.y) - (second.y - first.y) * (third.x - first.x))
        if a <= _EPSILON or b <= _EPSILON:
            continue
        if area2 <= _EPSILON:
            if (second.x - first.x) * (third.x - second.x) + (second.y - first.y) * (third.y - second.y) < 0.0:
                return False
            continue
        if a * b * c / (2.0 * area2) + tolerance < minimum_radius_m:
            return False
    return True


def _dubins_end_heading(start_heading, path, radius_m):
    heading = start_heading
    for control, length in zip(path.word, path.segment_lengths_m):
        if control == "L":
            heading += length / radius_m
        elif control == "R":
            heading -= length / radius_m
    return _normalize(heading)


def _edge_end_heading(start_heading, edge):
    heading = start_heading
    for control, radius, length_m in zip(edge.actual_controls, edge.control_radii_m, edge.control_lengths_m):
        if control == "left":
            heading += length_m / radius
        elif control == "right":
            heading -= length_m / radius
    return _normalize(heading)


def _dubins_controls(path: DubinsPath):
    return tuple(_NAME[control] for control, length in zip(path.word, path.segment_lengths_m) if length > 0.0)


def _switch_duration(last, controls):
    total = 0.0
    for control in controls:
        total += 0.25 * abs(_CONTROL[control] - _CONTROL[last])
        last = control
    return total


def _edge_cost(edge, lattice, current_mps):
    try:
        value = edge.cost(lattice.vehicle, current_mps)
    except SimulationError as error:
        if error.code == "CURRENT_INFEASIBLE":
            return None
        raise
    if not math.isfinite(value) or value < 0.0:
        raise SimulationError("COST_INFEASIBLE", "Lattice edge cost is not finite")
    return value


def _push(heap, state, g_cost, weight, goal_pose, lattice, current_mps, serial):
    heapq.heappush(heap, (g_cost + weight * _heuristic(state, goal_pose, lattice, current_mps), g_cost, state.row, state.col, state.heading_bin, state.last_primitive, serial, state))


def _heuristic(state, goal_pose, lattice, current_mps):
    return _distance(lattice.grid.cell_center(state.row, state.col), goal_pose.point) / (lattice.vehicle.speed_mps + math.hypot(current_mps.x, current_mps.y))


def _live_open(heap, costs):
    return {state for _, value, _, _, _, _, _, state in heap if value <= costs.get(state, math.inf) + _EPSILON}


def _join(first, second):
    first_points = tuple(first)
    second_points = tuple(second)
    if (
        first_points
        and second_points
        and _distance(first_points[-1], second_points[0]) <= _EPSILON
    ):
        return first_points[:-1] + second_points
    return first_points + second_points


def _result(incumbent, passes, lattice, start, goal, current, weights, expansions, first, started, deadline):
    try:
        final = _check(deadline, expansions)
    except SimulationError as error:
        final = error.details["observed_monotonic_s"]
    latency = max(0.0, final - started)
    return LatticeConnectorResult(incumbent.points, incumbent.length_m, incumbent.duration_s, incumbent.propulsion_energy_wh, incumbent.heading_change_rad, tuple(passes), "ara-star", _workspace_id(lattice, start, goal, current, weights), False, 0, expansions, first if first is not None else latency, latency)


def _workspace_id(lattice, start, goal, current, weights):
    data = {"authority": lattice.authority.__dict__, "start": (start.point.x.hex(), start.point.y.hex(), start.heading_rad.hex()), "goal": (goal.point.x.hex(), goal.point.y.hex(), goal.heading_rad.hex()), "current": (current.x.hex(), current.y.hex()), "weights": tuple(value.hex() for value in weights)}
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest()


def _validate_request(lattice, start, goal, current, weights, deadline):
    if not isinstance(lattice, LazyForwardLattice):
        raise ValueError("lattice must be a LazyForwardLattice")
    for pose, label in ((start, "start_pose"), (goal, "goal_pose")):
        if not isinstance(pose, Pose2D) or not isinstance(pose.point, Point2D) or not all(math.isfinite(value) for value in (pose.point.x, pose.point.y, pose.heading_rad)):
            raise ValueError(f"{label} must contain finite Pose2D values")
    if not isinstance(current, Point2D) or not all(math.isfinite(value) for value in (current.x, current.y)):
        raise ValueError("current_mps must contain finite Point2D values")
    if isinstance(deadline, bool) or not isinstance(deadline, (int, float)) or not math.isfinite(deadline):
        raise ValueError("deadline_monotonic_s must be finite")
    try:
        values = tuple(weights)
    except TypeError as error:
        raise ValueError("weights must be an ordered finite sequence") from error
    if not values or any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 1.0 for value in values) or any(first <= second for first, second in zip(values, values[1:])):
        raise ValueError("weights must be strictly decreasing finite values no smaller than one")
    return tuple(float(value) for value in values)


def _check(deadline, expansions):
    observed = time.monotonic()
    if observed >= deadline:
        _raise_deadline(deadline, expansions, observed)
    return observed


def _raise_deadline(deadline, expansions, observed=None):
    raise SimulationError(_DEADLINE, "Initial planning deadline exhausted", {"deadline_monotonic_s": deadline, "observed_monotonic_s": time.monotonic() if observed is None else observed, "expansions": expansions})


def _normalize(value):
    return value % _TWO_PI


def _angle_distance(first, second):
    return abs((first - second + math.pi) % _TWO_PI - math.pi)


def _distance(first, second):
    return math.hypot(first.x - second.x, first.y - second.y)
