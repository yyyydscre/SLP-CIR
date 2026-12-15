"""Authority-scoped persistent D* Lite state for online connector repair."""

import hashlib
import heapq
import json
import logging
import math
import time
import weakref
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Dict, Mapping, Optional, Tuple
from shapely.geometry import Point

from .ara_star import LatticeConnectorResult, SearchPassDiagnostics
from .dubins import (
    DubinsPath,
    Pose2D,
    _candidate_specs,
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
_DEADLINE_RESERVE_S = 0.25
_ANALYTIC_DETOUR_BUDGET_FRACTION = 0.6
_MAX_ANALYTIC_DETOUR_BUDGET_S = 0.5
_FORMAL_HISTORIES = ("straight", "left", "right")
_ALL_HISTORIES = ("start",) + _FORMAL_HISTORIES
_CONTROL_VALUE = {"start": 0, "right": -1, "straight": 0, "left": 1}
_DUBINS_CONTROL = {"L": "left", "S": "straight", "R": "right"}
_TERMINAL_FRONTIER_BATCH = 8
_ENTRY_FRONTIER_BATCH = 8
_FRONTIER_BUDGET_FRACTION = 0.35
# A local connector is allowed only a small number of collision-checked
# lattice poses. The diversity-preserving shortlist below stays intact; this
# cap limits the expensive tail so one endpoint cannot consume the complete
# online-replan deadline before another candidate is tried.
_MAX_FRONTIER_CANDIDATES = 64
_MAX_ANALYTIC_DETOUR_POSES = 256
_CACHE_LOG = logging.getLogger("coverage_sim.cache")


@dataclass(frozen=True)
class DStarLiteKey:
    normalized_geometry_hash: str
    grid_fingerprint: str
    vehicle_motion_signature: str
    goal_pose_signature: str
    geometry_revision: int
    physical_current_version: int
    ranking_current_version: int
    planner_configuration_hash: str

    @property
    def topology_key(self) -> Tuple[object, ...]:
        return (
            self.normalized_geometry_hash,
            self.grid_fingerprint,
            self.vehicle_motion_signature,
            self.goal_pose_signature,
            self.geometry_revision,
            self.planner_configuration_hash,
        )


@dataclass(frozen=True)
class DStarLiteResult(LatticeConnectorResult):
    diagnostics: Tuple[str, ...] = ()


@dataclass(frozen=True)
class OnlineConnectorAccounting:
    invocation_count: int = 0
    success_count: int = 0
    failure_count: int = 0
    deadline_exhaustion_count: int = 0
    new_expansion_count: int = 0
    reused_expansion_count: int = 0


_ONLINE_CONNECTOR_ACCOUNTING = weakref.WeakKeyDictionary()


def online_connector_accounting(registry) -> OnlineConnectorAccounting:
    if registry is None:
        return OnlineConnectorAccounting()
    return _ONLINE_CONNECTOR_ACCOUNTING.get(
        registry,
        OnlineConnectorAccounting(),
    )


def _record_online_connector_call(registry, *, result=None, error=None) -> None:
    current = online_connector_accounting(registry)
    _ONLINE_CONNECTOR_ACCOUNTING[registry] = replace(
        current,
        invocation_count=current.invocation_count + 1,
        success_count=current.success_count + int(error is None),
        failure_count=current.failure_count + int(error is not None),
        deadline_exhaustion_count=(
            current.deadline_exhaustion_count
            + int(
                isinstance(error, SimulationError)
                and error.code
                in {
                    "INITIAL_PLAN_DEADLINE_EXHAUSTED",
                    "LOCAL_REPLAN_DEADLINE_EXHAUSTED",
                }
            )
        ),
        new_expansion_count=(
            current.new_expansion_count
            + int(getattr(result, "new_expansions", 0))
        ),
        reused_expansion_count=(
            current.reused_expansion_count
            + int(getattr(result, "reused_expansions", 0))
        ),
    )


@dataclass(frozen=True)
class _AnalyticConnector:
    points: Tuple[Point2D, ...]
    cost_s: float
    start_heading_rad: float
    end_heading_rad: float
    controls: Tuple[str, ...]


@dataclass(frozen=True)
class _ValidatedCandidate:
    points: Tuple[Point2D, ...]
    length_m: float
    duration_s: float
    propulsion_energy_wh: float
    heading_change_rad: float


@dataclass
class _PoseFrontier:
    candidates: Tuple[Tuple[int, int, int], ...]
    cursor: int = 0

    @property
    def exhausted(self) -> bool:
        return self.cursor >= len(self.candidates)


class DStarLiteWorkspace:
    """Persistent D* Lite values over one immutable lattice topology."""

    def __init__(self, key, lattice, start, goal, current_mps) -> None:
        self.key = key
        self.lattice = lattice
        self.start = start
        self.last_start = start
        self.goal = goal
        self.current_mps = current_mps
        self.km = 0.0
        self.g = defaultdict(lambda: math.inf)
        self.rhs = defaultdict(lambda: math.inf)
        self.rhs[goal] = 0.0
        self._open = []
        self._queued = {}
        self._edge_costs = {}
        self.terminal_paths = {}
        self.terminal_frontier = None
        self.expansions = 0
        self.last_entry_state = None
        self.last_route_states = ()
        self._push(goal)

    @property
    def workspace_id(self) -> str:
        encoded = json.dumps(
            self.key.topology_key,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("ascii")
        return hashlib.sha256(encoded).hexdigest()

    def heuristic(self, first, second) -> float:
        return self._heuristic_with_current(first, second, self.current_mps)

    def calculate_key(self, state):
        best = min(self.g.get(state, math.inf), self.rhs.get(state, math.inf))
        return (
            best + self.heuristic(self.start, state) + self.km,
            best,
            stable_state_key(state),
        )

    def move_start(self, new_start) -> None:
        self.km += self.heuristic(self.last_start, new_start)
        self.last_start = new_start
        self.start = new_start

    def is_locally_consistent(self, state) -> bool:
        return state is not None and _equal(
            self.g.get(state, math.inf), self.rhs.get(state, math.inf)
        )

    def install_terminal_paths(self, paths, *, deadline_monotonic_s) -> None:
        _check_deadline(deadline_monotonic_s, self.expansions)
        merged = dict(self.terminal_paths)
        merged.update(paths)
        ordered = dict(sorted(merged.items(), key=lambda item: stable_state_key(item[0])))
        _check_deadline(deadline_monotonic_s, self.expansions)
        for _ in ordered:
            _check_deadline(deadline_monotonic_s, self.expansions)
        self.terminal_paths = ordered
        _check_deadline(deadline_monotonic_s, self.expansions)
        ordered_new_states = sorted(paths, key=stable_state_key)
        _check_deadline(deadline_monotonic_s, self.expansions)
        cold = self.expansions == 0 and not any(
            math.isfinite(value) for value in self.g.values()
        )
        for state in ordered_new_states:
            _check_deadline(deadline_monotonic_s, self.expansions)
            if cold and state != self.goal:
                self.rhs[state] = self.terminal_paths[state].cost_s
                self._queued.pop(state, None)
                if not self.is_locally_consistent(state):
                    self._push(state)
            else:
                self.update_vertex(state, deadline_monotonic_s=deadline_monotonic_s)
            _check_deadline(deadline_monotonic_s, self.expansions)
        _check_deadline(deadline_monotonic_s, self.expansions)

    def update_vertex(self, state, *, deadline_monotonic_s) -> None:
        _check_deadline(deadline_monotonic_s, self.expansions)
        if state != self.goal:
            terminal = self.terminal_paths.get(state)
            value = terminal.cost_s if terminal is not None else math.inf
            for edge in self._successors(state, deadline_monotonic_s):
                cost = self._cost(edge, deadline_monotonic_s)
                value = min(value, cost + self.g.get(edge.target, math.inf))
            self.rhs[state] = value
        self._queued.pop(state, None)
        if not self.is_locally_consistent(state):
            self._push(state)
        _check_deadline(deadline_monotonic_s, self.expansions)

    def compute_shortest_path(
        self,
        *,
        deadline_monotonic_s,
        entry_paths=None,
        max_new_expansions=None,
    ) -> int:
        before = self.expansions
        while True:
            _check_deadline(deadline_monotonic_s, self.expansions)
            top_key = self._peek_key()
            if entry_paths is None:
                if top_key is None:
                    break
                if not (
                    top_key < self.calculate_key(self.start)
                    or not self.is_locally_consistent(self.start)
                ):
                    break
            else:
                selected = self.best_entry(entry_paths)
                if selected is not None:
                    bound = entry_paths[selected].cost_s + self.g.get(
                        selected, math.inf
                    )
                    if (
                        self._entry_open_lower_bound(
                            entry_paths,
                            deadline_monotonic_s=deadline_monotonic_s,
                        )
                        + _EPSILON
                        >= bound
                        and self.is_locally_consistent(selected)
                    ):
                        break
                if top_key is None:
                    for state in sorted(entry_paths, key=stable_state_key):
                        self.update_vertex(
                            state, deadline_monotonic_s=deadline_monotonic_s
                        )
                    top_key = self._peek_key()
                    if top_key is None:
                        break
            old_key, state = self._pop()
            if state is None:
                continue
            new_key = self.calculate_key(state)
            if old_key < new_key[:2]:
                self._push(state)
                continue
            self.expansions += 1
            if self.g.get(state, math.inf) > self.rhs.get(state, math.inf):
                self.g[state] = self.rhs.get(state, math.inf)
                predecessors = self._predecessors(state, deadline_monotonic_s)
                for predecessor in predecessors:
                    self.update_vertex(
                        predecessor,
                        deadline_monotonic_s=deadline_monotonic_s,
                    )
            else:
                self.g[state] = math.inf
                predecessors = self._predecessors(state, deadline_monotonic_s)
                self.update_vertex(
                    state, deadline_monotonic_s=deadline_monotonic_s
                )
                for predecessor in predecessors:
                    self.update_vertex(
                        predecessor,
                        deadline_monotonic_s=deadline_monotonic_s,
                    )
            _check_deadline(deadline_monotonic_s, self.expansions)
            if max_new_expansions is not None and self.expansions - before >= max_new_expansions:
                break
        return self.expansions - before

    def _entry_open_lower_bound(
        self, entry_paths, *, deadline_monotonic_s
    ) -> float:
        """Return a cheap admissible bound for the remaining graph work.

        The exact state/entry cross-product is needlessly expensive during
        online repairs: it sorted thousands of queued states and recomputed
        one heuristic per state on every D* batch.  Both retained graph costs
        and entry connector costs are non-negative, and the motion heuristic
        is non-negative, so their two minima form a valid lower bound.  A
        weaker bound may do more graph work, but it cannot certify an invalid
        route or stop before the exact optimum is locally consistent.
        """
        _check_deadline(deadline_monotonic_s, self.expansions)
        minimum_retained = math.inf
        for state in self._queued:
            _check_deadline(deadline_monotonic_s, self.expansions)
            retained = min(
                self.g.get(state, math.inf), self.rhs.get(state, math.inf)
            )
            minimum_retained = min(minimum_retained, retained)
        minimum_entry = min(
            (connector.cost_s for connector in entry_paths.values()),
            default=math.inf,
        )
        _check_deadline(deadline_monotonic_s, self.expansions)
        if not math.isfinite(minimum_retained) or not math.isfinite(minimum_entry):
            return math.inf
        return minimum_retained + minimum_entry

    def best_entry(self, entry_paths):
        candidates = (
            (
                connector.cost_s + self.g.get(state, math.inf),
                stable_state_key(state),
                state,
            )
            for state, connector in entry_paths.items()
            if math.isfinite(connector.cost_s + self.g.get(state, math.inf))
        )
        return min(candidates, default=(math.inf, (), None))[2]

    def extract_route(self, entry_paths, *, deadline_monotonic_s):
        state = self.best_entry(entry_paths)
        if state is None or not self.is_locally_consistent(state):
            raise SimulationError(
                "LATTICE_CONNECTOR_INFEASIBLE",
                "D* Lite has no locally consistent exact-start relation",
            )
        entry = entry_paths[state]
        points = entry.points
        headings = [(entry.start_heading_rad, entry.end_heading_rad)]
        objective = entry.cost_s
        switch_relations = [("start", entry.controls)]
        states = [state]
        visited = set()
        while state != self.goal:
            _check_deadline(deadline_monotonic_s, self.expansions)
            if state in visited:
                raise SimulationError(
                    "LATTICE_CONNECTOR_INFEASIBLE",
                    "D* Lite extraction encountered a state cycle",
                )
            visited.add(state)
            choices = []
            terminal = self.terminal_paths.get(state)
            if terminal is not None and math.isfinite(terminal.cost_s):
                choices.append((terminal.cost_s, (0,), "terminal", terminal))
            for edge in self._successors(state, deadline_monotonic_s):
                cost = self._cost(edge, deadline_monotonic_s)
                value = cost + self.g.get(edge.target, math.inf)
                if math.isfinite(value):
                    choices.append(
                        (
                            value,
                            (1, stable_state_key(edge.target), edge.primitive),
                            "edge",
                            (edge, cost),
                        )
                    )
            if not choices:
                raise SimulationError(
                    "LATTICE_CONNECTOR_INFEASIBLE",
                    "D* Lite route chain terminates before the exact goal",
                )
            value, _, kind, payload = min(choices, key=lambda item: (item[0], item[1]))
            if not _equal(value, self.g.get(state, math.inf)):
                raise SimulationError(
                    "LATTICE_CONNECTOR_INFEASIBLE",
                    "D* Lite route chain does not realize the retained objective",
                )
            if kind == "terminal":
                points = _join(points, payload.points)
                headings.append((payload.start_heading_rad, payload.end_heading_rad))
                objective += payload.cost_s
                switch_relations.append((state.last_primitive, payload.controls))
                states.append(self.goal)
                state = self.goal
            else:
                edge, cost = payload
                points = _join(points, edge.points)
                start_heading = (
                    edge.source.heading_bin * _TWO_PI / self.lattice.heading_bins
                )
                headings.append(
                    (start_heading, _edge_end_heading(start_heading, edge))
                )
                objective += cost
                switch_relations.append(
                    (edge.source.last_primitive, edge.actual_controls)
                )
                state = edge.target
                states.append(state)
        _check_deadline(deadline_monotonic_s, self.expansions)
        return (
            points,
            tuple(headings),
            objective,
            tuple(switch_relations),
            tuple(states),
        )

    def refresh_physical_current(self, current_mps, *, deadline_monotonic_s) -> int:
        templates = self._template_snapshot(deadline_monotonic_s)
        replacement_costs = {}
        affected = set(self.terminal_paths)
        for state, edges in templates.items():
            for edge in edges:
                _check_deadline(deadline_monotonic_s, self.expansions)
                cost = _edge_cost(edge, self.lattice, current_mps)
                _check_deadline(deadline_monotonic_s, self.expansions)
                replacement_costs[_edge_key(edge)] = cost
                affected.add(edge.source)
                affected.add(edge.target)
        replacement_terminals = {}
        _check_deadline(deadline_monotonic_s, self.expansions)
        ordered_terminals = sorted(
            self.terminal_paths.items(), key=lambda item: stable_state_key(item[0])
        )
        _check_deadline(deadline_monotonic_s, self.expansions)
        for state, connector in ordered_terminals:
            _check_deadline(deadline_monotonic_s, self.expansions)
            cost = _connector_cost(
                connector.points,
                connector.start_heading_rad,
                state.last_primitive,
                connector.controls,
                self.lattice,
                current_mps,
            )
            _check_deadline(deadline_monotonic_s, self.expansions)
            replacement_terminals[state] = replace(connector, cost_s=cost)
        replacement_rhs = dict(self.rhs)
        _check_deadline(deadline_monotonic_s, self.expansions)
        ordered_affected = sorted(affected, key=stable_state_key)
        _check_deadline(deadline_monotonic_s, self.expansions)
        for state in ordered_affected:
            _check_deadline(deadline_monotonic_s, self.expansions)
            if state == self.goal:
                replacement_rhs[state] = 0.0
                continue
            terminal = replacement_terminals.get(state)
            value = terminal.cost_s if terminal is not None else math.inf
            for edge in templates.get(state, ()):
                value = min(
                    value,
                    replacement_costs[_edge_key(edge)]
                    + self.g.get(edge.target, math.inf),
                )
            replacement_rhs[state] = value
        known = set(self.g) | set(replacement_rhs) | set(self._queued) | affected
        replacement_open = []
        replacement_queued = {}
        _check_deadline(deadline_monotonic_s, self.expansions)
        ordered_known = sorted(known, key=stable_state_key)
        _check_deadline(deadline_monotonic_s, self.expansions)
        for state in ordered_known:
            _check_deadline(deadline_monotonic_s, self.expansions)
            if _equal(
                self.g.get(state, math.inf),
                replacement_rhs.get(state, math.inf),
            ):
                continue
            full_key = self._calculate_key_with(state, current_mps, replacement_rhs)
            replacement_queued[state] = full_key[:2]
            heapq.heappush(replacement_open, full_key + (state,))
        _check_deadline(deadline_monotonic_s, self.expansions)
        self.current_mps = current_mps
        self._edge_costs = replacement_costs
        self.terminal_paths = replacement_terminals
        self.rhs = defaultdict(lambda: math.inf, replacement_rhs)
        self._open = replacement_open
        self._queued = replacement_queued
        return len(replacement_costs)

    def _successors(self, state, deadline_monotonic_s):
        _check_deadline(deadline_monotonic_s, self.expansions)
        edges = self.lattice.successors(state)
        _check_deadline(deadline_monotonic_s, self.expansions)
        result = tuple(edges)
        _check_deadline(deadline_monotonic_s, self.expansions)
        return result

    def _predecessors(self, state, deadline_monotonic_s):
        _check_deadline(deadline_monotonic_s, self.expansions)
        if state == self.goal and self.terminal_paths:
            predecessors = tuple(sorted(self.terminal_paths, key=stable_state_key))
        else:
            edges = self.lattice.predecessors(state)
            _check_deadline(deadline_monotonic_s, self.expansions)
            predecessors = tuple(
                edge.source
                for edge in sorted(
                    edges,
                    key=lambda edge: (
                        stable_state_key(edge.source),
                        stable_state_key(edge.target),
                        edge.primitive,
                    ),
                )
            )
        _check_deadline(deadline_monotonic_s, self.expansions)
        return predecessors

    def _cost(self, edge, deadline_monotonic_s):
        key = _edge_key(edge)
        if key not in self._edge_costs:
            _check_deadline(deadline_monotonic_s, self.expansions)
            value = _edge_cost(edge, self.lattice, self.current_mps)
            _check_deadline(deadline_monotonic_s, self.expansions)
            self._edge_costs[key] = value
        return self._edge_costs[key]

    def _template_snapshot(self, deadline_monotonic_s):
        snapshot = {}
        _check_deadline(deadline_monotonic_s, self.expansions)
        if self.lattice.template_provider is not None:
            source_states = sorted(
                {
                    LatticeState(*edge_key[0])
                    for edge_key in self._edge_costs
                },
                key=stable_state_key,
            )
            _check_deadline(deadline_monotonic_s, self.expansions)
            for state in source_states:
                _check_deadline(deadline_monotonic_s, self.expansions)
                snapshot[state] = tuple(self.lattice.successors(state))
                _check_deadline(deadline_monotonic_s, self.expansions)
            return snapshot
        ordered_cache_keys = tuple(sorted(self.lattice._geometry_cache))
        _check_deadline(deadline_monotonic_s, self.expansions)
        for row, col, heading_bin in ordered_cache_keys:
            _check_deadline(deadline_monotonic_s, self.expansions)
            templates = self.lattice._geometry_cache.get(
                (row, col, heading_bin), {}
            )
            for last in _ALL_HISTORIES:
                state = LatticeState(row, col, heading_bin, last)
                edges = []
                for primitive in ("straight", "left", "right"):
                    template = templates.get(primitive)
                    if template is None:
                        continue
                    _check_deadline(deadline_monotonic_s, self.expansions)
                    edge = self.lattice._materialize(template, state)
                    _check_deadline(deadline_monotonic_s, self.expansions)
                    edges.append(edge)
                snapshot[state] = tuple(edges)
            _check_deadline(deadline_monotonic_s, self.expansions)
        _check_deadline(deadline_monotonic_s, self.expansions)
        return snapshot

    def _heuristic_with_current(self, first, second, current_mps):
        first_point = self.lattice.grid.cell_center(first.row, first.col)
        second_point = self.lattice.grid.cell_center(second.row, second.col)
        speed = self.lattice.vehicle.speed_mps + math.hypot(
            current_mps.x, current_mps.y
        )
        return math.hypot(
            first_point.x - second_point.x,
            first_point.y - second_point.y,
        ) / speed

    def _calculate_key_with(self, state, current_mps, rhs):
        best = min(
            self.g.get(state, math.inf), rhs.get(state, math.inf)
        )
        return (
            best
            + self._heuristic_with_current(self.start, state, current_mps)
            + self.km,
            best,
            stable_state_key(state),
        )

    def _push(self, state) -> None:
        full_key = self.calculate_key(state)
        self._queued[state] = full_key[:2]
        heapq.heappush(self._open, full_key + (state,))

    def _peek_key(self):
        while self._open:
            first, second, _, state = self._open[0]
            if self._queued.get(state) == (first, second):
                return (first, second, stable_state_key(state))
            heapq.heappop(self._open)
        return None

    def _pop(self):
        while self._open:
            first, second, _, state = heapq.heappop(self._open)
            if self._queued.get(state) != (first, second):
                continue
            del self._queued[state]
            return (first, second), state
        return (math.inf, math.inf), None


class DStarLiteRegistry:
    """Index persistent workspaces by topology authority, never by start pose."""

    def __init__(self, lattice=None) -> None:
        if lattice is not None and not isinstance(lattice, LazyForwardLattice):
            raise ValueError("lattice must be a LazyForwardLattice")
        self._default_lattice = lattice
        self._by_topology = {}
        self._by_id = {}

    def key_for(self, request=None, **kwargs):
        values = _request_values(request, kwargs)
        lattice = values.get("lattice") or self._default_lattice
        if not isinstance(lattice, LazyForwardLattice):
            raise ValueError("lattice must be a LazyForwardLattice")
        goal_pose = values.get("goal_pose")
        _validate_pose(goal_pose, "goal_pose")
        geometry_revision = values.get("geometry_revision", 0)
        physical = values.get(
            "physical_current_version",
            lattice.authority.physical_current_version,
        )
        ranking = values.get(
            "ranking_current_version",
            lattice.authority.ranking_current_version,
        )
        for label, value in (
            ("geometry_revision", geometry_revision),
            ("physical_current_version", physical),
            ("ranking_current_version", ranking),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{label} must be a nonnegative integer")
        authority = lattice.authority
        return DStarLiteKey(
            authority.normalized_geometry_hash,
            authority.grid_fingerprint,
            authority.vehicle_motion_signature,
            _pose_signature(goal_pose),
            geometry_revision,
            physical,
            ranking,
            authority.planner_configuration_hash,
        )

    def connect(self, request=None, **kwargs):
        connect_started = time.monotonic()
        values = _request_values(request, kwargs)
        lattice = values.get("lattice") or self._default_lattice
        if not isinstance(lattice, LazyForwardLattice):
            raise ValueError("lattice must be a LazyForwardLattice")
        require_precomputed = values.get("require_precomputed_adjacency", False)
        if not isinstance(require_precomputed, bool):
            raise ValueError("require_precomputed_adjacency must be boolean")
        prefer_direct = values.get("prefer_direct_analytic", False)
        if not isinstance(prefer_direct, bool):
            raise ValueError("prefer_direct_analytic must be boolean")
        if require_precomputed and not lattice.has_precomputed_adjacency:
            _CACHE_LOG.warning(
                "CACHE_AUTHORITY_MISS stage=reverse_adjacency_lookup"
            )
            raise SimulationError(
                "LATTICE_CONNECTOR_INFEASIBLE",
                "Proposed online D* requires validated reverse adjacency",
                {"stage": "reverse_adjacency_lookup"},
            )
        start_pose = values.get("start_pose")
        goal_pose = values.get("goal_pose")
        current_mps = values.get("current_mps")
        deadline = values.get("deadline_monotonic_s")
        _validate_pose(start_pose, "start_pose")
        _validate_pose(goal_pose, "goal_pose")
        _validate_current(current_mps)
        _validate_deadline(deadline)
        key = self.key_for(values)
        workspace = self._by_topology.get(key.topology_key)
        cache_hit = workspace is not None
        diagnostics = []
        try:
            start = _snap_endpoint_anchor(lattice, start_pose, deadline)
            snapped_goal = _snap_endpoint_anchor(lattice, goal_pose, deadline)
        except (SimulationError, ValueError) as error:
            if isinstance(error, SimulationError) and error.code == "LOCAL_REPLAN_DEADLINE_EXHAUSTED":
                raise
            raise SimulationError(
                "LATTICE_CONNECTOR_INFEASIBLE",
                "Online connector endpoint is outside navigable lattice space",
                {"cause": str(error)},
            ) from error
        goal = LatticeState(
            snapped_goal.row, snapped_goal.col, snapped_goal.heading_bin, "goal"
        )
        if workspace is None:
            diagnostics.append("CACHE_AUTHORITY_MISS")
            workspace = DStarLiteWorkspace(key, lattice, start, goal, current_mps)
            self._by_topology[key.topology_key] = workspace
            self._by_id[workspace.workspace_id] = workspace
        effective_deadline = deadline - _DEADLINE_RESERVE_S
        _check_deadline(effective_deadline, workspace.expansions)
        reused = workspace.expansions if cache_hit else 0
        updated_edges = 0
        if cache_hit:
            if workspace.lattice is not lattice:
                raise SimulationError(
                    "LATTICE_CONNECTOR_INFEASIBLE",
                    "A topology authority was reused with a different lattice instance",
                )
            if key.physical_current_version != workspace.key.physical_current_version:
                updated_edges = workspace.refresh_physical_current(
                    current_mps, deadline_monotonic_s=effective_deadline
                )
                diagnostics.append("PHYSICAL_CURRENT_REFRESHED")
            elif current_mps != workspace.current_mps:
                raise ValueError(
                    "current_mps change requires physical_current_version change"
                )
            if key.ranking_current_version != workspace.key.ranking_current_version:
                diagnostics.append("RANKING_CURRENT_REFRESHED")
            workspace.key = key
            workspace.move_start(start)
        if prefer_direct:
            direct = _connector_stage_call(
                "analytic_direct",
                _direct_analytic_candidate,
                lattice,
                start_pose,
                goal_pose,
                current_mps,
                deadline_monotonic_s=effective_deadline,
                expansions=workspace.expansions,
            )
            if direct is not None:
                workspace.last_entry_state = None
                workspace.last_route_states = ()
                diagnostics.append("ANALYTIC_DIRECT_VALIDATED")
                finished = _check_deadline(effective_deadline, workspace.expansions)
                latency = max(0.0, finished - connect_started)
                passes = (
                    SearchPassDiagnostics(1.0, 0, True, direct.duration_s),
                )
                return DStarLiteResult(
                    direct.points,
                    direct.length_m,
                    direct.duration_s,
                    direct.propulsion_energy_wh,
                    direct.heading_change_rad,
                    passes,
                    "dstar-lite",
                    workspace.workspace_id,
                    cache_hit,
                    reused,
                    0,
                    latency,
                    latency,
                    updated_edges,
                    workspace.km,
                    tuple(diagnostics),
                )
            detour_started = _check_deadline(
                effective_deadline, workspace.expansions
            )
            detour_budget = min(
                _MAX_ANALYTIC_DETOUR_BUDGET_S,
                (effective_deadline - detour_started)
                * _ANALYTIC_DETOUR_BUDGET_FRACTION,
            )
            detour_deadline = detour_started + detour_budget
            try:
                detour = _connector_stage_call(
                    "analytic_detour",
                    _analytic_obstacle_detour_candidate,
                    lattice,
                    start_pose,
                    goal_pose,
                    current_mps,
                    deadline_monotonic_s=detour_deadline,
                    expansions=workspace.expansions,
                )
            except SimulationError as error:
                observed = time.monotonic()
                if (
                    error.code == "LOCAL_REPLAN_DEADLINE_EXHAUSTED"
                    and observed >= detour_deadline
                    and observed < effective_deadline
                ):
                    diagnostics.append("ANALYTIC_DETOUR_BUDGET_EXHAUSTED")
                    detour = None
                else:
                    raise
            if detour is not None:
                workspace.last_entry_state = None
                workspace.last_route_states = ()
                diagnostics.append("ANALYTIC_OBSTACLE_DETOUR_VALIDATED")
                finished = _check_deadline(effective_deadline, workspace.expansions)
                latency = max(0.0, finished - connect_started)
                passes = (
                    SearchPassDiagnostics(1.0, 0, True, detour.duration_s),
                )
                return DStarLiteResult(
                    detour.points,
                    detour.length_m,
                    detour.duration_s,
                    detour.propulsion_energy_wh,
                    detour.heading_change_rad,
                    passes,
                    "dstar-lite",
                    workspace.workspace_id,
                    cache_hit,
                    reused,
                    0,
                    latency,
                    latency,
                    updated_edges,
                    workspace.km,
                    tuple(diagnostics),
                )
        if _poses_identical(start_pose, goal_pose):
            candidate = _connector_stage_call(
                "final_validation",
                _validate_candidate,
                (start_pose.point,),
                ((start_pose.heading_rad, goal_pose.heading_rad),),
                0.0,
                start_pose,
                goal_pose,
                lattice,
                current_mps,
                switch_relations=(),
                deadline_monotonic_s=effective_deadline,
                expansions=workspace.expansions,
            )
            workspace.last_entry_state = None
            workspace.last_route_states = (workspace.goal,)
            diagnostics.append("DSTAR_ROUTE_VALIDATED")
            finished = _check_deadline(effective_deadline, workspace.expansions)
            latency = max(0.0, finished - connect_started)
            passes = (SearchPassDiagnostics(1.0, 0, True, 0.0),)
            return DStarLiteResult(
                candidate.points,
                candidate.length_m,
                candidate.duration_s,
                candidate.propulsion_energy_wh,
                candidate.heading_change_rad,
                passes,
                "dstar-lite",
                workspace.workspace_id,
                cache_hit,
                reused,
                0,
                latency,
                latency,
                updated_edges,
                workspace.km,
                tuple(diagnostics),
            )
        screening_started = time.monotonic()
        screening_budget_s = (
            effective_deadline - screening_started
        ) * _FRONTIER_BUDGET_FRACTION
        frontier_deadline = min(effective_deadline, screening_started + screening_budget_s)
        if workspace.terminal_frontier is None:
            workspace.terminal_frontier = _connector_stage_call(
                "terminal_frontier",
                _pose_frontier,
                lattice,
                goal_pose,
                reverse=True,
                deadline_monotonic_s=frontier_deadline,
                expansions=workspace.expansions,
            )
        entry_frontier = _connector_stage_call(
            "entry_frontier",
            _pose_frontier,
            lattice,
            start_pose,
            deadline_monotonic_s=frontier_deadline,
            expansions=workspace.expansions,
        )
        entries = {}
        new_expansions = 0
        screening_budget_s -= max(0.0, time.monotonic() - screening_started)
        search_deadline = effective_deadline - min(
            _DEADLINE_RESERVE_S, (effective_deadline - screening_started) * 0.1
        )
        expand_terminal = not workspace.terminal_paths
        expand_entry = True
        while True:
            _check_deadline(effective_deadline, workspace.expansions)
            if (expand_entry or expand_terminal) and screening_budget_s <= 0.0:
                if entries and workspace.terminal_paths and workspace._peek_key() is not None:
                    expand_entry = False
                    expand_terminal = False
                else:
                    raise SimulationError(
                        "LOCAL_REPLAN_DEADLINE_EXHAUSTED",
                        "Exact frontier screening budget exhausted",
                        {
                            "connector_stage": "frontier_screening",
                            "deadline_monotonic_s": time.monotonic(),
                            "observed_monotonic_s": time.monotonic(),
                            "entry_frontier_cursor": entry_frontier.cursor,
                            "entry_frontier_candidate_count": len(entry_frontier.candidates),
                            "terminal_frontier_cursor": workspace.terminal_frontier.cursor,
                        },
                    )
            if expand_entry:
                stage_started = time.monotonic()
                new_entries, next_cursor = _connector_stage_call(
                    "entry_paths",
                    _entry_paths,
                    lattice,
                    start_pose,
                    current_mps,
                    entry_frontier,
                    deadline_monotonic_s=effective_deadline,
                    screening_deadline_monotonic_s=min(
                        effective_deadline, stage_started + max(0.0, screening_budget_s)
                    ),
                    expansions=workspace.expansions,
                )
                _merge_entry_paths(entries, new_entries)
                _check_deadline(effective_deadline, workspace.expansions)
                entry_frontier.cursor = next_cursor
                screening_budget_s -= max(0.0, time.monotonic() - stage_started)
                expand_entry = False
                if not entries and entry_frontier.exhausted:
                    raise SimulationError(
                        "LATTICE_CONNECTOR_INFEASIBLE",
                        "No exact-start forward connector reaches the lattice",
                    )
            if expand_terminal:
                stage_started = time.monotonic()
                terminals, next_cursor = _connector_stage_call(
                    "terminal_paths",
                    _terminal_paths,
                    lattice,
                    goal_pose,
                    current_mps,
                    workspace.terminal_frontier,
                    deadline_monotonic_s=effective_deadline,
                    # Until all entry poses have had a chance, one terminal
                    # attempt yields to the next entry even if it was slow.
                    max_attempts=(1 if not entry_frontier.exhausted else _TERMINAL_FRONTIER_BATCH),
                    screening_deadline_monotonic_s=min(
                        effective_deadline, stage_started + max(0.0, screening_budget_s)
                    ),
                    expansions=workspace.expansions,
                )
                _connector_stage_call(
                    "terminal_install",
                    workspace.install_terminal_paths,
                    terminals,
                    deadline_monotonic_s=effective_deadline,
                )
                workspace.terminal_frontier.cursor = next_cursor
                screening_budget_s -= max(0.0, time.monotonic() - stage_started)
                expand_terminal = False
            if entries and workspace.terminal_paths:
                before_search = workspace.expansions
                try:
                    _connector_stage_call(
                        "graph_search",
                        workspace.compute_shortest_path,
                        deadline_monotonic_s=search_deadline,
                        entry_paths=entries,
                        max_new_expansions=32,
                    )
                except SimulationError as error:
                    selected = workspace.best_entry(entries)
                    if error.code != "LOCAL_REPLAN_DEADLINE_EXHAUSTED":
                        raise
                    if (
                        selected is not None
                        and workspace.is_locally_consistent(selected)
                        and time.monotonic() < effective_deadline
                    ):
                        # A finite g value alone cannot authorize publication:
                        # extraction and every physical gate still run below.
                        diagnostics.append("DSTAR_IMPROVEMENT_BUDGET_EXHAUSTED")
                    else:
                        raise
                new_expansions += workspace.expansions - before_search
                selected = workspace.best_entry(entries)
                if selected is not None and workspace.is_locally_consistent(selected):
                    break
            _check_deadline(effective_deadline, workspace.expansions)
            # Widen both ends together. A rejected first entry must not force
            # a full terminal scan before another start relation is attempted.
            expand_terminal = not workspace.terminal_frontier.exhausted
            expand_entry = not entry_frontier.exhausted
            if expand_terminal or expand_entry:
                continue
            if entries and workspace.terminal_paths and workspace._peek_key() is not None:
                continue
            if not entries:
                raise SimulationError(
                    "LATTICE_CONNECTOR_INFEASIBLE",
                    "No exact-start forward connector reaches the lattice",
                )
            raise SimulationError(
                "LATTICE_CONNECTOR_INFEASIBLE",
                "No D* Lite route reaches the exact goal",
            )
        (
            points,
            headings,
            objective,
            switch_relations,
            route_states,
        ) = _connector_stage_call(
            "route_extraction",
            workspace.extract_route,
            entries,
            deadline_monotonic_s=effective_deadline,
        )
        candidate = _connector_stage_call(
            "final_validation",
            _validate_candidate,
            points,
            headings,
            objective,
            start_pose,
            goal_pose,
            lattice,
            current_mps,
            switch_relations=switch_relations,
            deadline_monotonic_s=effective_deadline,
            expansions=workspace.expansions,
        )
        workspace.last_entry_state = route_states[0]
        workspace.last_route_states = route_states
        diagnostics.append("DSTAR_ROUTE_VALIDATED")
        finished = _check_deadline(effective_deadline, workspace.expansions)
        latency = max(0.0, finished - connect_started)
        passes = (
            SearchPassDiagnostics(1.0, new_expansions, True, candidate.duration_s),
        )
        return DStarLiteResult(
            candidate.points,
            candidate.length_m,
            candidate.duration_s,
            candidate.propulsion_energy_wh,
            candidate.heading_change_rad,
            passes,
            "dstar-lite",
            workspace.workspace_id,
            cache_hit,
            reused,
            new_expansions,
            latency,
            latency,
            updated_edges,
            workspace.km,
            tuple(diagnostics),
        )

    def workspace(self, workspace_id):
        return self._by_id[workspace_id]


def connect_online(
    lattice,
    start_pose,
    goal_pose,
    current_mps,
    *,
    registry,
    geometry_revision=0,
    physical_current_version=None,
    ranking_current_version=None,
    weights=(2.5, 2.0, 1.5, 1.0),
    require_precomputed_adjacency=False,
    prefer_direct_analytic=False,
    deadline_monotonic_s,
):
    values = {
        "lattice": lattice,
        "start_pose": start_pose,
        "goal_pose": goal_pose,
        "current_mps": current_mps,
        "geometry_revision": geometry_revision,
        "weights": weights,
        "require_precomputed_adjacency": require_precomputed_adjacency,
        "prefer_direct_analytic": prefer_direct_analytic,
        "deadline_monotonic_s": deadline_monotonic_s,
    }
    if physical_current_version is not None:
        values["physical_current_version"] = physical_current_version
    if ranking_current_version is not None:
        values["ranking_current_version"] = ranking_current_version
    try:
        result = registry.connect(values)
    except Exception as error:
        _record_online_connector_call(registry, error=error)
        raise
    _record_online_connector_call(registry, result=result)
    return result


def _connector_stage_call(stage, operation, *args, **kwargs):
    try:
        return operation(*args, **kwargs)
    except SimulationError as error:
        error.details.setdefault("connector_stage", stage)
        if (
            stage == "entry_paths"
            and len(args) > 3
            and isinstance(args[3], _PoseFrontier)
        ):
            frontier = args[3]
            error.details.setdefault("entry_frontier_cursor", frontier.cursor)
            error.details.setdefault(
                "entry_frontier_candidate_count", len(frontier.candidates)
            )
        raise


def _direct_analytic_candidate(
    lattice,
    start_pose,
    goal_pose,
    current_mps,
    *,
    deadline_monotonic_s,
    expansions,
):
    _check_deadline(deadline_monotonic_s, expansions)
    path = shortest_collision_free_dubins(
        start_pose,
        goal_pose,
        lattice.vehicle.min_turn_radius_m,
        lattice.sample_step_m,
        lattice.free_space.navigable,
    )
    _check_deadline(deadline_monotonic_s, expansions)
    if path is None:
        return None
    points = _exact_connector_points(path.points, start_pose.point, goal_pose.point)
    controls = _dubins_controls(path)
    objective = _connector_cost(
        points,
        start_pose.heading_rad,
        "start",
        controls,
        lattice,
        current_mps,
    )
    _check_deadline(deadline_monotonic_s, expansions)
    if not math.isfinite(objective):
        return None
    end_heading = _dubins_end_heading(
        start_pose.heading_rad,
        path,
        lattice.vehicle.min_turn_radius_m,
    )
    try:
        return _validate_candidate(
            points,
            ((start_pose.heading_rad, end_heading),),
            objective,
            start_pose,
            goal_pose,
            lattice,
            current_mps,
            switch_relations=(("start", controls),),
            deadline_monotonic_s=deadline_monotonic_s,
            expansions=expansions,
        )
    except SimulationError as error:
        if error.code != "LATTICE_CONNECTOR_INFEASIBLE":
            raise
        return None


def _analytic_obstacle_detour_candidate(
    lattice,
    start_pose,
    goal_pose,
    current_mps,
    *,
    deadline_monotonic_s,
    expansions,
):
    best = None
    try:
        for ranked in _validated_analytic_detour_candidates(
            lattice, start_pose, goal_pose, current_mps,
            deadline_monotonic_s=deadline_monotonic_s,
            expansions=expansions,
        ):
            if best is None or ranked[:2] < best[:2]:
                best = ranked
    except SimulationError as error:
        if error.code != "LOCAL_REPLAN_DEADLINE_EXHAUSTED" or best is None:
            raise
        # Only candidates that completed every hard gate are yielded. A
        # later relay cutoff cannot revoke an already validated incumbent.
    return None if best is None else best[2]


def _validated_analytic_detour_candidates(
    lattice, start_pose, goal_pose, current_mps, *, deadline_monotonic_s, expansions
):
    for relay_key, relay_pose in _analytic_detour_relay_poses(
        lattice, start_pose, goal_pose,
        deadline_monotonic_s=deadline_monotonic_s,
        expansions=expansions,
    ):
        _check_deadline(deadline_monotonic_s, expansions)
        first = shortest_collision_free_dubins(
            start_pose,
            relay_pose,
            lattice.vehicle.min_turn_radius_m,
            lattice.sample_step_m,
            lattice.free_space.navigable,
        )
        _check_deadline(deadline_monotonic_s, expansions)
        if first is None:
            continue
        second = shortest_collision_free_dubins(
            relay_pose,
            goal_pose,
            lattice.vehicle.min_turn_radius_m,
            lattice.sample_step_m,
            lattice.free_space.navigable,
        )
        _check_deadline(deadline_monotonic_s, expansions)
        if second is None:
            continue
        first_controls = _dubins_controls(first)
        second_controls = _dubins_controls(second)
        first_points = _exact_connector_points(
            first.points, start_pose.point, relay_pose.point
        )
        second_points = _exact_connector_points(
            second.points, relay_pose.point, goal_pose.point
        )
        points = _join(first_points, second_points)
        controls = first_controls + second_controls
        objective = _connector_cost(
            points,
            start_pose.heading_rad,
            "start",
            controls,
            lattice,
            current_mps,
        )
        _check_deadline(deadline_monotonic_s, expansions)
        if not math.isfinite(objective):
            continue
        first_end = _dubins_end_heading(
            start_pose.heading_rad,
            first,
            lattice.vehicle.min_turn_radius_m,
        )
        second_end = _dubins_end_heading(
            relay_pose.heading_rad,
            second,
            lattice.vehicle.min_turn_radius_m,
        )
        last_first = first_controls[-1] if first_controls else "start"
        try:
            candidate = _validate_candidate(
                points,
                (
                    (start_pose.heading_rad, first_end),
                    (relay_pose.heading_rad, second_end),
                ),
                objective,
                start_pose,
                goal_pose,
                lattice,
                current_mps,
                switch_relations=(
                    ("start", first_controls),
                    (last_first, second_controls),
                ),
                deadline_monotonic_s=deadline_monotonic_s,
                expansions=expansions,
            )
        except SimulationError as error:
            if error.code != "LATTICE_CONNECTOR_INFEASIBLE":
                raise
            continue
        yield (candidate.duration_s, relay_key, candidate)


def _analytic_detour_relay_poses(
    lattice, start_pose, goal_pose, *, deadline_monotonic_s=math.inf, expansions=0
):
    _check_deadline(deadline_monotonic_s, expansions)
    components = getattr(
        lattice.free_space.navigable,
        "geoms",
        (lattice.free_space.navigable,),
    )
    rings = []
    for component_index, component in enumerate(components):
        _check_deadline(deadline_monotonic_s, expansions)
        for ring_index, ring in enumerate(component.interiors):
            _check_deadline(deadline_monotonic_s, expansions)
            rings.append((0, component_index, ring_index, ring, False))
    if not rings:
        rings = [
            (1, component_index, 0, component.exterior, True)
            for component_index, component in enumerate(components)
        ]

    relay_points = {}
    offset_m = max(
        lattice.vehicle.min_turn_radius_m,
        2.0 * lattice.grid.resolution_m,
    )
    for ring_kind, component_index, ring_index, ring, move_inward in rings:
        _check_deadline(deadline_monotonic_s, expansions)
        center = ring.centroid
        for vertex_index, (vertex_x, vertex_y) in enumerate(ring.coords[:-1]):
            _check_deadline(deadline_monotonic_s, expansions)
            delta_x = center.x - vertex_x if move_inward else vertex_x - center.x
            delta_y = center.y - vertex_y if move_inward else vertex_y - center.y
            magnitude = math.hypot(delta_x, delta_y)
            if magnitude <= _EPSILON:
                continue
            target = Point2D(
                vertex_x + offset_m * delta_x / magnitude,
                vertex_y + offset_m * delta_y / magnitude,
            )
            cell = _nearest_navigable_cell(
                lattice, target, deadline_monotonic_s=deadline_monotonic_s, expansions=expansions
            )
            if cell is None:
                continue
            row, col = cell
            vertex_key = (
                ring_kind,
                component_index,
                ring_index,
                float(vertex_x).hex(),
                float(vertex_y).hex(),
                vertex_index,
                row,
                col,
            )
            previous = relay_points.get((row, col))
            if previous is None or vertex_key < previous:
                relay_points[(row, col)] = vertex_key

    ranked = []
    for (row, col), vertex_key in relay_points.items():
        _check_deadline(deadline_monotonic_s, expansions)
        point = lattice.grid.cell_center(row, col)
        lower_bound = _distance(start_pose.point, point) + _distance(
            point, goal_pose.point
        )
        for heading_bin in range(lattice.heading_bins):
            _check_deadline(deadline_monotonic_s, expansions)
            heading = heading_bin * _TWO_PI / lattice.heading_bins
            relay_key = (lower_bound, vertex_key, heading_bin)
            ranked.append((relay_key, Pose2D(point, heading)))
    ranked.sort(key=lambda item: item[0])
    _check_deadline(deadline_monotonic_s, expansions)
    return tuple(ranked[:_MAX_ANALYTIC_DETOUR_POSES])


def _snap_endpoint_anchor(lattice, pose, deadline):
    """Choose a graph anchor without moving the exact continuous endpoint."""
    try:
        return lattice.snap_pose(pose)
    except (SimulationError, ValueError):
        if not lattice.free_space.navigable.covers(Point(pose.point.x, pose.point.y)):
            raise
        cell = _nearest_navigable_cell(lattice, pose.point,
                                      deadline_monotonic_s=deadline)
        if cell is None:
            raise
        return lattice.snap_pose(Pose2D(lattice.grid.cell_center(*cell), pose.heading_rad))


def _nearest_navigable_cell(lattice, target, *, deadline_monotonic_s=math.inf, expansions=0):
    _check_deadline(deadline_monotonic_s, expansions)
    grid = lattice.grid
    approximate_col = int(
        round((target.x - grid.origin_x) / grid.resolution_m - 0.5)
    )
    approximate_row = int(
        round((target.y - grid.origin_y) / grid.resolution_m - 0.5)
    )
    reach = max(
        2,
        int(math.ceil(lattice.vehicle.min_turn_radius_m / grid.resolution_m)),
    )
    candidates = []
    for row in range(approximate_row - reach, approximate_row + reach + 1):
        _check_deadline(deadline_monotonic_s, expansions)
        if not 0 <= row < grid.height:
            continue
        for col in range(approximate_col - reach, approximate_col + reach + 1):
            _check_deadline(deadline_monotonic_s, expansions)
            if not 0 <= col < grid.width or not grid.navigable_mask[row, col]:
                continue
            point = grid.cell_center(row, col)
            candidates.append((_distance(point, target), row, col))
    if not candidates:
        return None
    _, row, col = min(candidates)
    return row, col


def stable_state_key(state):
    return (state.row, state.col, state.heading_bin, state.last_primitive)


def _pose_frontier(
    lattice, pose, *, deadline_monotonic_s, expansions, reverse=False
):
    _check_deadline(deadline_monotonic_s, expansions)
    candidates = _nearby_poses(
        lattice,
        pose,
        deadline_monotonic_s=deadline_monotonic_s,
        expansions=expansions,
        reverse=reverse,
    )
    _check_deadline(deadline_monotonic_s, expansions)
    return _PoseFrontier(tuple(candidates))


def _terminal_paths(
    lattice,
    goal_pose,
    current_mps,
    frontier,
    *,
    deadline_monotonic_s,
    expansions,
    screening_deadline_monotonic_s=math.inf,
    max_attempts=_TERMINAL_FRONTIER_BATCH,
):
    paths = {}
    attempted_poses = 0
    next_cursor = frontier.cursor
    while next_cursor < len(frontier.candidates):
        _check_deadline(deadline_monotonic_s, expansions)
        if time.monotonic() >= screening_deadline_monotonic_s:
            break
        row, col, heading_bin = frontier.candidates[next_cursor]
        attempted_poses += 1
        heading = heading_bin * _TWO_PI / lattice.heading_bins
        _check_deadline(deadline_monotonic_s, expansions)
        source = Pose2D(lattice.grid.cell_center(row, col), heading)
        _check_deadline(deadline_monotonic_s, expansions)
        path = collision_checked_dubins(
            source,
            goal_pose,
            lattice.vehicle.min_turn_radius_m,
            lattice.sample_step_m,
            lattice.free_space.navigable,
        )
        _check_deadline(deadline_monotonic_s, expansions)
        if time.monotonic() >= screening_deadline_monotonic_s:
            break
        if path is None:
            next_cursor += 1
            if attempted_poses >= max_attempts:
                break
            continue
        controls = _dubins_controls(path)
        end_heading = _dubins_end_heading(
            heading, path, lattice.vehicle.min_turn_radius_m
        )
        _check_deadline(deadline_monotonic_s, expansions)
        points = _exact_connector_points(
            path.points, source.point, goal_pose.point
        )
        _check_deadline(deadline_monotonic_s, expansions)
        for history in _ALL_HISTORIES:
            if time.monotonic() >= screening_deadline_monotonic_s:
                return paths, next_cursor
            state = LatticeState(row, col, heading_bin, history)
            _check_deadline(deadline_monotonic_s, expansions)
            cost = _connector_cost(
                points,
                heading,
                history,
                controls,
                lattice,
                current_mps,
            )
            _check_deadline(deadline_monotonic_s, expansions)
            paths[state] = _AnalyticConnector(
                points, cost, heading, end_heading, controls
            )
            _check_deadline(deadline_monotonic_s, expansions)
        next_cursor += 1
        if attempted_poses >= max_attempts:
            break
    return paths, next_cursor


def _entry_paths(
    lattice,
    start_pose,
    current_mps,
    frontier,
    *,
    deadline_monotonic_s,
    expansions,
    screening_deadline_monotonic_s=math.inf,
):
    paths = {}
    attempted_poses = 0
    next_cursor = frontier.cursor
    while next_cursor < len(frontier.candidates):
        _check_deadline(deadline_monotonic_s, expansions)
        if time.monotonic() >= screening_deadline_monotonic_s:
            break
        row, col, heading_bin = frontier.candidates[next_cursor]
        next_cursor += 1
        attempted_poses += 1
        heading = heading_bin * _TWO_PI / lattice.heading_bins
        _check_deadline(deadline_monotonic_s, expansions)
        target = Pose2D(lattice.grid.cell_center(row, col), heading)
        _check_deadline(deadline_monotonic_s, expansions)
        path = shortest_collision_free_dubins(
            start_pose,
            target,
            lattice.vehicle.min_turn_radius_m,
            lattice.sample_step_m,
            lattice.free_space.navigable,
        )
        _check_deadline(deadline_monotonic_s, expansions)
        if time.monotonic() >= screening_deadline_monotonic_s:
            return paths, frontier.cursor
        if path is None:
            if attempted_poses >= _ENTRY_FRONTIER_BATCH:
                break
            continue
        controls = _dubins_controls(path)
        state = LatticeState(
            row, col, heading_bin, controls[-1] if controls else "start"
        )
        _check_deadline(deadline_monotonic_s, expansions)
        points = _exact_connector_points(
            path.points, start_pose.point, target.point
        )
        _check_deadline(deadline_monotonic_s, expansions)
        cost = _connector_cost(
            points,
            start_pose.heading_rad,
            "start",
            controls,
            lattice,
            current_mps,
        )
        _check_deadline(deadline_monotonic_s, expansions)
        if not math.isfinite(cost):
            if attempted_poses >= _ENTRY_FRONTIER_BATCH:
                break
            continue
        connector = _AnalyticConnector(
            points,
            cost,
            start_pose.heading_rad,
            _dubins_end_heading(
                start_pose.heading_rad, path, lattice.vehicle.min_turn_radius_m
            ),
            controls,
        )
        previous = paths.get(state)
        if previous is None or connector.cost_s + _EPSILON < previous.cost_s:
            paths[state] = connector
        _check_deadline(deadline_monotonic_s, expansions)
        if attempted_poses >= _ENTRY_FRONTIER_BATCH:
            break
    return paths, next_cursor


def _merge_entry_paths(paths, additions):
    for state, connector in additions.items():
        previous = paths.get(state)
        if previous is None or connector.cost_s + _EPSILON < previous.cost_s:
            paths[state] = connector


def _nearby_poses(
    lattice, pose, *, deadline_monotonic_s=None, expansions=0, reverse=False
):
    if deadline_monotonic_s is not None:
        _check_deadline(deadline_monotonic_s, expansions)
    row, col = lattice.grid.cell_at(pose.point)
    if deadline_monotonic_s is not None:
        _check_deadline(deadline_monotonic_s, expansions)
    reach = int(
        math.ceil(
            (
                2.0 * lattice.vehicle.min_turn_radius_m
                + math.sqrt(2.0) * lattice.grid.resolution_m
            )
            / lattice.grid.resolution_m
        )
    )
    candidates = []
    for candidate_row in range(
        max(0, row - reach), min(lattice.grid.height, row + reach + 1)
    ):
        if deadline_monotonic_s is not None:
            _check_deadline(deadline_monotonic_s, expansions)
        for candidate_col in range(
            max(0, col - reach), min(lattice.grid.width, col + reach + 1)
        ):
            if not lattice.grid.navigable_mask[candidate_row, candidate_col]:
                continue
            point = lattice.grid.cell_center(candidate_row, candidate_col)
            if deadline_monotonic_s is not None:
                _check_deadline(deadline_monotonic_s, expansions)
            for heading_bin in range(lattice.heading_bins):
                if deadline_monotonic_s is not None:
                    _check_deadline(deadline_monotonic_s, expansions)
                distance = _distance(point, pose.point)
                heading_delta = _angle_distance(
                    heading_bin * _TWO_PI / lattice.heading_bins,
                    pose.heading_rad,
                )
                target = Pose2D(point, heading_bin * _TWO_PI / lattice.heading_bins)
                dubins_bound = 0.0 if _poses_identical(pose, target) else min(
                    item[0] for item in _candidate_specs(
                        target if reverse else pose,
                        pose if reverse else target,
                        lattice.vehicle.min_turn_radius_m,
                    )
                )
                candidates.append(
                    (
                        dubins_bound,
                        distance,
                        heading_delta,
                        candidate_row,
                        candidate_col,
                        heading_bin,
                    )
                )
    if deadline_monotonic_s is not None:
        _check_deadline(deadline_monotonic_s, expansions)
    ordered = sorted(candidates)
    if deadline_monotonic_s is not None:
        _check_deadline(deadline_monotonic_s, expansions)
    result = tuple(
        (candidate_row, candidate_col, heading_bin)
        for _, _, _, candidate_row, candidate_col, heading_bin in ordered
    )
    # Preserve the best eight bounds, then expose the best member of every
    # position/heading sector. The center gets its own sector: nearby turns
    # must not disappear behind many cheap, similarly aligned distant poses.
    shortlist = list(result[:8])
    selected = set(shortlist)
    sectors = set()
    for candidate_row, candidate_col, heading_bin in result:
        if deadline_monotonic_s is not None:
            _check_deadline(deadline_monotonic_s, expansions)
        if (candidate_row, candidate_col) == (row, col):
            position_sector = 4
        else:
            point = lattice.grid.cell_center(candidate_row, candidate_col)
            position_sector = int(
                (math.atan2(point.y - pose.point.y, point.x - pose.point.x) % _TWO_PI)
                * 4 / _TWO_PI
            )
        sector = (position_sector, heading_bin * 4 // lattice.heading_bins)
        candidate = (candidate_row, candidate_col, heading_bin)
        if sector not in sectors:
            sectors.add(sector)
            if candidate not in selected:
                shortlist.append(candidate)
                selected.add(candidate)
    # Keep the exact connector bounded: the first items are ordered by a
    # Dubins lower bound, while the sector representatives preserve local
    # position/heading diversity.  Enumerating the full neighborhood here
    # turns every online repair into thousands of expensive collision checks.
    result = tuple(shortlist) + tuple(item for item in result if item not in selected)
    result = result[:_MAX_FRONTIER_CANDIDATES]
    if deadline_monotonic_s is not None:
        _check_deadline(deadline_monotonic_s, expansions)
    return result


def _validate_candidate(
    points,
    headings,
    objective_s,
    start_pose,
    goal_pose,
    lattice,
    current_mps,
    *,
    switch_relations=(),
    deadline_monotonic_s,
    expansions,
):
    _check_deadline(deadline_monotonic_s, expansions)
    if not points or points[0] != start_pose.point or points[-1] != goal_pose.point:
        raise SimulationError(
            "LATTICE_CONNECTOR_INFEASIBLE",
            "D* Lite candidate does not preserve exact endpoints",
        )
    continuous_headings = _headings_are_continuous(
        headings, lattice.sample_step_m, lattice.vehicle.min_turn_radius_m
    )
    _check_deadline(deadline_monotonic_s, expansions)
    if not continuous_headings:
        raise SimulationError(
            "LATTICE_CONNECTOR_INFEASIBLE",
            "D* Lite candidate has a discontinuous heading splice",
        )
    tolerance = _heading_tolerance(
        lattice.sample_step_m, lattice.vehicle.min_turn_radius_m
    )
    if (
        _angle_distance(headings[0][0], start_pose.heading_rad) > tolerance
        or _angle_distance(headings[-1][1], goal_pose.heading_rad) > tolerance
    ):
        raise SimulationError(
            "LATTICE_CONNECTOR_INFEASIBLE",
            "D* Lite candidate does not preserve exact endpoint headings",
        )
    _check_deadline(deadline_monotonic_s, expansions)
    valid_geometry = validate_polyline(points, lattice.free_space.navigable)
    _check_deadline(deadline_monotonic_s, expansions)
    valid_curvature = _curvature_is_feasible(
        points, lattice.vehicle.min_turn_radius_m
    )
    _check_deadline(deadline_monotonic_s, expansions)
    if not valid_geometry or not valid_curvature:
        raise SimulationError(
            "LATTICE_CONNECTOR_INFEASIBLE",
            "D* Lite candidate failed final geometry validation",
        )
    _check_deadline(deadline_monotonic_s, expansions)
    try:
        cost = evaluate_path_cost(
            points,
            lattice.vehicle,
            current_mps,
            0.0,
            initial_heading_rad=start_pose.heading_rad,
        )
    except SimulationError as error:
        if error.code == "CURRENT_INFEASIBLE":
            raise SimulationError(
                "LATTICE_CONNECTOR_INFEASIBLE",
                "D* Lite candidate is infeasible under physical current",
            ) from error
        raise
    _check_deadline(deadline_monotonic_s, expansions)
    recomputed_switch_s = _recompute_switch_duration(
        switch_relations,
        deadline_monotonic_s=deadline_monotonic_s,
        expansions=expansions,
    )
    recomputed_objective_s = cost.duration_s + recomputed_switch_s
    if (
        not math.isfinite(objective_s)
        or not math.isclose(
            objective_s,
            recomputed_objective_s,
            rel_tol=1e-9,
            abs_tol=1e-9,
        )
    ):
        raise SimulationError(
            "LATTICE_CONNECTOR_INFEASIBLE",
            "D* Lite candidate objective is inconsistent",
        )
    return _ValidatedCandidate(
        points,
        cost.distance_m,
        objective_s,
        cost.distance_energy_wh,
        cost.heading_change_rad,
    )


def _request_values(request, kwargs):
    values = dict(kwargs)
    if request is None:
        return values
    if isinstance(request, Mapping):
        merged = dict(request)
        merged.update(values)
        return merged
    for name in (
        "lattice",
        "start_pose",
        "goal_pose",
        "current_mps",
        "geometry_revision",
        "physical_current_version",
        "ranking_current_version",
        "weights",
        "require_precomputed_adjacency",
        "deadline_monotonic_s",
    ):
        if hasattr(request, name) and name not in values:
            values[name] = getattr(request, name)
    return values


def _pose_signature(pose):
    return ":".join(
        (
            float(pose.point.x).hex(),
            float(pose.point.y).hex(),
            float(pose.heading_rad).hex(),
        )
    )


def _edge_key(edge):
    return (stable_state_key(edge.source), stable_state_key(edge.target), edge.primitive)


def _edge_cost(edge, lattice, current_mps):
    try:
        value = edge.cost(lattice.vehicle, current_mps)
    except SimulationError as error:
        if error.code == "CURRENT_INFEASIBLE":
            return math.inf
        raise
    if not math.isfinite(value) or value < 0.0:
        raise SimulationError("COST_INFEASIBLE", "Lattice edge cost is not finite")
    return value


def _connector_cost(
    points, start_heading_rad, last_primitive, controls, lattice, current_mps
):
    try:
        cost = evaluate_path_cost(
            points,
            lattice.vehicle,
            current_mps,
            0.0,
            initial_heading_rad=start_heading_rad,
        )
    except SimulationError as error:
        if error.code == "CURRENT_INFEASIBLE":
            return math.inf
        raise
    return cost.duration_s + _switch_duration(last_primitive, controls)


def _dubins_controls(path):
    return tuple(
        _DUBINS_CONTROL[control]
        for control, length in zip(path.word, path.segment_lengths_m)
        if length > 0.0
    )


def _dubins_end_heading(start_heading, path, radius_m):
    heading = start_heading
    for control, length in zip(path.word, path.segment_lengths_m):
        if control == "L":
            heading += length / radius_m
        elif control == "R":
            heading -= length / radius_m
    return heading % _TWO_PI


def _edge_end_heading(start_heading, edge):
    heading = start_heading
    for control, radius, length in zip(
        edge.actual_controls, edge.control_radii_m, edge.control_lengths_m
    ):
        if control == "left":
            heading += length / radius
        elif control == "right":
            heading -= length / radius
    return heading % _TWO_PI


def _switch_duration(last, controls):
    total = 0.0
    for control in controls:
        total += 0.25 * abs(_CONTROL_VALUE[control] - _CONTROL_VALUE[last])
        last = control
    return total


def _recompute_switch_duration(
    relations, *, deadline_monotonic_s, expansions
):
    total = 0.0
    for last, controls in relations:
        _check_deadline(deadline_monotonic_s, expansions)
        if last not in _CONTROL_VALUE:
            raise SimulationError(
                "LATTICE_CONNECTOR_INFEASIBLE",
                "D* Lite route contains an invalid steering history",
            )
        for control in controls:
            _check_deadline(deadline_monotonic_s, expansions)
            if control not in _CONTROL_VALUE:
                raise SimulationError(
                    "LATTICE_CONNECTOR_INFEASIBLE",
                    "D* Lite route contains an invalid steering control",
                )
            total += 0.25 * abs(
                _CONTROL_VALUE[control] - _CONTROL_VALUE[last]
            )
            last = control
    _check_deadline(deadline_monotonic_s, expansions)
    return total


def _exact_connector_points(points, start, goal):
    materialized = tuple(points)
    if len(materialized) <= 1:
        return (start,) if start == goal else (start, goal)
    return (start,) + materialized[1:-1] + (goal,)


def _join(first, second):
    return tuple(first) + tuple(
        second[1:] if first and second and first[-1] == second[0] else second
    )


def _headings_are_continuous(segments, sample_step_m, radius_m):
    tolerance = _heading_tolerance(sample_step_m, radius_m)
    return bool(segments) and all(
        _angle_distance(first[1], second[0]) <= tolerance
        for first, second in zip(segments, segments[1:])
    )


def _heading_tolerance(sample_step_m, radius_m):
    return math.asin(min(1.0, sample_step_m / (2.0 * radius_m))) + 64.0 * math.ulp(1.0)


def _curvature_is_feasible(points, minimum_radius_m):
    tolerance = max(
        64.0 * math.ulp(minimum_radius_m), abs(minimum_radius_m) * 1e-9
    )
    for first, second, third in zip(points, points[1:], points[2:]):
        a, b, c = _distance(first, second), _distance(second, third), _distance(first, third)
        area2 = abs(
            (second.x - first.x) * (third.y - first.y)
            - (second.y - first.y) * (third.x - first.x)
        )
        if a <= _EPSILON or b <= _EPSILON:
            continue
        if area2 <= _EPSILON:
            if (
                (second.x - first.x) * (third.x - second.x)
                + (second.y - first.y) * (third.y - second.y)
                < 0.0
            ):
                return False
            continue
        if a * b * c / (2.0 * area2) + tolerance < minimum_radius_m:
            return False
    return True


def _distance(first, second):
    return math.hypot(first.x - second.x, first.y - second.y)


def _angle_distance(first, second):
    return abs((first - second + math.pi) % _TWO_PI - math.pi)


def _poses_identical(first, second):
    return (
        first.point == second.point
        and _angle_distance(first.heading_rad, second.heading_rad) == 0.0
    )


def _equal(first, second):
    if math.isinf(first) and math.isinf(second):
        return True
    return abs(first - second) <= _EPSILON


def _validate_pose(pose, label):
    if (
        not isinstance(pose, Pose2D)
        or not isinstance(pose.point, Point2D)
        or not all(
            math.isfinite(value)
            for value in (pose.point.x, pose.point.y, pose.heading_rad)
        )
    ):
        raise ValueError(f"{label} must contain finite Pose2D values")


def _validate_current(current):
    if (
        not isinstance(current, Point2D)
        or not math.isfinite(current.x)
        or not math.isfinite(current.y)
    ):
        raise ValueError("current_mps must contain finite Point2D values")


def _validate_deadline(deadline):
    if (
        isinstance(deadline, bool)
        or not isinstance(deadline, (int, float))
        or not math.isfinite(deadline)
    ):
        raise ValueError("deadline_monotonic_s must be finite")


def _check_deadline(deadline, expansions):
    observed = time.monotonic()
    if observed >= deadline:
        raise SimulationError(
            "LOCAL_REPLAN_DEADLINE_EXHAUSTED",
            "Online connector improvement deadline exhausted",
            {
                "deadline_monotonic_s": deadline,
                "observed_monotonic_s": observed,
                "expansions": expansions,
            },
        )
    return observed
