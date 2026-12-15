"""Lazy, forward-only motion topology for incremental lattice searches."""

import math
from dataclasses import dataclass
from itertools import product
from typing import Callable, Dict, Optional, Set, Tuple

import numpy as np
from shapely.geometry import LineString, Point

from .dubins import Pose2D, collision_checked_dubins, shortest_dubins_path
from .errors import SimulationError
from .geometry import FreeSpaceModel, GridGeometry
from .models import Point2D, VehicleSpec
from .planning_authority import PlanningAuthority
from .planning_cost import evaluate_path_cost


_TWO_PI = 2.0 * math.pi
_PRIMITIVES = ("straight", "left", "right")
_LAST_PRIMITIVES = ("start",) + _PRIMITIVES
_STEERING_VALUE = {"right": -1, "straight": 0, "left": 1, "start": 0}
_STEERING_SWITCH_UNIT_S = 0.25


@dataclass(frozen=True, order=True)
class LatticeState:
    row: int
    col: int
    heading_bin: int
    last_primitive: str


@dataclass(frozen=True)
class LatticeEdge:
    source: LatticeState
    target: LatticeState
    primitive: str
    points: Tuple[Point2D, ...]
    length_m: float
    heading_change_rad: float
    radius_m: float
    maximum_sample_spacing_m: float
    steering_switch_s: float
    actual_controls: Tuple[str, ...]
    control_radii_m: Tuple[float, ...]
    control_lengths_m: Tuple[float, ...]

    def cost(self, vehicle: VehicleSpec, current_mps: Point2D) -> float:
        return evaluate_path_cost(
            self.points,
            vehicle,
            current_mps,
            coverage_distance_m=0.0,
        ).duration_s + self.steering_switch_s


@dataclass(frozen=True)
class GeometryTemplate:
    source_row: int
    source_col: int
    source_heading_bin: int
    target_row: int
    target_col: int
    target_heading_bin: int
    primitive: str
    points: Tuple[Point2D, ...]
    length_m: float
    heading_change_rad: float
    radius_m: float
    maximum_sample_spacing_m: float
    actual_controls: Tuple[str, ...]
    control_radii_m: Tuple[float, ...]
    control_lengths_m: Tuple[float, ...]


@dataclass(frozen=True)
class _GeometryPrototype:
    target_row_delta: int
    target_col_delta: int
    primitive: str
    word: str
    normalized_segment_lengths: Tuple[float, float, float]
    length_m: float
    heading_change_rad: float
    radius_m: float
    maximum_sample_spacing_m: float
    actual_controls: Tuple[str, ...]
    control_radii_m: Tuple[float, ...]
    control_lengths_m: Tuple[float, ...]


@dataclass(frozen=True)
class _PrototypeSet:
    prototypes: Tuple[_GeometryPrototype, ...]
    deadline_check: Optional[Callable[[], None]]


class _GeometryPrototypeBank:
    def __init__(
        self,
        lattice: "LazyForwardLattice",
        deadline_check: Optional[Callable[[], None]] = None,
    ) -> None:
        self._deadline_check = deadline_check
        self._by_heading_and_primitive = {}
        for heading_bin in range(lattice.heading_bins):
            for primitive in _PRIMITIVES:
                self._check_deadline()
                prototypes = []
                offsets = lattice._prototype_offsets(heading_bin, primitive)
                self._check_deadline()
                for row_delta, col_delta in offsets:
                    self._check_deadline()
                    prototype = lattice._build_geometry_prototype(
                        heading_bin,
                        primitive,
                        row_delta,
                        col_delta,
                    )
                    self._check_deadline()
                    if prototype is not None:
                        prototypes.append(prototype)
                self._by_heading_and_primitive[(heading_bin, primitive)] = (
                    tuple(prototypes)
                )
                self._check_deadline()

    def lookup(self, heading_bin: int, primitive: str) -> _PrototypeSet:
        self._check_deadline()
        try:
            prototypes = self._by_heading_and_primitive[(heading_bin, primitive)]
        except KeyError as error:
            raise ValueError("prototype lookup is outside the formal lattice") from error
        self._check_deadline()
        return _PrototypeSet(prototypes, self._deadline_check)

    def _check_deadline(self) -> None:
        if self._deadline_check is not None:
            self._deadline_check()


class LazyForwardLattice:
    """Generate feasible forward primitives only when a state is expanded."""

    def __init__(
        self,
        authority: PlanningAuthority,
        vehicle: VehicleSpec,
        free_space: FreeSpaceModel,
        grid: GridGeometry,
        *,
        heading_bins: int = 24,
        sample_step_m: float = 0.5,
        template_provider=None,
    ) -> None:
        _validate_constructor(
            authority, vehicle, free_space, grid, heading_bins, sample_step_m
        )
        self.authority = authority
        self.vehicle = vehicle
        self.free_space = free_space
        self.grid = grid
        self.heading_bins = heading_bins
        self.sample_step_m = float(sample_step_m)
        self.template_provider = template_provider
        self._heading_step_rad = _TWO_PI / heading_bins
        # One heading-bin turn at the vehicle's minimum radius is an exact arc.
        self._primitive_length_m = vehicle.min_turn_radius_m * self._heading_step_rad
        self._geometry_cache: Dict[
            Tuple[int, int, int], Dict[str, Optional[GeometryTemplate]]
        ] = {}
        self._reverse_templates: Dict[
            LatticeState, Tuple[GeometryTemplate, ...]
        ] = {}
        self._completed_predecessor_states: Set[LatticeState] = set()
        self._predecessor_discovery_count = 0
        self._geometry_cache_hits = 0
        self._geometry_cache_misses = 0

    @property
    def generated_state_count(self) -> int:
        return len(self._geometry_cache)

    @property
    def generated_edge_count(self) -> int:
        return sum(
            template is not None
            for templates in self._geometry_cache.values()
            for template in templates.values()
        )

    @property
    def generated_geometry_count(self) -> int:
        return len(self._geometry_cache)

    @property
    def generated_template_count(self) -> int:
        return sum(len(templates) for templates in self._geometry_cache.values())

    @property
    def predecessor_discovery_count(self) -> int:
        return self._predecessor_discovery_count

    @property
    def geometry_cache_statistics(self) -> Tuple[int, int]:
        """Read-only (hits, misses) for exact geometry-template reuse."""
        return self._geometry_cache_hits, self._geometry_cache_misses

    @property
    def has_precomputed_adjacency(self) -> bool:
        matcher = getattr(self.template_provider, "matches_lattice", None)
        return callable(matcher) and bool(matcher(self))

    def build_geometry_prototype_bank(
        self, deadline_check: Optional[Callable[[], None]] = None
    ) -> _GeometryPrototypeBank:
        """Build translation-invariant prototypes without warming live caches."""
        return _GeometryPrototypeBank(self, deadline_check)

    def iter_complete_geometry_templates(self, prototype_bank):
        """Yield one canonical geometry template per feasible core primitive."""
        for row, col in zip(*np.nonzero(self.grid.navigable_mask)):
            for heading_bin in range(self.heading_bins):
                state = LatticeState(int(row), int(col), heading_bin, "start")
                for primitive in _PRIMITIVES:
                    template = self.geometry_template_for_storage(
                        state, primitive, prototype_bank
                    )
                    if template is not None:
                        yield template

    def geometry_template_for_storage(
        self, state, primitive, prototype_bank
    ) -> Optional[GeometryTemplate]:
        """Translate and collision-check prototypes without runtime caching."""
        self._validate_state(state)
        if primitive not in _PRIMITIVES:
            raise ValueError("primitive is invalid")
        prototypes = prototype_bank.lookup(state.heading_bin, primitive)
        return translate_and_validate_prototype(
            prototypes,
            state,
            self.grid,
            self.free_space,
            self.vehicle,
            self.sample_step_m,
        )

    def snap_pose(self, pose: Pose2D) -> LatticeState:
        _validate_pose(pose)
        row, col = self.grid.cell_at(pose.point)
        if not self.grid.navigable_mask[row, col]:
            raise ValueError("Pose is outside navigable lattice cells")
        return LatticeState(
            row,
            col,
            _heading_bin(pose.heading_rad, self._heading_step_rad, self.heading_bins),
            "start",
        )

    def successors(self, state: LatticeState) -> Tuple[LatticeEdge, ...]:
        self._validate_state(state)
        return tuple(self._materialize(template, state) for template in self._templates(state))

    def predecessors(self, state: LatticeState) -> Tuple[LatticeEdge, ...]:
        """Return lazily registered reverse adjacency from exact core templates."""
        self._validate_state(state)
        if self.template_provider is not None:
            templates = self.template_provider.reverse_templates(state)
            return self._materialize_predecessors(templates, state)
        if state not in self._completed_predecessor_states:
            self._discover_cold_predecessor_templates(state)
            self._completed_predecessor_states.add(state)
            self._predecessor_discovery_count += 1
        templates = self._reverse_templates.get(state, ())
        return self._materialize_predecessors(templates, state)

    def _materialize_predecessors(self, templates, state):
        return tuple(
            edge
            for template in sorted(
                templates,
                key=lambda item: (
                    item.source_row,
                    item.source_col,
                    item.source_heading_bin,
                    item.primitive,
                ),
            )
            for last_primitive in _LAST_PRIMITIVES
            for edge in (
                self._materialize(
                    template,
                    LatticeState(
                        template.source_row,
                        template.source_col,
                        template.source_heading_bin,
                        last_primitive,
                    ),
                ),
            )
            if edge.target == state
        )

    def _discover_cold_predecessor_templates(self, target: LatticeState) -> None:
        """Bounded canonical source stencil for an unseeded reverse query."""
        if target.last_primitive == "start":
            return
        target_point = self.grid.cell_center(target.row, target.col)
        maximum_steps = int(
            math.ceil(self._local_length_limit_m() / self.grid.resolution_m)
        )
        for primitive in _possible_terminal_primitives(target.last_primitive):
            heading_bin = {
                "straight": target.heading_bin,
                "left": (target.heading_bin - 1) % self.heading_bins,
                "right": (target.heading_bin + 1) % self.heading_bins,
            }[primitive]
            heading_rad = heading_bin * self._heading_step_rad
            for forward_steps in range(1, maximum_steps + 1):
                for lateral_steps in range(-2, 3):
                    source_point = Point2D(
                        target_point.x
                        - self.grid.resolution_m
                        * (
                            forward_steps * math.cos(heading_rad)
                            - lateral_steps * math.sin(heading_rad)
                        ),
                        target_point.y
                        - self.grid.resolution_m
                        * (
                            forward_steps * math.sin(heading_rad)
                            + lateral_steps * math.cos(heading_rad)
                        ),
                    )
                    try:
                        row, col = self.grid.cell_at(source_point)
                    except SimulationError as error:
                        if error.code == "STATE_BOUNDARY_VIOLATION":
                            continue
                        raise
                    if self.grid.navigable_mask[row, col]:
                        self._template(
                            LatticeState(row, col, heading_bin, "start"),
                            primitive,
                        )

    def _templates(self, state: LatticeState) -> Tuple[GeometryTemplate, ...]:
        if self.template_provider is not None:
            return self.template_provider.forward_templates(
                state.row, state.col, state.heading_bin
            )
        return tuple(
            template
            for primitive in _PRIMITIVES
            for template in (self._template(state, primitive),)
            if template is not None
        )

    def _template(
        self, state: LatticeState, primitive: str
    ) -> Optional[GeometryTemplate]:
        core = (state.row, state.col, state.heading_bin)
        core_cache = self._geometry_cache.setdefault(core, {})
        if primitive in core_cache:
            self._geometry_cache_hits += 1
            return core_cache[primitive]
        self._geometry_cache_misses += 1
        template = self._geometry_template(state, primitive)
        core_cache[primitive] = template
        if template is not None:
            target = LatticeState(
                template.target_row,
                template.target_col,
                template.target_heading_bin,
                template.actual_controls[-1],
            )
            self._reverse_templates[target] = (
                self._reverse_templates.get(target, ()) + (template,)
            )
        return template

    def _geometry_template(
        self, source: LatticeState, primitive: str
    ) -> Optional[GeometryTemplate]:
        source_point = self.grid.cell_center(source.row, source.col)
        heading_rad = source.heading_bin * self._heading_step_rad
        heading_change = self._heading_change(primitive)
        target_heading_bin = _heading_bin(
            heading_rad + heading_change,
            self._heading_step_rad,
            self.heading_bins,
        )
        expected_word = {"straight": "LSL", "left": "LSL", "right": "RSR"}[primitive]
        for target_row, target_col in self._target_cells(
            source, primitive, heading_rad
        ):
            target_point = self.grid.cell_center(target_row, target_col)
            if primitive == "straight" and not _is_forward_collinear(
                source_point, target_point, heading_rad
            ):
                continue
            path = collision_checked_dubins(
                Pose2D(source_point, heading_rad),
                Pose2D(target_point, target_heading_bin * self._heading_step_rad),
                self.vehicle.min_turn_radius_m,
                self.sample_step_m,
                self.free_space.navigable,
            )
            if path is None or path.word != expected_word:
                continue
            if path.length_m > self._local_length_limit_m():
                continue
            points = path.points[:-1] + (target_point,)
            if not _chords_are_navigable(points, self.free_space):
                continue
            controls = tuple(
                _control_name(control)
                for control, length_m in zip(path.word, path.segment_lengths_m)
                if length_m > 0.0
            )
            if not controls:
                continue
            radii = tuple(
                math.inf if control == "straight" else self.vehicle.min_turn_radius_m
                for control in controls
            )
            control_lengths = tuple(
                length_m
                for length_m in path.segment_lengths_m
                if length_m > 0.0
            )
            spacings = tuple(
                _distance(first, second) for first, second in zip(points, points[1:])
            )
            return GeometryTemplate(
                source.row,
                source.col,
                source.heading_bin,
                target_row,
                target_col,
                target_heading_bin,
                primitive,
                points,
                path.length_m,
                _sampled_heading_change(
                    points,
                    heading_rad,
                    target_heading_bin * self._heading_step_rad,
                ),
                min(radii),
                max(spacings, default=0.0),
                controls,
                radii,
                control_lengths,
            )
        return None

    def _materialize(
        self, template: GeometryTemplate, source: LatticeState
    ) -> LatticeEdge:
        target = LatticeState(
            template.target_row,
            template.target_col,
            template.target_heading_bin,
            template.actual_controls[-1],
        )
        return LatticeEdge(
            source,
            target,
            template.primitive,
            template.points,
            template.length_m,
            template.heading_change_rad,
            template.radius_m,
            template.maximum_sample_spacing_m,
            _control_switch_cost(source.last_primitive, template.actual_controls),
            template.actual_controls,
            template.control_radii_m,
            template.control_lengths_m,
        )

    def _prototype_offsets(
        self, heading_bin: int, primitive: str
    ) -> Tuple[Tuple[int, int], ...]:
        source = Point2D(0.0, 0.0)
        heading_rad = heading_bin * self._heading_step_rad
        nominal_points, _, _ = self._sample_primitive(
            source, heading_rad, primitive
        )
        nominal_endpoint = nominal_points[-1]
        delta_x = nominal_endpoint.x
        delta_y = nominal_endpoint.y
        extent = int(math.ceil(self._local_length_limit_m() / self.grid.resolution_m))
        candidates = []
        seen = set()
        for forward_steps in range(1, extent + 1):
            for lateral_steps in range(-2, 3):
                x = self.grid.resolution_m * (
                    forward_steps * math.cos(heading_rad)
                    - lateral_steps * math.sin(heading_rad)
                )
                y = self.grid.resolution_m * (
                    forward_steps * math.sin(heading_rad)
                    + lateral_steps * math.cos(heading_rad)
                )
                row_delta = int(math.floor(0.5 + y / self.grid.resolution_m))
                col_delta = int(math.floor(0.5 + x / self.grid.resolution_m))
                identity = (row_delta, col_delta)
                if identity in seen:
                    continue
                seen.add(identity)
                target = Point2D(
                    col_delta * self.grid.resolution_m,
                    row_delta * self.grid.resolution_m,
                )
                if target.x * delta_x + target.y * delta_y > 0.0:
                    candidates.append(
                        (_distance(target, nominal_endpoint), row_delta, col_delta)
                    )
        return tuple((row, col) for _, row, col in sorted(candidates))

    def _build_geometry_prototype(
        self,
        heading_bin: int,
        primitive: str,
        target_row_delta: int,
        target_col_delta: int,
    ) -> Optional[_GeometryPrototype]:
        source = Point2D(0.0, 0.0)
        target = Point2D(
            target_col_delta * self.grid.resolution_m,
            target_row_delta * self.grid.resolution_m,
        )
        heading_rad = heading_bin * self._heading_step_rad
        target_heading_bin = _heading_bin(
            heading_rad + self._heading_change(primitive),
            self._heading_step_rad,
            self.heading_bins,
        )
        if primitive == "straight" and not _is_forward_collinear(
            source, target, heading_rad
        ):
            return None
        path = shortest_dubins_path(
            Pose2D(source, heading_rad),
            Pose2D(target, target_heading_bin * self._heading_step_rad),
            self.vehicle.min_turn_radius_m,
            self.sample_step_m,
        )
        expected_word = {"straight": "LSL", "left": "LSL", "right": "RSR"}[
            primitive
        ]
        if path.word != expected_word or path.length_m > self._local_length_limit_m():
            return None
        normalized_segment_lengths = _recover_normalized_segment_lengths(
            path,
            source,
            heading_rad,
            self.vehicle.min_turn_radius_m,
            self.sample_step_m,
        )
        points = path.points[:-1] + (target,)
        controls = tuple(
            _control_name(control)
            for control, length_m in zip(path.word, path.segment_lengths_m)
            if length_m > 0.0
        )
        if not controls:
            return None
        radii = tuple(
            math.inf if control == "straight" else self.vehicle.min_turn_radius_m
            for control in controls
        )
        control_lengths = tuple(
            length_m
            for length_m in path.segment_lengths_m
            if length_m > 0.0
        )
        spacings = tuple(
            _distance(first, second) for first, second in zip(points, points[1:])
        )
        return _GeometryPrototype(
            target_row_delta,
            target_col_delta,
            primitive,
            path.word,
            normalized_segment_lengths,
            path.length_m,
            _sampled_heading_change(
                points,
                heading_rad,
                target_heading_bin * self._heading_step_rad,
            ),
            min(radii),
            max(spacings, default=0.0),
            controls,
            radii,
            control_lengths,
        )

    def _target_cells(
        self, source: LatticeState, primitive: str, heading_rad: float
    ) -> Tuple[Tuple[int, int], ...]:
        """Order a rotated local canonical offset stencil by nominal distance."""
        source_point = self.grid.cell_center(source.row, source.col)
        nominal_points, _, _ = self._sample_primitive(
            source_point, heading_rad, primitive
        )
        nominal_endpoint = nominal_points[-1]
        delta_x = nominal_endpoint.x - source_point.x
        delta_y = nominal_endpoint.y - source_point.y
        extent = int(math.ceil(self._local_length_limit_m() / self.grid.resolution_m))
        candidates = []
        seen = set()
        for forward_steps in range(1, extent + 1):
            for lateral_steps in range(-2, 3):
                candidate_point = Point2D(
                    source_point.x
                    + self.grid.resolution_m
                    * (forward_steps * math.cos(heading_rad) - lateral_steps * math.sin(heading_rad)),
                    source_point.y
                    + self.grid.resolution_m
                    * (forward_steps * math.sin(heading_rad) + lateral_steps * math.cos(heading_rad)),
                )
                try:
                    row, col = self.grid.cell_at(candidate_point)
                except SimulationError as error:
                    if error.code == "STATE_BOUNDARY_VIOLATION":
                        continue
                    raise
                if (row, col) in seen or not self.grid.navigable_mask[row, col]:
                    continue
                seen.add((row, col))
                candidate = self.grid.cell_center(row, col)
                candidate_x = candidate.x - source_point.x
                candidate_y = candidate.y - source_point.y
                if candidate_x * delta_x + candidate_y * delta_y > 0.0:
                    candidates.append((_distance(candidate, nominal_endpoint), row, col))
        return tuple((row, col) for _, row, col in sorted(candidates))

    def _local_length_limit_m(self) -> float:
        return 2.0 * self.vehicle.min_turn_radius_m + math.sqrt(2.0) * self.grid.resolution_m

    def _heading_change(self, primitive: str) -> float:
        if primitive == "left":
            return self._heading_step_rad
        if primitive == "right":
            return -self._heading_step_rad
        return 0.0

    def _sample_primitive(
        self, point: Point2D, heading_rad: float, primitive: str
    ) -> Tuple[Tuple[Point2D, ...], float, float]:
        if primitive == "straight":
            heading_change_rad = 0.0
            radius_m = math.inf
        elif primitive == "left":
            heading_change_rad = self._heading_step_rad
            radius_m = self.vehicle.min_turn_radius_m
        else:
            heading_change_rad = -self._heading_step_rad
            radius_m = self.vehicle.min_turn_radius_m
        sample_count = max(
            1, int(math.ceil(self._primitive_length_m / self.sample_step_m))
        )
        samples = [point]
        for index in range(1, sample_count + 1):
            fraction = index / sample_count
            length_m = self._primitive_length_m * fraction
            if primitive == "straight":
                sample = Point2D(
                    point.x + length_m * math.cos(heading_rad),
                    point.y + length_m * math.sin(heading_rad),
                )
            else:
                signed_angle = heading_change_rad * fraction
                sample = _arc_point(point, heading_rad, radius_m, signed_angle)
            samples.append(sample)
        return tuple(samples), heading_change_rad, radius_m


    def _validate_state(self, state: LatticeState) -> None:
        if not isinstance(state, LatticeState):
            raise ValueError("state must be a LatticeState")
        if not 0 <= state.row < self.grid.height or not 0 <= state.col < self.grid.width:
            raise ValueError("state is outside the grid")
        if not self.grid.navigable_mask[state.row, state.col]:
            raise ValueError("state is outside navigable lattice cells")
        if not 0 <= state.heading_bin < self.heading_bins:
            raise ValueError("state heading_bin is outside the lattice")
        if state.last_primitive not in _LAST_PRIMITIVES:
            raise ValueError("state last_primitive is invalid")


def translate_and_validate_prototype(
    prototype_set,
    state,
    grid,
    free_space,
    vehicle,
    sample_step_m,
) -> Optional[GeometryTemplate]:
    """Translate the first feasible canonical prototype without caching it."""
    source = grid.cell_center(state.row, state.col)
    check_deadline = prototype_set.deadline_check
    for prototype in prototype_set.prototypes:
        _run_deadline_check(check_deadline)
        target_row = state.row + prototype.target_row_delta
        target_col = state.col + prototype.target_col_delta
        if not (
            0 <= target_row < grid.height
            and 0 <= target_col < grid.width
            and grid.navigable_mask[target_row, target_col]
        ):
            _run_deadline_check(check_deadline)
            continue
        target = grid.cell_center(target_row, target_col)
        collision_points = _sample_prototype_points(
            source,
            state.heading_bin * (2.0 * math.pi / 24),
            prototype,
            vehicle.min_turn_radius_m,
            sample_step_m,
        )
        if not all(
            _deadline_checked_covers(
                free_space.navigable,
                Point(point.x, point.y),
                check_deadline,
            )
            for point in collision_points
        ):
            continue
        if not all(
            _deadline_checked_covers(
                free_space.navigable,
                LineString(((first.x, first.y), (second.x, second.y))),
                check_deadline,
            )
            for first, second in zip(collision_points, collision_points[1:])
        ):
            continue
        points = collision_points[:-1] + (target,)
        if not all(
            _deadline_checked_covers(
                free_space.navigable,
                LineString(((first.x, first.y), (second.x, second.y))),
                check_deadline,
            )
            for first, second in zip(points, points[1:])
        ):
            continue
        target_heading_bin = {
            "straight": state.heading_bin,
            "left": (state.heading_bin + 1) % 24,
            "right": (state.heading_bin - 1) % 24,
        }[prototype.primitive]
        spacings = tuple(
            _distance(first, second) for first, second in zip(points, points[1:])
        )
        template = GeometryTemplate(
            state.row,
            state.col,
            state.heading_bin,
            target_row,
            target_col,
            target_heading_bin,
            prototype.primitive,
            points,
            prototype.length_m,
            _sampled_heading_change(
                points,
                state.heading_bin * (2.0 * math.pi / 24),
                target_heading_bin * (2.0 * math.pi / 24),
            ),
            prototype.radius_m,
            max(spacings, default=0.0),
            prototype.actual_controls,
            prototype.control_radii_m,
            prototype.control_lengths_m,
        )
        _run_deadline_check(check_deadline)
        return template
    return None


def _sample_prototype_points(
    source, heading_rad, prototype, radius_m, sample_step_m
) -> Tuple[Point2D, ...]:
    return _sample_normalized_path(
        source,
        heading_rad,
        prototype.word,
        prototype.normalized_segment_lengths,
        radius_m,
        sample_step_m,
    )


def _sample_normalized_path(
    source,
    heading_rad,
    word,
    normalized_segment_lengths,
    radius_m,
    sample_step_m,
) -> Tuple[Point2D, ...]:
    points = [source]
    x = source.x
    y = source.y
    heading = heading_rad
    for segment, normalized_length in zip(word, normalized_segment_lengths):
        segment_length_m = normalized_length * radius_m
        sample_count = max(1, int(math.ceil(segment_length_m / sample_step_m)))
        segment_x, segment_y, segment_heading = x, y, heading
        for index in range(1, sample_count + 1):
            partial = normalized_length * index / sample_count
            x, y, heading = _advance_prototype(
                segment_x,
                segment_y,
                segment_heading,
                segment,
                partial,
                radius_m,
            )
            point = Point2D(x, y)
            coordinate_ulp = max(
                math.ulp(points[-1].x),
                math.ulp(points[-1].y),
                math.ulp(point.x),
                math.ulp(point.y),
            )
            if _distance(points[-1], point) > 16.0 * coordinate_ulp:
                points.append(point)
            elif len(points) > 1:
                points[-1] = point
    return tuple(points)


def _recover_normalized_segment_lengths(
    path, source, heading_rad, radius_m, sample_step_m
):
    candidates = []
    for segment_length_m in path.segment_lengths_m:
        estimate = segment_length_m / radius_m
        values = {estimate}
        lower = upper = estimate
        for _ in range(4):
            lower = math.nextafter(lower, -math.inf)
            upper = math.nextafter(upper, math.inf)
            values.update((lower, upper))
        matching = tuple(
            value
            for value in sorted(values)
            if value >= 0.0 and value * radius_m == segment_length_m
        )
        if not matching:
            raise ValueError("cannot recover exact normalized Dubins segment")
        candidates.append(matching)
    for parameters in product(*candidates):
        sampled = _sample_normalized_path(
            source,
            heading_rad,
            path.word,
            parameters,
            radius_m,
            sample_step_m,
        )
        # Dubins paths replace the analytic endpoint with the exact goal.
        if sampled[:-1] == path.points[:-1]:
            return tuple(parameters)
    raise ValueError("cannot recover exact normalized Dubins samples")


def _advance_prototype(x, y, heading, segment, normalized_length, radius_m):
    if segment == "S":
        distance_m = normalized_length * radius_m
        return (
            x + distance_m * math.cos(heading),
            y + distance_m * math.sin(heading),
            heading,
        )
    if segment == "L":
        center_x = x - radius_m * math.sin(heading)
        center_y = y + radius_m * math.cos(heading)
        next_heading = heading + normalized_length
        return (
            center_x + radius_m * math.sin(next_heading),
            center_y - radius_m * math.cos(next_heading),
            next_heading,
        )
    center_x = x + radius_m * math.sin(heading)
    center_y = y - radius_m * math.cos(heading)
    next_heading = heading - normalized_length
    return (
        center_x - radius_m * math.sin(next_heading),
        center_y + radius_m * math.cos(next_heading),
        next_heading,
    )


def _deadline_checked_covers(navigable, geometry, check_deadline) -> bool:
    _run_deadline_check(check_deadline)
    result = bool(navigable.covers(geometry))
    _run_deadline_check(check_deadline)
    return result


def _run_deadline_check(check_deadline) -> None:
    if check_deadline is not None:
        check_deadline()


def _validate_constructor(
    authority: PlanningAuthority,
    vehicle: VehicleSpec,
    free_space: FreeSpaceModel,
    grid: GridGeometry,
    heading_bins: int,
    sample_step_m: float,
) -> None:
    if not isinstance(authority, PlanningAuthority):
        raise ValueError("authority must be a PlanningAuthority")
    if not isinstance(vehicle, VehicleSpec):
        raise ValueError("vehicle must be a VehicleSpec")
    if not isinstance(free_space, FreeSpaceModel) or not isinstance(grid, GridGeometry):
        raise ValueError("free_space and grid must use coverage geometry types")
    if not isinstance(heading_bins, int) or isinstance(heading_bins, bool) or heading_bins != 24:
        raise ValueError("heading_bins must be exactly 24")
    if not isinstance(sample_step_m, (int, float)) or isinstance(sample_step_m, bool):
        raise ValueError("sample_step_m must be numeric")
    if not math.isfinite(sample_step_m) or not 0.0 < sample_step_m <= 0.5:
        raise ValueError("sample_step_m must be finite, positive, and at most 0.5")
    vehicle_values = (vehicle.speed_mps, vehicle.min_turn_radius_m)
    if not all(math.isfinite(value) and value > 0.0 for value in vehicle_values):
        raise ValueError("vehicle speed and minimum turn radius must be positive")
    if free_space.navigable.is_empty or grid.navigable_geometry.is_empty:
        raise ValueError("navigable geometry must not be empty")


def _validate_pose(pose: Pose2D) -> None:
    values = (pose.point.x, pose.point.y, pose.heading_rad)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("pose must contain finite values")


def _heading_bin(heading_rad: float, heading_step_rad: float, heading_bins: int) -> int:
    return int(math.floor((heading_rad % _TWO_PI) / heading_step_rad + 0.5)) % heading_bins


def _arc_point(
    start: Point2D, heading_rad: float, radius_m: float, signed_angle: float
) -> Point2D:
    if signed_angle > 0.0:
        center = _arc_center(start, heading_rad, radius_m, "left")
        return Point2D(
            center.x + radius_m * math.sin(heading_rad + signed_angle),
            center.y - radius_m * math.cos(heading_rad + signed_angle),
        )
    center = _arc_center(start, heading_rad, radius_m, "right")
    return Point2D(
        center.x - radius_m * math.sin(heading_rad + signed_angle),
        center.y + radius_m * math.cos(heading_rad + signed_angle),
    )


def _arc_center(
    point: Point2D, heading_rad: float, radius_m: float, primitive: str
) -> Point2D:
    if primitive == "left":
        return Point2D(
            point.x - radius_m * math.sin(heading_rad),
            point.y + radius_m * math.cos(heading_rad),
        )
    return Point2D(
        point.x + radius_m * math.sin(heading_rad),
        point.y - radius_m * math.cos(heading_rad),
    )


def _chords_are_navigable(points: Tuple[Point2D, ...], free_space: FreeSpaceModel) -> bool:
    return all(
        free_space.navigable.covers(
            LineString(((first.x, first.y), (second.x, second.y)))
        )
        for first, second in zip(points, points[1:])
    )


def _steering_switch_s(last_primitive: str, primitive: str) -> float:
    return _STEERING_SWITCH_UNIT_S * abs(
        _STEERING_VALUE[primitive] - _STEERING_VALUE[last_primitive]
    )


def _control_switch_cost(last_primitive: str, controls: Tuple[str, ...]) -> float:
    previous = last_primitive
    cost_s = 0.0
    for control in controls:
        cost_s += _steering_switch_s(previous, control)
        previous = control
    return cost_s


def _sampled_heading_change(
    points: Tuple[Point2D, ...], source_heading_rad: float, target_heading_rad: float
) -> float:
    headings = []
    for first, second in zip(points, points[1:]):
        if first != second:
            headings.append(math.atan2(second.y - first.y, second.x - first.x))
    if not headings:
        return abs((target_heading_rad - source_heading_rad + math.pi) % _TWO_PI - math.pi)
    return (
        abs((headings[0] - source_heading_rad + math.pi) % _TWO_PI - math.pi)
        + sum(
        abs((second - first + math.pi) % _TWO_PI - math.pi)
        for first, second in zip(headings, headings[1:])
    )
        + abs((target_heading_rad - headings[-1] + math.pi) % _TWO_PI - math.pi)
    )


def _control_name(control: str) -> str:
    return {"L": "left", "S": "straight", "R": "right"}[control]


def _possible_terminal_primitives(last_primitive: str) -> Tuple[str, ...]:
    if last_primitive == "straight":
        return _PRIMITIVES
    if last_primitive == "left":
        return ("straight", "left")
    if last_primitive == "right":
        return ("right",)
    return ()


def _distance(first: Point2D, second: Point2D) -> float:
    return math.hypot(first.x - second.x, first.y - second.y)


def _is_forward_collinear(
    source: Point2D, target: Point2D, heading_rad: float
) -> bool:
    delta_x = target.x - source.x
    delta_y = target.y - source.y
    distance_m = math.hypot(delta_x, delta_y)
    if distance_m == 0.0:
        return False
    unit_x = delta_x / distance_m
    unit_y = delta_y / distance_m
    return (
        unit_x * math.cos(heading_rad) + unit_y * math.sin(heading_rad) > 0.0
        and abs(unit_x * math.sin(heading_rad) - unit_y * math.cos(heading_rad))
        <= 1e-12
    )
