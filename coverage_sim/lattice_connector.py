"""Initial connector entry point backed by the deadline-aware ARA* search."""

from typing import Iterable

from .ara_star import LatticeConnectorResult, ara_star_connect
from .dstar_lite import DStarLiteRegistry, DStarLiteResult, connect_online
from .dubins import Pose2D
from .models import Point2D
from .state_lattice import LazyForwardLattice


def connect_initial(
    lattice: LazyForwardLattice,
    start_pose: Pose2D,
    goal_pose: Pose2D,
    current_mps: Point2D,
    weights: Iterable[float] = (2.5, 2.0, 1.5, 1.0),
    *,
    deadline_monotonic_s: float,
) -> LatticeConnectorResult:
    """Return an initial-plan connector and immutable search diagnostics."""
    return ara_star_connect(
        lattice, start_pose, goal_pose, current_mps, weights,
        deadline_monotonic_s=deadline_monotonic_s,
    )


__all__ = (
    "DStarLiteRegistry",
    "DStarLiteResult",
    "connect_initial",
    "connect_online",
)
