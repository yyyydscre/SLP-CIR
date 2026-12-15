"""Deterministic distributed task bidding and lease convergence."""

import math
from dataclasses import dataclass, replace
from typing import Mapping, Optional, Sequence, Tuple

from .distributed_models import TaskKey
from .errors import SimulationError


@dataclass(frozen=True)
class TaskBid:
    task_key: TaskKey
    bidder_id: str
    score: float
    submitted_frame: int
    feasible: bool


@dataclass(frozen=True)
class TaskLease:
    task_key: TaskKey
    winner_id: Optional[str]
    score: float
    revision: int
    awarded_frame: int
    updated_frame: int
    expires_frame: int
    progress_revision: int
    status: str


@dataclass(frozen=True)
class LeaseProgress:
    task_key: TaskKey
    winner_id: str
    progress_revision: int
    frame_index: int


def choose_lease(
    task_key: TaskKey,
    feasible_bids: Sequence[TaskBid],
    deadline_frame: int,
    ttl_superframes: int = 3,
) -> Optional[TaskLease]:
    if deadline_frame < 0 or ttl_superframes <= 0:
        raise SimulationError(
            "LEASE_INVALID",
            "Lease deadline and lifetime must be positive",
        )
    candidates = []
    seen_bidders = set()
    for bid in feasible_bids:
        if bid.task_key != task_key:
            raise SimulationError(
                "LEASE_INVALID",
                "Bid task key does not match the auction",
            )
        if bid.bidder_id in seen_bidders:
            raise SimulationError(
                "LEASE_INVALID",
                "A vehicle may bid only once per task deadline",
                {"vehicle_id": bid.bidder_id},
            )
        seen_bidders.add(bid.bidder_id)
        if not math.isfinite(bid.score):
            raise SimulationError("LEASE_INVALID", "Bid score must be finite")
        if not bid.feasible or bid.submitted_frame > deadline_frame:
            continue
        candidates.append(bid)
    if not candidates:
        return None
    winner = min(candidates, key=lambda bid: (-bid.score, bid.bidder_id))
    return TaskLease(
        task_key=task_key,
        winner_id=winner.bidder_id,
        score=winner.score,
        revision=1,
        awarded_frame=deadline_frame,
        updated_frame=deadline_frame,
        expires_frame=deadline_frame + ttl_superframes,
        progress_revision=0,
        status="ACTIVE",
    )


def merge_lease(current: TaskLease, incoming: TaskLease) -> TaskLease:
    if current is incoming:
        return current
    if current.task_key != incoming.task_key:
        raise SimulationError(
            "LEASE_INVALID",
            "Conflicting leases use different task keys",
        )
    if incoming.revision != current.revision:
        return incoming if incoming.revision > current.revision else current
    if incoming.updated_frame != current.updated_frame:
        return incoming if incoming.updated_frame > current.updated_frame else current
    current_winner = current.winner_id if current.winner_id is not None else "\uffff"
    incoming_winner = incoming.winner_id if incoming.winner_id is not None else "\uffff"
    if incoming_winner != current_winner:
        return incoming if incoming_winner < current_winner else current
    incoming_tail = (
        incoming.progress_revision,
        incoming.expires_frame,
        incoming.status,
        incoming.score,
    )
    current_tail = (
        current.progress_revision,
        current.expires_frame,
        current.status,
        current.score,
    )
    return incoming if incoming_tail > current_tail else current


def expire_leases(
    leases: Sequence[TaskLease],
    frame_index: int,
    progress: Mapping[TaskKey, LeaseProgress],
) -> Tuple[TaskLease, ...]:
    result = []
    for lease in leases:
        if lease.status != "ACTIVE" or frame_index <= lease.expires_frame:
            result.append(lease)
            continue
        update = progress.get(lease.task_key)
        if (
            update is not None
            and update.winner_id == lease.winner_id
            and update.progress_revision > lease.progress_revision
            and lease.updated_frame < update.frame_index <= frame_index
        ):
            ttl = max(1, lease.expires_frame - lease.updated_frame)
            result.append(
                replace(
                    lease,
                    updated_frame=update.frame_index,
                    expires_frame=update.frame_index + ttl,
                    progress_revision=update.progress_revision,
                )
            )
            continue
        result.append(
            replace(
                lease,
                winner_id=None,
                score=0.0,
                revision=lease.revision + 1,
                updated_frame=frame_index,
                expires_frame=frame_index,
                status="OPEN",
            )
        )
    return tuple(sorted(result, key=lambda item: item.task_key))
