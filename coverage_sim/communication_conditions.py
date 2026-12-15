"""Deterministic communication-condition decisions for paper experiments."""

from dataclasses import dataclass
from typing import Mapping, Optional, Tuple, Union

from .distributed_models import AckAuthorizationFields, DeadlineLevel, LongAction, ProbeAction
from .rule_policy import (
    AckView,
    CommunicationObservation,
    LongDecision,
    ProbeDecision,
    RuleCommunicationPolicy,
)


COMMUNICATION_CONDITIONS = (
    "no-communication",
    "ideal",
    "fixed-periodic-long",
    "long-only",
    "probe-ack-long",
)


def local_ack_authorization(observation: CommunicationObservation) -> AckAuthorizationFields:
    """Quantize local demand; no deadline is invented without a local lease."""
    utility = max(observation.health_severity, observation.anomaly_severity,
                  observation.coverage_delta_fraction, observation.pending_task_fraction)
    return AckAuthorizationFields(DeadlineLevel.NO_DEADLINE,
                                  min(15, max(0, int(round(15 * utility)))))


@dataclass(frozen=True)
class CommunicationCondition:
    name: str
    probe_enabled: bool
    ack_required: bool
    ideal_delivery: bool
    periodic_long: bool
    period_s: float = 10.0


@dataclass(frozen=True)
class ConditionDecisions:
    probe_decisions: Tuple[Tuple[str, ProbeDecision], ...]
    long_decisions: Tuple[Tuple[str, LongDecision], ...]


_CONDITIONS = {
    "no-communication": CommunicationCondition(
        "no-communication", False, False, False, False
    ),
    "ideal": CommunicationCondition("ideal", False, False, True, False),
    "fixed-periodic-long": CommunicationCondition(
        "fixed-periodic-long", False, False, False, True
    ),
    "long-only": CommunicationCondition("long-only", False, False, False, False),
    "probe-ack-long": CommunicationCondition(
        "probe-ack-long", True, True, False, False
    ),
}


def communication_condition(name: str) -> CommunicationCondition:
    try:
        return _CONDITIONS[name]
    except (KeyError, TypeError) as error:
        raise ValueError(f"Unknown communication condition: {name!r}") from error


def periodic_sender_order(
    vehicle_ids: Tuple[str, ...],
    frame_index: int,
    slot_count: int,
) -> Tuple[str, ...]:
    ordered = tuple(sorted(vehicle_ids))
    if not ordered:
        return ()
    if int(frame_index) != frame_index or frame_index < 0:
        raise ValueError("frame_index must be a non-negative integer")
    if int(slot_count) != slot_count or slot_count < 0:
        raise ValueError("slot_count must be a non-negative integer")
    offset = (int(frame_index) * int(slot_count)) % len(ordered)
    rotated = ordered[offset:] + ordered[:offset]
    return rotated[: min(int(slot_count), len(ordered))]


def condition_decisions(
    condition: Union[str, CommunicationCondition],
    frame_index: int,
    observations: Mapping[str, CommunicationObservation],
    rule_policy: RuleCommunicationPolicy,
    *,
    ack_views: Optional[Mapping[str, AckView]] = None,
    slot_count: int = 4,
) -> ConditionDecisions:
    selected = (
        communication_condition(condition)
        if isinstance(condition, str)
        else condition
    )
    if not isinstance(selected, CommunicationCondition):
        raise TypeError("condition must be a name or CommunicationCondition")
    if not isinstance(rule_policy, RuleCommunicationPolicy):
        raise TypeError("rule_policy must be a RuleCommunicationPolicy")

    vehicle_ids = tuple(sorted(observations))
    silent = tuple(
        (
            vehicle_id,
            ProbeDecision(ProbeAction.SILENT, 0, 0.0, "CONDITION_SILENT"),
        )
        for vehicle_id in vehicle_ids
    )
    cancelled = tuple(
        (
            vehicle_id,
            LongDecision(LongAction.CANCEL_LONG, 0, 0.0, "CONDITION_SILENT"),
        )
        for vehicle_id in vehicle_ids
    )

    if selected.name in ("no-communication", "ideal"):
        return ConditionDecisions(silent, cancelled)

    if selected.periodic_long:
        senders = periodic_sender_order(vehicle_ids, frame_index, slot_count)
        sender_set = set(senders)
        by_vehicle = {
            vehicle_id: LongDecision(
                (
                    LongAction.SEND_STATE_PAGE
                    if vehicle_id in sender_set
                    else LongAction.CANCEL_LONG
                ),
                1 if vehicle_id in sender_set else 0,
                1.0 if vehicle_id in sender_set else 0.0,
                "PERIODIC_SLOT" if vehicle_id in sender_set else "NO_PERIODIC_SLOT",
            )
            for vehicle_id in vehicle_ids
        }
        return ConditionDecisions(
            silent,
            tuple((vehicle_id, by_vehicle[vehicle_id]) for vehicle_id in senders)
            + tuple(
                (vehicle_id, by_vehicle[vehicle_id])
                for vehicle_id in vehicle_ids
                if vehicle_id not in sender_set
            ),
        )

    probe_by_vehicle = {
        vehicle_id: rule_policy.safe_probe_action(observations[vehicle_id])
        for vehicle_id in vehicle_ids
    }
    if selected.name == "long-only":
        long_decisions = tuple(
            (
                vehicle_id,
                _long_only_decision(
                    observations[vehicle_id], probe_by_vehicle[vehicle_id]
                ),
            )
            for vehicle_id in vehicle_ids
        )
        return ConditionDecisions(silent, long_decisions)

    ack_views = ack_views or {}
    long_decisions = tuple(
        (
            vehicle_id,
            rule_policy.long_action(
                observations[vehicle_id],
                ack_views.get(vehicle_id, AckView((), False, float("-inf"))),
            ),
        )
        for vehicle_id in vehicle_ids
    )
    return ConditionDecisions(
        tuple((vehicle_id, probe_by_vehicle[vehicle_id]) for vehicle_id in vehicle_ids),
        long_decisions,
    )


def _long_only_decision(
    observation: CommunicationObservation,
    probe: ProbeDecision,
) -> LongDecision:
    if probe.action == ProbeAction.SILENT:
        return LongDecision(LongAction.CANCEL_LONG, 0, probe.score, probe.reason)
    has_delta = (
        observation.health_severity >= 0.5
        or observation.anomaly_severity > 0.0
        or observation.coverage_delta_fraction > 0.0
        or observation.pending_task_fraction > 0.0
    )
    return LongDecision(
        (
            LongAction.SEND_DELTA_PAGE
            if has_delta
            else LongAction.SEND_STATE_PAGE
        ),
        max(1, probe.urgency_level),
        probe.score,
        "ACK_BYPASSED",
    )
