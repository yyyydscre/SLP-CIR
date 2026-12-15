"""Auditable communication and task-bid baseline for safe fallback."""

import math
from dataclasses import dataclass, replace
from typing import Optional, Tuple

from .distributed_models import LongAction, ProbeAction, TaskDelta
from .errors import SimulationError


@dataclass(frozen=True)
class CommunicationObservation:
    vehicle_id: str
    health_severity: float
    anomaly_severity: float
    coverage_delta_fraction: float
    information_age_s: float
    energy_risk: float
    pending_task_fraction: float
    route_revision: int


@dataclass(frozen=True)
class AckView:
    reachable_vehicle_ids: Tuple[str, ...]
    complete_two_hop_view: bool
    best_snr_db: float


@dataclass(frozen=True)
class TaskFeasibility:
    feasible: bool
    normalized_cost: float
    energy_risk: float
    reachable: bool
    workload_ratio: float = 0.0
    projected_finish_s: Optional[float] = None
    incremental_energy_wh: Optional[float] = None


@dataclass(frozen=True)
class ProbeDecision:
    action: ProbeAction
    urgency_level: int
    score: float
    reason: str


@dataclass(frozen=True)
class LongDecision:
    action: LongAction
    priority: int
    score: float
    reason: str


@dataclass(frozen=True)
class RulePolicyConfig:
    probe_threshold: float = 0.15
    bid_threshold: float = 0.55
    critical_energy_risk: float = 0.95
    information_age_scale_s: float = 30.0


class RuleCommunicationPolicy:
    def __init__(self, config: RulePolicyConfig = None) -> None:
        self.config = config or RulePolicyConfig()

    def probe_action(self, observation: CommunicationObservation) -> ProbeDecision:
        self._validate_observation(observation)
        score = self._urgency_score(observation)
        urgency_level = _priority_level(score)
        if (
            observation.energy_risk >= self.config.critical_energy_risk
            and observation.health_severity == 0.0
            and observation.anomaly_severity == 0.0
            and observation.pending_task_fraction == 0.0
        ):
            return ProbeDecision(ProbeAction.SILENT, 0, score, "ENERGY_GUARD")
        if observation.information_age_s >= self.config.information_age_scale_s:
            return ProbeDecision(
                ProbeAction.PROBE_AND_BID,
                max(1, urgency_level),
                score,
                "STATE_REFRESH_DUE",
            )
        if score >= self.config.bid_threshold:
            return ProbeDecision(
                ProbeAction.PROBE_AND_BID,
                max(1, urgency_level),
                score,
                "URGENT_DELTA",
            )
        if score >= self.config.probe_threshold:
            return ProbeDecision(
                ProbeAction.PROBE_ONLY,
                max(1, urgency_level),
                score,
                "FRESHNESS_PROBE",
            )
        return ProbeDecision(ProbeAction.SILENT, 0, score, "BELOW_THRESHOLD")

    def safe_probe_action(
        self, observation: CommunicationObservation
    ) -> ProbeDecision:
        try:
            return self.probe_action(observation)
        except (SimulationError, TypeError, ValueError):
            return ProbeDecision(
                ProbeAction.SILENT,
                0,
                0.0,
                "INVALID_OBSERVATION",
            )

    def long_action(
        self,
        observation: CommunicationObservation,
        ack_view: AckView,
    ) -> LongDecision:
        self._validate_observation(observation)
        if (
            not ack_view.complete_two_hop_view
            or not ack_view.reachable_vehicle_ids
            or not math.isfinite(ack_view.best_snr_db)
        ):
            return LongDecision(
                LongAction.CANCEL_LONG,
                0,
                0.0,
                "ACK_VIEW_UNAVAILABLE",
            )
        score = self._urgency_score(observation)
        priority = max(1, _priority_level(score))
        has_interpretable_delta = (
            observation.health_severity >= 0.5
            or observation.anomaly_severity > 0.0
            or observation.coverage_delta_fraction > 0.0
            or observation.pending_task_fraction > 0.0
        )
        action = (
            LongAction.SEND_DELTA_PAGE
            if has_interpretable_delta
            else LongAction.SEND_STATE_PAGE
        )
        return LongDecision(action, priority, score, "ACK_CONFIRMED")

    def task_bid(
        self,
        task: TaskDelta,
        feasibility: TaskFeasibility,
    ) -> Optional[float]:
        values = (
            feasibility.normalized_cost,
            feasibility.energy_risk,
            feasibility.workload_ratio,
            task.information_value,
        )
        if not all(math.isfinite(value) for value in values):
            return None
        if (
            not feasibility.feasible
            or not feasibility.reachable
            or not 0.0 <= feasibility.normalized_cost <= 1.0
            or not 0.0 <= feasibility.energy_risk <= 1.0
            or not 0.0 <= feasibility.workload_ratio <= 1.0
            or task.severity not in range(4)
            or not 0.0 <= task.information_value <= 1.0
        ):
            return None
        score = (
            0.45 * (task.severity / 3.0)
            + 0.35 * task.information_value
            + 0.20 * (1.0 - feasibility.normalized_cost)
            - 0.20 * feasibility.energy_risk
            - 0.25 * feasibility.workload_ratio
        )
        return max(0.0, min(1.0, score))

    def _urgency_score(self, observation: CommunicationObservation) -> float:
        age = min(
            1.0,
            observation.information_age_s
            / max(self.config.information_age_scale_s, 1e-9),
        )
        return max(
            0.0,
            min(
                1.0,
                0.25 * observation.health_severity
                + 0.30 * observation.anomaly_severity
                + 0.15 * observation.coverage_delta_fraction
                + 0.15 * age
                + 0.15 * observation.pending_task_fraction,
            ),
        )

    @staticmethod
    def _validate_observation(observation: CommunicationObservation) -> None:
        fractions = (
            observation.health_severity,
            observation.anomaly_severity,
            observation.coverage_delta_fraction,
            observation.energy_risk,
            observation.pending_task_fraction,
        )
        if (
            not observation.vehicle_id
            or not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in fractions)
            or not math.isfinite(observation.information_age_s)
            or observation.information_age_s < 0
            or observation.route_revision < 0
        ):
            raise SimulationError(
                "POLICY_INPUT_INVALID",
                "Rule-policy observation is invalid",
            )


B0_POLICY_VERSION = "b0-rule-v1"
B0_RULE_POLICY_CONFIG = RulePolicyConfig(
    probe_threshold=0.15,
    bid_threshold=0.55,
    critical_energy_risk=0.95,
    information_age_scale_s=30.0,
)


def build_b0_policy() -> RuleCommunicationPolicy:
    return RuleCommunicationPolicy(replace(B0_RULE_POLICY_CONFIG))


def _priority_level(score: float) -> int:
    if score >= 0.70:
        return 3
    if score >= 0.45:
        return 2
    if score >= 0.10:
        return 1
    return 0


class EfficiencyCommunicationPolicy(RuleCommunicationPolicy):
    """Periodic short slots; rank feasible assignments by time and added energy."""
    allocation_strategy = "optimize"

    def probe_action(self, observation):
        self._validate_observation(observation)
        score = self._urgency_score(observation)
        return ProbeDecision(ProbeAction.PROBE_AND_BID, _priority_level(score),
                             score, "PERIODIC_VALUE_REPORT")

    def task_bid(self, task, feasibility):
        if super().task_bid(task, feasibility) is None:
            return None
        duration = feasibility.projected_finish_s
        energy = feasibility.incremental_energy_wh
        if duration is None or energy is None:
            return None
        if not all(math.isfinite(x) and x >= 0. for x in (duration, energy)):
            return None
        # Fixed physical reference scales; no dependence on chosen mission cap.
        objective = .7 * duration / 600. + .3 * energy / 100.
        return 1. / (1. + objective)
