"""Probe and ACK phases for the fixed five-AUV acoustic superframe."""

import math
from typing import Mapping, Optional, Sequence

from .acoustic_channel import acoustic_link, packet_received
from .communication import decode_compact_probe
from .distributed_models import (
    AckPacket,
    AckAuthorizationFields,
    AcousticPacketOutcome,
    AcousticProtocolSpec,
    CoverageDelta,
    LongAction,
    LongDelivery,
    LongPage,
    LongPhaseResult,
    LongProposal,
    LongReservation,
    LongRequest,
    ProbeAckResult,
    ProbeAction,
    ProbePacket,
    ProtocolInterval,
    ReservationResult,
    StateDelta,
    TaskDelta,
)
from .errors import SimulationError
from .models import Point2D
from .randomness import RandomOracle


def run_probe_ack(
    spec: AcousticProtocolSpec,
    now_s: float,
    positions: Mapping[str, Point2D],
    decisions: Mapping[str, ProbeAction],
    probes: Mapping[str, ProbePacket],
    oracle: RandomOracle,
    ack_authorization: Optional[Mapping[str, AckAuthorizationFields]] = None,
    *,
    ack_enabled: Optional[Mapping[str, bool]] = None,
) -> ProbeAckResult:
    vehicle_ids = tuple(sorted(positions))
    _validate_inputs(now_s, vehicle_ids, decisions, probes, spec.compact_probe_enabled)
    authorization = ack_authorization or {}
    if any(key not in vehicle_ids or not isinstance(value, AckAuthorizationFields)
           for key, value in authorization.items()):
        raise SimulationError("PROTOCOL_INVALID", "ACK authorization mapping is invalid")
    enabled_acks = (
        {vehicle_id: True for vehicle_id in vehicle_ids}
        if ack_enabled is None
        else dict(ack_enabled)
    )
    if set(enabled_acks) != set(vehicle_ids) or any(
        not isinstance(value, bool) for value in enabled_acks.values()
    ):
        raise SimulationError("PROTOCOL_INVALID", "ACK energy gate is invalid")
    frame_index = int(math.floor(now_s / spec.superframe_s + 1e-9))
    probe_intervals = tuple(
        ProtocolInterval(
            "probe",
            vehicle_id,
            now_s + index * spec.probe_slot_s,
            now_s + (index + 1) * spec.probe_slot_s,
        )
        for index, vehicle_id in enumerate(vehicle_ids)
    )
    ack_start_s = probe_intervals[-1].end_s
    ack_intervals = tuple(
        ProtocolInterval(
            "ack",
            vehicle_id,
            ack_start_s + index * spec.ack_slot_s,
            ack_start_s + (index + 1) * spec.ack_slot_s,
        )
        for index, vehicle_id in enumerate(vehicle_ids)
    )
    ack_starts = {item.vehicle_id: item.start_s for item in ack_intervals}

    transmitted_probes = []
    probe_outcomes = []
    received_by_vehicle = {vehicle_id: [] for vehicle_id in vehicle_ids}
    for interval in probe_intervals:
        sender_id = interval.vehicle_id
        action = ProbeAction(decisions[sender_id])
        if action == ProbeAction.SILENT:
            continue
        packet = probes[sender_id]
        transmitted_probes.append(packet)
        serialization_s = (
            spec.probe_bytes
            * 8.0
            / spec.rate_bps
            * (1.0 + abs(spec.clock_drift_ppm) * 1e-6)
        )
        for receiver_id in vehicle_ids:
            if receiver_id == sender_id:
                continue
            link = acoustic_link(
                spec,
                sender_id,
                positions[sender_id],
                receiver_id,
                positions[receiver_id],
                frame_index,
                oracle,
            )
            arrived_at_s = interval.start_s + serialization_s + link.propagation_s
            success = (
                packet_received(link, "probe", packet.sequence, oracle)
                and arrived_at_s <= ack_starts[receiver_id] + 1e-9
            )
            outcome = AcousticPacketOutcome(
                "probe",
                sender_id,
                receiver_id,
                packet.sequence,
                interval.start_s,
                arrived_at_s,
                link.propagation_s,
                link.snr_db,
                success,
                *_relative_measurements(spec, positions, sender_id, receiver_id,
                                        "probe", packet.sequence, oracle, success),
            )
            probe_outcomes.append(outcome)
            if success:
                received_by_vehicle[receiver_id].append(outcome)

    acks = []
    for interval in ack_intervals:
        if not enabled_acks[interval.vehicle_id]:
            continue
        received = sorted(
            received_by_vehicle[interval.vehicle_id],
            key=lambda item: item.sender_id,
        )
        acks.append(
            AckPacket(
                sender_id=interval.vehicle_id,
                sequence=frame_index,
                sampled_at_s=interval.start_s,
                received_probe_ids=tuple(item.sender_id for item in received),
                quantized_snr=tuple(
                    (item.sender_id, _quantize_snr(item.snr_db))
                    for item in received
                ),
                echoed_rolling_sequences=(tuple(
                    (item.sender_id, probes[item.sender_id].sequence % 4)
                    for item in received
                ) if spec.compact_probe_enabled else ()),
                deadline_level=authorization.get(interval.vehicle_id, AckAuthorizationFields(5, 0)).deadline_level,
                utility_level=authorization.get(interval.vehicle_id, AckAuthorizationFields(5, 0)).utility_level,
            )
        )

    ack_end_s = ack_intervals[-1].end_s
    ack_outcomes = []
    ack_by_sender = {packet.sender_id: packet for packet in acks}
    for interval in ack_intervals:
        packet = ack_by_sender.get(interval.vehicle_id)
        if packet is None:
            continue
        serialization_s = (
            spec.ack_bytes
            * 8.0
            / spec.rate_bps
            * (1.0 + abs(spec.clock_drift_ppm) * 1e-6)
        )
        for receiver_id in vehicle_ids:
            if receiver_id == packet.sender_id:
                continue
            link = acoustic_link(
                spec,
                packet.sender_id,
                positions[packet.sender_id],
                receiver_id,
                positions[receiver_id],
                frame_index,
                oracle,
            )
            arrived_at_s = interval.start_s + serialization_s + link.propagation_s
            success = (
                packet_received(link, "ack", packet.sequence, oracle)
                and arrived_at_s <= ack_end_s + 1e-9
            )
            ack_outcomes.append(
                AcousticPacketOutcome(
                    "ack",
                    packet.sender_id,
                    receiver_id,
                    packet.sequence,
                    interval.start_s,
                    arrived_at_s,
                    link.propagation_s,
                    link.snr_db,
                    success,
                    *_relative_measurements(spec, positions, packet.sender_id,
                                            receiver_id, "ack", packet.sequence, oracle, success),
                )
            )

    return ProbeAckResult(
        frame_index=frame_index,
        start_s=now_s,
        end_s=ack_end_s,
        intervals=probe_intervals + ack_intervals,
        probes=tuple(transmitted_probes),
        acks=tuple(acks),
        probe_outcomes=tuple(probe_outcomes),
        ack_outcomes=tuple(ack_outcomes),
    )


def _validate_inputs(
    now_s: float,
    vehicle_ids: Sequence[str],
    decisions: Mapping[str, ProbeAction],
    probes: Mapping[str, ProbePacket],
    compact_probe_enabled: bool = False,
) -> None:
    if not 3 <= len(vehicle_ids) <= 6:
        raise SimulationError(
            "PROTOCOL_INVALID",
            "Probe/ACK phase requires three to six vehicles",
        )
    if set(decisions) != set(vehicle_ids):
        raise SimulationError(
            "PROTOCOL_INVALID",
            "Probe decisions must cover exactly the active vehicles",
        )
    if now_s < 0 or not math.isfinite(now_s):
        raise SimulationError("PROTOCOL_INVALID", "Superframe time must be finite")
    for vehicle_id in vehicle_ids:
        try:
            action = ProbeAction(decisions[vehicle_id])
        except (TypeError, ValueError) as error:
            raise SimulationError(
                "PROTOCOL_INVALID",
                "Unsupported probe action",
                {"vehicle_id": vehicle_id},
            ) from error
        if action == ProbeAction.SILENT:
            continue
        packet = probes.get(vehicle_id)
        if packet is None or packet.sender_id != vehicle_id:
            raise SimulationError(
                "PROTOCOL_INVALID",
                "Transmitting vehicle requires its own probe packet",
                {"vehicle_id": vehicle_id},
            )
        if packet.protocol_version != (2 if compact_probe_enabled else 1) or packet.sampled_at_s > now_s + 1e-9:
            raise SimulationError(
                "PROTOCOL_INVALID",
                "Probe version or sample time is invalid",
                {"vehicle_id": vehicle_id},
            )
        expected_bid = action == ProbeAction.PROBE_AND_BID
        bid_requested = packet.bid_requested
        if compact_probe_enabled:
            decoded = decode_compact_probe(packet.application_payload)
            if (type(packet.sequence) is not int or packet.sequence < 0
                    or decoded.rolling_sequence != packet.sequence % 4):
                raise SimulationError("PROTOCOL_INVALID", "Probe rolling sequence is invalid")
            if not math.isfinite(packet.sampled_at_s) or packet.sampled_at_s < 0:
                raise SimulationError("PROTOCOL_INVALID", "Probe sample time is invalid")
            bid_requested = decoded.long_request != LongRequest.NONE
        if bid_requested != expected_bid:
            raise SimulationError(
                "PROTOCOL_INVALID",
                "Probe bid flag does not match the selected action",
                {"vehicle_id": vehicle_id},
            )


def _quantize_snr(snr_db: float) -> int:
    return max(-32, min(31, int(round(snr_db))))


def _relative_measurements(spec, positions, sender, receiver, kind, sequence, oracle, success):
    if not spec.compact_probe_enabled or not success:
        return None, None
    dx = positions[sender].x - positions[receiver].x
    dy = positions[sender].y - positions[receiver].y
    keys = (sender, receiver, kind, sequence)
    # Receiver-frame range and global-axis bearing, with independent keyed noise.
    distance = max(0.0, math.hypot(dx, dy) + oracle.normal("acoustic_range", *keys))
    bearing = math.atan2(dy, dx) + .02 * oracle.normal("acoustic_bearing", *keys)
    return distance, (bearing + math.pi) % (2 * math.pi) - math.pi


def _ack_matches(spec, ack, probe):
    return (probe.sender_id in ack.received_probe_ids and
            (not spec.compact_probe_enabled or
             dict(ack.echoed_rolling_sequences).get(probe.sender_id) == probe.sequence % 4))


def reserve_long_slots(
    spec: AcousticProtocolSpec,
    probe_ack: ProbeAckResult,
    proposals: Sequence[LongProposal],
) -> ReservationResult:
    probe_by_sender = {packet.sender_id: packet for packet in probe_ack.probes}
    ack_by_sender = {packet.sender_id: packet for packet in probe_ack.acks}
    delivered_ack_senders = {}
    for outcome in probe_ack.ack_outcomes:
        if outcome.success:
            delivered_ack_senders.setdefault(outcome.receiver_id, set()).add(
                outcome.sender_id
            )

    eligible = []
    rejected = []
    seen = set()
    for proposal in proposals:
        sender_id = proposal.sender_id
        if sender_id in seen:
            raise SimulationError(
                "PROTOCOL_INVALID",
                "A vehicle may submit only one long-packet proposal per frame",
                {"vehicle_id": sender_id},
            )
        seen.add(sender_id)
        reason = _proposal_rejection_reason(
            spec,
            probe_ack,
            proposal,
            probe_by_sender,
            ack_by_sender,
            delivered_ack_senders.get(sender_id, set()),
        )
        if reason is not None:
            rejected.append((sender_id, reason))
            continue
        received_acks = delivered_ack_senders[sender_id]
        recipients = tuple(
            sorted(
                ack_sender
                for ack_sender in received_acks
                if _ack_matches(spec, ack_by_sender[ack_sender], probe_by_sender[sender_id])
            )
        )
        eligible.append((proposal, recipients))

    ranked = sorted(
        eligible,
        key=lambda item: (-item[0].priority, item[0].sender_id),
    )
    selected = ranked[: spec.max_long_slots]
    for proposal, _ in ranked[spec.max_long_slots :]:
        rejected.append((proposal.sender_id, "CAPACITY_EXHAUSTED"))
    reservations = tuple(
        LongReservation(
            sender_id=proposal.sender_id,
            slot_index=slot_index,
            action=LongAction(proposal.action),
            priority=proposal.priority,
            recipients=recipients,
            page=proposal.page,
        )
        for slot_index, (proposal, recipients) in enumerate(selected)
    )
    return ReservationResult(
        reservations=reservations,
        rejected=tuple(sorted(rejected)),
    )


def _proposal_rejection_reason(
    spec,
    probe_ack,
    proposal,
    probe_by_sender,
    ack_by_sender,
    received_ack_senders,
):
    try:
        action = LongAction(proposal.action)
    except (TypeError, ValueError):
        return "INVALID_ACTION"
    if action == LongAction.CANCEL_LONG:
        return "CANCELLED"
    if proposal.priority not in range(4):
        return "INVALID_PRIORITY"
    probe = probe_by_sender.get(proposal.sender_id)
    if probe is None or not (
        decode_compact_probe(probe.application_payload).long_request != LongRequest.NONE
        if spec.compact_probe_enabled else probe.bid_requested
    ):
        return "NO_BID_PROBE"
    page = proposal.page
    if (
        page is None
        or page.source_id != proposal.sender_id
        or page.kind != action
        or page.page_count <= 0
        or page.page_index not in range(page.page_count)
    ):
        return "INVALID_PAGE"
    own_ack = ack_by_sender.get(proposal.sender_id)
    if own_ack is None:
        return "NO_ACK"
    if probe_ack.end_s - own_ack.sampled_at_s > spec.ack_max_age_s + 1e-9:
        return "STALE_ACK"
    known_neighbors = set(own_ack.received_probe_ids)
    for neighbor_id in known_neighbors:
        neighbor_ack = ack_by_sender.get(neighbor_id)
        if (
            neighbor_ack is not None
            and probe_ack.end_s - neighbor_ack.sampled_at_s
            > spec.ack_max_age_s + 1e-9
        ):
            return "STALE_ACK"
    if not known_neighbors.issubset(received_ack_senders):
        return "INCOMPLETE_TWO_HOP_VIEW"
    recipients = {
        sender_id
        for sender_id in received_ack_senders
        if _ack_matches(spec, ack_by_sender[sender_id], probe)
    }
    if not recipients:
        return "NO_ACK"
    return None


def deliver_long_pages(
    spec: AcousticProtocolSpec,
    probe_ack: ProbeAckResult,
    reservations: Sequence[LongReservation],
    positions: Mapping[str, Point2D],
    oracle: RandomOracle,
) -> LongPhaseResult:
    intervals = []
    outcomes = []
    deliveries = []
    serialization_s = (
        spec.long_page_bytes
        * 8.0
        / spec.rate_bps
        * (1.0 + abs(spec.clock_drift_ppm) * 1e-6)
    )
    for reservation in sorted(reservations, key=lambda item: item.slot_index):
        if reservation.slot_index not in range(spec.max_long_slots):
            raise SimulationError(
                "PROTOCOL_INVALID",
                "Long-packet slot index is outside the fixed superframe",
            )
        start_s = probe_ack.end_s + reservation.slot_index * spec.long_slot_s
        interval = ProtocolInterval(
            "long",
            reservation.sender_id,
            start_s,
            start_s + spec.long_slot_s,
        )
        intervals.append(interval)
        for receiver_id in reservation.recipients:
            link = acoustic_link(
                spec,
                reservation.sender_id,
                positions[reservation.sender_id],
                receiver_id,
                positions[receiver_id],
                probe_ack.frame_index,
                oracle,
            )
            arrived_at_s = start_s + serialization_s + link.propagation_s
            success = (
                packet_received(
                    link,
                    "long",
                    reservation.page.sequence,
                    oracle,
                )
                and arrived_at_s <= interval.end_s + 1e-9
            )
            outcomes.append(
                AcousticPacketOutcome(
                    "long",
                    reservation.sender_id,
                    receiver_id,
                    reservation.page.sequence,
                    start_s,
                    arrived_at_s,
                    link.propagation_s,
                    link.snr_db,
                    success,
                    *_relative_measurements(spec, positions, reservation.sender_id,
                                            receiver_id, "long", reservation.page.sequence, oracle, success),
                )
            )
            if success:
                deliveries.append(
                    LongDelivery(
                        receiver_id,
                        reservation.page,
                        arrived_at_s,
                        link.snr_db,
                    )
                )
    end_s = max((item.end_s for item in intervals), default=probe_ack.end_s)
    if end_s > probe_ack.start_s + spec.superframe_s + 1e-9:
        raise SimulationError(
            "PROTOCOL_INVALID",
            "Long-packet phase exceeds the fixed superframe",
        )
    return LongPhaseResult(
        start_s=probe_ack.end_s,
        end_s=end_s,
        intervals=tuple(intervals),
        outcomes=tuple(outcomes),
        deliveries=tuple(deliveries),
        collision_count=0,
    )


def build_delta_pages(
    source_id: str,
    first_sequence: int,
    route_revision: int,
    sampled_at_s: float,
    coverage_delta: Sequence[CoverageDelta],
    task_deltas: Sequence[TaskDelta],
    max_entries_per_page: int,
) -> tuple:
    if max_entries_per_page <= 0:
        raise SimulationError(
            "PROTOCOL_INVALID",
            "Delta page capacity must be positive",
        )
    ordered_coverage = sorted(
        coverage_delta,
        key=lambda item: (-item.information_value, item.cell),
    )
    ordered_tasks = sorted(
        task_deltas,
        key=lambda item: (
            -item.severity,
            -item.age_s,
            -item.information_value,
            item.key,
        ),
    )
    entries = [("task", item) for item in ordered_tasks]
    entries.extend(("coverage", item) for item in ordered_coverage)
    if not entries:
        return ()
    chunks = [
        entries[index : index + max_entries_per_page]
        for index in range(0, len(entries), max_entries_per_page)
    ]
    page_count = len(chunks)
    pages = []
    for page_index, chunk in enumerate(chunks):
        pages.append(
            LongPage(
                source_id=source_id,
                sequence=first_sequence + page_index,
                route_revision=route_revision,
                page_index=page_index,
                page_count=page_count,
                kind=LongAction.SEND_DELTA_PAGE,
                sampled_at_s=sampled_at_s,
                coverage_delta=tuple(
                    item for kind, item in chunk if kind == "coverage"
                ),
                task_deltas=tuple(item for kind, item in chunk if kind == "task"),
                state_delta=None,
            )
        )
    return tuple(pages)
