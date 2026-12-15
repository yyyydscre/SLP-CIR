"""Deterministic directed acoustic-link model for distributed protocols."""

import math
from typing import Mapping, Tuple

from .distributed_models import AcousticLink, AcousticProtocolSpec
from .models import Point2D
from .randomness import RandomOracle


def acoustic_link(
    spec: AcousticProtocolSpec,
    sender_id: str,
    sender_position: Point2D,
    receiver_id: str,
    receiver_position: Point2D,
    frame_index: int,
    oracle: RandomOracle,
) -> AcousticLink:
    distance_m = math.hypot(
        receiver_position.x - sender_position.x,
        receiver_position.y - sender_position.y,
    )
    in_range = distance_m <= spec.max_range_m + 1e-9
    reference_distance_m = 10.0
    path_loss_db = 20.0 * math.log10(
        max(distance_m, 1.0) / reference_distance_m
    ) + spec.attenuation_db_per_m * distance_m
    noise_db = spec.noise_sigma_db * oracle.normal(
        "acoustic_snr",
        sender_id,
        receiver_id,
        int(frame_index),
    )
    snr_db = (
        spec.snr_threshold_db
        + spec.reference_snr_margin_db
        - path_loss_db
        - spec.background_noise_db
        + noise_db
    )
    if in_range:
        margin = max(-60.0, min(60.0, (snr_db - spec.snr_threshold_db) / 2.0))
        success_probability = 1.0 / (1.0 + math.exp(-margin))
    else:
        success_probability = 0.0
    if spec.outage_period_frames and int(frame_index) % spec.outage_period_frames < spec.outage_frames:
        success_probability = 0.0
    return AcousticLink(
        sender_id=str(sender_id),
        receiver_id=str(receiver_id),
        frame_index=int(frame_index),
        distance_m=distance_m,
        snr_db=snr_db,
        propagation_s=(
            distance_m / spec.sound_speed_mps * spec.propagation_delay_scale
        ),
        success_probability=success_probability,
        in_range=in_range,
        burst_loss_probability=spec.burst_loss_probability,
        ack_loss_probability=spec.ack_loss_probability,
        long_loss_probability=spec.long_loss_probability,
    )


def packet_received(
    link: AcousticLink,
    packet_kind: str,
    sequence: int,
    oracle: RandomOracle,
) -> bool:
    if not link.in_range or link.success_probability <= 0.0:
        return False
    draw = oracle.uniform(
        "acoustic_packet",
        link.sender_id,
        link.receiver_id,
        link.frame_index,
        str(packet_kind),
        int(sequence),
    )
    loss_probability = link.burst_loss_probability
    if str(packet_kind) == "ack":
        loss_probability = 1.0 - (
            (1.0 - loss_probability) * (1.0 - link.ack_loss_probability)
        )
    elif str(packet_kind) == "long":
        loss_probability = 1.0 - (
            (1.0 - loss_probability) * (1.0 - link.long_loss_probability)
        )
    return draw < link.success_probability * (1.0 - loss_probability)


def neighbor_graph(
    spec: AcousticProtocolSpec,
    positions: Mapping[str, Point2D],
    frame_index: int,
    oracle: RandomOracle,
) -> Mapping[str, Tuple[AcousticLink, ...]]:
    result = {}
    vehicle_ids = tuple(sorted(positions))
    for sender_id in vehicle_ids:
        links = []
        for receiver_id in vehicle_ids:
            if sender_id == receiver_id:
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
            if link.in_range:
                links.append(link)
        result[sender_id] = tuple(links)
    return result
