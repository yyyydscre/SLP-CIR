"""Run a selected M3 fault through the original SLP-CIR superframe kernel."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import time

SCENARIO_SHA = "7d059b2a8cb9b3f769df5d2da985bac1e90b1a420ad0e81861fbf785f2b62ade"
ROUTE_SHA = "90937e176f57c5f907ea01bc49fd1acfe5be17cf8c4540030b027d9cce84d930"
SEED = 114


def emit(kind, **payload):
    print(json.dumps({"kind": kind, **payload}, separators=(",", ":"), allow_nan=False), flush=True)


def verified_json(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("M3 source artifact hash mismatch")
    return json.loads(raw)


def build_scenario(raw, boat, fault_time):
    from coverage_sim import models
    from coverage_sim.config import _vehicle

    def point(value):
        return models.Point2D(**value)

    environment = raw["environment"]
    catalog = raw["vehicle_catalog"]
    return models.Scenario(
        name=raw["name"],
        environment=models.EnvironmentSpec(**{
            **environment,
            "boundary": tuple(map(point, environment["boundary"])),
            "obstacles": tuple(tuple(map(point, polygon)) for polygon in environment["obstacles"]),
            "coordinator": point(environment["coordinator"]),
            "base_current_mps": point(environment["base_current_mps"]),
        }),
        vehicle_catalog=tuple(_vehicle({
            **item, "start": (item["start"]["x"], item["start"]["y"]),
            "recovery": (item["recovery"]["x"], item["recovery"]["y"]),
        }) for item in catalog),
        active_vehicle_ids=tuple(raw["active_vehicle_ids"]),
        communication=models.CommunicationSpec(**raw["communication"]),
        planner_weights=models.PlannerWeights(**{k: tuple(v) for k, v in raw["planner_weights"].items()}),
        scheduler_weights=models.SchedulerWeights(**{k: tuple(v) for k, v in raw["scheduler_weights"].items()}),
        acoustic_protocol=models.AcousticProtocolSpec(**raw["acoustic_protocol"]),
        coverage_planner=models.CoveragePlannerSpec(**raw["coverage_planner"]),
        events=(models.EventSpec(kind="mission_fault", start_s=fault_time, vehicle_id=boat),),
    )


def build_kernel(source_root, scenario):
    from coverage_sim.config import load_scenario, scenario_hash
    from coverage_sim.distributed_simulator import DistributedSuperframeKernel, _SETUP_CACHE
    from coverage_sim.geometry import build_free_space, rasterize_free_space
    from coverage_sim.planning_artifacts import _decode_artifact, InitialRouteArtifactKey
    from coverage_sim.reverse_adjacency import (
        ReverseAdjacencyArtifactKey, ReverseAdjacencyBinding, ReverseAdjacencyRegistry,
        load_validated_reverse_adjacency_artifact,
    )
    from coverage_sim.simulator import _InitialSetup

    route = source_root / "data/initial-routes.json"
    initial = _decode_artifact(verified_json(route, ROUTE_SHA), ROUTE_SHA)
    nominal = load_scenario(source_root / "scenarios/coverage_m3_corridors.yaml")
    # The archived seed increased AUV-05's launch energy after initial planning.
    nominal_energy = {vehicle.id: vehicle.initial_energy_wh for vehicle in nominal.vehicle_catalog}
    route_scenario = replace(scenario, vehicle_catalog=tuple(
        replace(vehicle, initial_energy_wh=nominal_energy[vehicle.id])
        for vehicle in scenario.vehicle_catalog
    ))
    if initial.key != InitialRouteArtifactKey.from_scenario(route_scenario):
        raise ValueError("M3 initial-route authority mismatch")
    space = build_free_space(scenario)
    grid = rasterize_free_space(space, scenario.environment.grid_resolution_m)
    root = (source_root / "data/adjacency").resolve()
    bindings = {}
    for vehicle in scenario.vehicles:
        key = ReverseAdjacencyArtifactKey.from_inputs(
            scenario, grid, vehicle, heading_bins=scenario.coverage_planner.heading_bins, sample_step_m=0.5
        )
        if key in bindings:
            continue
        artifact = load_validated_reverse_adjacency_artifact(root, key, free_space=space, grid=grid, vehicle=vehicle)
        if artifact is None:
            bindings.clear()
            break
        bindings[key] = ReverseAdjacencyBinding(artifact, space, grid, vehicle)
    registry = ReverseAdjacencyRegistry(bindings.values()) if bindings else None
    if registry is None:
        # Use the original online connector when this map has no precomputed adjacency.
        scenario = replace(scenario, coverage_planner=replace(
            scenario.coverage_planner, require_precomputed_adjacency=False
        ))
    _SETUP_CACHE[(scenario_hash(scenario), str(root))] = _InitialSetup(
        space, grid, initial.partition, initial.routes, initial.planning_runtime_s, registry
    )
    return DistributedSuperframeKernel(scenario, seed=SEED, adjacency_artifact_root=root)


def as_row(point):
    return [point.time_s, round(point.truth_x, 3), round(point.truth_y, 3), round(point.energy_wh, 2),
            point.route_revision, point.status == "FAULTED", round(point.heading_rad, 5)]


def record_frame_events(frame, boat, fault_time, events, task_pages):
    if frame.probe_ack.start_s < fault_time:
        return
    for item in frame.reservation.reservations:
        page = item.page
        state = page.state_delta
        if (item.sender_id == boat and page.sampled_at_s >= fault_time
                and state is not None and state.health == "FAULTED" and state.sampled_at_s >= fault_time
                and any(task.key.source_vehicle_id == boat for task in page.task_deltas)):
            task_pages[page.sequence] = frame
    for kind, outcomes in (("probe", frame.probe_ack.probe_outcomes), ("ack", frame.probe_ack.ack_outcomes)):
        matching = (item for item in outcomes if item.success and
                    (item.sender_id == boat if kind == "probe" else item.receiver_id == boat))
        outcome = min(matching, key=lambda item: item.arrived_at_s, default=None)
        if outcome:
            payload = {"time": outcome.arrived_at_s, "sender": outcome.sender_id, "receiver": outcome.receiver_id}
            if kind == "ack":
                payload["snrDb"] = outcome.snr_db
            events.setdefault(kind, payload)


def record_kernel_events(raw_events, boat, fault_time, events, revisions, task_pages):
    for at, _, kind, _, vehicle, success, details in sorted(raw_events):
        if at < fault_time:
            continue
        if kind == "FAULT_APPLIED" and vehicle == boat:
            events["fault"] = {"time": at, "boat": boat}
        elif (kind == "LONG_PAGE_RECEIVED" and vehicle == boat and success and "page" not in events
              and details.get("sequence") in task_pages
              and details.get("merge_reason") == "APPLIED" and details.get("updated_task_count", 0) > 0):
            frame = task_pages[details["sequence"]]
            events["frame"] = {"time": frame.probe_ack.end_s, "number": frame.frame_index,
                               "probes": len(frame.probe_ack.probes), "longs": len(frame.reservation.reservations)}
            events["page"] = {"time": at, "sender": boat, "receiver": details["receiver_id"],
                              "sequence": details["sequence"], "tasks": details["updated_task_count"]}
        elif (kind == "PATH_COMMAND_APPLIED" and success
              and details.get("task_key", "").startswith(boat + ":")):
            revisions[vehicle].add(details["route_revision"])
            events.setdefault("commit", {"time": at, "boat": vehicle, "taskKey": details["task_key"],
                                         "revision": details["route_revision"],
                                         "planningS": details.get("replan_latency_s", 0.0)})


def run(args):
    import numpy as np

    sys.path.insert(0, str(args.source))
    from coverage_sim.rule_policy import EfficiencyCommunicationPolicy

    data = verified_json(args.source / "data/m3-114.json", SCENARIO_SHA)
    scenario = build_scenario(data, args.boat, args.time)
    dt = scenario.environment.dt_s
    if args.boat not in scenario.active_vehicle_ids or not 0 <= args.time < scenario.environment.max_time_s or args.time % dt:
        raise ValueError("Invalid fault time or boat")
    started = time.monotonic()
    emit("progress", phase="preparing", time=0)
    kernel = build_kernel(args.source, scenario)
    policy = EfficiencyCommunicationPolicy()
    grid = kernel.setup.grid
    events = {}
    task_pages = {}
    revisions = {boat: set() for boat in scenario.active_vehicle_ids}
    first_cover = np.full(grid.free_mask.shape, np.inf)
    released = set()
    tracks = {boat: [] for boat in scenario.active_vehicle_ids}
    track_cursor = event_cursor = 0
    emit("init", replay={
        "source": {"map": "M3", "seed": SEED, "mode": "trial", "boat": args.boat, "faultTime": args.time},
        "start": max(0.0, args.time - 30), "end": 0.0, "faultBoat": args.boat,
        "protocol": data["acoustic_protocol"], "depthM": data["environment"]["operating_depth_m"],
        "boundary": data["environment"]["boundary"], "obstacles": data["environment"]["obstacles"],
        "grid": {"rows": grid.height, "cols": grid.width, "resolutionM": grid.resolution_m,
                 "firstCover": [scenario.environment.max_time_s + 1 if free else None for free in grid.free_mask.flat],
                 "faultCells": []},
        "tracks": tracks, "events": {}, "takeoverRevisions": {},
    })
    last_publish = time.monotonic()
    delta = []
    while not kernel.terminated:
        step = kernel.run_superframe(policy=policy)
        now = kernel.time_s
        newly_covered = np.isinf(first_cover) & grid.free_mask & (
            kernel.truth_coverage.confidence >= scenario.environment.confidence_threshold
        )
        first_cover[newly_covered] = now
        delta.extend(np.flatnonzero(newly_covered).tolist())
        record_frame_events(step.frame, args.boat, args.time, events, task_pages)
        record_kernel_events(kernel.raw_events[event_cursor:], args.boat, args.time, events, revisions, task_pages)
        task_pages = {sequence: frame for sequence, frame in task_pages.items()
                      if now - frame.probe_ack.start_s < 2 * kernel.spec.superframe_s}
        event_cursor = len(kernel.raw_events)
        if "fault" in events:
            for task, cells in kernel.task_cells.items():
                if task.source_vehicle_id == args.boat:
                    released.update(row * grid.width + col for row, col in cells if grid.free_mask[row, col])
        for point in kernel.trajectories[track_cursor:]:
            if point.time_s >= max(0, args.time - 30) and (
                point.time_s % 2.5 == 0 or point.time_s == now or point.time_s == args.time
            ):
                tracks[point.vehicle_id].append(as_row(point))
        track_cursor = len(kernel.trajectories)
        wall = time.monotonic()
        if kernel.terminated and step.truth_coverage_ratio >= kernel.coverage_target_ratio:
            events["complete"] = {"time": now}
        # Stop between completed superframes so all published events and poses share a time boundary.
        done = kernel.terminated or (args.wall_limit is not None and wall - started >= args.wall_limit)
        if done or wall - last_publish >= 2:
            emit("chunk", end=now, ratio=step.truth_coverage_ratio,
                 coverage=[[i, float(first_cover.flat[i])] for i in delta], events=events,
                 faultCells=sorted(released), tracks=tracks,
                 revisions={boat: sorted(values) for boat, values in revisions.items()})
            tracks = {boat: [] for boat in tracks}
            delta.clear()
            last_publish = wall
        if done:
            emit("done", reason=kernel.termination if kernel.terminated else "WORKER_TIME_LIMIT")
            return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--boat", required=True)
    parser.add_argument("--time", type=float, required=True)
    parser.add_argument("--wall-limit", type=float)
    arguments = parser.parse_args()
    run(arguments)
