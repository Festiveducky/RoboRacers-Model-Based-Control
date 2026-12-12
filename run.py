"""Map or race with the AutoDRIVE multi-track player."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time

import numpy as np

from sim.player import DEFAULT_SOURCE, TRACKS, Simulator
from localization.core import Lines, Localizer, compose, inverse, wrap


def run(options, output, publish=lambda _: None, stopped=lambda: False, mapping_driver=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    official = getattr(options, "official", False)
    official_pace = official and getattr(options, "official_pace", False)
    official_compensation = official and getattr(options, "official_compensation", False)
    rate = min(options.rate, 10) if official_pace else options.rate
    if official:
        from sim.official import SPAWNS, TRACK, OfficialSimulator, find_player, predict_pose
        if options.track not in SPAWNS or options.mode not in ("map", "race"):
            raise ValueError("Official mode supports mapping and racing on ICRA 2025 and ICRA 2026.")
        if official_pace and (options.track != TRACK or options.mode != "race"):
            raise ValueError("The stock Track 3 pace limits apply to ICRA 2026 races.")
        player = options.official_player or (find_player(options.source) if options.track == TRACK else None)
        if player is None or not player.is_file():
            raise ValueError("Select the official AutoDRIVE Simulator executable.")
        simulator = OfficialSimulator(player, options.source, output, publish, stopped,
                                      options.official_port, rate, track=options.track)
        simulator.compensate_timing = official_compensation
    else:
        simulator = Simulator(options.source, options.track, output, options.visible, options.time_scale)
    if options.mode == "map":
        from localization.mapping import Explorer, save_map
        controller = Explorer(1 if options.wall_side == "left" else -1)
        localizer = Localizer()
    else:
        from tracking.mpc import MPC, PROFILE_MODEL, Route, pace_limits
        manifest = options.map_dir / "summary.json"
        if manifest.is_file() and json.loads(manifest.read_text())["track"] != options.track:
            raise ValueError(f"{options.map_dir} was recorded on a different track")
        with np.load(options.map_dir / "walls.npz") as data:
            localizer = Localizer(Lines(data["points"], data["normals"]))
        speed_cap, lateral_cap = pace_limits(options.track, options.speed, options.lateral)
        path_file = getattr(options, "path", None) or options.map_dir / "route/path.npz"
        tight_lateral = getattr(options, "tight_lateral", None)
        route = Route(path_file, speed_cap, lateral_cap, tight_lateral)
        if options.profile is not None:
            route.load_speed_profile(options.profile)
        if official_pace:
            from planning.profile import OFFICIAL_TRACK3_PACE
            route.apply_pace_limit(*OFFICIAL_TRACK3_PACE)
        controller = MPC(route, rate)
        np.savez_compressed(output / "profile.npz", s=route.s, xy=route.xy,
                            speed=route.speed, curvature=route.curvature)
    keyframes, laps, solve_times, update_times = [], [], [], []
    result = "timed out"
    with simulator as sim:
        with (output / "telemetry.jsonl").open("w", buffering=1) as log:
            frame = sim.frame()
            initial_laps, lap_count = frame.laps, frame.laps
            start = frame.time
            next_control = start
            received_scans = 0
            skipped_scans = 0
            command_times = []
            scans_per_control = round(frame.scan_rate / rate)
            if not official and (scans_per_control < 1 or
                                 not np.isclose(scans_per_control * rate, frame.scan_rate)):
                raise ValueError(f"Control rate must divide the {frame.scan_rate:g} Hz LiDAR rate")
            throttle, steer = 0.0, 0.0
            while frame.time - start < options.timeout and not stopped():
                processed_at = time.perf_counter()
                pose = localizer.update(frame)
                ground = compose(inverse(sim.origin), frame.truth)
                offset = pose - ground
                offset[2] = wrap(offset[2])
                if options.mode == "map" and (not keyframes or
                        np.linalg.norm(pose[:2] - keyframes[-1][0][:2]) >= 0.14):
                    keyframes.append((pose.copy(), frame.scan, frame.lidar_rays))
                if frame.collisions:
                    result = "collision"
                    break
                if frame.laps > lap_count:
                    lap_count = frame.laps
                    # The stock lap clock also counts time spent in the menu before connecting.
                    seconds = frame.time - start if official and not laps else frame.lap_time
                    laps.append(seconds)
                    publish({"status": f"Clean lap {len(laps)} in {seconds:.3f} s"})
                if (options.mode == "map" and abs(pose[2]) > 1.5 * np.pi
                        and np.linalg.norm(pose[:2]) < 0.60 and abs(wrap(pose[2])) < 0.80):
                    keyframes.append((pose.copy(), frame.scan, frame.lidar_rays))
                    save_map(output, keyframes, frame)
                    result = "completed"
                    break
                if options.mode == "race" and frame.laps - initial_laps >= options.laps:
                    result = "completed"
                    break
                control_due = (frame.time >= next_control - 1e-5 if official
                               else received_scans % scans_per_control == 0)
                if control_due:
                    command_times.append(frame.time)
                    if official:
                        next_control = start + (np.floor((frame.time-start)*rate+1e-4)+1) / rate
                    begin = time.perf_counter()
                    if options.mode == "map":
                        throttle, steer = (controller.command(frame)
                                           if mapping_driver is None else mapping_driver(frame))
                    else:
                        try:
                            control_pose = (predict_pose(pose, localizer.speed, frame.gyro)
                                            if official_compensation else pose)
                            throttle, steer = controller.solve(control_pose, localizer.speed, frame.steering)
                        except RuntimeError as exc:
                            result = str(exc)
                            break
                    solve_times.append(time.perf_counter() - begin)
                    update_times.append(time.perf_counter() - processed_at)
                    row = dict(t=frame.time-start, sequence=frame.sequence, pose=pose.tolist(),
                               truth=ground.tolist(), error=offset.tolist(), speed=localizer.speed,
                               truth_speed=frame.truth_speed, throttle=throttle, steering=steer,
                               wheel_angle=frame.steering,
                               lap_count=frame.laps, solve_ms=1000*solve_times[-1])
                    log.write(json.dumps(row) + "\n")
                    publish(row | {"scan": frame.scan})
                try:
                    next_frame = sim.step(throttle, steer)
                except RuntimeError as exc:
                    if not official:
                        raise
                    result = str(exc)
                    break
                if next_frame.sequence <= frame.sequence:
                    raise RuntimeError(f"Received out-of-order LiDAR sequence {next_frame.sequence}")
                skipped_scans += next_frame.sequence - frame.sequence - 1
                frame = next_frame
                received_scans += 1
    if stopped():
        result = "stopped"
    summary = dict(track=options.track, mode=options.mode, result=result,
                   mapping_driver=("wall follower" if mapping_driver is None else "Unity-guided")
                   if options.mode == "map" else None,
                   clean_laps_s=laps, collisions=frame.collisions, simulated_seconds=frame.time-start,
                   control_hz=rate, scans_per_control=None if official else scans_per_control,
                   skipped_lidar_scans=None if official else skipped_scans,
                   player="official" if official else "multitrack",
                   command_period_max_ms=float(1000 * max(np.diff(command_times)))
                   if len(command_times) > 1 else None,
                   solver_p95_ms=float(1000 * np.quantile(solve_times, 0.95)) if solve_times else None,
                   processing_p95_ms=float(1000 * np.quantile(update_times, 0.95)) if update_times else None,
                   missed_compute_deadlines=sum(elapsed > 1/rate for elapsed in update_times))
    if official_pace:
        summary["official_pace_limit"] = OFFICIAL_TRACK3_PACE
    if official_compensation:
        summary["official_compensation"] = True
    if options.mode == "race":
        summary["map_dir"] = str(options.map_dir.resolve())
        summary["path_file"] = str(path_file.resolve())
        summary["ideal_lap_s"] = float(np.sum(2 * route.ds / (route.speed + np.roll(route.speed, -1))))
        if options.profile is None:
            summary.update(profile_model=PROFILE_MODEL, max_speed_mps=speed_cap,
                           lateral_accel_mps2=lateral_cap)
            if tight_lateral is not None:
                summary["tight_lateral_accel_mps2"] = tight_lateral
        else:
            summary.update(profile_model="saved", profile_file=str(options.profile.resolve()),
                           max_speed_mps=float(np.max(route.speed)))
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lap_text = ", ".join(f"{lap:.3f} s" for lap in laps)
    outcome = f"{options.mode.capitalize()} {result}. " + (f"Clean laps {lap_text}. " if laps else "")
    publish({"status": outcome + f"Logs saved in {output}."})
    return summary


def parser():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("mode", choices=("map", "plan", "race", "gui"))
    args.add_argument("--track", choices=TRACKS, default="icra-2026")
    args.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    args.add_argument("--output", type=Path, default=Path(__file__).parent / "runs")
    args.add_argument("--map-dir", type=Path)
    args.add_argument("--path", type=Path, help="race on an explicit path.npz in the selected map frame")
    args.add_argument("--official", action="store_true", help="use a stock ICRA 2025 or ICRA 2026 player")
    args.add_argument("--official-pace", action="store_true",
                      help="apply the stock Track 3 pace limits to the selected speed profile")
    args.add_argument("--official-compensation", action="store_true",
                      help="synchronize official bridge replies and predict pose at command application")
    args.add_argument("--official-player", type=Path, help="path to the official AutoDRIVE executable")
    args.add_argument("--official-port", type=int, default=4567, help="localhost port for the stock player")
    args.add_argument("--rate", type=float, default=10)
    args.add_argument("--wall-side", choices=("left", "right"), default="right")
    args.add_argument("--timeout", type=float, default=100)
    args.add_argument("--laps", type=int, default=3)
    args.add_argument("--speed", type=float, help="speed cap in m/s (defaults to the selected course's pace)")
    args.add_argument("--lateral", type=float, help="lateral acceleration cap in m/s²")
    args.add_argument("--tight-lateral", type=float, help="optional lower acceleration cap for tight bends")
    args.add_argument("--profile", type=Path, help="race with a saved profile.npz for this raceline")
    args.add_argument("--visible", action="store_true")
    args.add_argument("--time-scale", type=float, default=1)
    return args


if __name__ == "__main__":
    arguments = parser()
    options = arguments.parse_args()
    if options.profile is not None and (options.mode != "race" or options.speed is not None
                                        or options.lateral is not None or options.tight_lateral is not None):
        arguments.error("--profile is for race mode and already contains the speed targets.")
    if options.path is not None and options.mode != "race":
        arguments.error("--path is for race mode.")
    if options.tight_lateral is not None and options.mode != "race":
        arguments.error("--tight-lateral is for race mode.")
    if options.official_pace and not options.official:
        arguments.error("--official-pace requires --official.")
    if options.official_compensation and not options.official:
        arguments.error("--official-compensation requires --official.")
    if options.mode == "gui":
        from ui.viewer import show
        show(options)
    elif options.mode == "plan":
        from localization.mapping import plan
        plan(options.map_dir or options.output)
    else:
        if options.rate <= 0 or options.timeout <= 0 or options.laps <= 0:
            raise SystemExit("Rate, timeout and laps must be positive.")
        if options.mode == "race" and options.map_dir is None:
            raise SystemExit("Race requires --map-dir.")
        output = options.output
        if output == Path(__file__).parent / "runs":
            output = output / options.track / datetime.now().strftime(f"{options.mode}-%Y%m%d-%H%M%S")
        def publish(row):
            if options.official and "status" in row:
                print(row["status"], flush=True)

        summary = run(options, output, publish)
        print(json.dumps(summary, indent=2))
        raise SystemExit(summary["result"] != "completed")
