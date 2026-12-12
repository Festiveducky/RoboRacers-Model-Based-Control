"""Rank candidate paths and profiles using matched Unity races."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from planning.joint import corner_exit_weights
from run import parser, run


def corner_exit_errors(reference, logs):
    """Measure signed outward deviation on uniformly spaced reference stations."""
    with np.load(reference) as data:
        s, xy = data["s"], data["xy"]
        heading, curvature = data["heading"], data["curvature"]
    weights = corner_exit_weights(s, curvature)
    exits = np.abs(weights) >= .20
    if not exits.any():
        return None
    tangent = np.column_stack((np.cos(heading), np.sin(heading)))
    normal = np.column_stack((-np.sin(heading), np.cos(heading)))
    tree = cKDTree(xy)
    period = (s[1] - s[0]) * len(s)
    outward = []
    for log in logs:
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        laps = np.asarray([row["lap_count"] for row in rows])
        points = np.asarray([row["truth"][:2] for row in rows])
        for lap in np.unique(laps)[1:]:
            samples = points[laps == lap]
            if len(samples) < 2:
                continue
            _, index = tree.query(samples)
            delta = samples - xy[index]
            station = s[index] + np.sum(delta * tangent[index], axis=1)
            lateral = np.sum(delta * normal[index], axis=1)
            shifted = np.interp(s[exits], station, lateral, period=period)
            outward.extend(-np.sign(weights[exits]) * shifted)
    return tuple(float(value) for value in np.quantile(outward, (.5, .9))) if outward else None


def summarize(name, results, laps):
    flying = [time for result in results for time in result["clean_laps_s"][1:]]
    clean_laps = sum(len(result["clean_laps_s"]) for result in results)
    collisions = sum(result["collisions"] for result in results)
    completed = sum(result["result"] == "completed" for result in results)
    skipped = [result["skipped_lidar_scans"] for result in results]
    return dict(name=name, clean_laps=clean_laps, planned_laps=len(results)*laps,
                completed=completed, attempts=len(results), collisions=collisions,
                ideal_lap_s=results[0].get("ideal_lap_s"),
                median_flying_s=float(np.median(flying)) if flying else None,
                p90_flying_s=float(np.quantile(flying, .90)) if flying else None,
                best_flying_s=min(flying, default=None),
                max_command_period_ms=max((result["command_period_max_ms"] or 0 for result in results)),
                missed_compute_deadlines=sum(result["missed_compute_deadlines"] for result in results),
                skipped_lidar_scans=None if None in skipped else sum(skipped))


def rank(row):
    """Use pace only after accounting for failed attempts and missed laps."""
    return (-row["completed"], row["collisions"], -row["clean_laps"],
            row["median_flying_s"] or float("inf"), row["p90_flying_s"] or float("inf"))


def compare(config, output, attempts, laps, time_scale, *, source=None,
            official=False, publish=None, stopped=lambda: False):
    track, survey = config["track"], config["map"]
    candidates = config["candidates"]
    allowed = {"path", "profile", "speed", "lateral", "tight_lateral", "rate"}
    names = [item["name"] for item in candidates]
    if not names or len(names) != len(set(names)) or any(
            not name or name in (".", "..") or Path(name).name != name for name in names):
        raise ValueError("Candidate names must be distinct directory names.")
    race_args = {}
    for item in candidates:
        settings = {key: value for key, value in item.items() if key != "name"}
        if settings.keys() - allowed:
            raise ValueError(f"Unknown settings for {item['name']}.")
        if "profile" in settings and settings.keys() & {"speed", "lateral", "tight_lateral"}:
            raise ValueError(f"{item['name']} combines a saved profile with pace settings.")
        args = ["race", "--track", track, "--map-dir", survey, "--laps", str(laps),
                "--time-scale", str(time_scale), "--timeout", str(config.get("timeout", 100))]
        if official:
            args += ["--official", "--official-compensation"]
        if source is not None:
            args += ["--source", str(source)]
        for key, value in settings.items():
            args += ["--" + key.replace("_", "-"), str(value)]
        race_args[item["name"]] = parser().parse_args(args)
    output.mkdir(parents=True)
    (output / "config.json").write_text(json.dumps(config | dict(attempts=attempts, laps=laps,
                                                                  time_scale=time_scale, official=official), indent=2))
    results = {name: [] for name in names}
    ranking = []
    player = "Official compensated" if official else "Lockstep"

    def race_progress(message):
        next_update = 0.

        def update(row):
            nonlocal next_update
            if official and "status" in row:
                if publish is None:
                    print(row["status"], flush=True)
                else:
                    publish(row["status"])
            elif not official and publish is not None and "t" in row:
                elapsed = row["t"]
                if elapsed >= next_update:
                    next_update = elapsed + 1.
                    publish(f"{message} · {elapsed:.1f} s simulated · laps {row['lap_count']}/{laps}")

        return update

    for attempt in range(1, attempts + 1):
        # Interleave candidates so a single slow period on the host does not affect one candidate alone.
        for index, name in enumerate(names, 1):
            if stopped():
                return ranking
            message = (f"{player} {output.name} · candidate {index}/{len(names)} {name}"
                       f" · attempt {attempt}/{attempts}")
            if publish is not None:
                publish(f"{message} · starting player")
            elif official:
                print(message, flush=True)
            item = run(race_args[name], output / name / str(attempt), publish=race_progress(message),
                       stopped=stopped)
            results[name].append(item)
            print(name, attempt, item["result"], item["clean_laps_s"], flush=True)
            if publish is not None and not official:
                publish(f"{message} · {item['result']} · {len(item['clean_laps_s'])}/{laps} clean laps"
                        f" · {item['collisions']} collisions")
        ranking = sorted((summarize(name, results[name], laps) for name in names), key=rank)
        (output / "ranking.json").write_text(json.dumps(ranking, indent=2) + "\n")
    return ranking


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("config", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--attempts", type=int, default=2)
    cli.add_argument("--laps", type=int, default=3)
    cli.add_argument("--time-scale", type=float, default=1.0)
    cli.add_argument("--official", action="store_true", help="race on official Track 3 with timing compensation")
    options = cli.parse_args()
    if options.attempts < 1 or options.laps < 2 or options.time_scale <= 0:
        cli.error("Use at least one attempt, two laps per attempt, and a positive time scale.")
    compare(json.loads(options.config.read_text()), options.output, options.attempts, options.laps,
            options.time_scale, official=options.official)
