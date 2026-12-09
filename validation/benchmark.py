"""Rank candidate paths and profiles using matched Unity races."""
import argparse
import json
from pathlib import Path

import numpy as np

from run import parser, run


def summarize(name, results, laps):
    flying = [time for result in results for time in result["clean_laps_s"][1:]]
    clean_laps = sum(len(result["clean_laps_s"]) for result in results)
    collisions = sum(result["collisions"] for result in results)
    completed = sum(result["result"] == "completed" for result in results)
    return dict(name=name, clean_laps=clean_laps, planned_laps=len(results)*laps,
                completed=completed, attempts=len(results), collisions=collisions,
                ideal_lap_s=results[0].get("ideal_lap_s"),
                median_flying_s=float(np.median(flying)) if flying else None,
                p90_flying_s=float(np.quantile(flying, .90)) if flying else None,
                best_flying_s=min(flying, default=None),
                max_command_period_ms=max((result["command_period_max_ms"] or 0 for result in results)),
                missed_compute_deadlines=sum(result["missed_compute_deadlines"] for result in results),
                skipped_lidar_scans=sum(result["skipped_lidar_scans"] for result in results))


def rank(row):
    """Use pace only after accounting for failed attempts and missed laps."""
    return (-row["completed"], row["collisions"], -row["clean_laps"],
            row["median_flying_s"] or float("inf"), row["p90_flying_s"] or float("inf"))


def compare(config, output, attempts, laps, time_scale, *, source=None,
            publish=None, stopped=lambda: False):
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
        if source is not None:
            args += ["--source", str(source)]
        for key, value in settings.items():
            args += ["--" + key.replace("_", "-"), str(value)]
        race_args[item["name"]] = parser().parse_args(args)
    output.mkdir(parents=True)
    (output / "config.json").write_text(json.dumps(config | dict(attempts=attempts, laps=laps,
                                                                  time_scale=time_scale), indent=2))
    results = {name: [] for name in names}
    ranking = []
    for attempt in range(1, attempts + 1):
        # Interleave candidates so a single slow period on the host does not affect one candidate alone.
        for name in names:
            if stopped():
                return ranking
            if publish is not None:
                publish(f"Lockstep {output.name} · {name} · attempt {attempt}/{attempts}")
            item = run(race_args[name], output / name / str(attempt), stopped=stopped)
            results[name].append(item)
            print(name, attempt, item["result"], item["clean_laps_s"], flush=True)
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
    options = cli.parse_args()
    if options.attempts < 1 or options.laps < 2 or options.time_scale <= 0:
        cli.error("Use at least one attempt, two laps per attempt, and a positive time scale.")
    compare(json.loads(options.config.read_text()), options.output, options.attempts, options.laps,
            options.time_scale)
