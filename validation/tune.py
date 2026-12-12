"""Generate, race, and backtrack joint trajectory proposals."""
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from planning.joint import solve
from planning.profile import corner_speed_cap, speed_profile
from planning.refinement import backtrack, collision_stations, path_and_speed, refine
from validation.benchmark import compare, rank


# Straight speed, open-turn acceleration, and tight-turn acceleration.
RACE_PACES = {
    "icra-2026": ((10.5, 9.6, 7.), (9.6, 8.7, 6.6), (8.8, 7.4, 6.2)),
    "iros-2026": ((7.5, 5.5, 5.5),),
    "icra-2025": ((7.5, 5., 5.),),
    "iros-2024": ((6.5, 4.2, 4.2),),
}


def export_pace(baseline, output, limits):
    """Build a fresh cyclic profile on the exact baseline raceline."""
    path = baseline / "path.npz"
    with np.load(path) as data:
        s, xy, curvature = data["s"], data["xy"], data["curvature"]
    ds = s[1] - s[0]
    cap = corner_speed_cap(curvature, *limits)
    velocity = speed_profile(curvature, ds, cap, limits[1])
    seed = json.loads((baseline / "candidate.json").read_text())
    output.mkdir()
    copyfile(path, output / "path.npz")
    np.savez_compressed(output / "profile.npz", s=s, xy=xy, curvature=curvature, speed=velocity)
    candidate = dict(map_dir=seed["map_dir"], reference=str(path.resolve()), speed_limits=limits,
                     exported_ideal_s=float(np.sum(2 * ds / (velocity + np.roll(velocity, -1)))))
    if "footprint" in seed:
        candidate["footprint"] = seed["footprint"]
    (output / "candidate.json").write_text(json.dumps(candidate, indent=2) + "\n")


def joint_plan(survey, reference, output, speed, lateral, profile=None, *, rate=None):
    """Reuse a selected joint plan's limits when it supplies the starting pace."""
    reference = reference or survey / "route/path.npz"
    metadata = reference.with_name("candidate.json")
    limits = (speed, lateral, min(lateral, 7.))
    if profile is not None and metadata.is_file():
        limits = json.loads(metadata.read_text())["speed_limits"]
    if not reference.is_file():
        from planning.survey_path import plan
        plan(survey)
    candidate = solve(survey, reference, output, *limits)
    if rate is not None:
        candidate["control_hz"] = rate
        (output / "candidate.json").write_text(json.dumps(candidate, indent=2) + "\n")
    return candidate


def tune(survey, track, reference, profile, output, speed, lateral, rate, source, publish, stopped):
    """Return a new path only when it improves on the baseline in repeated lockstep races."""
    work = output / ".tuning"
    start = work / "baseline"
    metadata = reference.with_name("candidate.json") if reference else None
    if profile is not None and metadata is not None and metadata.is_file():
        seed = json.loads(metadata.read_text())
        seed["map_dir"] = str(survey.resolve())
        with np.load(profile) as data:
            stations, velocity = data["s"], data["speed"]
        seed["exported_ideal_s"] = float(np.sum(2 * (stations[1] - stations[0])
                                               / (velocity + np.roll(velocity, -1))))
        start.mkdir(parents=True)
        (start / "candidate.json").write_text(json.dumps(seed, indent=2))
        copyfile(reference, start / "path.npz")
        copyfile(profile, start / "profile.npz")
    else:
        publish("Generating a joint baseline…")
        joint_plan(survey, reference, start, speed, lateral, profile)

    candidates = {"baseline": start}

    def race(stage, names, attempts, laps, control_rate=rate):
        config = dict(track=track, map=str(survey), candidates=[
            dict(name=name, path=str(candidates[name] / "path.npz"),
                 profile=str(candidates[name] / "profile.npz"), rate=control_rate)
            for name in names
        ])
        return compare(config, work / stage, attempts, laps, 1., source=source,
                       publish=publish, stopped=stopped)

    def confirm(stage, finalists, control_rate=rate):
        results = race(stage, ["baseline", *finalists], 2, 3, control_rate)
        if stopped():
            return None
        baseline = next(row for row in results if row["name"] == "baseline")
        return next((row for row in results if row["name"] != "baseline" and row["completed"] == 2
                     and row["skipped_lidar_scans"] == 0 and row["missed_compute_deadlines"] == 0
                     and (baseline["completed"] < 2 or row["median_flying_s"] < baseline["median_flying_s"])),
                    None)

    def select(winner, control_rate):
        for name in ("path.npz", "profile.npz", "candidate.json"):
            copyfile(candidates[winner["name"]] / name, output / name)
        meta = json.loads((output / "candidate.json").read_text())
        meta.update(control_hz=control_rate, lockstep_validation=winner)
        (output / "candidate.json").write_text(json.dumps(meta, indent=2) + "\n")
        return output / "path.npz", f"Tuned path selected · {winner['median_flying_s']:.3f} s lockstep flying median."

    baseline_limits = np.array(json.loads((start / "candidate.json").read_text())["speed_limits"])
    race_paces = [limits for limits in RACE_PACES.get(track, ())
                  if np.all(limits >= baseline_limits) and np.any(limits > baseline_limits)]
    if race_paces and not stopped():
        pace_rate = max(rate, 20) if track == "icra-2026" else rate
        publish(f"Screening race pace on the selected raceline at {pace_rate:g} Hz…")
        for index, limits in enumerate(race_paces, 1):
            name = f"race-pace-{index}"
            candidates[name] = work / name
            export_pace(start, candidates[name], limits)
        screen = race("pace-screen", list(candidates)[1:], 1, 2, pace_rate)
        finalists = [row["name"] for row in screen if row["completed"]][:2]
        if finalists and not stopped():
            winner = confirm("pace-confirmation", finalists, pace_rate)
            if winner is not None:
                return select(winner, pace_rate)
        if stopped():
            return None, "Tuning stopped."
        publish("Race pace did not pass repeat validation. Refining with the selected limits…")
        candidates = {"baseline": start}

    proposals = refine(survey, start, work, publish=publish, stopped=stopped)
    if stopped():
        return None, "Tuning stopped."
    candidates.update({entry.name: entry for entry in sorted(work.glob("iteration-*"))
                       if (entry / "profile.npz").is_file()})
    if len(candidates) == 1:
        return None, "The joint solver produced no feasible refinements."

    screen = race("screen", candidates, 1, 2)
    if stopped():
        return None, "Tuning stopped."
    completed = [row for row in screen if row["completed"] and row["name"] != "baseline"]
    best_model = min((row for row in proposals if "ideal_s" in row), key=lambda row: row["ideal_s"])
    proposal = completed[0]["name"] if completed else Path(best_model["proposal"]).name
    failures = [work / "screen" / row["name"] / "1" for row in screen
                if row["collisions"] and row["name"] != "baseline"]
    base, _, _ = path_and_speed(start)
    regions = collision_stations(base, failures, survey)
    if regions:
        publish("Refining the approaches flagged by collision telemetry…")
        for name, scale in (("protected", 1.), ("protected-half", .5)):
            target = work / name
            if backtrack(start, candidates[proposal], survey, target, scale, regions) is not None:
                candidates[name] = target
    additional = [name for name in ("protected", "protected-half") if name in candidates]
    if additional:
        guarded = race("screen-protected", additional, 1, 2)
        completed.extend(row for row in guarded if row["completed"])
    if stopped():
        return None, "Tuning stopped."
    if not completed:
        return None, "No refined candidate completed its lockstep screen. The selected path is still active."

    finalists = [row["name"] for row in sorted(completed, key=rank)[:2]]
    winner = confirm("confirmation", finalists)
    if stopped():
        return None, "Tuning stopped."
    if winner is None:
        return None, "No refinement beat the baseline in repeat lockstep races. The selected path is still active."
    return select(winner, rate)
