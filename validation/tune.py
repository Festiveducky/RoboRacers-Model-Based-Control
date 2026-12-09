"""Generate, race, and backtrack joint trajectory proposals."""
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from planning.joint import solve
from planning.refinement import backtrack, collision_stations, path_and_speed, refine
from validation.benchmark import compare, rank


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
    proposals = refine(survey, start, work, publish=publish, stopped=stopped)
    if stopped():
        return None, "Tuning stopped."
    candidates = {"baseline": start}
    candidates.update({entry.name: entry for entry in sorted(work.glob("iteration-*"))
                       if (entry / "profile.npz").is_file()})
    if len(candidates) == 1:
        return None, "The joint solver produced no feasible refinements."

    def race(stage, names, attempts, laps):
        config = dict(track=track, map=str(survey), candidates=[
            dict(name=name, path=str(candidates[name] / "path.npz"),
                 profile=str(candidates[name] / "profile.npz"), rate=rate)
            for name in names
        ])
        return compare(config, work / stage, attempts, laps, 1., source=source,
                       publish=publish, stopped=stopped)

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
    confirm = race("confirmation", ["baseline", *finalists], 2, 3)
    if stopped():
        return None, "Tuning stopped."
    baseline = next(row for row in confirm if row["name"] == "baseline")
    winner = next((row for row in confirm if row["name"] != "baseline" and row["completed"] == 2
                   and row["skipped_lidar_scans"] == 0 and row["missed_compute_deadlines"] == 0), None)
    if winner is None or (baseline["completed"] == 2
                          and winner["median_flying_s"] >= baseline["median_flying_s"]):
        return None, "No refinement beat the baseline in repeat lockstep races. The selected path is still active."

    for name in ("path.npz", "profile.npz", "candidate.json"):
        copyfile(candidates[winner["name"]] / name, output / name)
    meta = json.loads((output / "candidate.json").read_text())
    meta.update(control_hz=rate, lockstep_validation=winner)
    (output / "candidate.json").write_text(json.dumps(meta, indent=2) + "\n")
    return output / "path.npz", f"Tuned path selected · {winner['median_flying_s']:.3f} s lockstep flying median."
