"""Generate, race, and backtrack joint trajectory proposals."""
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from planning.joint import solve
from planning.profile import Route, corner_speed_cap, speed_profile
from planning.refinement import (
    PLANNER_SETTINGS, backtrack, collision_stations, path_and_speed, refine, sharp_turn_exits,
)
from planning.survey_path import plan
from validation.benchmark import compare, corner_exit_errors, rank


# Straight speed, open-turn acceleration, and tight-turn acceleration.
ICRA25_SHORT_LINE_PACE = (10.3, 8.5, 6.4)
RACE_PACES = {
    "icra-2026": ((10.5, 9.6, 7.), (9.6, 8.7, 6.6), (8.8, 7.4, 6.2)),
    "iros-2026": ((7.5, 5.5, 5.5),),
    "icra-2025": (ICRA25_SHORT_LINE_PACE, (7.5, 5., 5.)),
    "iros-2024": ((6.5, 4.2, 4.2),),
}
MIN_FLYING_GAIN_S = .15
MIN_EXIT_GAIN_M = .05
MAX_EXIT_TAIL_LOSS_M = .02
MAX_EXIT_PACE_LOSS_S = .05


def better_exits(baseline, candidate, baseline_errors, candidate_errors):
    return (baseline_errors is not None and candidate_errors is not None
            and candidate["median_flying_s"] <= baseline["median_flying_s"] + MAX_EXIT_PACE_LOSS_S
            and candidate_errors[0] <= baseline_errors[0] - MIN_EXIT_GAIN_M
            and candidate_errors[1] <= baseline_errors[1] + MAX_EXIT_TAIL_LOSS_M)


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
    settings = {}
    if profile is not None and metadata.is_file():
        previous = json.loads(metadata.read_text())
        limits = previous["speed_limits"]
        settings = {key: previous[key] for key in PLANNER_SETTINGS if key in previous}
    if not reference.is_file():
        plan(survey)
    candidate = solve(survey, reference, output, *limits, **settings)
    if rate is not None:
        candidate["control_hz"] = rate
        (output / "candidate.json").write_text(json.dumps(candidate, indent=2) + "\n")
    return candidate


def tune(survey, track, reference, profile, output, speed, lateral, rate, source, publish, stopped):
    """Return a new path only when it improves on the baseline in repeated lockstep races."""
    reference = reference or survey / "route/path.npz"
    if not reference.is_file():
        publish("Generating the minimum-curvature baseline from the survey…")
        plan(survey)
    if stopped():
        return None, "Tuning stopped."

    work = output / ".tuning"
    start = work / "baseline"
    metadata = reference.with_name("candidate.json")
    seed = json.loads(metadata.read_text()) if profile is not None and metadata.is_file() else {}
    limits = tuple(seed.get("speed_limits", (speed, lateral, lateral)))
    baseline = Route(reference, speed, lateral)
    if profile is not None:
        baseline.load_speed_profile(profile)
    seed.update(map_dir=str(survey.resolve()), reference=str(reference.resolve()), speed_limits=limits,
                exported_ideal_s=float(np.sum(2 * baseline.ds / (baseline.speed + np.roll(baseline.speed, -1)))))
    start.mkdir(parents=True)
    copyfile(reference, start / "path.npz")
    np.savez_compressed(start / "profile.npz", s=baseline.s, xy=baseline.xy,
                        curvature=baseline.curvature, speed=baseline.speed)
    (start / "candidate.json").write_text(json.dumps(seed, indent=2) + "\n")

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
                     and (baseline["completed"] < 2 or
                          baseline["median_flying_s"] - row["median_flying_s"] >= MIN_FLYING_GAIN_S)),
                    None)

    def select(winner, control_rate):
        for name in ("path.npz", "profile.npz", "candidate.json"):
            copyfile(candidates[winner["name"]] / name, output / name)
        meta = json.loads((output / "candidate.json").read_text())
        meta.update(control_hz=control_rate, lockstep_validation=winner)
        (output / "candidate.json").write_text(json.dumps(meta, indent=2) + "\n")
        message = f"Tuned path selected · {winner['median_flying_s']:.3f} s lockstep flying median."
        exits = winner.get("corner_exits")
        if exits:
            inward_cm = 100 * (exits["original_median_m"] - exits["median_m"])
            message += f" Median corner exit moved {inward_cm:.0f} cm inward."
        return output / "path.npz", message

    def tighten_exits(base_name, control_rate, base_result=None, base_stage=None):
        if stopped():
            return None
        base = candidates[base_name]
        base_path = base / "path.npz"
        metadata = json.loads((base / "candidate.json").read_text())
        settings = {key: metadata[key] for key in PLANNER_SETTINGS if key in metadata}
        settings["exit_cost"] = .14
        stage = "corner-exit-confirmation"
        target = work / "tighter-exits"
        publish("Optimizing a line that stays farther inside at corner exits…")
        try:
            protected = sharp_turn_exits(base)
            proposal = work / "exit-proposal" if protected else target
            solve(survey, base_path, proposal, *metadata["speed_limits"],
                  offsets=20, offset_limit=.20, **settings)
            if protected and backtrack(base, proposal, survey, target, 1., protected) is None:
                publish("The tighter line failed footprint validation after preserving the hairpins.")
                return None
        except (KeyError, RuntimeError, ValueError) as exc:
            publish(f"Corner exit refinement failed. {exc}")
            return None
        candidates[target.name] = target
        names = [target.name] if base_result else [base_name, target.name]
        results = race(stage, names, 2, 3, control_rate)
        if stopped():
            return None
        result = next(row for row in results if row["name"] == target.name)
        original = base_result or next(row for row in results if row["name"] == base_name)
        if any(row["completed"] != 2 or row["collisions"] != 0
               or row["skipped_lidar_scans"] != 0 or row["missed_compute_deadlines"] != 0
               for row in (original, result)):
            return None

        def errors(run_stage, name):
            return corner_exit_errors(base_path, [
                work / run_stage / name / str(attempt) / "telemetry.jsonl" for attempt in (1, 2)
            ])

        before = errors(base_stage or stage, base_name)
        after = errors(stage, target.name)
        if better_exits(original, result, before, after):
            result["corner_exits"] = dict(original_median_m=before[0], median_m=after[0],
                                         original_p90_m=before[1], p90_m=after[1])
            return result
        return None

    baseline_limits = np.asarray(limits)
    race_paces = [pace for pace in RACE_PACES.get(track, ())
                  if np.all(pace >= baseline_limits) and np.any(pace > baseline_limits)]
    proposals = race_paces or [limits]
    fast_icra25 = track == "icra-2025" and ICRA25_SHORT_LINE_PACE in proposals
    pace_rate = max(rate, 20) if track == "icra-2026" or fast_icra25 else rate
    exits_first = track == "icra-2025" and profile is not None and not race_paces
    if exits_first:
        tightened = tighten_exits("baseline", pace_rate)
        if stopped():
            return None, "Tuning stopped."
        if tightened is not None:
            return select(tightened, pace_rate)
        candidates = {"baseline": start}
    for index, race_limits in enumerate(proposals, 1):
        if stopped():
            return None, "Tuning stopped."
        publish(f"Optimizing raceline and speed for pace {index} of {len(proposals)}…")
        joint = work / f"joint-pace-{index}"
        try:
            if fast_icra25 and race_limits == ICRA25_SHORT_LINE_PACE:
                solve(survey, reference, joint, *race_limits, length_cost=.24, curvature_jerk=26.,
                      tight_brake_lead=.28)
            else:
                solve(survey, reference, joint, *race_limits)
        except (RuntimeError, ValueError) as exc:
            publish(f"Joint solve at pace {index} failed. {exc}")
        else:
            candidates[joint.name] = joint
        if race_paces:
            pace = work / f"race-pace-{index}"
            export_pace(start, pace, race_limits)
            candidates[pace.name] = pace
    if len(candidates) > 1 and not stopped():
        screen = race("pace-screen", list(candidates)[1:], 1, 2, pace_rate)
        finalists = [row["name"] for row in screen if row["completed"]][:2]
        if finalists and not stopped():
            winner = confirm("pace-confirmation", finalists, pace_rate)
            if winner is not None:
                if track == "icra-2025" and not exits_first:
                    winner = tighten_exits(winner["name"], pace_rate, winner, "pace-confirmation") or winner
                    if stopped():
                        return None, "Tuning stopped."
                return select(winner, pace_rate)
        if stopped():
            return None, "Tuning stopped."
        publish("Race pace did not pass repeat validation. Refining with the selected limits…")
        candidates = {"baseline": start}

    if track == "icra-2025" and profile is not None and not exits_first:
        tightened = tighten_exits("baseline", pace_rate)
        if stopped():
            return None, "Tuning stopped."
        if tightened is not None:
            return select(tightened, pace_rate)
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
