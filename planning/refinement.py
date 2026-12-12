"""Refine a validated joint path and back off steps that fail in Unity."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

from planning.joint import (
    PeriodicPath, TrackMap, arc_samples, corner_speed_cap, solve, speed_profile,
    stored_planning_config, validate_path,
)

# Coarser offsets first, with tighter movement bounds for later refinements.
REFINEMENT_STEPS = ((24, .18), (32, .13), (40, .09), (32, .07))
PLANNER_SETTINGS = ("length_cost", "curvature_jerk", "tight_brake_lead", "exit_cost")


def path_and_speed(folder):
    with np.load(folder / "path.npz") as data:
        path = PeriodicPath(data["control_points"], data["spline_knots"])
    with np.load(folder / "profile.npz") as data:
        s, speed = data["s"], data["speed"]
    return path, s, speed


def distance_table(path):
    parameter = np.linspace(0, path.period, max(4000, len(path.points)*20)+1)
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path.spline(parameter), axis=0), axis=1))]
    return parameter, distance


def sharp_turn_exits(folder):
    """Find hairpins whose tested geometry and pace should carry through the exit."""
    with np.load(folder / "path.npz") as path, np.load(folder / "profile.npz") as profile:
        stations, curvature, speed = path["s"], path["curvature"], profile["speed"]
    ds = stations[1] - stations[0]
    period = len(stations) * ds
    magnitude = gaussian_filter1d(np.abs(curvature), .12/ds, mode="wrap")
    count = len(stations)
    peaks = find_peaks(np.tile(magnitude, 3), height=1.10, distance=max(1, int(2./ds)))[0]
    peaks = peaks[(count <= peaks) & (peaks < 2*count)] - count
    exits = (stations[peaks] + 1.4) % period
    return list(zip(exits.tolist(), np.interp(exits, stations, speed, period=period).tolist()))


def taper(stations, period, failures):
    weight = np.ones_like(stations)
    for station, speed in failures:
        delta = (stations - station + period/2) % period - period/2
        # Reserve one prediction horizon before contact, with a smooth two-metre transition.
        reserve = np.where(delta < 0, .6 * speed + 1.5, .3 * speed + .6)
        x = np.clip((abs(delta) - reserve) / 2, 0, 1)
        weight *= x**3 * (10 + x * (-15 + 6*x))
    return weight


def collision_stations(path, evidence, survey=None):
    parameter, distance = distance_table(path)
    points = path.spline(parameter)
    tree = cKDTree(points[:-1])
    failures = []
    for folder in evidence:
        summary = json.loads((folder / "summary.json").read_text())
        if survey is not None and Path(summary["map_dir"]).resolve() != survey.resolve():
            raise ValueError(f"{folder} was recorded on a different survey.")
        if not summary["collisions"]:
            continue
        rows = [json.loads(line) for line in (folder / "telemetry.jsonl").read_text().splitlines()]
        if not rows:
            continue
        at = rows[-1]
        _, index = tree.query(at["truth"][:2])
        speed = max(row["truth_speed"] for row in rows if row["t"] >= at["t"] - .6)
        failures.append((float(distance[index]), speed))
    return failures


def backtrack(baseline, proposal, survey, output, blend, failures=()):
    base, base_s, base_speed = path_and_speed(baseline)
    change, change_s, change_speed = path_and_speed(proposal)
    if not np.array_equal(base.knots, change.knots):
        raise ValueError("The proposal must be derived from the baseline spline frame")
    bp, bd = distance_table(base)
    cp, cd = distance_table(change)
    weight = taper(np.interp(base.knots[:-1], bp, bd), bd[-1], failures)
    path = PeriodicPath(base.points + blend * weight[:, None] * (change.points-base.points), base.knots)
    grid = TrackMap.load(survey / "map.yaml")
    check = validate_path(grid, path, stored_planning_config(survey / "route/path.npz"))
    if not check["valid"]:
        return None
    s, xy, heading, curvature, length = arc_samples(path)
    pp, pd = distance_table(path)
    parameters = np.interp(s, pd, pp)
    base_station = np.interp(parameters, bp, bd)
    proposal_station = np.interp(parameters, cp, cd)
    nominal = np.interp(base_station, base_s, base_speed, period=bd[-1])
    target = np.interp(proposal_station, change_s, change_speed, period=cd[-1])
    target = nominal + blend * taper(base_station, bd[-1], failures) * (target - nominal)
    proposal_metadata = json.loads((proposal/"candidate.json").read_text())
    limits = proposal_metadata["speed_limits"]
    straight, lateral, tight = limits
    limit = np.minimum(target, corner_speed_cap(curvature, straight, lateral, tight))
    speeds = speed_profile(curvature, length/len(s), limit, lateral)
    ideal = float(np.sum(2*length/len(s)/(speeds+np.roll(speeds,-1))))
    generated = datetime.now(timezone.utc).isoformat()
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output/"path.npz", s=s, xy=xy, heading=heading, curvature=curvature,
                        control_points=path.points, spline_knots=path.knots, generated_at=generated)
    np.savez_compressed(output/"profile.npz", s=s, xy=xy, curvature=curvature, speed=speeds)
    data = dict(generated_at=generated, map_dir=str(survey.resolve()), speed_limits=limits, footprint=check,
                exported_ideal_s=ideal, blend=blend, protected=failures,
                reference=str(baseline), proposal=str(proposal))
    data.update({key: proposal_metadata[key] for key in PLANNER_SETTINGS if key in proposal_metadata})
    (output/"candidate.json").write_text(json.dumps(data, indent=2)+"\n")
    return ideal


def refine(survey, baseline, output, publish=lambda _: None, stopped=lambda: False):
    """Export each feasible joint solve and continue from the best predicted improvement."""
    previous = json.loads((baseline / "candidate.json").read_text())
    limits = previous["speed_limits"]
    settings = {key: previous[key] for key in PLANNER_SETTINGS if key in previous}
    score = previous["exported_ideal_s"]
    reference = baseline / "path.npz"
    results = []
    for index, (knots, offset) in enumerate(REFINEMENT_STEPS, 1):
        if stopped():
            break
        proposal = output / f"iteration-{index}"
        publish(f"Joint refinement {index} of {len(REFINEMENT_STEPS)}…")
        try:
            candidate = solve(survey, reference, proposal, *limits, offsets=knots, offset_limit=offset,
                              **settings)
        except (RuntimeError, ValueError) as exc:
            results.append({"proposal": str(proposal), "error": str(exc)})
            continue
        results.append({"proposal": str(proposal), "ideal_s": candidate["exported_ideal_s"]})
        if candidate["exported_ideal_s"] < score:
            reference, score = proposal / "path.npz", candidate["exported_ideal_s"]
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("survey", type=Path)
    cli.add_argument("baseline", type=Path, help="validated joint candidate folder")
    cli.add_argument("output", type=Path, help="folder for new candidates")
    cli.add_argument("--backtrack", type=Path, metavar="PROPOSAL")
    cli.add_argument("--collision-run", action="append", type=Path, default=[],
                     help="race result folder containing summary and telemetry; can be repeated")
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Output folder must be new.")
    metadata = json.loads((args.baseline / "candidate.json").read_text())
    if Path(metadata["map_dir"]).resolve() != args.survey.resolve():
        cli.error("The baseline belongs to a different survey.")
    if args.backtrack is None:
        results = refine(args.survey, args.baseline, args.output)
    else:
        base, _, _ = path_and_speed(args.baseline)
        failures = collision_stations(base, args.collision_run, args.survey)
        steps = [("half-step", .5, ()), ("quarter-step", .25, ())]
        if failures:
            steps.extend([("protected", 1., failures), ("protected-half", .5, failures)])
        results = [{"proposal": label, "ideal_s": backtrack(args.baseline, args.backtrack, args.survey,
                                                            args.output / label, scale, regions)}
                   for label, scale, regions in steps]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
