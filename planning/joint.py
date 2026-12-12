"""Propose periodic trajectory and velocity candidates with one minimum-time solve."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from sim.player import WHEELBASE
from tracking.mpc import YAW_RESPONSE
from planning.profile import corner_speed_cap, speed_profile
from autodrive_roboracer.track_geometry import (
    PeriodicPath, TrackMap, footprint_offsets, footprint_world, stored_planning_config, validate_path,
)
from autodrive_roboracer.track_planning import arc_samples


def spline_basis(base, count):
    """Express a periodic normal offset in the existing spline's knot frame."""
    _, heading, _, _ = base.evaluate(base.knots[:-1])
    normal = np.column_stack((-np.sin(heading), np.cos(heading)))
    knots = np.linspace(0., base.period, count + 1)
    identity = np.eye(count)
    weights = CubicSpline(knots, np.vstack((identity, identity[0])), bc_type="periodic")
    basis = normal[:, :, None] * weights(base.knots[:-1])[:, None, :]
    return basis, CubicSpline(base.knots, np.concatenate((basis, basis[:1])), bc_type="periodic")


def corridor_bounds(grid, xy, heading, config, offset_limit):
    """Intersect each normal with the connected clearance interval containing the reference."""
    footprint = footprint_world(xy, heading, footprint_offsets(config, dense=True))
    normal = np.column_stack((-np.sin(heading), np.cos(heading)))
    samples = np.linspace(0., offset_limit, 13)
    bounds = []
    for direction in (-1, 1):
        shifted = footprint[:, None] + direction * normal[:, None, None, :] * samples[None, :, None, None]
        valid = grid.clearance(shifted).min(axis=-1) >= config.clearance_required + .012
        valid[:, 0] = True  # The original trajectory has its own dense validation.
        reachable = np.logical_and.accumulate(valid, axis=1)
        bounds.append(direction * samples[reachable.sum(axis=1) - 1])
    return bounds


def corner_exit_weights(s, curvature):
    """Identify the inside of an unwinding turn, fading out before an opposite bend."""
    period = (s[1] - s[0]) * len(s)
    previous = np.interp(s - 1.25, s, curvature, period=period)
    upcoming = np.interp(s + .85, s, curvature, period=period)
    direction = np.sign(previous)
    unwind = np.clip((np.abs(previous) - np.abs(curvature)) / .35, 0., 1.)
    turn = np.clip((np.abs(previous) - .22) / .28, 0., 1.)
    reversal = np.clip(1. + direction * upcoming / .23, 0., 1.)
    return direction * unwind * turn * reversal


def solve(survey, reference, output, straight, lateral, tight, spacing=.23, offsets=14,
          offset_limit=.28, *, length_cost=0., curvature_jerk=None, tight_brake_lead=0.,
          exit_cost=0.):
    if not np.isfinite(length_cost) or length_cost < 0:
        raise ValueError("Path length cost must be finite and nonnegative.")
    if curvature_jerk is not None and (not np.isfinite(curvature_jerk) or curvature_jerk <= 0):
        raise ValueError("Curvature jerk limit must be positive and finite.")
    if not np.isfinite(tight_brake_lead) or tight_brake_lead < 0:
        raise ValueError("Tight-turn braking lead must be finite and nonnegative.")
    if not np.isfinite(exit_cost) or exit_cost < 0:
        raise ValueError("Corner exit cost must be finite and nonnegative.")
    try:
        import casadi as ca
    except ImportError as exc:
        raise RuntimeError("Install casadi in the SLAM environment to use joint planning.") from exc

    survey, reference, output = map(Path, (survey, reference, output))
    with np.load(reference) as data:
        base = PeriodicPath(data["control_points"], data["spline_knots"])
    config = stored_planning_config(survey / "route/path.npz")
    grid = TrackMap.load(survey / "map.yaml")
    s, _, psi, k, length = arc_samples(base, spacing)
    ds0 = length / len(s)
    dense_t = np.linspace(0, base.period, 10001)
    dense_xy = base.spline(dense_t)
    base_distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(dense_xy, axis=0), axis=1))]
    stations = np.interp(s, base_distance, dense_t)
    xy = base.spline(stations)
    lo, hi = corridor_bounds(grid, xy, psi, config, offset_limit)
    basis, spline = spline_basis(base, offsets)
    next_row = lambda value: ca.vertcat(value[1:], value[0])
    problem = ca.Opti()
    shift = problem.variable(offsets)
    q = problem.variable(len(s))  # squared speed in m²/s²

    def component(axis, derivative):
        return ca.DM(base.spline(stations, derivative)[:, axis]) + ca.DM(
            spline(stations, derivative)[:, axis, :]) @ shift

    x, y = component(0, 0), component(1, 0)
    tx, ty = component(0, 1), component(1, 1)
    metric = ca.sqrt(tx**2 + ty**2 + 1e-10)
    curvature = (tx*component(1, 2) - ty*component(0, 2))/metric**3
    step = ca.sqrt((next_row(x)-x)**2 + (next_row(y)-y)**2)
    lateral_offset = -ca.sin(psi)*(x-xy[:, 0]) + ca.cos(psi)*(y-xy[:, 1])
    problem.subject_to(problem.bounded(-offset_limit, shift, offset_limit))
    problem.subject_to(problem.bounded(lo-.0002, lateral_offset, hi+.0002))
    problem.subject_to(problem.bounded(-.10, ca.sin(psi)*tx - ca.cos(psi)*ty, .10))
    curvature_limit = min(config.curvature_limit, np.max(np.abs(k)) + .06)
    problem.subject_to(problem.bounded(-curvature_limit, curvature, curvature_limit))
    problem.subject_to(problem.bounded(k-.16, curvature, k+.16))
    problem.subject_to(problem.bounded(.25, q, straight**2))

    v = ca.sqrt(q)
    ax = (next_row(q)-q)/(2*step)
    ay = q*curvature
    grip = tight+(lateral-tight)*ca.fmin(1, ca.fmax(0, (.72-ca.fabs(curvature))/.34))
    problem.subject_to(problem.bounded(-grip, ay, grip))
    problem.subject_to(ax <= 4.8-.14*v)
    problem.subject_to(-ax <= 5.35+.14*next_row(v))
    problem.subject_to(-ax <= 6.6)
    problem.subject_to(ca.fmax(ax, 0)**2 + ay**2 <= lateral**2)
    problem.subject_to(ca.fmin(ax, 0)**2 + next_row(ay)**2 <= lateral**2)
    steer = ca.atan(WHEELBASE*curvature/YAW_RESPONSE)
    segment_time = 2*step/(v+next_row(v))
    problem.subject_to(problem.bounded(-1.15*segment_time, next_row(steer)-steer, 1.15*segment_time))
    ideal = ca.sum1(segment_time)
    objective = ideal + .025*ca.sumsqr(shift)
    if length_cost:
        objective += length_cost * ca.sum1(step)
    if exit_cost:
        objective -= exit_cost * ds0 * ca.dot(ca.DM(corner_exit_weights(s, k)), lateral_offset)
    problem.minimize(objective)
    initial = speed_profile(k, ds0, corner_speed_cap(k, straight, lateral, tight), lateral)
    problem.set_initial(q, initial**2)
    problem.set_initial(shift, 0)
    problem.solver("ipopt", {"print_time": False}, {"print_level": 0, "max_iter": 250, "tol": 5e-6,
                                                  "hessian_approximation": "limited-memory"})
    result = problem.solve()
    displacement = result.value(shift).ravel()
    samples = basis @ displacement
    for offset_scale in (1., .75, .5, .25):
        path = PeriodicPath(base.points + offset_scale*samples, base.knots)
        check = validate_path(grid, path, config)
        if check["valid"]:
            break
    else:
        raise ValueError(f"Joint candidate failed dense footprint validation: {check}")

    s, xy, psi, curvature, total = arc_samples(path)
    dense_path = path.spline(dense_t)
    dense_distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(dense_path, axis=0), axis=1))]
    sample_distance = np.interp(stations, dense_t, dense_distance) * total/dense_distance[-1]
    target = np.sqrt(np.interp(s, sample_distance, result.value(q).ravel(), period=total))
    ds = total/len(s)
    cap = np.minimum(target, corner_speed_cap(curvature, straight, lateral, tight))
    speed = speed_profile(curvature, ds, cap, lateral)
    if curvature_jerk is not None:
        # Reserve time for steering reversals where the lateral load changes rapidly.
        # At constant speed the curvature contribution to lateral jerk is v³ dk/ds.
        dk_ds = gaussian_filter1d(curvature, .30/ds, order=1, mode="wrap") / ds
        turn_cap = np.cbrt(curvature_jerk / np.maximum(np.abs(dk_ds), 1e-7))
        speed = speed_profile(curvature, ds, np.minimum(speed, turn_cap), lateral)
    if tight_brake_lead:
        # Look ahead for tight bends and move their braking targets upstream.
        window = int(np.ceil(3.5/ds))
        ahead = maximum_filter1d(np.abs(curvature), window, origin=-(window//2), mode="wrap")
        weight = np.clip((ahead - .55)/.35, 0., 1.)
        preview = np.interp(s + tight_brake_lead*speed*weight, s, speed, period=total)
        speed = speed_profile(curvature, ds, np.minimum(speed, preview), lateral)
    generated = datetime.now(timezone.utc).isoformat()
    output.mkdir(parents=True)
    np.savez_compressed(output/"path.npz", s=s, xy=xy, heading=psi, curvature=curvature,
                        control_points=path.points, spline_knots=path.knots, generated_at=generated)
    np.savez_compressed(output/"profile.npz", s=s, xy=xy, curvature=curvature, speed=speed)
    metadata = dict(generated_at=generated, map_dir=str(survey.resolve()), reference=str(reference.resolve()),
                    baseline_ideal_s=float(np.sum(2*ds0/(initial+np.roll(initial, -1)))),
                    solved_ideal_s=float(result.value(ideal)),
                    exported_ideal_s=float(np.sum(2*ds/(speed+np.roll(speed, -1)))),
                    speed_limits=[straight, lateral, tight], footprint=check, offset_scale=offset_scale,
                    length_cost=length_cost, curvature_jerk=curvature_jerk, tight_brake_lead=tight_brake_lead,
                    exit_cost=exit_cost)
    (output/"candidate.json").write_text(json.dumps(metadata, indent=2)+"\n")
    return metadata


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("map", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--reference", type=Path)
    cli.add_argument("--speed", type=float, default=10.)
    cli.add_argument("--lateral", type=float, default=9.3)
    cli.add_argument("--tight-lateral", type=float, default=6.8)
    cli.add_argument("--offset", type=float, default=.28)
    cli.add_argument("--offsets", type=int, default=14, help="number of periodic offset knots")
    cli.add_argument("--length-cost", type=float, default=0., help="path length weight in estimated seconds per metre")
    cli.add_argument("--curvature-jerk", type=float, help="speed cap for the curvature contribution to lateral jerk in m/s³")
    cli.add_argument("--tight-brake-lead", type=float, default=0., help="advance tight-turn braking targets by this many seconds")
    cli.add_argument("--exit-cost", type=float, default=0., help="reward staying farther inside at corner exits")
    args = cli.parse_args()
    reference = args.reference or args.map/"route/path.npz"
    print(json.dumps(solve(args.map, reference, args.output, args.speed, args.lateral,
                           args.tight_lateral, offsets=args.offsets, offset_limit=args.offset,
                           length_cost=args.length_cost, curvature_jerk=args.curvature_jerk,
                           tight_brake_lead=args.tight_brake_lead, exit_cost=args.exit_cost), indent=2))


if __name__ == "__main__":
    main()
