"""Propose periodic trajectory and velocity candidates with one minimum-time solve."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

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


def solve(survey, reference, output, straight, lateral, tight, spacing=.23, offsets=14,
          offset_limit=.28):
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
    problem.minimize(ideal + .025*ca.sumsqr(shift))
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
    generated = datetime.now(timezone.utc).isoformat()
    output.mkdir(parents=True)
    np.savez_compressed(output/"path.npz", s=s, xy=xy, heading=psi, curvature=curvature,
                        control_points=path.points, spline_knots=path.knots, generated_at=generated)
    np.savez_compressed(output/"profile.npz", s=s, xy=xy, curvature=curvature, speed=speed)
    metadata = dict(generated_at=generated, map_dir=str(survey.resolve()), reference=str(reference.resolve()),
                    baseline_ideal_s=float(np.sum(2*ds0/(initial+np.roll(initial, -1)))),
                    solved_ideal_s=float(result.value(ideal)),
                    exported_ideal_s=float(np.sum(2*ds/(speed+np.roll(speed, -1)))),
                    speed_limits=[straight, lateral, tight], footprint=check, offset_scale=offset_scale)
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
    args = cli.parse_args()
    reference = args.reference or args.map/"route/path.npz"
    print(json.dumps(solve(args.map, reference, args.output, args.speed, args.lateral,
                           args.tight_lateral, offset_limit=args.offset), indent=2))


if __name__ == "__main__":
    main()
