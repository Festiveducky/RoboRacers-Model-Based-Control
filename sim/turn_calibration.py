"""Measure yaw response during matched steering and throttle steps in Unity."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from sim.player import DEFAULT_SOURCE, Simulator, WHEELBASE


def collect(source, track, output, repeats):
    with Simulator(source, track, output, time_scale=1) as sim:
        with (output / "turns.csv").open("w", newline="", buffering=1) as stream:
            writer = csv.writer(stream)
            writer.writerow(["trial", "repeat", "target_speed", "steer_command", "mode",
                             "t", "speed", "ax", "yaw_rate", "wheel_angle", "throttle",
                             "collisions"])
            for trial, (repeat, speed, steer, mode) in enumerate(itertools.product(
                    range(repeats), (2.5, 4.0, 5.5), (-0.36, -0.19, 0.19, 0.36),
                    ("hold", "drive", "brake"))):
                seq = int(sim.raw["RL Action Sequence"])
                sim.raw = sim.bridge.exchange(sim.command_fields({1: (0.0, 0.0)}, resets=(1,)), seq)
                frame = sim.frame()
                start = frame.time
                for _ in range(8):
                    frame = sim.step(0.0, 0.0)
                target = speed / 25
                while frame.truth_speed < speed - 0.10 and frame.time - start < 3:
                    frame = sim.step(target + 0.12, 0.0)
                start = frame.time
                power = {"hold": target, "drive": target + 0.15, "brake": 0.0}[mode]
                previous_collisions = frame.collisions
                for _ in range(20):
                    elapsed = frame.time - start
                    command = target if elapsed < 0.20 else power
                    frame = sim.step(command, steer)
                    collision = frame.collisions > previous_collisions
                    writer.writerow([trial, repeat, speed, steer, mode, frame.time - start,
                                     frame.truth_speed, frame.acceleration, frame.gyro,
                                     frame.steering, command, int(collision)])
                    if collision:
                        break


def samples(folder):
    """Use the settled part of each step before any wall contact."""
    with (folder / "turns.csv").open() as stream:
        rows = ([float(row[key]) for key in ("speed", "ax", "yaw_rate", "wheel_angle")]
                for row in csv.DictReader(stream)
                if 0.30 <= float(row["t"]) <= 0.49 and not int(row["collisions"])
                and float(row["speed"]) >= 2 and abs(float(row["wheel_angle"])) >= 0.05)
        return np.array(list(rows))


def yaw_model(data, parameters):
    speed, ax, _, wheel = data.T
    yaw = speed * np.tan(wheel) / WHEELBASE
    demand = abs(speed * yaw)
    return yaw * yaw_gain(demand, ax, parameters)


def yaw_gain(demand, ax, parameters):
    """Reduce bicycle yaw beyond a lateral demand that depends on measured acceleration."""
    onset, ax_slope, width = parameters
    excess = np.maximum(0.0, demand - onset - ax_slope * ax)
    return 0.96 / (1 + excess / width)


def fit(root, held_out):
    """Fit on whole courses and score against an independent one."""
    data = {path.parent.name: samples(path.parent) for path in sorted(root.glob("*/turns.csv"))}
    if len(data) < 2 or held_out not in data or any(len(rows) == 0 for rows in data.values()):
        raise ValueError("Calibration needs usable turn samples from at least two courses, including the held-out course.")
    train = np.concatenate([rows for course, rows in data.items() if course != held_out])
    solved = least_squares(lambda theta: yaw_model(train, theta) - train[:, 2],
                           [8.0, 0.5, 5.0], loss="soft_l1", f_scale=0.3,
                           bounds=([4, -0.5, 0.5], [15, 2, 12]))
    # Fit the same saturation model without measured acceleration as an ablation.
    onset, width = least_squares(
        lambda theta: yaw_model(train, (theta[0], 0, theta[1])) - train[:, 2],
        [8.0, 5.0], loss="soft_l1", f_scale=0.3, bounds=([4, 0.5], [15, 12]),
    ).x
    scores = {}
    for course, rows in data.items():
        speed, _, actual, wheel = rows.T
        baseline = 0.96 * speed * np.tan(wheel) / WHEELBASE
        scores[course] = {
            "samples": len(rows),
            "bicycle_rmse_rad_s": float(np.sqrt(np.mean((baseline - actual) ** 2))),
            "lateral_only_rmse_rad_s": float(np.sqrt(
                np.mean((yaw_model(rows, (onset, 0, width)) - actual) ** 2))),
            "calibrated_rmse_rad_s": float(np.sqrt(np.mean((yaw_model(rows, solved.x) - actual) ** 2))),
        }
    result = {"held_out": held_out, "fit": solved.x.tolist(), "courses": scores}
    (root / "fit.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    command = cli.add_subparsers(dest="command", required=True)
    collect_cli = command.add_parser("collect")
    collect_cli.add_argument("track")
    collect_cli.add_argument("output", type=Path)
    collect_cli.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    collect_cli.add_argument("--repeats", type=int, default=3)
    fit_cli = command.add_parser("fit")
    fit_cli.add_argument("root", type=Path)
    fit_cli.add_argument("--held-out", required=True)
    args = cli.parse_args()
    if args.command == "collect":
        collect(args.source, args.track, args.output, args.repeats)
    else:
        print(json.dumps(fit(args.root, args.held_out), indent=2))
