import json
from os import utime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from benchmark import rank
from ui.catalog import scan, sort_paths
from control import Route, corner_speed_cap, pace_limits, speed_profile
from planning.refinement import sharp_turn_exits
from slam import Lines, inverse, transform
from sim.official import OfficialSimulator
from turn_calibration import yaw_model
from validation.benchmark import corner_exit_errors
from validation.tune import better_exits, export_pace, tune


class LocalizationTests(unittest.TestCase):
    def test_parallel_walls_preserve_encoder_progress(self):
        x = np.linspace(-3, 5, 200)
        right = np.column_stack((x, -np.ones_like(x)))
        left = np.column_stack((x[::-1], np.ones_like(x)))
        scan = np.vstack((right, left))
        current = transform(scan, [-0.12, -0.08, 0])
        pose, cov = Lines.from_scan(scan).correct(current, np.array([0.12, 0, 0.0]),
                                                 np.diag([0.1, 0.1, 0.1]) ** 2)
        self.assertAlmostEqual(pose[0], 0.12, places=4)
        self.assertLess(abs(pose[1] - 0.08), 0.005)
        self.assertGreater(cov[0, 0], 10 * cov[1, 1])

    def test_curved_walls_correct_translation_and_yaw(self):
        angle = np.linspace(0, np.pi, 300)
        curve = np.column_stack((1.8 * np.sin(angle), np.cos(angle)))
        actual = np.array([0.12, 0.09, 0.065])
        current = transform(curve, inverse(actual))
        pose, _ = Lines.from_scan(curve).correct(current, np.zeros(3),
                                                 np.diag([0.2, 0.2, 0.2]) ** 2)
        np.testing.assert_allclose(pose, actual, atol=0.01)


class ProfileTests(unittest.TestCase):
    def test_saved_profile_requires_matching_raceline(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "route.npz"
            profile = Path(folder) / "profile.npz"
            geometry = dict(s=np.arange(4.0), xy=np.eye(4, 2),
                            curvature=np.array([0.5, 1.0, 1.0, 1.5]), heading=np.zeros(4))
            np.savez(path, **geometry)
            route = Route(path, 5.5, 3.0)
            speeds = np.array([2.0, 2.1, 2.1, 2.4])
            np.savez(profile, **geometry, speed=speeds)
            route.load_speed_profile(profile)
            np.testing.assert_array_equal(route.speed, speeds)
            _, _, _, target = route.preview(np.zeros(3), 2., .10, 12)
            self.assertEqual(target.shape, (13,))
            # Project behind station zero and preview through the loop seam.
            _, _, curvature, target = route.preview(np.array([0.8, 0., 0.]), 2.08, .10, 12)
            self.assertAlmostEqual(curvature[0], 0.7)
            self.assertAlmostEqual(target[0], 2.08)
            self.assertLess(curvature[1], curvature[0])
            np.savez(profile, **(geometry | {"xy": geometry["xy"] + 0.01}), speed=speeds)
            with self.assertRaisesRegex(ValueError, "different raceline"):
                route.load_speed_profile(profile)

    def test_course_pace_and_explicit_overrides(self):
        self.assertEqual(pace_limits("iros-2026"), (6.5, 4.0))
        self.assertEqual(pace_limits("icra-2026"), (5.5, 3.0))
        self.assertEqual(pace_limits("iros-2026", speed=5.0), (5.0, 4.0))
        self.assertEqual(pace_limits("iros-2026", lateral=2.5), (6.5, 2.5))
        with self.assertRaises(ValueError):
            pace_limits("iros-2026", speed=float("nan"))

    def test_limits_hold_across_loop_seam(self):
        curvature = np.zeros(100)
        curvature[:10] = 0.9
        ds = 0.1
        lateral_accel = 3.0
        profile = speed_profile(curvature, ds, 6.0, lateral_accel)
        squared = profile**2
        delta = np.roll(squared, -1) - squared
        drive = 4.8 - 0.14 * profile
        brake = 5.35 + 0.14 * np.roll(profile, -1)
        self.assertTrue(np.all(delta <= 2 * ds * drive + 1e-7))
        self.assertTrue(np.all(delta >= -2 * ds * brake - 1e-7))
        lateral_load = squared * curvature / lateral_accel
        self.assertLessEqual(max(lateral_load), 1.0)
        self.assertLessEqual(max(np.hypot(np.maximum(delta, 0) / (2 * ds * lateral_accel),
                                          lateral_load)), 1.0 + 1e-6)
        self.assertLessEqual(max(np.hypot(np.maximum(-delta, 0) / (2 * ds * lateral_accel),
                                          np.roll(lateral_load, -1))), 1.0 + 1e-6)
        self.assertLess(profile[-1], profile[50])

    def test_drive_limit_can_bind_before_tire_grip(self):
        ds = 0.1
        curvature = np.zeros(100)
        curvature[:10] = 0.9
        curvature[10:20] = 0.25
        profile = speed_profile(curvature, ds, 7.0, 7.4)
        speed = profile[10]
        tire_accel = np.sqrt(7.4**2 - (speed**2 * curvature[10])**2)
        drive = 4.8 - 0.14 * speed
        self.assertGreater(tire_accel, drive)
        self.assertAlmostEqual((profile[11]**2 - speed**2) / (2 * ds), drive)


class TurnCalibrationTests(unittest.TestCase):
    def test_braking_reduces_yaw_more_than_drive_in_the_measured_model(self):
        conditions = np.array([[5, 3, 0, .2], [5, -5, 0, .2], [5, -5, 0, -.2]])
        turn = yaw_model(conditions, (10.4, .6, 3.6))
        self.assertGreater(turn[0], turn[1])
        self.assertAlmostEqual(turn[1], -turn[2])


class ReserveTests(unittest.TestCase):
    def test_stock_pace_cap_cannot_raise_the_selected_speed(self):
        route = Route.__new__(Route)
        route.ds = .2
        route.curvature = np.r_[np.full(8, 1.), np.zeros(12)]
        original = np.full(20, 4.2)
        route.speed = original.copy()
        route.apply_pace_limit(8.2, 6., 5.3)
        self.assertTrue(np.all(route.speed <= original))
        self.assertTrue(np.all(route.speed[:8]**2 <= 5.3 + 1e-10))
        self.assertGreater(max(route.speed[8:]), max(route.speed[:8]))

    def test_tight_corner_reserve_leaves_straight_speed_available(self):
        curvature = np.array([0.0, 0.3, -0.8, 0.8])
        caps = corner_speed_cap(curvature, 10.0, 9.0, 6.5)
        np.testing.assert_allclose(caps, [10.0, np.sqrt(9.0 / .3),
                                         np.sqrt(6.5 / .8), np.sqrt(6.5 / .8)])
        with self.assertRaises(ValueError):
            corner_speed_cap(curvature, 10.0, 9.0, 9.5)

    def test_failed_runs_cannot_win_on_one_fast_lap(self):
        clean = dict(completed=2, collisions=0, clean_laps=6, median_flying_s=11.8, p90_flying_s=11.9)
        fast = dict(completed=1, collisions=1, clean_laps=5, median_flying_s=11.0, p90_flying_s=11.2)
        self.assertLess(rank(clean), rank(fast))

    def test_catalog_keeps_profiles_with_different_control_rates(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            survey = root / "survey"
            (survey / "route").mkdir(parents=True)
            (survey / "map.yaml").touch()
            np.savez(survey / "walls.npz", points=np.zeros((1, 2)))
            (survey / "summary.json").write_text(json.dumps({"track": "icra-2026"}))
            stations = dict(s=np.arange(2), xy=np.zeros((2, 2)), curvature=np.zeros(2))
            np.savez(survey / "route/path.npz", **stations, generated_at="2026-12-08T16:00:00-05:00")
            for name, rate, lap, stamp in (("10", 10, 12.0, 200), ("20", 20, 11.9, 100),
                                           ("compensated", 20, 11.8, 300)):
                race = root / name
                race.mkdir()
                compensated = name == "compensated"
                profile = race / ("applied_profile.npz" if compensated else "profile.npz")
                np.savez(profile, **stations, speed=np.ones(2))
                utime(profile, (stamp, stamp))
                (race / "summary.json").write_text(json.dumps({
                    "track": "icra-2026", "map_dir": str(survey), "control_hz": rate,
                    "clean_laps_s": [lap] * 3, "player": "official", "result": "completed",
                    "official_compensation": compensated,
                }))
            _, paths = scan(root)
            profiles = [entry for entry in paths if entry.profile]
            self.assertEqual(len(profiles), 3)
            self.assertEqual({entry.control_rate for entry in profiles}, {10, 20})
            self.assertTrue(all(entry.official_verified for entry in profiles))
            self.assertTrue(next(entry for entry in profiles if entry.best_lap == 11.8).official_compensation)
            self.assertEqual([entry.best_lap for entry in sort_paths(profiles, "Fastest lap")],
                             [11.8, 11.9, 12.0])
            self.assertEqual([entry.saved_at for entry in sort_paths(profiles, "Newest first")],
                             [300, 200, 100])
            self.assertEqual([entry.saved_at for entry in sort_paths(profiles, "Oldest first")],
                             [100, 200, 300])

    def test_generated_plan_keeps_its_identity_after_racing(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            survey = root / "survey"
            survey.mkdir()
            (survey / "map.yaml").touch()
            np.savez(survey / "walls.npz", points=np.zeros((1, 2)))
            (survey / "summary.json").write_text(json.dumps({"track": "icra-2026"}))
            geometry = dict(s=np.arange(2), xy=np.zeros((2, 2)), curvature=np.zeros(2))
            for candidate in (root / "joint-plan", root / ".tuning" / "iteration-1"):
                candidate.mkdir(parents=True)
                np.savez(candidate / "path.npz", **geometry)
                np.savez(candidate / "profile.npz", **geometry, speed=np.ones(2))
                (candidate / "candidate.json").write_text(json.dumps({"map_dir": str(survey), "control_hz": 20}))
            _, paths = scan(root)
            self.assertEqual(len(paths), 1)
            planned = paths[0]

            race = root / "race"
            race.mkdir()
            np.savez(race / "profile.npz", **geometry, speed=np.ones(2))
            (race / "summary.json").write_text(json.dumps({
                "track": "icra-2026", "map_dir": str(survey), "path_file": str(planned.geometry),
                "control_hz": 20, "clean_laps_s": [12.0, 11.1], "result": "completed",
            }))
            _, paths = scan(root)
            self.assertEqual(len(paths), 1)
            self.assertEqual(paths[0].geometry, planned.geometry)
            self.assertEqual(paths[0].profile_key, planned.profile_key)
            self.assertEqual(paths[0].control_rate, planned.control_rate)


class TuneTests(unittest.TestCase):
    def test_hairpin_protection_wraps_across_the_lap_seam(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            s = np.arange(100) * .05
            distance = np.minimum(s, 5. - s)
            curvature = -1.6 * np.exp(-(distance/.35)**2)
            np.savez(folder / "path.npz", s=s, curvature=curvature)
            np.savez(folder / "profile.npz", speed=np.full(len(s), 3.))
            self.assertEqual(sharp_turn_exits(folder), [(1.4, 3.)])

    def test_exit_scoring_uses_the_same_stations_and_ignores_the_standing_lap(self):
        with TemporaryDirectory() as directory:
            reference = Path(directory) / "path.npz"
            log = Path(directory) / "telemetry.jsonl"
            s = np.arange(12.0)
            curvature = np.array([0, 0, .6, .6, .2, .05, 0, 0, 0, 0, 0, 0])
            xy = np.column_stack((s, np.zeros_like(s)))
            np.savez(reference, s=s, xy=xy, heading=np.zeros_like(s), curvature=curvature)
            rows = [
                dict(lap_count=lap, truth=[station, offset, 0])
                for lap, offset in ((0, -.7), (1, .08), (2, .08))
                for station in s
            ]
            log.write_text("\n".join(map(json.dumps, rows)))
            np.testing.assert_allclose(corner_exit_errors(reference, [log]), [-.08, -.08])
            np.savez(reference, s=s, xy=xy, heading=np.zeros_like(s), curvature=-curvature)
            np.testing.assert_allclose(corner_exit_errors(reference, [log]), [.08, .08])

    def test_tighter_exit_selection_limits_pace_and_wide_exit_regressions(self):
        baseline = {"median_flying_s": 12.9}
        original = (.02, .08)
        self.assertTrue(better_exits(baseline, {"median_flying_s": 12.93}, original, (-.04, .085)))
        self.assertFalse(better_exits(baseline, {"median_flying_s": 12.97}, original, (-.04, .085)))
        self.assertFalse(better_exits(baseline, {"median_flying_s": 12.9}, original, (-.04, .11)))
        self.assertFalse(better_exits(baseline, {"median_flying_s": 12.9}, original, (-.01, .06)))

    def test_unplanned_survey_races_joint_solution_and_exact_baseline(self):
        with TemporaryDirectory() as directory:
            survey = Path(directory) / "survey"
            reference = survey / "route/path.npz"
            output = Path(directory) / "result"
            geometry = dict(s=np.arange(4.), xy=np.eye(4, 2),
                            heading=np.zeros(4), curvature=np.full(4, .4))

            def plan_map(folder):
                self.assertEqual(folder, survey)
                reference.parent.mkdir(parents=True)
                np.savez(reference, **geometry)

            def joint(folder, path, target, *limits):
                self.assertEqual((folder, path), (survey, reference))
                export_pace(target.with_name("baseline"), target, limits)

            def race(config, folder, attempts, laps, *_args, **_kwargs):
                rows = []
                for item in config["candidates"]:
                    name = item["name"]
                    self.assertEqual(item["rate"], 20)
                    if name == "baseline":
                        with np.load(item["profile"]) as profile:
                            np.testing.assert_array_equal(profile["speed"], Route(reference, 5.5, 3.).speed)
                    rows.append(dict(name=name, completed=attempts, skipped_lidar_scans=0,
                                     missed_compute_deadlines=0, clean_laps=attempts*laps,
                                     median_flying_s=11.2 if name == "joint-pace-1" else 12.))
                return sorted(rows, key=lambda row: row["median_flying_s"])

            with (patch("validation.tune.plan", side_effect=plan_map) as planner,
                  patch("validation.tune.solve", side_effect=joint) as solver,
                  patch("validation.tune.compare", side_effect=race) as benchmark):
                path, _ = tune(survey, "icra-2026", None, None, output, 5.5, 3., 10,
                               None, lambda _: None, lambda: False)

            planner.assert_called_once_with(survey)
            self.assertEqual(solver.call_count, 3)
            self.assertEqual([call.args[2:4] for call in benchmark.call_args_list], [(1, 2), (2, 3)])
            self.assertEqual(path, output / "path.npz")
            winner = json.loads((output / "candidate.json").read_text())
            self.assertEqual(winner["control_hz"], 20)
            self.assertEqual(winner["lockstep_validation"]["name"], "joint-pace-1")


class OfficialProtocolTests(unittest.TestCase):
    def test_icra_2025_uses_the_stock_global_reset_field(self):
        simulator = OfficialSimulator.__new__(OfficialSimulator)
        simulator.track = "icra-2025"
        packet = simulator._reply((.2, -.3))
        self.assertTrue(packet.startswith("42"))
        self.assertEqual(json.loads(packet[2:]), [
            "Bridge", {"V1 Throttle": "0.2", "V1 Steering": "-0.3", "Reset": "False"},
        ])


if __name__ == "__main__":
    unittest.main()
