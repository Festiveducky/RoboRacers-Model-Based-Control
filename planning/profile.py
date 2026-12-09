"""Cyclic speed planning and a sampled raceline reference."""
import numpy as np
from scipy.spatial import cKDTree

from localization.core import wrap

PROFILE_MODEL = "powertrain_and_grip_circle"
DRIVE_ACCEL, BRAKE_ACCEL = 4.0, 5.0  # MPC input bounds.
OFFICIAL_TRACK3_PACE = (8.2, 6.0, 5.3)  # Straight, open bend, tight bend.


def pace_limits(track, speed=None, lateral=None):
    """Resolve course defaults while respecting explicitly entered limits."""
    default_speed, default_lateral = (6.5, 4.0) if track == "iros-2026" else (5.5, 3.0)
    limits = (default_speed if speed is None else speed,
              default_lateral if lateral is None else lateral)
    if not np.isfinite(limits).all() or min(limits) <= 0:
        raise ValueError("Speed and lateral acceleration caps must be positive and finite.")
    return limits


def speed_profile(curvature, ds, max_speed, lateral_accel):
    squared = np.minimum(max_speed**2, 0.95 * lateral_accel / np.maximum(abs(curvature), 1e-6))
    for _ in range(len(squared)):
        previous = squared.copy()
        for i in range(len(squared)):
            j = (i + 1) % len(squared)
            # Effective limits for the profile, tuned against repeated Unity
            # probes and closed-loop laps. Propulsion falls off with speed.
            drive = max(0.0, 4.8 - 0.14 * np.sqrt(squared[i]))
            tire_accel = np.sqrt(max(0.0, lateral_accel**2 - (squared[i] * curvature[i])**2))
            squared[j] = min(squared[j], squared[i] + 2 * ds * min(drive, tire_accel))
        for i in range(len(squared) - 1, -1, -1):
            j = (i + 1) % len(squared)
            # Use the lower, downstream speed when calculating braking
            # authority. Cap extrapolation beyond the measured speed range.
            brake = min(6.6, 5.35 + 0.14 * np.sqrt(squared[j]))
            tire_accel = np.sqrt(max(0.0, lateral_accel**2 - (squared[j] * curvature[j])**2))
            squared[i] = min(squared[i], squared[j] + 2 * ds * min(brake, tire_accel))
        if np.max(abs(squared - previous)) < 1e-6:
            break
    return np.sqrt(squared)


def corner_speed_cap(curvature, max_speed, lateral_accel, tight_lateral):
    """Leave more lateral authority for feedback through tight bends."""
    if not np.isfinite(tight_lateral) or not 0 < tight_lateral <= lateral_accel:
        raise ValueError("The tight-turn lateral cap must be positive and at most the open-turn cap.")
    magnitude = np.abs(curvature)
    # A smooth range of lateral load limits from a 2.63 m to a 1.39 m turn radius.
    open_fraction = np.clip((0.72 - magnitude) / (0.72 - 0.38), 0.0, 1.0)
    limit = tight_lateral + (lateral_accel - tight_lateral) * open_fraction
    return np.minimum(max_speed, np.sqrt(limit / np.maximum(magnitude, 1e-6)))


class Route:
    def __init__(self, filename, max_speed, lateral_accel, tight_lateral=None):
        with np.load(filename) as data:
            self.s, self.xy = data["s"], data["xy"]
            self.heading, self.curvature = data["heading"], data["curvature"]
        self.ds = self.s[1] - self.s[0]
        self.length = len(self.s) * self.ds
        self.tree = cKDTree(self.xy)
        stations = self.s % self.length
        order = np.argsort(stations)
        stations = stations[order]
        self._periodic_stations = np.r_[stations[-1] - self.length, stations, stations[0] + self.length]
        self._periodic_order = np.r_[order[-1], order, order[0]]
        cap = max_speed if tight_lateral is None else corner_speed_cap(
            self.curvature, max_speed, lateral_accel, tight_lateral)
        self.speed = speed_profile(self.curvature, self.ds, cap, lateral_accel)

    def load_speed_profile(self, filename):
        with np.load(filename) as profile:
            if (not np.array_equal(profile["s"], self.s)
                    or not np.array_equal(profile["xy"], self.xy)
                    or not np.array_equal(profile["curvature"], self.curvature)):
                raise ValueError("The saved speed profile belongs to a different raceline.")
            speed = profile["speed"]
        if speed.shape != self.s.shape or not np.isfinite(speed).all() or np.any(speed <= 0):
            raise ValueError("A speed profile must have one positive, finite speed per station.")
        self.speed = speed

    def apply_pace_limit(self, straight, lateral, tight):
        cap = np.minimum(self.speed, corner_speed_cap(self.curvature, straight, lateral, tight))
        self.speed = speed_profile(self.curvature, self.ds, cap, lateral)

    def preview(self, pose, speed, dt, horizon):
        _, i = self.tree.query(pose[:2])
        heading = self.heading[i]
        delta = pose[:2] - self.xy[i]
        lateral = np.array([-np.sin(heading), np.cos(heading)]) @ delta
        progress = self.s[i] + np.array([np.cos(heading), np.sin(heading)]) @ delta
        stations = [progress]
        velocity = speed
        periodic_speed = self.speed[self._periodic_order]
        for _ in range(horizon):
            target = np.interp(progress % self.length, self._periodic_stations, periodic_speed)
            velocity = np.clip(target, velocity - BRAKE_ACCEL * dt, velocity + DRIVE_ACCEL * dt)
            progress += dt * max(0.5, velocity)
            stations.append(progress)
        stations = np.asarray(stations) % self.length
        curvature = np.interp(stations, self._periodic_stations, self.curvature[self._periodic_order])
        speeds = np.interp(stations, self._periodic_stations, periodic_speed)
        return lateral, wrap(pose[2] - heading), curvature, speeds
