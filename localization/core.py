"""Point-to-line LiDAR measurements and a rear-axle pose EKF."""
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

DEVKIT = Path(__file__).resolve().parents[2] / "autodrive_devkit"
sys.path.insert(0, str(DEVKIT))
from autodrive_roboracer.local_odometry import compose, integrate_pose, inverse, rotation


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def transform(points, pose):
    return points @ rotation(pose[2]).T + pose[:2]


# F1TENTH prefab: LiDAR at +0.1133 m and rear axle at -0.16 m.
LIDAR_OFFSET = 0.2733


class Lines:
    def __init__(self, points, normals):
        self.points = points
        self.normals = normals
        self.tree = cKDTree(points)

    @classmethod
    def from_scan(cls, scan):
        tangent = scan[2:] - scan[:-2]
        length = np.linalg.norm(tangent, axis=1)
        adjacent = np.linalg.norm(np.diff(scan, axis=0), axis=1)
        valid = (length > 0.003) & (adjacent[:-1] < 0.18) & (adjacent[1:] < 0.18)
        normals = tangent[valid][:, ::-1] * [-1, 1] / length[valid, None]
        return cls(scan[1:-1][valid], normals)

    def correct(self, scan, pose, covariance, iterations=5, gate=0.22):
        """Apply the point-to-line measurement with a fixed Gaussian pose prior.

        The wall Jacobian contributes zero information along a straight wall.
        The encoder therefore carries forward motion in a parallel corridor.
        """
        estimate = pose.copy()
        prior = np.linalg.inv(covariance)
        posterior = covariance
        for _ in range(iterations):
            rotated = scan @ rotation(estimate[2]).T
            world = rotated + estimate[:2]
            distances, indices = self.tree.query(world)
            valid = distances < gate
            if np.count_nonzero(valid) < 20:
                return pose, covariance
            index = indices[valid]
            normal = self.normals[index]
            residual = np.einsum("ij,ij->i", normal, world[valid] - self.points[index])
            dx, dy = rotated[valid].T
            jacobian = np.column_stack((normal, -normal[:, 0] * dy + normal[:, 1] * dx))
            # Neighboring rays are correlated. Normalize the information by scan size.
            weight = 1 / (len(index) * 0.012**2 * np.maximum(1, np.abs(residual) / 0.035))
            weighted = jacobian.T * weight
            posterior = np.linalg.inv(prior + weighted @ jacobian)
            step = posterior @ (prior @ (pose - estimate) - weighted @ residual)
            estimate += step
            if np.linalg.norm(step) < 1e-5:
                break
        return estimate, posterior


class Localizer:
    def __init__(self, walls=None, encoder_scale=0.0584):
        self.walls = walls
        self.encoder_scale = encoder_scale
        self.pose = np.zeros(3)
        self.covariance = np.diag([0.02, 0.02, 0.01]) ** 2
        self.speed = 0.0
        self.previous = None

    def update(self, frame):
        if self.previous is not None:
            dt = frame.time - self.previous.time
            if dt <= 0:
                raise ValueError("LiDAR timestamps must increase")
            encoder_speed = self.encoder_scale * (frame.encoder - self.previous.encoder) / dt
            predicted_speed = max(0, self.speed + dt * (frame.acceleration + self.previous.acceleration) / 2)
            # Wheel spin under power and lockup under braking appear as a large
            # disagreement with inertial prediction. Use a robust encoder update.
            speed_error = encoder_speed - predicted_speed
            encoder_gain = 0.35 / (1 + (speed_error / 0.30) ** 2)
            speed = predicted_speed + encoder_gain * speed_error
            distance = (self.speed + speed) * dt / 2
            yaw = dt * (frame.gyro + self.previous.gyro) / 2
            increment = np.array([distance * np.cos(yaw / 2), distance * np.sin(yaw / 2), yaw])
            # Slip and timing error grow with motion. This is the process noise
            # of one relative increment, independent of accumulated map pose.
            noise = np.diag([0.012 + 0.15 * abs(distance), 0.013, 0.007]) ** 2
            motion, noise = self.previous.lines.correct(frame.scan, increment, noise)
            self.speed = max(0, speed + 0.21 * (motion[0] - distance) / dt)
            self.pose, self.covariance = integrate_pose(self.pose, self.covariance, motion, noise)
        if self.walls is not None:
            self.pose, self.covariance = self.walls.correct(frame.scan, self.pose, self.covariance)
        self.previous = frame
        return self.pose


def close_lap(keyframes, final_pose, closing_scan):
    """Close the one known loop at the start and distribute its SE(2) correction."""
    start_lines = Lines.from_scan(keyframes[0][1])
    # Use the estimated return to the start as the seed for LiDAR registration.
    initial = final_pose.copy()
    initial[:2] -= keyframes[0][0][:2]
    initial[2] = wrap(initial[2])
    corrected, _ = start_lines.correct(closing_scan, initial,
                                       np.diag([0.35, 0.35, 0.35]) ** 2,
                                       iterations=20, gate=0.65)
    corrected[2] = final_pose[2] + wrap(corrected[2] - final_pose[2])
    offset = compose(corrected, inverse(final_pose))
    poses = np.array([pose for pose, _ in keyframes])
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1))]
    fraction = distance / distance[-1]
    return [(compose(f * offset, pose), scan) for f, (pose, scan) in zip(fraction, keyframes)]
