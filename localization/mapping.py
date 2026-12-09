"""Slow LiDAR exploration with swept bicycle arcs, followed by map rasterization."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_closing, gaussian_filter
import yaml

from sim.player import STEER_LIMIT, WHEELBASE
from localization.core import DEVKIT, LIDAR_OFFSET, Lines, close_lap, transform
from autodrive_roboracer.gap_controller import ControllerConfig
from autodrive_roboracer.mapping_gap import arc_clearance
from planning.survey_path import plan


class Explorer:
    def __init__(self, side):
        self.side = side
        self.config = ControllerConfig(clearance=0.27, wheelbase=WHEELBASE)

    def command(self, frame):
        scan = SimpleNamespace(ranges=frame.ranges, angle_min=frame.angle_min,
                               angle_increment=frame.angle_increment,
                               range_min=frame.range_min, range_max=frame.range_max)
        wall = frame.scan - [LIDAR_OFFSET, 0]
        bearing = self.side * np.arctan2(wall[:, 1], wall[:, 0])
        x, y = wall.T
        wall = wall[(0.6 < bearing) & (bearing < 2) & (-0.35 < x) & (x < 1.7) & (abs(y) < 3)]
        desired = 0.0
        if len(wall) >= 8 and np.ptp(wall[:, 0]) > 0.22:
            slope, offset = np.polyfit(*wall.T, 1)
            residual = abs(wall[:, 1] - (slope * wall[:, 0] + offset))
            inliers = wall[residual < max(0.05, 2 * np.median(residual))]
            if len(inliers) >= 8 and np.ptp(inliers[:, 0]) > 0.22:
                slope, offset = np.polyfit(*inliers.T, 1)
            distance = abs(offset) / np.hypot(1, slope)
            curvature = 1.85 * (np.arctan(slope) + self.side * (distance - 0.68))
            desired = np.clip(np.arctan(WHEELBASE * curvature) / STEER_LIMIT, -1, 1)
        steering = np.r_[desired, np.linspace(-1, 1, 13)]
        clearance = np.array([arc_clearance(scan, value, self.config, 1.5, lidar_to_rear=LIDAR_OFFSET)
                              for value in steering])
        score = 1.35 * np.minimum(clearance, 1.10) - 0.56 * abs(steering - desired)
        best = np.argmax(score)
        speed = 0.9 * min(1.5 * clearance[best], 1.35)
        return float(speed / 25), float(steering[best])


def save_map(output, keyframes, final_frame):
    paired = [(pose, scan) for pose, scan, _ in keyframes]
    closed = close_lap(paired, keyframes[-1][0], final_frame.scan)
    scans = [transform(scan, pose) for pose, scan in closed]
    cloud = np.concatenate(scans)
    resolution = 0.04
    origin = np.floor((cloud.min(axis=0) - 1.0) / resolution) * resolution
    size = np.ceil((cloud.max(axis=0) + 1.0 - origin) / resolution).astype(int)

    def pixels(points):
        return np.floor((points - origin) / resolution).astype(int)

    seen_free = np.zeros(tuple(size[::-1]), dtype=np.uint16)
    seen_wall = np.zeros_like(seen_free)
    points, normals = [], []
    for (pose, scan), (_, _, rays), projected in zip(closed, keyframes, scans):
        # Trace the free fan slightly short of the measured boundary.
        lidar = np.array([LIDAR_OFFSET, 0])
        relative = rays - lidar
        distance = np.linalg.norm(relative, axis=1)
        trim = np.clip(distance - 0.08, 0, 4.0) / np.maximum(distance, 1e-5)
        vertices = np.vstack((lidar, lidar + relative * trim[:, None]))
        fan = Image.new("L", tuple(size))
        ImageDraw.Draw(fan).polygon(list(map(tuple, pixels(transform(vertices, pose)))), fill=1)
        seen_free += np.asarray(fan)
        local = np.linalg.norm(scan - lidar, axis=1) < 4.0
        hits = pixels(projected[local])
        np.add.at(seen_wall, (hits[:, 1], hits[:, 0]), 1)
        lines = Lines.from_scan(scan)
        near = np.linalg.norm(lines.points - lidar, axis=1) < 4.0
        points.append(transform(lines.points[near], pose))
        normals.append(transform(lines.normals[near], [0, 0, pose[2]]))
    wall_votes = gaussian_filter(seen_wall.astype(float), 0.9)
    hit = wall_votes > np.maximum(0.4, seen_free * 0.10)
    free = binary_closing(seen_free >= 3, iterations=2) & ~hit
    image = np.full(free.shape, 205, dtype=np.uint8)
    image[hit] = 0
    image[free] = 254
    Image.fromarray(np.flipud(image)).save(output / "map.pgm")
    (output / "map.yaml").write_text(yaml.safe_dump(dict(
        image="map.pgm", resolution=resolution, origin=[*map(float, origin), 0.0],
        negate=0, occupied_thresh=0.65, free_thresh=0.25)))
    points, normals = np.concatenate(points), np.concatenate(normals)
    _, unique = np.unique(np.floor(points / 0.035).astype(int), axis=0, return_index=True)
    np.savez_compressed(output / "walls.npz", points=points[unique], normals=normals[unique])
    np.save(output / "mapping_poses.npy", np.array([pose for pose, _ in closed]))
