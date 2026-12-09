"""Adapter for the existing multi-track lockstep player."""
from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from localization.core import LIDAR_OFFSET, Lines

DEFAULT_SOURCE = (Path.home() / "Documents/Codex/2026-11-08/i-want-you-to-now-implement"
                  / "outputs/RoboRacerRL")
PLAYER = Path("simulator-multitrack/AutoDRIVE Parallel Racing.exe")
TRACKS = ("icra-2026", "iros-2026", "icra-2025", "cdc-tf-2025", "iros-2024", "cdc-2024")
WHEELBASE = 0.324
STEER_LIMIT = np.deg2rad(30)
STEER_RATE = np.deg2rad(183.346)


@dataclass
class Frame:
    time: float
    sequence: int
    scan: np.ndarray
    lines: Lines
    encoder: float
    gyro: float
    acceleration: float
    steering: float
    collisions: int
    laps: int
    lap_time: float
    truth: np.ndarray
    truth_speed: float
    scan_rate: float
    lidar_rays: np.ndarray
    ranges: list
    angle_min: float
    angle_increment: float
    range_min: float
    range_max: float


def decode_frame(value, timestamp, sequence, lidar_geometry):
    first, inc, minimum, maximum = lidar_geometry
    fields = value.fields
    ranges = np.asarray(value.ranges)[::3]
    angle = first + 3 * inc * np.arange(len(ranges))
    direction = np.column_stack((np.cos(angle), np.sin(angle)))
    valid = (ranges >= minimum) & (ranges < maximum)
    scan = ranges[valid, None] * direction[valid] + [LIDAR_OFFSET, 0]
    valid_rays = ~np.isnan(ranges) & (ranges >= minimum)
    rays = np.minimum(ranges[valid_rays], maximum)[:, None] * direction[valid_rays]
    yaw = Rotation.from_quat(value.orientation).as_euler("xyz")[2]
    # GPS publishes the rear-axle center.
    return Frame(timestamp, sequence, scan, Lines.from_scan(scan),
                 float(np.mean(value.encoder_angles)), value.angular_velocity[2],
                 value.linear_acceleration[0], float(fields["Steering"]), int(fields["Collisions"]),
                 int(fields["Lap Count"]), float(fields["Last Lap Time"]),
                 np.r_[value.position[:2], yaw], float(np.linalg.norm(value.linear_velocity[:2])),
                 value.scan_rate, rays + [LIDAR_OFFSET, 0], ranges.tolist(),
                 first, 3 * inc, minimum, maximum)


class Simulator:
    def __init__(self, source, track, output, visible=False, time_scale=3):
        self.source = Path(source).resolve()
        self.track = track
        self.output = Path(output).resolve()
        self.visible = visible
        self.time_scale = time_scale

    def __enter__(self):
        player = self.source / PLAYER
        if not player.is_file():
            raise FileNotFoundError(player)
        sys.path.insert(0, str(self.source))
        from bridge import UnityBridge
        from protocol import Decoder, command_fields

        self.decoder = Decoder()
        self.command_fields = command_fields
        self.output.mkdir(parents=True, exist_ok=True)
        self.bridge = UnityBridge(0, timeout=25, course=self.track)
        args = [str(player), "-cars", "1", "-ip", "127.0.0.1", "-port", str(self.bridge.port),
                "-rl-lockstep", "-lidar-encoding", "float32", "-telemetry-rate", "scan",
                "-track", self.track, "-time-scale", str(self.time_scale), "-job-worker-count", "2",
                "-logFile", str(self.output / "unity.log")]
        args += ["-force-d3d11"] if self.visible else ["-batchmode", "-nographics"]
        self.player = None
        try:
            self.player = subprocess.Popen(args, cwd=player.parent,
                                           creationflags=0 if self.visible else subprocess.CREATE_NO_WINDOW)
            self.raw = self.bridge.receive()
            self.origin = self.frame().truth
            return self
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *_):
        if self.player is not None and self.player.poll() is None:
            self.player.terminate()
            try:
                self.player.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.player.kill()
                self.player.wait()
        self.bridge.close()

    def step(self, throttle, steering):
        sequence = int(self.raw["RL Action Sequence"])
        self.raw = self.bridge.exchange(self.command_fields({1: (throttle, steering)}), sequence)
        return self.frame()

    def frame(self):
        value = self.decoder.decode(self.raw, 1)
        fields = value.fields
        geometry = tuple(float(fields[key]) for key in
                         ("LIDAR Minimum Angle", "LIDAR Resolution",
                          "LIDAR Minimum Range", "LIDAR Maximum Range"))
        return decode_frame(value, value.scan_time, value.sequence, geometry)
