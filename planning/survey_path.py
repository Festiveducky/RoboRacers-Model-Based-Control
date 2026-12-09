"""Generate the minimum-curvature path for a saved SLAM survey."""
from pathlib import Path

import numpy as np
import yaml

from localization.core import DEVKIT
from autodrive_roboracer.track_geometry import PlanningConfig
from autodrive_roboracer.track_planning import generate


def plan(output, max_seconds=30):
    output = Path(output)
    poses = np.load(output / "mapping_poses.npy")
    clockwise = poses[-1, 2] < 0
    config = PlanningConfig(**yaml.safe_load((DEVKIT / "config/track_planning.yaml").read_text()))
    return generate(output / "map.yaml", output / "route", config, clockwise=clockwise,
                    max_seconds=max_seconds)
