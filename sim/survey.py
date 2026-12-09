"""Development-only survey. Unity pose steers the car along an exported centerline."""
import numpy as np
from scipy.spatial import cKDTree

from run import parser, run
from sim.player import STEER_LIMIT, WHEELBASE
from localization.core import rotation


class CenterlineDriver:
    def __init__(self, centers):
        self.centers = centers
        self.tree = cKDTree(centers)
        self.direction = None
        self.station = None

    def __call__(self, frame):
        count = len(self.centers)
        if self.direction is None:
            _, station = self.tree.query(frame.truth[:2])
            tangent = self.centers[(station + 3) % count] - self.centers[(station - 3) % count]
            forward = rotation(frame.truth[2])[:, 0]
            self.direction = 1 if tangent @ forward > 0 else -1
        else:
            nearby = (self.station + self.direction * np.arange(-4, 18)) % count
            distances = np.linalg.norm(self.centers[nearby] - frame.truth[:2], axis=1)
            station = nearby[np.argmin(distances)]
        self.station = station
        waypoint = self.centers[(station + 9 * self.direction) % count]
        offset = rotation(-frame.truth[2]) @ (waypoint - frame.truth[:2])
        steering = np.arctan2(2 * WHEELBASE * offset[1], offset @ offset)
        return 0.069, float(np.clip(steering / STEER_LIMIT, -1, 1))


if __name__ == "__main__":
    options = parser().parse_args()
    if options.mode != "map":
        raise SystemExit("Use map mode to record a development survey.")
    centerline = options.source / "tracks" / options.track / "centerline.csv"
    driver = CenterlineDriver(np.loadtxt(centerline, delimiter=",", skiprows=1))
    summary = run(options, options.output, mapping_driver=driver)
    print(summary)
    raise SystemExit(summary["result"] != "completed")
