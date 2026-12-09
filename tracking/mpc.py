"""Cyclic speed profile and a small linear time-varying bicycle MPC."""
import cvxpy as cp
import numpy as np

from sim.player import STEER_LIMIT, STEER_RATE, WHEELBASE
from planning.profile import (
    BRAKE_ACCEL, DRIVE_ACCEL, PROFILE_MODEL, Route, corner_speed_cap, pace_limits, speed_profile,
)

THROTTLE_SPEED = 25.0  # Steady-state metres per second per positive normalized input.
SPEED_LAG = 0.16
YAW_RESPONSE = 0.96  # Low-to-moderate speed yaw response fitted on Unity telemetry.


class MPC:
    def __init__(self, route, rate, horizon=12):
        self.route = route
        self.dt = dt = 1 / rate
        self.horizon = horizon
        initial = self.initial = cp.Parameter(4, value=np.zeros(4))
        reference_shape = (2, horizon + 1)
        reference = self.reference = cp.Parameter(reference_shape, value=np.zeros(reference_shape))
        linear_shape = (4, horizon)
        linear = self.linear = cp.Parameter(linear_shape, value=np.zeros(linear_shape))
        x = cp.Variable((4, horizon + 1))
        u = self.command = cp.Variable((2, horizon))
        self.previous = cp.Parameter()
        steering_slew = min(STEER_RATE, 1.5) * dt
        constraints = [x[:, 0] == initial, x[2, 1:] >= 0,
                       u[0] >= -BRAKE_ACCEL, u[0] <= DRIVE_ACCEL,
                       cp.abs(u[1]) <= STEER_LIMIT,
                       cp.abs(cp.diff(u[1])) <= steering_slew,
                       cp.abs(u[1, 0] - self.previous) <= steering_slew,
                       x[2, :-1] + SPEED_LAG * u[0] >= 0]
        lateral, heading, speed, steer = x[:, :-1]
        # Exact discrete coefficient for a first-order steering actuator.
        steering_lag = 0.035
        actuator = 1 - np.exp(-dt / steering_lag)
        hold_weight = steering_lag * actuator / dt
        average_steer = hold_weight * steer + (1 - hold_weight) * u[1]
        constraints += [
            x[0, 1:] == lateral + cp.multiply(linear[0], (heading + x[1, 1:]) / 2),
            x[1, 1:] == heading + cp.multiply(linear[1], average_steer)
            + cp.multiply(linear[3], lateral) + linear[2],
            x[2, 1:] == speed + dt * u[0],
            x[3, 1:] == steer + actuator * (u[1] - steer),
        ]
        cost = (14 * cp.sum_squares(x[0]) + 18 * cp.sum_squares(x[1])
                + 0.9 * cp.sum_squares(x[2] - reference[0])
                + 4 * cp.sum_squares(x[3] - reference[1])
                + 0.045 * cp.sum_squares(u[0])
                + 22 * cp.sum_squares(cp.diff(u[1]))
                + 22 * cp.square(u[1, 0] - self.previous))
        self.problem = cp.Problem(cp.Minimize(cost), constraints)
        self.previous.value = 0.0
        # Compile the QP before the simulator starts streaming live telemetry.
        self.problem.get_problem_data(cp.OSQP)

    def solve(self, pose, speed, steering):
        lateral, heading, curvature, target = self.route.preview(pose, speed, self.dt, self.horizon)
        nominal = np.clip(target[:-1], np.maximum(0.5, speed - 1.2), max(0.7, speed + 1.6))
        feedforward = np.arctan(curvature * WHEELBASE / YAW_RESPONSE)
        distance = self.dt * nominal
        linear = distance * YAW_RESPONSE / WHEELBASE / np.cos(feedforward[:-1]) ** 2
        self.initial.value = [lateral, heading, max(0, speed), steering]
        self.reference.value = np.array([target, feedforward])
        self.linear.value = np.array([distance, linear, -linear * feedforward[:-1],
                                      -distance * curvature[:-1] ** 2])
        try:
            self.problem.solve(solver=cp.OSQP, warm_start=True, max_iter=5000,
                               eps_abs=0.001, eps_rel=0.001, time_limit=0.75 * self.dt)
        except cp.SolverError as exc:
            raise RuntimeError(f"OSQP failed: {exc}") from exc
        if self.problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            raise RuntimeError(f"OSQP returned {self.problem.status}")
        acceleration, steer = self.command.value[:, 0]
        steer = np.clip(steer, -STEER_LIMIT, STEER_LIMIT)
        self.previous.value = steer
        return float(np.clip((speed + SPEED_LAG * acceleration) / THROTTLE_SPEED, 0, 0.50)), float(steer / STEER_LIMIT)
