"""Simulation-only single-box policy and 200 Hz command conversion."""

import numpy as np
from heading import Heading
from feedback import tracking

# The smaller of the actuator and joint effort limits in course.mjb.
EFFORT = np.array(
    [88, 139, 88, 139, 35, 35] * 2 + [88, 35, 35] + [25, 25, 25, 25, 25, 5, 5] * 2,
    float,
)


class AutoCore:
    def __init__(
        self, walk, climb, controller, initial, gate=0.85, duration=100, fraction=0.8
    ):
        if not 0 <= fraction <= 0.8:
            raise ValueError("invalid simulation effort fraction")
        self.walk, self.climb, self.c = walk, climb, controller
        self.last = np.zeros(29, np.float32)
        self.target = np.asarray(initial, np.float32).copy()
        self.buf, self.events = [], []
        self.remaining = self.tick = 0
        self.gate, self.duration = gate, duration
        self.cap = EFFORT * fraction
        self.heading = Heading()
        self.request = None
        self.control_tick = 0
        self.gains = (0.7, 0.4)

    def update(self, state, depth, dist):
        if not self.remaining:
            self.buf = (
                (self.buf + [dist])[-3:]
                if dist is not None and 0.3 <= dist <= self.gate
                else []
            )
            if len(self.buf) == 3 and max(self.buf) - min(self.buf) <= 0.08:
                self.events.append(self.tick)
                self.remaining = self.duration
                self.buf.clear()
        self.active = self.remaining > 0
        policy = self.climb if self.active else self.walk
        self.last = policy(state, self.last, depth)
        if self.last.shape != (29,) or not np.isfinite(self.last).all():
            raise ValueError("invalid policy output")
        self.desired = np.clip(policy.default + self.last, -2.5, 2.5)
        if (
            (self.request is not None or len(self.events) >= 3)
            and not self.active
            and (not self.events or len(self.events) >= 3)
            and dist is not None
            and dist > 1.15
        ):
            yaw = self.c.yaw_deg_from_quat(state.quat_wxyz) - np.degrees(state.q[12])
            self.desired[12] += self.heading.trim(yaw, self.request or 0.0)
        self.remaining = max(0, self.remaining - 1)
        self.tick += 1

    def command(self, state):
        tick = self.control_tick
        j = tick // 4
        self.control_tick += 1
        des = self.desired
        if self.events and 140 <= j < 510:
            phase = (
                tick
                if len(self.events) < 3
                else min(2199, tick + 4 * (406 - self.events[2]))
            )
            des = tracking(phase, state, des, self.gains[int(j >= 290)], 0)

        self.target = self.c.rate_limit(
            self.target, des, 100 if self.active else 20, 0.005
        )
        q = self.c.clamp_target(self.target)
        ff = np.clip((self.target - q) * self.c.KP, -self.cap, self.cap)
        return q, ff
