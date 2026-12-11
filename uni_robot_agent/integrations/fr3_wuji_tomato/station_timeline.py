"""Paced single samples with a stationary hold between planner calls."""

import time

import numpy as np
from deploy.fr3_wuji_fast.timeline import Timeline


class StationTimeline(Timeline):
    def __init__(self, first, **options):
        super().__init__(first, **options)
        self.held = first.actions[0].copy()
        self.pending = None
        self.last_command = time.monotonic()

    def request_due(self, now):
        return False

    def check_pending(self, now):
        if now - self.last_command > 120:
            raise RuntimeError("Planner hold timed out")

    def install(self, packet, now, limits):
        if isinstance(packet, str) and packet == "finish":
            self.number = self.rounds
            self.actions[-1] = self.held
            return {"event": "planner_finishing"}
        token, target, deadline, *duration = packet
        if duration and duration != [1.0]:
            raise ValueError("Invalid station primitive duration")
        target = np.asarray(target, dtype=float)
        if (
            self.pending is not None
            or now > deadline
            or target.shape != (54,)
            or not np.isfinite(target).all()
            or np.any(target < limits["lower"])
            or np.any(target > limits["upper"])
        ):
            raise ValueError("Invalid or expired planner sample")
        arms = np.r_[0:7, 27:34]
        if np.max(np.abs(target[arms] - self.held[arms])) > 0.3:
            raise ValueError("Arm sample exceeds station acquisition bound")
        self.interval = 1.0 if duration else 1 / self.source_hz
        self.pending = (token, self.held.copy(), target, now)
        self.last_command = now
        return {"event": "planner_sample_started", "id": token}

    def sample(self, now):
        if not self.pending:
            return self.held.copy(), np.zeros(54)
        _, start, target, began = self.pending
        fraction = min(1.0, max(0.0, (now - began) / self.interval))
        rate = 1 / self.interval
        if self.interval == 1.0:
            rate *= 6 * fraction * (1 - fraction)
            fraction = fraction**2 * (3 - 2 * fraction)
        return start + (target - start) * fraction, (
            (target - start) * rate if fraction < 1 else np.zeros(54)
        )

    def after_submit(self, sequence, now, notify, feedback, issued):
        if self.pending and now - self.pending[3] > 2:
            raise RuntimeError("Bounded sample did not reach the controller output")
        if (
            self.pending
            and now - self.pending[3] >= self.interval
            and np.allclose(issued, self.pending[2], rtol=0, atol=1e-5)
        ):
            token, _, self.held, began = self.pending
            self.pending = None
            notify(
                {
                    "event": "planner_sample_ack",
                    "id": token,
                    "sequence": sequence,
                    "duration_s": now - began,
                    "measured": feedback.positions.tolist(),
                    "issued": self.held.tolist(),
                }
            )
