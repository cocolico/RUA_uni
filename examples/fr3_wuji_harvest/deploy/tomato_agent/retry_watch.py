"""One fixed-right retry after one measured miss and a separate, current visual review."""

from collections import deque

import numpy as np

from .pick_attempts import (
    CONTACT_DISTANCE_M, MAX_CYCLE_S, MAX_SAMPLE_GAP_S, REVIEW_AGE_S,
    measured_right, same_box, same_cluster_views, same_withdrawal_views,
)


# The old withdrawal is an identity reference only. New authorization always
# needs fresh images, a stable measured pose and a matching dispatch boundary.
REFERENCE_AGE_S = 60.0
STABLE_SECONDS = 1.5
RECHECK_INTERVAL_S = 4.0


class RetryWatch:
    def __init__(self):
        self.used = set()
        self.clear()

    def clear(self):
        self.seed = self.pending = self.confirmed = None
        self.motion = deque()
        self.last_check = 0.0

    def remember(self, attempt):
        self.clear()
        if attempt.fruit and attempt.fruit not in self.used:
            self.seed = attempt

    def observe(self, obs, meta, grip, views):
        if self.seed is None:
            return
        now = meta["target_stamp"]
        if now - self.seed.frames[-1][0] > REFERENCE_AGE_S:
            self.clear()
            return
        samples = meta.get("samples", {})
        names = ["left_arm", "left_hand", "right_arm", "right_hand", *(name for name, _, _ in views)]
        stamps = [samples.get(name, {}).get("stamp") for name in names]
        pose = obs.get("observation/state")
        if (np.shape(pose) != (54,) or not np.isfinite(pose).all()
                or any(t is None or not np.isfinite(t) for t in stamps)
                or max([now, *stamps]) - min([now, *stamps]) > 0.080):
            self.motion.clear()
            self.confirmed = None
            return
        stamp = min(stamps[:4])
        if self.motion:
            gap = stamp - self.motion[-1][0]
            if gap < -0.080 or gap > MAX_SAMPLE_GAP_S:
                self.motion.clear()
                self.confirmed = None
            elif gap <= 0:
                return
        right = measured_right(pose, meta)
        tips = grip.left_tips(pose)
        if self.pending is not None or self.confirmed is not None:
            reference = self.pending if self.pending is not None else self.confirmed
            delta = np.abs(right - reference["right"])
            if delta[:7].max() > 0.025 or delta[7:].max() > 0.060:
                self.clear()
                return
            if np.linalg.norm(tips - reference["tips"], axis=1).max() > CONTACT_DISTANCE_M:
                self.pending = self.confirmed = None
        self.motion.append((stamp, tips, right))
        while self.motion and stamp - self.motion[0][0] > STABLE_SECONDS + MAX_SAMPLE_GAP_S:
            self.motion.popleft()

    @staticmethod
    def close_pose(tips, right, reference_tips, reference_right):
        delta = np.abs(right - reference_right)
        return (np.linalg.norm(tips - reference_tips, axis=1).max() <= CONTACT_DISTANCE_M
                and delta[:7].max() <= 0.025 and delta[7:].max() <= 0.060)

    def stable(self, now):
        # target_stamp is the camera anchor. Real synchronized joints can be a
        # few milliseconds on either side; observe() already checks the seven-source span.
        if not self.motion or not -0.080 <= now - self.motion[-1][0] <= 0.20:
            return False
        if self.motion[-1][0] - self.motion[0][0] < STABLE_SECONDS:
            return False
        tips = np.ptp(np.stack([row[1] for row in self.motion]), axis=0)
        right = np.ptp(np.stack([row[2] for row in self.motion]), axis=0)
        return (np.linalg.norm(tips, axis=1).max() <= CONTACT_DISTANCE_M
                and right[:7].max() <= 0.025 and right[7:].max() <= 0.060)

    def request(self, frames, now):
        if self.confirmed is not None and now - self.confirmed["cutoff"] > REVIEW_AGE_S:
            self.confirmed = None
        if (self.seed is None or self.confirmed is not None or now - self.last_check < RECHECK_INTERVAL_S
                or not self.stable(now)):
            return None
        earlier, current = frames[-2], frames[-1]
        source = self.seed.frames[-1]
        if (earlier[0] - source[0] < MAX_CYCLE_S or current[0] <= earlier[0]
                or earlier[0] < self.motion[0][0] or min(current[3]) <= max(earlier[3])
                or now - source[0] > REFERENCE_AGE_S):
            return None
        self.last_check = now
        self.pending = {"number": self.seed.number, "cutoff": current[0], "images": current[2],
                        "tips": self.motion[-1][1], "right": self.motion[-1][2]}
        return ({"number": self.seed.number, "fruit_id": self.seed.fruit, "head_box": self.seed.box},
                (source, earlier, current))

    def review(self, result, cutoff):
        pending, self.pending = self.pending, None
        if pending is None or self.seed is None or pending["cutoff"] != cutoff:
            return
        if result.get("review_number") != self.seed.number:
            return
        if result.get("visual_choice") == "B":
            self.clear()
            return
        row = result.get("answer", {})
        if (result.get("visual_choice") == "A"
                and result.get("target_check") == "intended" and result.get("head_target_visible") is True
                and row.get("right_holding") is True and row.get("fruit_id") == self.seed.fruit
                and row.get("event") == "working" and row.get("remaining") == "fruit" and row.get("next") == "pick"
                and same_box(self.seed.box, row.get("target"))):
            self.confirmed = dict(pending, box=list(row["target"]))

    def claim(self, now, images, measured, metadata, grip, target_visible, *, diagnostics=None):
        def reject(reason):
            if diagnostics is not None:
                diagnostics["reason"] = reason
            return None

        check = self.confirmed
        if self.seed is None or check is None or not self.stable(now):
            return reject("measured_pose_not_stable")
        if not 0 <= now - check["cutoff"] <= REVIEW_AGE_S:
            self.confirmed = None
            return reject("visual_review_expired")
        right = measured_right(measured, metadata)
        if right is None or not self.close_pose(grip.left_tips(measured), right, check["tips"], check["right"]):
            self.confirmed = None
            return reject("measured_pose_changed")
        if not target_visible(check["box"], images[0]):
            self.confirmed = None
            return reject("target_not_visible")
        # Both paths are already used by the station's fixed-right handoff. Three-view fruit
        # geometry can corroborate a stationary pose across exposure changes. The held Qwen
        # review must still confirm the assigned fruit before a pick can be queued.
        if same_withdrawal_views(check["images"], images, check["box"]):
            mode = "withdrawal_images"
        elif same_cluster_views(check["images"], images, check["box"]):
            mode = "fruit_in_three_views_and_stationary_right"
        else:
            self.confirmed = None
            return reject("three_views_changed")
        result = {"method": "single_miss_rechecked", "fruit": self.seed.fruit, "box": check["box"],
                  "first": self.seed.description(), "recheck_stamp": check["cutoff"],
                  "dispatch_observation_stamp": now, "fixed_right_only": True, "live_visual_check": mode}
        return result
