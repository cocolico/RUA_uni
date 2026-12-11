"""Read-only evidence for a recovery handoff. Coordinates are metres in the left FR3 base."""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np


# Initial station thresholds. Each accepted attempt includes a closure and reopening.
MIN_CLOSURE_M = 0.010
MIN_REOPEN_M = 0.008
REGION_DIAGONAL_M = 0.080
CONTACT_DISTANCE_M = 0.020
PATH_RMS_M = 0.015
HISTORY_SECONDS = 45.0
MAX_SAMPLE_GAP_S = 0.55
MAX_CYCLE_S = 8.0
REVIEW_AGE_S = 18.0


@dataclass(eq=False)
class Attempt:
    number: int
    generation: int
    fruit: str | None
    box: tuple | None
    start: float
    closed: float
    end: float
    path: np.ndarray
    frames: tuple
    fixed_right_only: bool = False

    def description(self):
        return {
            "number": self.number,
            "fruit_id": self.fruit,
            "head_box": self.box,
            "open_stamp": self.start,
            "closed_stamp": self.closed,
            "reopened_stamp": self.end,
        }


def same_box(reference, box):
    if reference is None or box is None:
        return False
    a, b, c, d = reference
    x, y, z, w = box
    intersection = max(0, min(c, z) - max(a, x)) * max(0, min(d, w) - max(b, y))
    union = (c - a) * (d - b) + (z - x) * (w - y) - intersection
    return intersection > 0 and intersection >= 0.5 * union


def same_withdrawal_views(earlier, current, box):
    """Veto changes around the fruit or either hand since the verified withdrawal."""
    for i, (a, b) in enumerate(zip(earlier, current, strict=True)):
        h, w = a.shape[:2]
        if a.shape != b.shape:
            return False
        if i == 0:
            x, y, z, t = np.rint(np.array(box) * [w, h, w, h] / 1000).astype(int)
            if z <= x or t <= y:
                return False
            a, b = a[y:t, x:z], b[y:t, x:z]
        else:
            a, b = a[h // 4 : 7 * h // 8, w // 4 : 3 * w // 4], b[h // 4 : 7 * h // 8, w // 4 : 3 * w // 4]
        a, b = (cv2.resize(img, (24, 24), interpolation=cv2.INTER_AREA) for img in (a, b))
        diff = cv2.absdiff(a, b).max(axis=2)
        if diff.mean() > 12 or np.quantile(diff, 0.95) > 32:
            return False
    return True


def same_cluster_views(earlier, current, box):
    """Compare the fruit footprint in three views when the taped fingers are still nearby."""
    kernel = np.ones((5, 5), np.uint8)
    for i, (first, last) in enumerate(zip(earlier, current, strict=True)):
        if first.shape != last.shape:
            return False
        h, w = first.shape[:2]
        if i == 0:
            x, y, z, t = np.rint(np.array(box) * [w, h, w, h] / 1000).astype(int)
            dx, dy = z - x, t - y
            x, z, y, t = max(0, x - dx), min(w, z + dx), max(0, y - dy), min(h, t + dy)
        else:
            x, z, y, t = w // 8, 7 * w // 8, h // 8, 7 * h // 8
        if z <= x or t <= y:
            return False
        masks = []
        for image in (first, last):
            small = cv2.resize(image[y:t, x:z], (64, 48), interpolation=cv2.INTER_AREA)
            hue, sat, val = cv2.split(cv2.cvtColor(small, cv2.COLOR_RGB2HSV))
            masks.append(np.uint8(((hue <= 14) | (hue > 167)) & (sat > 70) & (val > 45)))
        a, b = masks
        na, nb = int(a.sum()), int(b.sum())
        if min(na, nb) < 16 or max(na, nb) > 0.8 * a.size or min(na, nb) < 0.75 * max(na, nb):
            return False
        coverage = min((a * cv2.dilate(b, kernel)).sum() / na, (b * cv2.dilate(a, kernel)).sum() / nb)
        shift = np.array(np.where(a)).mean(axis=1) - np.array(np.where(b)).mean(axis=1)
        if coverage < 0.85 or np.linalg.norm(shift / [48, 64]) > 0.08:
            return False
    return True


def measured_right(measured, metadata):
    if metadata is None:
        return None
    for source in ("right_arm", "right_hand"):
        stamp = metadata.get("samples", {}).get(source, {}).get("stamp")
        if stamp is None or not np.isfinite(stamp) or abs(stamp - metadata["target_stamp"]) > 0.080:
            return None
    right = np.asarray(measured[27:])
    return right.copy() if right.shape == (27,) and np.isfinite(right).all() else None


class PickAttempts:
    def __init__(self):
        self.number = self.generation = 0
        self.reset()

    def reset(self):
        self.generation += 1
        self.fruit = self.box = self.last_miss = self.proof = None
        self.reviewed = 0
        self.queue = deque(maxlen=2)
        self.paths = deque(maxlen=128)
        self.locations = deque()
        self.samples = []
        self.open_frame = self.closed_frame = None
        self.last_sources = None

    def matches(self, fruit, box):
        return bool(fruit and fruit == self.fruit and same_box(self.box, box))

    def bind(self, fruit, box):
        if not self.matches(fruit, box):
            self.reset()
            self.fruit, self.box = fruit, tuple(box)

    def identify(self, attempt, fruit, box):
        """Attach a visually verified identity to a previously unlabelled physical attempt."""
        if attempt.generation != self.generation:
            return False
        if self.fruit is None:
            self.fruit, self.box = fruit, tuple(box)
        if not self.matches(fruit, box):
            return False
        attempt.fruit, attempt.box = self.fruit, self.box
        return True

    def observe(self, obs, meta, grip, views):
        sources = meta.get("samples", {})
        names = ("left_arm", "left_hand", *(name for name, _, _ in views))
        stamps = [sources.get(name, {}).get("stamp") for name in names]
        pose = obs.get("observation/state")
        if (
            any(s is None or not np.isfinite(s) for s in stamps)
            or max(stamps) - min(stamps) > 0.080
            or np.shape(pose) != (54,)
            or not np.isfinite(pose[:27]).all()
        ):
            self.reset()
            return
        stamp = min(stamps[:2])
        if self.last_sources is not None:
            gaps = [s - old for s, old in zip(stamps, self.last_sources, strict=True)]
            if min(gaps) < -0.080 or max(gaps) > MAX_SAMPLE_GAP_S:
                self.reset()
                return
            if min(gaps) <= 0 or stamp - min(self.last_sources[:2]) < 0.060:
                return
        self.last_sources = stamps
        frame = (
            meta["target_stamp"],
            measured_right(pose, meta),
            [obs[k] for _, _, k in views],
            stamps[2:],
        )
        self._sample(stamp, grip.left_tips(pose), frame)

    def _begin(self, stamp, tips, frame, width):
        self.samples = [(stamp, tips)]
        self.open_frame = self.closed_frame = frame
        self.open_width = self.min_width = width
        self.bottom = 0

    def _sample(self, stamp, tips, frame):
        self.locations.append((stamp, tips.mean(axis=0)))
        while self.locations[0][0] < stamp - HISTORY_SECONDS:
            self.locations.popleft()
        width = float(np.linalg.norm(tips[0] - tips[1]))
        if not self.samples or stamp - self.samples[0][0] > MAX_CYCLE_S:
            self._begin(stamp, tips, frame, width)
            return
        if self.open_width - self.min_width < MIN_CLOSURE_M and width >= self.open_width - 0.001:
            # Refresh the open frame during a plateau without following a slow closure downwards.
            peak = max(width, self.open_width)
            self._begin(stamp, tips, frame, width)
            self.open_width = peak
            return
        self.samples.append((stamp, tips))
        if width < self.min_width:
            self.min_width, self.bottom, self.closed_frame = width, len(self.samples) - 1, frame
        closure = self.open_width - self.min_width
        if closure < MIN_CLOSURE_M or width - self.min_width < max(MIN_REOPEN_M, 0.70 * closure):
            return
        self.number += 1
        start = self.samples[0][0]
        if (
            stamp - start >= 0.35
            and self.bottom >= 2
            and len(self.samples) - self.bottom >= 3
            and self._span(start) <= REGION_DIAGONAL_M
        ):
            # Resample closure and reopening separately, retaining absolute XYZ of both fingertips.
            times = [s for s, _ in self.samples]
            closed = times[self.bottom]
            grid = np.r_[np.linspace(start, closed, 6), np.linspace(closed, stamp, 6)[1:]]
            points = np.stack([p for _, p in self.samples]).reshape(-1, 6)
            path = np.stack([np.interp(grid, times, axis) for axis in points.T], axis=1).reshape(11, 2, 3)
            self.paths.append((self.number, path))
            self.queue.append(
                Attempt(
                    self.number,
                    self.generation,
                    self.fruit,
                    self.box,
                    start,
                    closed,
                    stamp,
                    path,
                    (self.open_frame, self.closed_frame, frame),
                )
            )
        self._begin(stamp, tips, frame, width)

    def _span(self, start, current=None):
        if not self.locations or self.locations[0][0] > start:
            return float("inf")
        centers = [xyz for stamp, xyz in self.locations if stamp >= start]
        if current is not None:
            centers.append(current)
        return float(np.linalg.norm(np.ptp(centers, axis=0)))

    def next_review(self, stamp, last_cutoff):
        while self.queue:
            attempt = self.queue.popleft()
            cutoff = attempt.frames[-1][0]
            if cutoff > last_cutoff and 0 <= stamp - cutoff < REVIEW_AGE_S:
                attempt.fruit, attempt.box = self.fruit, self.box
                return attempt
        return None

    def awaiting_repeat(self, stamp):
        # Give the next local attempt priority over a generic overview. A trip
        # to the basket or expiry immediately restores normal visual monitoring.
        return (
            self.last_miss is not None
            and 0 <= stamp - self.last_miss.end <= MAX_CYCLE_S
            and self._span(self.last_miss.start) <= REGION_DIAGONAL_M
        )

    def _path_errors(self, reference, through):
        paths = [path for n, path in self.paths if reference.number < n <= through]
        if not paths or len(paths) != through - reference.number:
            return float("inf"), float("inf")
        distances = np.linalg.norm(np.stack(paths) - reference.path, axis=-1)
        return float(distances[:, 5].max()), float(np.sqrt(np.mean(distances**2, axis=(1, 2))).max())

    def confirm(self, attempt, failed):
        if attempt.generation != self.generation or attempt.number <= self.reviewed:
            return
        self.reviewed = attempt.number
        previous = self.last_miss
        self.last_miss = attempt if failed else None
        self.proof = None
        if (
            not failed
            or previous is None
            or attempt.start < previous.end
            or not attempt.fruit
            or previous.fruit != attempt.fruit
            or not self.matches(attempt.fruit, attempt.box)
        ):
            return
        contact, rms = self._path_errors(previous, attempt.number)
        span = self._span(previous.start)
        if contact <= CONTACT_DISTANCE_M and rms <= PATH_RMS_M and span <= REGION_DIAGONAL_M:
            self.proof = {
                "fruit": self.fruit,
                "box": self.box,
                "first": previous.description(),
                "second": attempt.description(),
                "contact_distance_m": contact,
                "path_rms_m": rms,
                "region_diagonal_m": span,
                "fixed_right_only": previous.fixed_right_only or attempt.fixed_right_only,
            }
        # Keep rejected comparisons inspectable alongside the two visual verdicts.
        # A missing or expired trajectory has no measured distance.
        return {
            "first_number": previous.number,
            "second_number": attempt.number,
            "contact_distance_m": contact if np.isfinite(contact) else None,
            "path_rms_m": rms if np.isfinite(rms) else None,
            "region_diagonal_m": span if np.isfinite(span) else None,
            "matched": self.proof is not None,
        }

    def permits(self, now, live_views, measured, grip, metadata=None):
        if not self.proof or not self.locations or not self.samples:
            return False
        previous = self.last_miss
        # Compare all motion since the last visually verified withdrawal, including
        # grasps completed while Qwen was still reading the preceding camera frames.
        latest = self.samples[-1][0]
        # The RTC request may fall between two trajectory samples. Read the exact
        # measured pose paired with its camera images before handing it to the agent.
        tips = grip.left_tips(measured)
        region = self._span(self.proof["first"]["open_stamp"], tips.mean(axis=0))
        withdrawal = previous.path[-1]
        if (
            abs(now - latest) > 0.20
            or not 0 <= now - previous.frames[-1][0] <= REVIEW_AGE_S
            or region > REGION_DIAGONAL_M
        ):
            self.proof = None
            return False
        width = np.linalg.norm(tips[0] - tips[1])
        if (
            np.linalg.norm(tips - withdrawal, axis=1).max() > CONTACT_DISTANCE_M
            or width < np.linalg.norm(withdrawal[0] - withdrawal[1]) - 0.004
        ):
            return False
        if self.number > previous.number:
            contact, rms = self._path_errors(previous, self.number)
            if contact > CONTACT_DISTANCE_M or rms > PATH_RMS_M:
                self.proof = None
                return False
        reference_views = previous.frames[-1][2]
        fixed = self.proof["fixed_right_only"]
        if fixed:
            anchor = previous.frames[-1][1]
            right = measured_right(measured, metadata)
            if right is None or anchor is None:
                return False
            delta = np.abs(right - anchor)
            if float(delta[:7].max()) > 0.025 or float(delta[7:].max()) > 0.060:
                self.reset()
                return False
        if same_withdrawal_views(reference_views, live_views, self.box):
            mode = "withdrawal_images"
        elif fixed and same_cluster_views(reference_views, live_views, self.box):
            mode = "fruit_in_three_views_and_stationary_right"
        else:
            if not fixed:
                self.reset()
            return False
        self.proof["live_visual_check"] = mode
        self.proof["additional_matching_motion_cycles"] = self.number - previous.number
        self.proof["dispatch_observation_stamp"] = now
        self.proof["region_diagonal_m"] = region
        return True
