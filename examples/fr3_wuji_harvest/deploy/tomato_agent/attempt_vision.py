"""Locate the fruit beside the moving taped fingertips, then ask about that fruit only."""

import re

import cv2
import numpy as np
from PIL import Image, ImageDraw

if __package__:
    from .pick_attempts import same_box
else:
    from pick_attempts import same_box


ATTEMPT_QUESTION = """These are synchronized views of a dual-arm tomato picker before closing the LEFT fingers, at closest pinch, and after reopening. The RIGHT hand holds the cluster. In the enlarged head-camera sequence the cyan rectangle identifies ONE fruit. Follow that particular fruit and the moving left fingers using BOTH wrist views.
Choose A only if the left fingers tried the marked fruit, then reopened without taking it away, and the very same fruit remains attached to the cluster held by the right hand. The open fingers can still be near the fruit. Choose D for that same failed outcome ONLY if both wrist views also show the left fingers fully withdrawn with space to rotate the truss. Use A when the failure is visible but rotation clearance is unclear.
Choose B if the left hand took a detached fruit away or dropped it. Choose C for a different fruit, no attempt, obscured outcome, or any doubt about the failure. Reply with the single letter A, B, C or D."""

HELD_QUESTION = """The enlarged head views mark one specific tomato in cyan. Use both wrist views as well. Report the current visible state of that tomato. A = this tomato is still attached on the cluster supported by the RIGHT hand and the LEFT hand has not carried a detached tomato away. The left fingers may be close to or touching the cluster. B = detached or carried away. C = unclear, different fruit or cluster not held. Report only A, B or C. Judge the visible fruit, not clearance for rotation or the next motion."""


RETRY_QUESTION = """First are the three views when the left fingers reopened after an earlier unsuccessful attempt. The next two sets are independent, recent synchronized head, left wrist and right wrist views. Enlarged head views mark the reference tomato in cyan. Compare the arrangement of the stem and neighbouring tomatoes and cross-check both wrist views.
A = the very same marked fruit is still attached to the truss supported by the RIGHT hand, and the LEFT hand is visibly empty and is neither transporting nor releasing a fruit in both recent sets. Proximity of empty fingertips is allowed. B = fruit detached, being carried or dropped, a release into the basket, or a different target. C = occlusion, ambiguous identity or state, or insufficient views. Choose A only when the evidence in the new views establishes both attachment and an empty left hand. Answer A, B, or C."""


def propose(heads, boxes, reference=None):
    """A station-specific visual cue. A proposal alone supplies no failure verdict."""
    if len(heads) != 3 or not boxes:
        return None
    before, pinch, after = (np.asarray(im) for im in heads)
    if before.shape != pinch.shape or pinch.shape != after.shape:
        return None
    h, w = pinch.shape[:2]
    scale = w / 640
    hsv = cv2.cvtColor(pinch, cv2.COLOR_RGB2HSV)
    change = np.minimum(cv2.absdiff(pinch, before).max(axis=2), cv2.absdiff(pinch, after).max(axis=2))
    tape = cv2.medianBlur(np.uint8((hsv[:, :, 1] < 95) & (hsv[:, :, 2] > 133) & (change > 26)), 3)
    distance = cv2.distanceTransform(1 - tape, cv2.DIST_L2, 5)
    scores = []
    for key, box in boxes.items():
        x, y, z, t = np.rint(np.array(box) * [w, h, w, h] / 1000).astype(int)
        cx, cy = min(w - 1, (x + z) // 2), min(h - 1, (y + t) // 2)
        radius = (z - x + t - y) / 4
        reach = radius + 13 * scale
        if distance[cy, cx] > radius + 7 * scale:
            continue
        x0, x1 = max(0, int(cx - reach)), min(w, int(cx + reach) + 1)
        y0, y1 = max(0, int(cy - reach)), min(h, int(cy + reach) + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        ring = (d2 < reach**2) & (d2 > (radius * 0.8) ** 2)
        density = float(tape[y0:y1, x0:x1][ring].mean()) if ring.any() else 0.0
        scores.append((density, key))
    scores.sort(reverse=True)
    if not scores or scores[0][0] < 0.07 or (len(scores) > 1 and scores[1][0] >= 0.68 * scores[0][0]):
        return None
    key = scores[0][1]
    return key if reference is None or same_box(reference, boxes[key]) else None


def locate_held(boxes, reference):
    matches = [key for key, box in boxes.items() if same_box(box, reference)]
    return matches[0] if len(matches) == 1 else None


def closeups(heads, box):
    """Same enlarged head-camera crop and reference for every frame. Keep the original three views."""
    w, h = heads[-1].size
    x, y, z, t = np.rint(np.array(box) * [w, h, w, h] / 1000).astype(int)
    cx, cy = (x + z) // 2, (y + t) // 2
    radius = max(34, 3 * max(z - x, t - y))
    cropped = []
    for head in heads:
        tile = head.crop((cx - radius, cy - radius, cx + radius, cy + radius)).resize((224, 224))
        rect = tuple(
            (v - c + radius) * 112 / radius for v, c in zip((x - 2, y - 2, z + 2, t + 2), (cx, cy, cx, cy))
        )
        ImageDraw.Draw(tile).rectangle(rect, outline=(0, 245, 255), width=2)
        cropped.append(tile)
    strip = Image.new("RGB", (224 * len(cropped), 224))
    for i, tile in enumerate(cropped):
        strip.paste(tile, (224 * i, 0))
    return strip


def verdict(raw, key, box, fruit, held):
    choice = raw.strip().upper()
    accepted = (
        choice in (("A",) if held else ("A", "D"))
        and key is not None
        and box is not None
        and isinstance(fruit, str)
        and re.fullmatch(r"F[1-9][0-9]{0,2}", fruit) is not None
    )
    relation = ("intended" if held else "failed_same_attached") if accepted else "unconfirmed"
    return {
        "answer": {
            "event": ("working" if held else "miss") if accepted else "uncertain",
            "remaining": "fruit" if accepted else "unknown",
            "left_clear": accepted and choice == "D",
            "right_holding": accepted,
            "fruit_id": fruit if accepted else None,
            "target": list(box) if accepted else None,
            "next": "pick" if accepted else "watch",
            "evidence": "marked attached fruit verified"
            if accepted
            else "marked fruit or outcome unconfirmed",
        },
        "target_check": relation,
        "candidate": key,
        "visual_choice": choice,
        "focused_review": "held" if held else "attempt",
    }
