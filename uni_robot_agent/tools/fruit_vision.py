"""RGB candidate features shared by harvest tools and passive displays."""

import numpy as np


def region(box, image):
    h, w = image.shape[:2]
    a, b, c, d = np.rint(np.array(box) * [w, h, w, h] / 1000).astype(int)
    if min(c - a, d - b) < 3:
        raise ValueError(
            "Expected an ordered xyxy region covering at least three pixels per axis"
        )
    return image[b:d, a:c]


def red_mask(rgb):
    import cv2

    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    return (((h < 12) | (h > 168)) & (s > 65) & (v > 45)).astype(np.uint8)


def candidates(rgb):
    import cv2

    mask = red_mask(rgb)
    h, w = mask.shape
    stats = cv2.connectedComponentsWithStats(mask, connectivity=8)[2]
    found = []
    for x, y, dx, dy, area in stats[1:]:
        if (
            min(dx, dy) < 6
            or max(dx, dy) > min(dx, dy) * 2
            or area < 50
            or area < 0.38 * dx * dy
            or area > h * w * 0.08
        ):
            continue
        box = (
            np.rint(np.array([x, y, x + dx, y + dy]) * 1000 / [w, h, w, h])
            .astype(int)
            .tolist()
        )
        found.append((int(area), box))
    return [box for _, box in sorted(found, reverse=True)[:32]]


def inside(box, roi):
    a, b, c, d = box
    x, y, u, v = roi
    return x <= (a + c) / 2 <= u and y <= (b + d) / 2 <= v
