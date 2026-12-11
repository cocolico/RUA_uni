"""Camera roles and visual checks shared by the two station entry points."""
import cv2
import numpy as np

VIEWS = (
    ("cam0", "head", "observation/image"),
    ("cam1", "left_wrist", "observation/left_wrist_image"),
    ("cam2", "right_wrist", "observation/right_wrist_image"),
)


def target_visible(box, image):
    if box is None:
        return False
    h, w = image.shape[:2]
    x, y, x2, y2 = np.rint(np.array(box) * [w, h, w, h] / 1000).astype(int)
    if min(x2 - x, y2 - y) < 3:
        return False
    roi = image[y:y2, x:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    red = (
        ((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 168))
        & (hsv[:, :, 1] > 65)
        & (hsv[:, :, 2] > 45)
    )
    return bool(
        red.mean() >= 0.10
        and red[
            len(roi) // 4 : 3 * len(roi) // 4 + 1, (x2 - x) // 4 : 3 * (x2 - x) // 4 + 1
        ].mean()
        >= 0.18
    )


def left_wrist_near_fruit(rgb):
    # A close red fruit occupies substantial central area in this station's left wrist view.
    # This veto can contradict a VLM clearance claim; absence alone never establishes clearance.
    h, w = rgb.shape[:2]
    patch = rgb[h // 4 : 4 * h // 5 : 2, w // 4 : 3 * w // 4 : 2]
    hue, sat, val = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV))
    red, green = patch[:, :, 0].astype(float), patch[:, :, 1].astype(float)
    foreground = (
        ((hue < 10) | (hue > 170)) & (sat > 110) & (val > 55) & (red > 1.7 * green)
    )
    return bool(foreground.mean() > 0.07)
