"""Explicit, optional target conditioning for the local tomato policy."""

import numpy as np


def target_instruction(box):
    coords = np.asarray(box)
    if coords.shape != (4,) or coords.dtype.kind not in "iu":
        raise ValueError("Invalid head-camera tomato box")
    x1, y1, x2, y2 = map(int, coords)
    if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
        raise ValueError("Invalid head-camera tomato box")
    # The 54 discrete joint positions share the tokenizer's 256-token budget.
    x, y = (x1 + x2) / 20, (y1 + y2) / 20
    return f"Left hand: pick tomato at ({x:.0f}%,{y:.0f}%) in head image, place in left basket."


class TomatoPrompt:
    def __init__(self, default):
        self.default = default

    def __call__(self, data):
        data = dict(data)
        box = data.pop("tomato_target_box", None)
        data["prompt"] = np.asarray(self.default if box is None else target_instruction(box))
        return data
