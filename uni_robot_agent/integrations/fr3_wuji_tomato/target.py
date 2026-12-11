"""Validate structured target conditioning separately from free-form planner text."""

import re


def validate_target(target):
    if not isinstance(target, dict) or set(target) != {
        "fruit_id",
        "head_box",
        "attempt_number",
        "observation_ref",
    }:
        raise ValueError("Target requires fruit_id, head_box and attempt_number")
    box = target["head_box"]
    if (
        not isinstance(box, list)
        or len(box) != 4
        or not all(type(v) is int for v in box)
        or not (0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000)
        or not isinstance(target["fruit_id"], str)
        or not re.fullmatch(r"F[1-9][0-9]{0,2}", str(target["fruit_id"]))
        or not isinstance(target["observation_ref"], str)
        or not target["observation_ref"]
        or type(target["attempt_number"]) is not int
        or target["attempt_number"] < 1
    ):
        raise ValueError("Invalid recovery target")


def check_attempt(metadata, target):
    validate_target(target)
    if metadata.get("attempt_number") != target["attempt_number"]:
        raise ValueError("Measured attempt expired or no matching close/reopen")
