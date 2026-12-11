"""Regression for the 17:01 run: every broad review was rejected and uncued motion was discarded."""

import json

import numpy as np
import pytest
from PIL import Image

from deploy.tomato_agent import attempt_vision, vision
from deploy.tomato_agent.test_pick_attempts import Rig, BOX, answer


def old_reply(event, **changes):
    row = dict(
        event=event,
        remaining="fruit",
        left_clear=False,
        right_holding=True,
        candidate=1,
        target_check="intended",
        next="roll_plus",
        evidence="recorded reply form",
    )
    return json.dumps({**row, **changes})


def test_regular_watch_and_missing_id_never_authorize_a_corrective_action():
    for raw in (
        old_reply("watch"),
        old_reply("carrying"),
        old_reply("miss", target_check="failed_same_attached"),
    ):
        r = vision.regular_result(raw, {1: BOX})
        assert r["normalized"] and r["target_check"] == "unconfirmed"
        assert (
            r["answer"]["fruit_id"] is None
            and r["answer"]["target"] is None
            and r["answer"]["next"] == "watch"
        )
    assert vision.regular_result(old_reply("watch"), {1: BOX})["answer"]["event"] == "uncertain"
    assert vision.regular_result(old_reply("carrying"), {1: BOX})["answer"]["event"] == "carrying"
    assert "invalid" in vision.regular_result(old_reply("miss", candidate=8), {1: BOX})
    assert "invalid" in vision.regular_result("[]", {})


def test_missing_model_id_reuses_only_an_existing_matching_reference():
    ref = {"fruit_id": "F12", "head_box": BOX}
    assert vision.regular_result(old_reply("working"), {1: BOX}, ref)["answer"]["fruit_id"] == "F12"
    r = vision.regular_result(old_reply("working"), {1: [110, 110, 170, 170]}, ref)
    assert r["answer"]["fruit_id"] is None and r["target_check"] == "unconfirmed"


def test_motion_cue_rejects_static_views_and_an_ambiguous_neighbour():
    blank = np.zeros((400, 640, 3), np.uint8)
    before, pinch, after = (blank.copy() for _ in range(3))
    # Moving white tape touches the lower fruit only.
    for im in (before, pinch, after):
        im[170:183, 330:342, 0] = im[146:159, 340:352, 0] = 215
    pinch[179:193, 320:336] = 205
    boxes = {1: [531, 365, 550, 398], 2: [516, 425, 534, 458]}
    h = list(map(Image.fromarray, (before, pinch, after)))
    assert attempt_vision.propose(h, boxes) == 2
    assert attempt_vision.propose(h, boxes, boxes[1]) is None
    assert attempt_vision.propose([h[0]] * 3, boxes) is None
    assert attempt_vision.propose(h, {**boxes, 3: boxes[2]}) is None
    assert attempt_vision.locate_held({1: BOX, 2: BOX}, BOX) is None
    assert attempt_vision.locate_held({1: BOX}, BOX) == 1


@pytest.mark.parametrize("raw", ["B", "C", "", "A or C", "A. Probably failed", "unknown"])
def test_only_an_explicit_visually_verified_failure_is_counted(raw):
    r = attempt_vision.verdict(raw, 2, BOX, "F7", False)
    assert r["target_check"] == "unconfirmed" and r["answer"]["target"] is None
    for k, b, f in ((None, BOX, "F7"), (2, None, "F7"), (2, BOX, None)):
        assert attempt_vision.verdict("A", k, b, f, False)["target_check"] == "unconfirmed"
    assert not attempt_vision.verdict("A", 2, BOX, "F7", False)["answer"]["left_clear"]
    assert attempt_vision.verdict("D", 2, BOX, "F7", False)["answer"]["left_clear"]


@pytest.mark.parametrize("held_choice, expected", [("A", "pick"), ("B", "resume"), ("C", "resume")])
def test_unbound_real_attempt_path_and_wrist_near_retry_never_rotate(
    tmp_path, monkeypatch, held_choice, expected
):
    rig = Rig(tmp_path, monkeypatch)
    rig.focused, rig.held_choice = True, held_choice
    # Reproduce the ordinary non-localizing responses observed in this run.
    rig.regular_answer = answer("miss", target=None, fruit_id=None, next="watch")
    rig.review_answer = answer("miss", left_clear=False)
    try:
        for _ in range(32):
            rig.step(near=True, boundary=True)
        assert rig.s.pick_attempts.fruit is None and rig.c.incoming.empty()
        rig.reviewed_cycle(near=True, boundary=True)
        assert rig.s.pick_attempts.fruit == "F1" and rig.c.incoming.empty()
        rig.reviewed_cycle(near=True, boundary=True)
        cmd = rig.c.incoming.get_nowait()
        assert cmd["op"] == "inspect" and cmd["evidence"]["fixed_right_only"]
        rig.s.receipt(
            dict(op="inspect", id=cmd["id"], ticket=cmd["id"], status="settled", positions=[0.0] * 54)
        )
        rig.s.after = 100 + rig.tick * 0.1  # virtual camera clock at the settled receipt
        rig.until(lambda: not rig.c.incoming.empty(), near=True)
        command = rig.c.incoming.get_nowait()
        assert command["op"] == expected
        if expected == "pick":
            assert command["fruit"] == "F1" and command["target"] == BOX
        else:
            assert command["keep_truss"] is True and command.get("target") is None
    finally:
        rig.s.finish(False)


def test_same_fruit_and_fresh_window_still_required_for_nearby_fingers(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch)
    rig.focused = True
    rig.regular_answer = answer("uncertain", target=None, fruit_id=None, next="watch")
    rig.review_answer = answer("miss", left_clear=False)
    try:
        for _ in range(32):
            rig.step(near=True)
        rig.reviewed_cycle(near=True)
        rig.review_answer = answer("miss", fruit_id="F2", left_clear=False)
        rig.reviewed_cycle(near=True, boundary=True)
        assert rig.c.incoming.empty() and rig.s.phase == "native"
    finally:
        rig.s.finish(False)


def test_reviewed_withdrawal_survives_transient_occlusion_until_matching_live_boundary(
    tmp_path, monkeypatch
):
    rig = Rig(tmp_path, monkeypatch)
    rig.focused = True
    rig.regular_answer = answer("uncertain", target=None, fruit_id=None, next="watch")
    rig.review_answer = answer("miss", left_clear=False)
    try:
        for _ in range(32):
            rig.step(near=True)
        rig.reviewed_cycle(near=True)
        rig.hold_reviews = True
        rig.cycle(near=True)
        rig.until(lambda: rig.job is not None and "attempt_review" in rig.job[1], near=True)
        rig.hold_reviews = False
        assert rig.step(near=True, hidden=True, boundary=True) == {"number": 50}
        assert rig.s.intent == "recover" and rig.c.incoming.empty()
        rig.step(near=True, boundary=True)
        assert rig.c.incoming.get_nowait()["evidence"]["fixed_right_only"]
    finally:
        rig.s.finish(False)


def test_right_fixed_visual_check_requires_consistent_fruit_in_all_three_views():
    from deploy.tomato_agent.pick_attempts import same_cluster_views

    base = np.full((100, 100, 3), 20, np.uint8)
    base[42:58, 42:58] = (200, 38, 20)
    changed_glove = base.copy()
    changed_glove[22:42, 28:48] = 200
    assert same_cluster_views([base] * 3, [changed_glove] * 3, BOX)
    gone = np.full_like(base, 30)
    unrelated = gone.copy()
    unrelated[63:79, 63:79] = (205, 40, 15)
    for i in range(3):
        for mismatch in (gone, unrelated):
            fresh = [changed_glove] * 3
            fresh[i] = mismatch
            assert not same_cluster_views([base] * 3, fresh, BOX)


def test_changed_right_arm_cancels_nearby_corrective_handoff(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch)
    rig.focused = True
    rig.regular_answer = answer("uncertain", target=None, fruit_id=None, next="watch")
    rig.review_answer = answer("miss", left_clear=False)
    try:
        for _ in range(32):
            rig.step(near=True)
        rig.reviewed_cycle(near=True)
        rig.reviewed_cycle(near=True)
        pose = np.zeros(54)
        pose[:3], pose[7], pose[27] = (0.30, -0.4, 0.10), 0.052, 0.050
        assert rig.step(near=True, measured=pose, boundary=True) == {"number": 50}
        assert not rig.s.pick_attempts.proof and rig.c.incoming.empty()
    finally:
        rig.s.finish(False)
