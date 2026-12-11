"""Exercise the native Session.observe → visual worker → RTC request path without devices."""

import json
import queue
from types import SimpleNamespace

import numpy as np
import pytest

from deploy.tomato_agent import grip, session


BOX = [400, 400, 600, 600]
PROFILE = (0, 0.2, 0.4, 0.6, 0.8, 1, 0.8, 0.6, 0.4, 0.2, 0)


def answer(event="working", **kwargs):
    return dict(
        dict(
            event=event,
            remaining="fruit",
            right_holding=True,
            left_clear=True,
            fruit_id="F1",
            target=list(BOX),
            next="pick",
            evidence="offline test",
        ),
        **kwargs,
    )


class MeasuredHand:
    def left_tips(self, state):
        separation = np.array([state[7] / 2, 0, 0])
        return np.stack([state[:3] - separation, state[:3] + separation])


class Rig:
    def __init__(self, directory, monkeypatch):
        vision = SimpleNamespace(results=queue.Queue(), work=queue.Queue(1), close=lambda: None)
        monkeypatch.setattr(session, "Vision", lambda *_: vision)
        monkeypatch.setattr(grip, "Grip", lambda _: MeasuredHand())
        self.s = session.Session("offline", directory, {})
        self.vision = vision
        self.c = SimpleNamespace(incoming=queue.Queue(), process=object(), request=None)
        self.tick = 0
        self.job = None
        self.reviewed = []
        self.hold_reviews = False
        self.regular_answer = answer()
        self.review_answer = answer("miss")
        self.relation = "failed_same_attached"
        self.review_number_offset = 0
        self.pending_result = None
        self.focused = False
        self.held_choice = "A"

    def step(
        self,
        *,
        width=0.052,
        offset=0.0,
        lateral=0.0,
        near=False,
        hidden=False,
        changed_right=False,
        boundary=False,
        skew=0.0,
        delta=1,
        measured=None,
    ):
        self.tick += delta
        stamp = 100 + self.tick * 0.1
        state = measured
        if state is None:
            state = np.zeros(54)
            state[:3], state[7] = [0.30 + offset, -0.4 + lateral, 0.10], width
        head = np.zeros((80, 80, 3), np.uint8)
        if not hidden:
            head[20:65, 20:65, 0] = 225
        left, right = np.zeros_like(head), np.zeros_like(head)
        if near:
            left[20:65, 20:65, 0] = 225
        if changed_right:
            right[20:65, 20:65] = 190
        obs = {"observation/state": state}
        samples = {name: {"stamp": stamp} for name in ("left_arm", "left_hand", "right_arm", "right_hand")}
        for (name, _, key), image in zip(session.VIEWS, (head, left, right), strict=True):
            obs[key] = image
            samples[name] = {"stamp": stamp + (skew if name == "cam2" else 0.0)}
        if self.job is None and not self.vision.work.empty():
            self.job = self.vision.work.get_nowait()
        if self.job:
            basis, context, frames = self.job
            audit = context.get("attempt_review")
            if not (audit and self.hold_reviews):
                row = self.review_answer if audit else self.regular_answer
                result = {
                    "answer": row,
                    "target_check": self.relation if audit else "intended",
                    "left_wrist_near_fruit": session.left_wrist_near_fruit(frames[-1][2][1]),
                    "head_target_visible": session.target_visible(row["target"], frames[-1][2][0]),
                }
                if audit:
                    assert len(frames) == 3 and all(len(f[2]) == 3 for f in frames)
                    times = [frame[0] for frame in frames]
                    assert times == [audit[k] for k in ("open_stamp", "closed_stamp", "reopened_stamp")]
                    assert times[0] < times[1] < times[2]
                    result["review_number"] = audit["number"] + self.review_number_offset
                    if self.focused:
                        result["focused_review"] = "attempt"
                    self.reviewed.append(audit["number"])
                if "held_target" in context:
                    from deploy.tomato_agent.attempt_vision import verdict
                    ref = context["held_target"]
                    result.update(verdict(self.held_choice, 1, ref["head_box"], ref["fruit_id"], True))
                    result["head_target_visible"] = session.target_visible(result["answer"]["target"], frames[-1][2][0])
                self.pending_result = (basis, frames[-1][0], result)
                self.vision.results.put(self.pending_result)
                self.job = None
        self.c.request = {"number": 50} if boundary else None
        self.s.observe(obs, {"target_stamp": stamp, "samples": samples}, self.c)
        return self.c.request

    def until(self, predicate, **kwargs):
        for _ in range(32):
            if predicate():
                return
            self.step(**kwargs)
        pytest.fail("Expected a visual job or a measured cycle")

    def cycle(self, offset=0.0, detour=0.0, **kwargs):
        for phase in PROFILE:
            self.step(
                width=0.052 - 0.026 * phase,
                offset=offset + 0.012 * phase,
                lateral=detour * np.sin(np.pi * phase),
                **kwargs,
            )

    def reviewed_cycle(self, offset=0.0, detour=0.0, **kwargs):
        count = len(self.reviewed)
        self.cycle(offset, detour, **kwargs)
        self.until(lambda: len(self.reviewed) > count, offset=offset, **kwargs)

    def events(self):
        return [
            json.loads(line) for line in (self.s.output / "agent-events.jsonl").read_text().splitlines()
        ]


@pytest.fixture
def rig(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch)
    try:
        rig.until(lambda: rig.s.pick_attempts.fruit == "F1")
        yield rig
    finally:
        rig.s.finish(False)


def test_two_independent_reviews_and_matching_paths_at_native_boundary(rig):
    rig.reviewed_cycle(boundary=True)
    assert rig.reviewed == [1] and rig.c.incoming.empty() and not rig.s.attempts
    rig.reviewed_cycle(boundary=True)
    request = rig.c.incoming.get_nowait()
    assert request["op"] == "inspect" and request["number"] == 50 and rig.c.request is None
    proof = request["evidence"]
    assert proof["fruit"] == "F1"
    assert proof["first"]["number"] == 1 and proof["second"]["number"] == 2
    assert proof["first"]["reopened_stamp"] <= proof["second"]["open_stamp"]
    assert proof["path_rms_m"] < 0.001 and proof["region_diagonal_m"] < 0.02
    assert rig.s.attempts == {"F1": 1} and rig.s.phase == "waiting"
    assert all(row["visually_confirmed"] for row in rig.events() if row["kind"] == "attempt_review")
    rig.step(boundary=True)
    assert rig.c.incoming.empty()


@pytest.mark.parametrize(
    "case",
    [
        "stationary",
        "visual_only",
        "wrong_fruit",
        "new_box",
        "uncertain",
        "stalled",
        "no_clearance",
        "holding",
        "watch",
        "wrong_number",
    ],
)
def test_one_channel_or_contradictory_observation_never_takes_control(rig, case):
    if case in ("stationary", "visual_only"):
        rig.regular_answer = answer("miss" if case == "visual_only" else "stalled")
        for _ in range(60):
            assert rig.step(boundary=True) == {"number": 50}
        assert not rig.reviewed
    else:
        rig.reviewed_cycle(boundary=True)
        if case == "uncertain":
            rig.relation = "unconfirmed"
        elif case == "wrong_number":
            rig.review_number_offset = -1
        else:
            overrides = {
                "wrong_fruit": {"fruit_id": "F2"},
                "new_box": {"target": [650, 650, 750, 750]},
                "stalled": {"event": "stalled"},
                "no_clearance": {"left_clear": False},
                "holding": {"event": "carrying", "left_clear": False},
                "watch": {"next": "watch"},
            }
            rig.review_answer = answer(**{"event": "miss", **overrides[case]})
        rig.reviewed_cycle(boundary=True)
    assert rig.s.phase == "native" and rig.c.incoming.empty() and not rig.s.attempts


@pytest.mark.parametrize(
    "case",
    [
        "shift_3cm",
        "different_path",
        "travel_to_basket",
        "capture_gap",
        "time_skew",
        "new_generation",
        "duplicate_reply",
        "old_reply",
    ],
)
def test_distinct_visually_confirmed_misses_still_require_continuous_local_motion(rig, case):
    rig.reviewed_cycle()
    if case == "shift_3cm":
        rig.reviewed_cycle(offset=0.035, boundary=True)
    elif case == "different_path":
        rig.reviewed_cycle(detour=0.050, boundary=True)
    elif case == "travel_to_basket":
        for delta in (0.025, 0.055, 0.10, 0.22, 0.1, 0.04, 0):
            rig.step(offset=delta, boundary=True)
        rig.reviewed_cycle(boundary=True)
    elif case in ("capture_gap", "time_skew", "new_generation"):
        if case == "capture_gap":
            rig.tick += 10
        elif case == "time_skew":
            rig.step(skew=0.12)
        else:
            rig.s.pick_attempts.bind("F2", [650, 650, 750, 750])
        rig.step()
        rig.until(lambda: rig.s.pick_attempts.fruit == "F1")
        rig.reviewed_cycle(boundary=True)
    elif case == "duplicate_reply":
        rig.vision.results.put(rig.pending_result)
        rig.step(boundary=True)
    else:
        rig.hold_reviews = True
        rig.cycle()
        rig.until(lambda: rig.job is not None and "attempt_review" in rig.job[1])
        for _ in range(190):
            rig.step(boundary=True)
        rig.hold_reviews = False
        rig.step(boundary=True)
    assert rig.c.incoming.empty() and rig.s.phase == "native" and not rig.s.attempts


@pytest.mark.parametrize(
    "override",
    [{"near": True}, {"hidden": True}, {"changed_right": True}, {"offset": 0.15}, {"width": 0.032}],
)
def test_live_views_and_measured_fingers_are_checked_again_at_dispatch(rig, override):
    rig.reviewed_cycle()
    rig.reviewed_cycle()
    assert rig.s.intent == "recover"
    assert rig.step(boundary=True, **override) == {"number": 50}
    assert rig.c.incoming.empty() and rig.s.phase == "native"


@pytest.mark.parametrize("changed", [False, True])
def test_inference_lag_with_further_motion(rig, changed):
    rig.reviewed_cycle()
    rig.hold_reviews = True
    rig.cycle()
    rig.until(lambda: rig.job is not None and "attempt_review" in rig.job[1])
    for _ in range(2):
        rig.cycle(detour=0.050 if changed else 0.0)
    rig.hold_reviews = False
    resumed = rig.step(boundary=True)
    if changed:
        assert resumed == {"number": 50} and rig.c.incoming.empty()
    else:
        proof = rig.c.incoming.get_nowait()["evidence"]
        assert proof["first"]["number"] == 1 and proof["second"]["number"] == 2
        assert proof["additional_matching_motion_cycles"] == 2


def test_old_carrying_observation_cannot_block_two_new_verified_empty_withdrawals(rig):
    rig.s.decision(answer("carrying", left_clear=False), 103.0, True)
    assert rig.s.carry
    rig.until(lambda: rig.s.pick_attempts.fruit == "F1")
    rig.reviewed_cycle()
    assert rig.s.carry and rig.c.incoming.empty()
    rig.reviewed_cycle(boundary=True)
    assert rig.c.incoming.get_nowait()["evidence"]["previous_carry_outcome_unobserved"]
    assert not rig.s.carry and rig.s.delivered == rig.s.dropped == 0


def test_a_finish_recheck_cannot_issue_a_corrective_motion(rig):
    rig.s.phase, rig.s.reason = "held", "finish"
    rig.s.decision(answer("miss"), 105.0, True)
    msg = rig.c.incoming.get_nowait()
    assert msg["op"] == "resume" and msg["keep_truss"] and not rig.s.finished


def test_two_slow_reviews_can_match_independent_attempts_while_policy_continues(rig):
    for completed in range(2):
        rig.hold_reviews = True
        rig.cycle()
        rig.until(lambda: rig.job is not None and "attempt_review" in rig.job[1])
        for _ in range(11):  # 12.1 seconds of continued motion during each model review
            rig.cycle(boundary=True)
        assert rig.c.incoming.empty()
        rig.hold_reviews = False
        rig.step(boundary=True)
        if completed == 0:
            assert rig.c.incoming.empty()
    proof = rig.c.incoming.get_nowait()["evidence"]
    assert proof["second"]["number"] - proof["first"]["number"] > 1
    assert proof["additional_matching_motion_cycles"] >= 11


def test_new_pose_at_boundary_between_trajectory_samples_vetoes_request(rig):
    rig.reviewed_cycle()
    rig.reviewed_cycle()
    assert rig.s.intent == "recover"
    assert rig.step(boundary=True, offset=0.12, delta=0.25) == {"number": 50}
    assert not rig.s.pick_attempts.proof and rig.c.incoming.empty()


@pytest.mark.parametrize(
    "changed",
    [{"fruit_id": "F2"}, {"target": [610, 610, 740, 740]}, {"event": "carrying", "left_clear": True}],
)
def test_fresh_settled_scene_can_cancel_the_correction(rig, changed):
    rig.reviewed_cycle()
    rig.reviewed_cycle(boundary=True)
    command = rig.c.incoming.get_nowait()
    rig.s.receipt(
        dict(op="inspect", id=command["id"], ticket=command["id"], status="settled", positions=[0.0] * 54)
    )
    rig.s.decision(answer(**changed), rig.s.after + 1.0, True)
    command = rig.c.incoming.get_nowait()
    assert command["op"] == "resume" and command["keep_truss"]


def test_reference_outline_preserves_fruit_and_original_proposal_image():
    from PIL import Image
    from deploy.tomato_agent.vision import mark_reference

    raw = np.zeros((80, 100, 3), np.uint8)
    raw[32:48, 40:60, 0] = 220
    head = Image.fromarray(raw)
    marked = np.array(mark_reference(head, BOX))
    np.testing.assert_array_equal(np.array(head), raw)
    np.testing.assert_array_equal(marked[32:48, 40:60], raw[32:48, 40:60])
    assert tuple(marked[28, 36]) == (20, 220, 240)
