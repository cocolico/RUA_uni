"""Regression tests for a watch decision made while a tomato was being delivered."""

import queue
from types import SimpleNamespace

import numpy as np
import pytest

from deploy.fr3_wuji_fast.control import run_control
from deploy.fr3_wuji_fast.test_fast import Clock, Devices, LIMITS, chunk, initial
from deploy.tomato_agent import grip, session


@pytest.fixture
def planner(tmp_path, monkeypatch):
    monkeypatch.setattr(
        session,
        "Vision",
        lambda *_: SimpleNamespace(results=queue.Queue(), work=queue.Queue(1), close=lambda: None),
    )
    monkeypatch.setattr(grip, "Grip", lambda _: object())
    s = session.Session("offline", tmp_path, LIMITS)
    s.pipe = queue.Queue()
    try:
        yield s
    finally:
        s.finish(False)


def visual(**changes):
    return dict(
        {
            "event": "stalled",
            "remaining": "fruit",
            "right_holding": True,
            "left_clear": True,
            "fruit_id": None,
            "target": None,
            "next": "watch",
            "evidence": "recorded type of held observation",
        },
        **changes,
    )


def plan(**changes):
    return visual(**dict({"fruit_id": "F1", "target": [400, 400, 600, 600], "next": "pick"}, **changes))


def settle(s):
    s.reason = "recover"
    s.send("inspect", number=50)
    msg = s.pipe.get_nowait()
    s.receipt(dict(op="inspect", id=msg["id"], ticket=msg["id"], status="settled", positions=[0.0] * 54))


def feed(s, row, cutoff, *, basis=None, now=None, head=None):
    now = cutoff + 2 if now is None else now
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    if head is not None:
        img[40:60, 40:60, 0] = head
    result = {
        "left_wrist_near_fruit": False,
        "head_target_visible": row is not None and row["target"] is not None,
    }
    if row is not None:
        result["answer"] = row
    else:
        result["invalid"] = "invalid visual event"
    s.vision.results.put((s.basis if basis is None else basis, cutoff, result))
    s.last_sample = now
    consumer = SimpleNamespace(incoming=s.pipe, request={"number": 50}, process=object())
    s.observe(
        {"observation/image": img, "observation/left_wrist_image": np.zeros_like(img)},
        {"target_stamp": now},
        consumer,
    )
    return consumer.request


def test_native_visual_suggestions_alone_leave_policy_in_control(planner):
    s = planner
    for row, visible, near in [
        (visual(), False, False),
        (plan(next="watch"), True, False),
        (plan(), False, False),
        (plan(event="carrying"), True, False),
        (plan(), True, True),
    ]:
        s.decision(row, 50.0, visible, wrist_near=near)
        assert s.intent is None
    for stamp in (51.0, 55.0, 105.0):
        assert feed(s, plan(event="miss"), stamp, head=255) == {"number": 50}
        assert s.intent is None and s.pipe.empty()


def test_two_distinct_fresh_held_reviews_preserve_truss(planner):
    s = planner
    settle(s)
    basis_time = s.after
    watch = visual()
    feed(s, watch, basis_time - 1)  # Before settling
    feed(s, watch, basis_time + 1, basis="old-ticket")
    feed(s, watch, basis_time + 2)
    feed(s, watch, basis_time + 2)
    feed(s, visual(remaining="unknown"), basis_time + 3)
    feed(s, watch, basis_time + 4)
    feed(s, None, basis_time + 5)  # Interrupted by an invalid model output
    feed(s, watch, basis_time + 6)
    feed(s, watch, basis_time + 7, now=basis_time + 30)  # Expired result
    feed(s, watch, basis_time + 31)
    assert s.pipe.empty()
    feed(s, plan(next="watch"), basis_time + 37, head=255)
    msg = s.pipe.get_nowait()
    assert msg["op"] == "resume" and msg["keep_truss"] is True and msg["basis"] == s.basis
    assert msg.get("target") is None and not s.finished and s.delivered == 0
    ack = dict(op="resume", id=msg["id"], ticket=s.ticket, status="submitted")
    with pytest.raises(RuntimeError, match="did not confirm"):
        s.receipt(ack)
    s.fruit = s.failed_fruit = "F1"
    s.target = [100, 100, 200, 200]
    s.receipt({**ack, "keep_truss": True})
    assert s.phase == "native" and s.keep_truss and not s.recovery and s.target is None
    assert "F1" in s.deferred and s.delivered == 0


def test_attached_or_obscured_last_fruit_keeps_right_side_held(planner):
    s = planner
    s.keep_truss = True
    for row in (visual(remaining="unknown"), visual(), visual(event="finished")):
        s.decision(row, 50.0, False)
        assert s.intent is None and not s.finished
    bare = visual(event="bare", remaining="bare")
    s.decision(bare, 52.0, False)
    s.decision(bare, 55.0, False)
    assert s.intent == "resume" and not s.finished
    settle(s)
    s.reason = "resume"
    s.decision(visual(), 60.0, False)  # A fruit came back into view during the drain.
    assert s.pipe.get_nowait()["keep_truss"] is True


@pytest.mark.parametrize("keep", [False, True])
def test_resume_restarts_from_hold_with_fresh_policy_and_bound_right_side(keep):
    clock, pipe, receipts = Clock(), queue.Queue(), []
    devices = Devices(clock, arm_motion_limits="legacy")
    right_anchor = None
    first_held_index = None

    def notify(event):
        nonlocal right_anchor, first_held_index
        if event["event"] == "infer":
            if not event.get("agent_restart"):
                pipe.put(dict(op="inspect", number=event["number"], id="inspect"))
            else:
                assert event["target"] is None and "rtc_token" not in event
                pipe.put(chunk(event["number"], clock(), clock(), raw=np.full((50, 54), 0.04)))
        if event["event"] == "agent_receipt":
            receipts.append((event["op"], event["status"]))
            if event["op"] == "inspect" and event["status"] == "settled":
                right_anchor = devices.frames[-1].positions[27:].copy()
                first_held_index = len(devices.frames)
                pipe.put(dict(op="resume", basis=event["id"], ticket="inspect", id="resume", keep_truss=keep))
            elif event["op"] == "resume":
                assert event.get("keep_truss", False) is keep

    run_control(
        devices,
        initial(arm_motion_limits="legacy"),
        LIMITS,
        {"tomato_agent": True, "rounds": 2, "mode": "rtc", "arm_motion_limits": "legacy"},
        pipe,
        notify,
        lambda *args: None,
        lambda: False,
        clock=clock,
        sleep=clock.sleep,
    )
    assert receipts == [
        ("inspect", "accepted"),
        ("inspect", "settled"),
        ("resume", "accepted"),
        ("resume", "submitted"),
    ]
    assert devices.finishes == 1
    np.testing.assert_allclose(devices.frames[-1].positions[:27], 0.04)
    np.testing.assert_allclose(devices.frames[-1].positions[27:], right_anchor if keep else 0.04)
    if keep:
        right = np.stack([f.positions[27:] for f in devices.frames[first_held_index:]])
        np.testing.assert_allclose(right - right_anchor, 0.0, atol=1e-8)
