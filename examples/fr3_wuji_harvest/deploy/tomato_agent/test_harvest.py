"""Hardware-free regression tests for Agent handoff through the actual Fast controller."""

import os
import queue
import select
import threading

import numpy as np
import pytest

from deploy.fr3_wuji_fast.control import run_control
from deploy.fr3_wuji_fast.test_fast import Clock, Devices, LIMITS, chunk, initial
from deploy.tomato_agent.target import TomatoPrompt
from deploy.tomato_agent.vision import checked


def test_image_patch_projection_preserves_weights_and_channel_order():
    import torch
    from torch import nn
    from deploy.tomato_agent.vision_projection import PackedPatchProjection

    conv = nn.Conv3d(3, 7, (2, 4, 4), stride=(2, 4, 4), dtype=torch.float64)
    projection = PackedPatchProjection(conv)
    assert projection.weight is conv.weight and projection.bias is conv.bias
    assert projection.state_dict().keys() == conv.state_dict().keys()
    for shape in ((5, 3, 2, 4, 4), (2, 3, 6, 8, 4)):
        pixels = torch.arange(int(np.prod(shape)), dtype=torch.float64).reshape(shape) / 100
        torch.testing.assert_close(projection(pixels), conv(pixels), atol=1e-12, rtol=1e-12)


def test_visual_decode_yields_and_resumes_when_policy_request_fails():
    from deploy.tomato_agent.session import Vision
    from deploy.tomato_agent.vision import YieldToPolicy

    vision = Vision.__new__(Vision)
    vision.policy_fd = os.eventfd(0, os.EFD_NONBLOCK | os.EFD_CLOEXEC)
    gate = YieldToPolicy(vision.policy_fd)
    entered, finished = threading.Event(), threading.Event()
    scores = object()

    def decode():
        entered.set()
        if gate(None, scores) is scores:
            finished.set()

    decoder = threading.Thread(target=decode)
    try:
        with pytest.raises(TimeoutError), vision.policy_priority():
            assert select.select([vision.policy_fd], [], [], 0)[0]
            decoder.start()
            assert entered.wait(1) and not finished.wait(0.03)
            raise TimeoutError("inference disconnected")
        assert finished.wait(1)
        assert gate.paused_s > 0
        assert not select.select([vision.policy_fd], [], [], 0)[0]
    finally:
        decoder.join(1)
        os.close(vision.policy_fd)


@pytest.mark.parametrize("broker", ["rtc", "serial", "rtg"])
def test_roll_feedback_and_restart(broker):
    clock, incoming, events = Clock(), queue.Queue(), []
    devices = Devices(clock)
    target = [100, 210, 250, 355]

    def notify(event):
        events.append(event)
        if event["event"] == "infer":
            if not event.get("agent_restart"):
                incoming.put(dict(op="inspect", number=event["number"], id="inspect"))
            else:
                assert event["target"] == target and "rtc_token" not in event
                incoming.put(
                    chunk(
                        event["number"], clock(), clock(), raw=np.full((50, 54), 0.04)
                    )
                )
        if event["event"] == "agent_receipt" and event["status"] == "settled":
            if event["op"] == "inspect":
                seed = np.array(event["positions"][27:34])
                incoming.put(
                    dict(
                        op="roll",
                        basis=event["id"],
                        ticket="inspect",
                        id="roll",
                        seed=seed.tolist(),
                        right_arm=(seed + 0.03).tolist(),
                        target=target,
                    )
                )
            else:
                assert event["op"] == "roll"
                np.testing.assert_allclose(event["positions"][27:34], 0.04)
                incoming.put(
                    dict(
                        op="pick",
                        id="pick",
                        basis=event["id"],
                        ticket="inspect",
                        target=target,
                    )
                )

    run_control(
        devices,
        initial(),
        LIMITS,
        {"tomato_agent": True, "rounds": 2, "mode": broker},
        incoming,
        notify,
        lambda *args: None,
        lambda: False,
        clock=clock,
        sleep=clock.sleep,
    )
    receipts = [(e["op"], e["status"]) for e in events if e["event"] == "agent_receipt"]
    assert receipts == [
        ("inspect", "accepted"),
        ("inspect", "settled"),
        ("roll", "accepted"),
        ("roll", "settled"),
        ("pick", "accepted"),
        ("pick", "submitted"),
    ]
    assert devices.finishes == 1
    np.testing.assert_allclose(devices.frames[-1].positions[34:], 0.01)
    np.testing.assert_allclose(devices.frames[-1].positions[:27], 0.04)


def test_target_reaches_policy_and_empty_box_is_rejected():
    transform = TomatoPrompt("original")
    assert transform({})["prompt"].item() == "original"
    assert (
        "(20%,30%)"
        in transform({"tomato_target_box": np.array([100, 200, 300, 400])})[
            "prompt"
        ].item()
    )
    with pytest.raises(ValueError):
        transform({"tomato_target_box": [100, 200, 100, 400]})
    with pytest.raises(ValueError):
        checked(
            dict(
                event="miss",
                remaining="fruit",
                left_clear=True,
                right_holding=True,
                target=[None] * 4,
                fruit_id="F1",
                next="pick",
                evidence="occluded",
            )
        )


def test_failed_fruit_roll_receipt_then_pick_and_deposit(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from deploy.tomato_agent import session
    from deploy.tomato_agent import grip

    monkeypatch.setattr(
        session, "Vision", lambda *a: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(
        grip,
        "Grip",
        lambda limits: SimpleNamespace(roll=lambda pos, sign: [0.02 * sign] * 7),
    )
    s = session.Session("test", tmp_path, LIMITS)
    s.pipe = queue.Queue()
    bbox = [100, 220, 180, 290]
    row = dict(
        event="miss",
        remaining="fruit",
        left_clear=True,
        right_holding=True,
        fruit_id="F1",
        target=bbox,
        next="pick",
        evidence="failed grasp, left withdrawn",
    )
    s.decision(row, 20.0, True)
    assert s.intent is None and "F1" not in s.attempts
    # Isolate post-handoff executor receipts; the normal entry is covered in test_pick_attempts.
    s.reason = "recover"
    s.fruit = s.failed_fruit = "F1"
    s.attempts["F1"] = 1
    s.send("inspect", number=2)

    def ack(op, status):
        msg = s.pipe.get_nowait()
        assert msg["op"] == op
        s.receipt(
            dict(
                event="agent_receipt",
                id=msg["id"],
                op=op,
                ticket="t",
                status=status,
                positions=[0.0] * 54,
                **({"actor_target": msg["target"], "actor_fruit": msg["fruit"], "policy_chunk": 2,
                    "right_hold_commanded": True} if op == "pick" else {}),
            )
        )

    ack("inspect", "settled")
    s.decision(row, 25.0, True)
    assert not s.rotated
    ack("roll", "settled")
    assert s.rotated
    s.decision(row, 30.0, True)
    ack("pick", "submitted")
    assert s.recovery and s.delivered == 0
    s.decision({**row, "event": "carrying", "left_clear": False}, 35.0, False)
    s.decision({**row, "event": "deposited"}, 40.0, False)
    s.decision({**row, "event": "deposited"}, 45.0, False)
    assert s.delivered == 1
    for stamp in (50.0, 55.0):
        s.decision(
            {**row, "event": "finished", "remaining": "fruit", "right_holding": False},
            stamp,
            False,
        )
    assert not s.finished
    for stamp in (60.0, 65.0):
        s.decision(
            {
                **row,
                "event": "finished",
                "remaining": "bare",
                "right_holding": False,
                "target": None,
                "fruit_id": None,
            },
            stamp,
            False,
        )
    assert s.intent == "finish"
    s.finish(False)
    assert "待复核" in (tmp_path / "agent-outcome.json").read_text()


def test_candidate_alignment_and_wrist_veto():
    from deploy.tomato_agent.vision import candidate_sheet
    from deploy.tomato_agent.session import left_wrist_near_fruit
    import cv2
    from PIL import Image

    img = np.zeros((400, 640, 3), np.uint8)
    cv2.circle(img, (320, 160), 9, (200, 40, 20), -1)
    boxes, sheet = candidate_sheet(Image.fromarray(img))
    assert len(boxes) == 1 and sheet is not None
    x, y, x2, y2 = boxes[1]
    assert x < 500 < x2 and y < 400 < y2
    assert not left_wrist_near_fruit(img)
    cv2.circle(img, (320, 210), 65, (230, 40, 25), -1)
    assert left_wrist_near_fruit(img)
