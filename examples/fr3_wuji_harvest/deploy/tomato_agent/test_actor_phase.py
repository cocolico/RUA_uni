"""Production tool bindings, packet serialization and the native device loop, with in-memory devices."""

from contextlib import nullcontext
import json
import queue
from types import SimpleNamespace

import numpy as np
from openpi_client import msgpack_numpy, rtc
import pytest

from deploy.fr3_wuji_fast import consumer as native
from deploy.fr3_wuji_fast.control import run_control
from deploy.fr3_wuji_fast.test_fast import Clock, Devices, LIMITS, CONFIG, initial
from deploy.tomato_agent import session
from deploy.tomato_agent.actor_phase import DEFAULT_CHUNKS, MAX_CHUNKS, pick_arguments
from deploy.tomato_agent.target import TomatoPrompt
from deploy.tomato_agent.test_hold_recovery import planner, settle
from deploy.tomato_agent.test_pick_attempts import MeasuredHand, answer

BOX = [519, 378, 545, 420]


def events(s):
    return [json.loads(line) for line in (s.output / "agent-events.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("changes", [
    {"active_groups": ["left_arm", "right_hand"]}, {"active_groups": ["left_hand"]},
    {"actions_per_chunk": 1}, {"max_chunks": MAX_CHUNKS + 1},
    {"constraints": {"head_box": BOX, "fruit_id": "F1", "hold_right": False}},
    {"instruction": "pick any other tomato"},
])
def test_framework_rejects_unbound_or_out_of_scope_requests(planner, changes):
    s = planner
    args = pick_arguments("F1", BOX, 0)
    assert not s.tools.call("actor_act", args).output.success
    settle(s)
    s._planned_request = {"op": "pick", "fruit": "F1", "target": BOX, "id": "offline", "ticket": s.ticket, "basis": s.basis}
    result = s.tools.call("actor_act", {**args, **changes}).output
    assert not result.success and result.to_dict()["no_execution"]
    assert not s.tools.call("harvest", s._planned_request).output.success
    assert s.pipe.empty() and s.actor_phase is None


def test_receipt_must_echo_the_target_and_right_hold(planner):
    s = planner
    settle(s)
    s.send("pick", fruit="F1", target=BOX)
    msg = s.pipe.get_nowait()
    ack = dict(id=msg["id"], op="pick", ticket=s.ticket, status="submitted", actor_fruit="F1",
               actor_target=BOX, policy_chunk=50, right_hold_commanded=True)
    for changes in ({"actor_target": None}, {"actor_fruit": "F2"}, {"right_hold_commanded": False},
                    {"ticket": "old"}, {"policy_chunk": 51}):
        with pytest.raises(RuntimeError, match="targeted actor phase"):
            s.receipt({**ack, **changes})
    s.receipt(ack)
    assert s.actor_submissions == 1 and s.keep_truss and not s.delivered
    with pytest.raises(RuntimeError, match="Duplicate"):
        s.receipt(ack)


@pytest.mark.parametrize("mode", ["rtc", "serial", "rtg"])
def test_checked_policy_packets_stop_at_budget_then_drop_resumes_native(planner, tmp_path, monkeypatch, mode):
    s, clock = planner, Clock()
    clock_api = SimpleNamespace(time=lambda: 1700000000 + clock(), monotonic=clock)
    monkeypatch.setattr(native, "time", clock_api)
    monkeypatch.setattr(session, "time", clock_api)
    s.grip = MeasuredHand()
    s.vision.policy_priority = nullcontext
    devices = Devices(clock, arm_motion_limits="legacy")
    opts = {"mode": mode, "rounds": 2 + DEFAULT_CHUNKS, "arm_motion_limits": "legacy", "tomato_agent": True}
    commands = queue.Queue()
    received = []
    packets = []

    class Policy:
        def send(self, packet):
            obs, self.context = rtc.unwrap_request(msgpack_numpy.unpackb(packet))
            box = obs.get("tomato_target_box")
            packets.append((None if box is None else box.tolist(), TomatoPrompt("native")(obs)["prompt"].item(),
                            self.context is not None))

        def recv(self, **kwargs):
            raw = np.full((50, 54), 0.04, dtype=np.float32)
            payload = {"actions": raw}
            if self.context is not None:
                payload[rtc.RTC_RECEIPT_KEY] = rtc.make_receipt(self.context)
            return msgpack_numpy.packb(payload)

    c = native.FastConsumer(SimpleNamespace(finish_policy="disable"), Policy(), {"checkpoint_manifest_sha256": "weights"},
                            LIMITS, tmp_path, opts, CONFIG)
    c.process = SimpleNamespace(is_alive=lambda: True)
    c.agent = s
    monkeypatch.setattr(c.incoming, "put_nowait", commands.put_nowait)
    s.pipe = c.incoming
    img = np.zeros((90, 120, 3), np.uint8)

    def notify(event):
        kind = event["event"]
        if kind == "infer":
            if event["number"] == 2 and not event.get("agent_restart"):
                # The detector and its live handoff conditions have separate trajectory tests.
                s.reason, s.fixed_right_retry, s.single_retry = "recover", True, True
                s.fruit, s.inspect_target = "F1", BOX
                s.send("inspect", number=2, reason="recover")
                return
            ts = clock_api.time()
            names = ["left_arm", "left_hand", "right_arm", "right_hand", *(v[0] for v in session.VIEWS)]
            meta = {"target_stamp": ts, "samples": {name: {"stamp": ts} for name in names}}
            obs = {"observation/state": devices.q, **{key: img for _, _, key in session.VIEWS}}
            c.request = event
            c.consume(None, obs, meta, tmp_path)
        elif kind == "agent_receipt":
            received.append(event)
            s.receipt(event)
            if event["op"] == "inspect" and event["status"] == "settled":
                if s.reason == "recover":
                    s.decision(answer(target=BOX), clock_api.time(), True, target_check="intended", focused="held")
                else:
                    assert s.reason == "actor_review"
                    # A drop is resolved; the next native prediction can pick another fruit.
                    s.decision(answer("dropped", target=None, fruit_id=None, next="watch"), clock_api.time(), False)

    try:
        run_control(devices, initial(arm_motion_limits="legacy"), LIMITS, opts, commands, notify,
                    lambda *args: None, lambda: False, clock=clock, sleep=clock.sleep)
    finally:
        c.process = None
        c.close()
    assert [(e["op"], e["status"]) for e in received] == [
        ("inspect", "accepted"), ("inspect", "settled"), ("pick", "accepted"), ("pick", "submitted"),
        ("inspect", "accepted"), ("inspect", "settled"), ("resume", "accepted"), ("resume", "submitted"),
    ]
    assert devices.finishes == 1 and s.dropped == 1 and s.delivered == 0 and not s.deferred
    targeted, resumed = packets[:-1], packets[-1]
    assert len(targeted) == DEFAULT_CHUNKS and resumed == (None, "native", False)
    assert all(box == BOX and "(53%,40%)" in prompt for box, prompt, rtc_on in targeted)
    assert [rtc_on for box, prompt, rtc_on in targeted] == [False] + [mode == "rtc"] * (DEFAULT_CHUNKS - 1)
    pick = next(r for r in events(s) if r.get("tool") == "actor_act")
    assert pick["arguments"]["instruction"] == targeted[0][1]
    assert s.last_actor_result["confirmed_installed_chunks"] == DEFAULT_CHUNKS
    assert s.last_actor_result["phase_id"] == pick["request"]["id"] and not s.finished
    start = next(e["at"] for e in received if e["op"] == "pick" and e["status"] == "submitted")
    for frame in devices.frames:
        if frame.created >= start:
            np.testing.assert_allclose(frame.positions[27:], .01, atol=1e-6)

@pytest.mark.parametrize("operation,fixed,near,expected", [
    ("pick", False, False, "pick"), ("roll_minus", False, False, "roll"),
    ("roll_plus", True, False, "resume"), ("roll_plus", False, True, "resume"),
])
def test_fresh_actor_review_can_revise_a_two_miss_plan(planner, operation, fixed, near, expected):
    s = planner
    settle(s)
    s.reason, s.fixed_right_retry, s.single_retry = "actor_review", fixed, False
    s.fruit, s.target, s.inspect_target = "F1", BOX, BOX
    s.grip = SimpleNamespace(roll=lambda pos, direction: [direction * 0.02] * 7)
    s.decision(answer(target=BOX, next=operation), s.after + 1, True, target_check="intended", wrist_near=near)
    msg = s.pipe.get_nowait()
    assert msg["op"] == expected
    if expected == "roll":
        assert msg["fruit"] == "F1" and msg["right_arm"] == [-.02] * 7
    elif expected == "resume":
        assert msg["keep_truss"] is True


def test_carry_observed_at_phase_end_is_resolved_by_later_basket_release(planner):
    s = planner
    settle(s)
    s.reason, s.recovery, s.single_retry = "actor_review", True, True
    s.fruit, s.target, s.inspect_target = "F1", BOX, BOX
    s.decision(answer("carrying", left_clear=False), s.after + 1, False)
    msg = s.pipe.get_nowait()
    assert msg["op"] == "resume" and msg["keep_truss"]
    s.receipt(dict(id=msg["id"], op="resume", ticket=s.ticket, status="submitted", keep_truss=True))
    assert "F1" in s.deferred and s.delivered == 0
    s.decision(answer("deposited", target=None, fruit_id=None, next="watch"), s.after + 2, False)
    assert s.delivered == 1 and not s.deferred and not s.carry
