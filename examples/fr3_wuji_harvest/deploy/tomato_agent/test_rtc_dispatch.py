"""Exercise the Agent poll path with the actual RTC envelope, codec and admission."""

from contextlib import nullcontext
import json
from types import SimpleNamespace

import numpy as np
from openpi_client import msgpack_numpy, rtc
import pytest

from deploy.fr3_wuji_fast import consumer as native
from deploy.tomato_agent import rtc_dispatch, selection
from experiments.weight_motion_eval.reference import deployment_module

observation = deployment_module("observation")


class Clock:
    wall = 1700000000.0
    mono = 100.0

    def time(self):
        return self.wall

    def monotonic(self):
        return self.mono

    def advance(self, delta):
        self.wall += delta
        self.mono += delta


class Policy:
    def __init__(self):
        self.packets = []

    def send(self, packet):
        self.packets.append(packet)

    def recv(self, **kwargs):
        _, context = rtc.unwrap_request(msgpack_numpy.unpackb(self.packets[-1]))
        return msgpack_numpy.packb({"actions": np.zeros((50, 54)), "rtc": rtc.make_receipt(context)})


class Process:
    def is_alive(self):
        return True

    def join(self, timeout):
        self.is_alive = lambda: False


def add(store, key, age, clock):
    stamp = clock.wall - age
    data = dict(source=key, stamp=stamp, stamp_basis="measured_test_stamp")
    payload = b""
    if key in observation.IMAGE_KEYS:
        shape = observation.IMAGE_SHAPES[key]
        payload = np.arange(np.prod(shape), dtype=np.uint8).tobytes()
        data.update(shape=shape, encoding="rgb8")
    else:
        names = observation.joint_names(key)
        data.update(units="radian", measured=True, names=names, positions=[0.0] * len(names))
    store.add(data, payload, now_wall=clock.wall, now_mono=clock.mono)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    clock = Clock()
    for module in (rtc_dispatch, native, selection):
        monkeypatch.setattr(module, "time", clock)
    policy = Policy()
    c = rtc_dispatch.AgentRtcConsumer(
        SimpleNamespace(finish_policy="disable"),
        policy,
        {"checkpoint_manifest_sha256": "weights"},
        {"lower": np.full(54, -2.0), "upper": np.full(54, 2.0)},
        tmp_path,
        {"rounds": 14, "mode": "rtc"},
        tmp_path / "unused",
        check_camera_images=True,
    )
    c.agent = SimpleNamespace(
        observe=lambda *args: None, recovery=False, vision=SimpleNamespace(policy_priority=nullcontext)
    )
    c.request = dict(
        number=14,
        rtc_token="test-14",
        rtc_source_number=13,
        rtc_source_sha256="a" * 64,
        rtc_reference_time=clock.mono,
        rtc_previous_actions=np.zeros((30, 54)).tolist(),
    )
    c.process = Process()
    store = observation.ObservationBuffer()
    for key in observation.SOURCES:
        add(store, key, 0.060 if key == "cam0" else (0.077 if key == "left_hand" else 0.030), clock)
    try:
        yield c, store, clock
    finally:
        c.close()


def test_late_joint_dispatches_once_on_same_camera_anchor(rig, tmp_path):
    c, store, clock = rig
    old_obs, old_meta = store.snapshot(now_wall=clock.wall, now_mono=clock.mono)
    c.poll(store, tmp_path)
    c(store, old_obs, old_meta, tmp_path)
    window = c.report["agent_rtc_observation"]["last_window"]
    assert not c.ws.packets and c.request["number"] == 14
    assert window["unavailable_by_reason"] == {"no_fresh_sample:left_hand": 1}
    assert set(window["unavailable_polls"][0]["latest"]) == set(observation.SOURCES)
    clock.advance(0.005)
    add(store, "left_hand", 0.024, clock)
    assert (
        store.snapshot(now_wall=clock.wall, now_mono=clock.mono)[1]["target_stamp"]
        == old_meta["target_stamp"]
    )
    c.poll(store, tmp_path)
    c(store, old_obs, old_meta, tmp_path)
    c.poll(store, tmp_path)
    assert len(c.ws.packets) == 1 and window["outcome"] == "admitted"
    result = json.loads((tmp_path / "chunk-0014/admission.json").read_text())
    assert result["rtc"]["receipt"]["token"] == "test-14"
    assert (
        result["observation_metadata"]["samples"]["left_hand"]["stamp"]
        == store.buffers["left_hand"][-1].stamp
    )
    obs, context = rtc.unwrap_request(msgpack_numpy.unpackb(c.ws.packets[0]))
    assert obs["observation/state"].shape == (54,) and context.source_number == 13


def test_expiry_while_packing_or_waiting_never_sends(rig, tmp_path):
    c, store, clock = rig
    add(store, "left_hand", 0.025, clock)
    codec = c.codec

    def slow_pack(payload):
        clock.advance(0.015)
        return codec.packb(payload)

    c.codec = SimpleNamespace(packb=slow_pack)
    c.poll(store, tmp_path)
    window = c.report["agent_rtc_observation"]["last_window"]
    assert window["last_packet_rejection"]["stage"] == "after_pack"
    assert len(window["last_packet_rejection"]["selected"]) == 7
    assert c.request is not None and not c.ws.packets and not c.stop_flag.is_set()
    clock.advance(1.05)
    with pytest.raises(ValueError, match="reference unavailable"):
        c.poll(store, tmp_path)
    assert not c.ws.packets and c.stop_flag.is_set()
    report = json.loads((tmp_path / "fast-report.json").read_text())
    assert report["state"] == "failed" and window["remaining_reference_steps"] == 0


def test_agent_can_claim_request_during_wait(rig, tmp_path):
    c, store, clock = rig
    handoffs = []

    def inspect(obs, metadata, consumer):
        handoffs.append(consumer.request["number"])
        consumer.request = None

    c.agent.observe = inspect
    c.poll(store, tmp_path)
    c(store, *store.snapshot(now_wall=clock.wall, now_mono=clock.mono), tmp_path)
    c.poll(store, tmp_path)
    assert handoffs == [14] and not c.ws.packets
    assert c.report["agent_rtc_observation"]["last_window"]["outcome"] == "agent_handoff"


def test_unhealthy_camera_stops_while_joint_is_stale(rig, tmp_path):
    c, store, clock = rig
    c.camera_check = lambda: (_ for _ in ()).throw(RuntimeError("camera monitor offline"))
    c.poll(store, tmp_path)
    with pytest.raises(RuntimeError, match="camera monitor offline"):
        c(store, *store.snapshot(now_wall=clock.wall, now_mono=clock.mono), tmp_path)
    assert c.stop_flag.is_set() and not c.ws.packets


@pytest.mark.parametrize(
    "mode,expected",
    [("rtc", rtc_dispatch.AgentRtcConsumer), ("rtg", native.FastConsumer), ("serial", native.FastConsumer)],
)
def test_session_routes_only_its_next_consumer(mode, expected, tmp_path):
    from deploy.fr3_wuji_fast import deploy
    from deploy.tomato_agent.session import _route_next_consumer

    assert deploy.FastConsumer is native.FastConsumer
    restore = _route_next_consumer()
    try:
        c = deploy.FastConsumer(
            SimpleNamespace(finish_policy="disable"),
            Policy(),
            {},
            {},
            tmp_path,
            {"rounds": 1, "mode": mode},
            tmp_path / "unused",
        )
        try:
            assert type(c) is expected
            assert deploy.FastConsumer is native.FastConsumer
        finally:
            c.close()
    finally:
        restore()
    _route_next_consumer()()
    assert deploy.FastConsumer is native.FastConsumer
