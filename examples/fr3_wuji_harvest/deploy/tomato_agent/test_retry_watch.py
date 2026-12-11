"""A single physical miss earns a new observation. Only a matching fresh review earns a retry."""

import numpy as np
import pytest

from deploy.tomato_agent import attempt_vision, session
from deploy.tomato_agent.pick_attempts import MAX_CYCLE_S, Attempt
from deploy.tomato_agent.retry_watch import REFERENCE_AGE_S
from deploy.tomato_agent.test_pick_attempts import BOX, Rig, answer


@pytest.fixture
def miss(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch)
    rig.focused = True
    rig.regular_answer = answer("uncertain", target=None, fruit_id=None, next="watch")
    rig.review_answer = answer("miss", left_clear=False)
    for _ in range(32):
        rig.step(near=True, boundary=True)
    rig.reviewed_cycle(near=True)
    assert rig.s.retry_watch.seed is not None and rig.c.incoming.empty()
    try:
        yield rig
    finally:
        rig.s.finish(False)


def step_after_miss(rig, variant, reviews, *, boundary=True):
    rig.tick += 1
    stamp = 100 + 0.1 * rig.tick
    s, c = rig.s, rig.c
    if not rig.vision.work.empty():
        basis, context, frames = rig.vision.work.get_nowait()
        cutoff = frames[-1][0]
        if "retry_check" in context:
            ref = context["retry_check"]
            assert len(frames) == 3 and all(len(frame[2]) == 3 for frame in frames)
            assert frames[1][0] - frames[0][0] >= MAX_CYCLE_S
            assert frames[2][0] > frames[1][0]
            reviews.append(cutoff)
            choice = variant if variant in {"B", "C"} else "A"
            box = [100, 100, 150, 150] if variant == "different" else BOX
            result = attempt_vision.verdict(choice, 1, box, ref["fruit_id"], True)
            result.update(focused_review="retry_check", review_number=ref["number"], head_target_visible=True)
            if variant == "old":
                cutoff -= 20
        else:
            result = dict(answer=rig.regular_answer, target_check="unconfirmed", head_target_visible=False)
        rig.vision.results.put((basis, cutoff, result))
    state = np.zeros(54)
    state[:3], state[7] = [0.32, -0.4, 0.1], 0.052
    if variant == "moving":
        state[0] += 0.045 * np.sin(rig.tick / 3)
    if variant == "right_moved" and reviews:
        state[27] = 0.20
    head = np.zeros((80, 80, 3), np.uint8)
    if variant != "hidden" or not reviews:
        head[20:65, 20:65, 0] = 225
    joint_stamp = stamp + {"joints_later": .015, "unsynced_joints": .100}.get(variant, 0.0)
    samples = {name: {"stamp": joint_stamp} for name in ("left_arm", "left_hand", "right_arm", "right_hand")}
    obs = {"observation/state": state}
    for i, (name, _, key) in enumerate(session.VIEWS):
        obs[key] = head if i == 0 else np.zeros_like(head)
        samples[name] = {"stamp": stamp - (0.18 if variant == "stale_wrist" and i == 2 else 0)}
    if variant == "carrying" and reviews:
        s.decision(answer("carrying", left_clear=False), stamp, False)
    c.request = {"number": 50} if boundary else None
    s.observe(obs, {"target_stamp": stamp, "samples": samples}, c)
    return c.request


@pytest.mark.parametrize("variant", ["A", "B", "C", "different", "old", "moving", "right_moved",
                                     "hidden", "stale_wrist", "carrying", "joints_later", "unsynced_joints"])
def test_live_single_miss_review_and_boundary(miss, variant):
    s = miss.s
    seed, reviews = s.retry_watch.seed, []
    for _ in range(165):
        step_after_miss(miss, variant, reviews)
        if not miss.c.incoming.empty():
            break
    if variant not in {"A", "joints_later"}:
        assert miss.c.incoming.empty() and not s.retry_watch.used
        if variant in {"moving", "stale_wrist", "unsynced_joints"}:
            assert not reviews
        else:
            assert reviews
        return
    msg = miss.c.incoming.get_nowait()
    proof = msg["evidence"]
    assert msg["op"] == "inspect" and proof["method"] == "single_miss_rechecked" and "second" not in proof
    assert proof["first"]["number"] == seed.number and proof["fruit"] == "F1" and proof["fixed_right_only"]
    assert seed.end + MAX_CYCLE_S < proof["recheck_stamp"] <= proof["dispatch_observation_stamp"]
    assert not s.delivered and s.single_retry and s.fixed_right_retry and s.retry_watch.used == {"F1"}
    s.retry_watch.remember(seed)
    assert s.retry_watch.seed is None
    s.receipt(dict(id=msg["id"], op="inspect", ticket=msg["id"], status="settled", positions=[0.] * 54))
    s.decision(answer("working", left_clear=False), s.after + 1, True, wrist_near=True,
               focused="held", target_check="intended")
    assert miss.c.incoming.get_nowait()["op"] == "pick"


def test_reference_expires_without_a_new_cycle(miss):
    s = miss.s
    miss.tick += int((REFERENCE_AGE_S + 2) * 10)
    reviews = []
    for _ in range(60):
        step_after_miss(miss, "A", reviews)
    assert s.retry_watch.seed is None and not reviews and miss.c.incoming.empty()


@pytest.mark.parametrize("review", ["unknown", "pick_again", "roll_plus"])
def test_one_shot_always_yields_to_right_held_native_after_its_budget(miss, review):
    s = miss.s
    s.phase, s.reason, s.single_retry, s.fixed_right_retry = "held", "actor_review", True, True
    s.fruit, s.target, s.inspect_target, s.pipe = "F1", BOX, BOX, miss.c.incoming
    if review == "unknown":
        row = answer("uncertain", right_holding=False, target=None, fruit_id=None, next="watch")
    else:
        row = answer(next="pick" if review == "pick_again" else review)
    s.decision(row, 200, True, target_check="intended")
    msg = miss.c.incoming.get_nowait()
    assert msg["op"] == "resume" and msg["keep_truss"] and not s.finished and not s.delivered


def test_overview_cutoff_does_not_consume_an_unreviewed_physical_cycle(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch)
    s = rig.s
    try:
        # A completed cycle can enter the recorder after the overview has already
        # taken a newer camera anchor. The outcome of the cycle still needs its own review.
        for _ in range(45):
            rig.step()
            if not s.vision.work.empty():
                break
        _, _, overview = s.vision.work.get_nowait()
        t = overview[-1][0]
        frames = tuple((t - offset, None, overview[-1][2], [t - offset] * 3) for offset in (1.2, 0.8, 0.3))
        gate = s.pick_attempts
        cycle = Attempt(7, gate.generation, None, None, t - 1.2, t - .8, t - .3,
                        np.zeros((11, 2, 3)), frames)
        gate.queue.append(cycle)
        rig.vision.results.put((s.basis, t, {"answer": answer("uncertain", target=None, fruit_id=None, next="watch")}))
        for _ in range(14):
            rig.step()
            if not s.vision.work.empty():
                break
        _, context, sent = rig.vision.work.get_nowait()
        assert context["attempt_review"]["number"] == 7 and sent[-1][0] < t
        assert rig.c.incoming.empty()
    finally:
        s.finish(False)

@pytest.mark.parametrize("wrist_changes,expected", [(False, True), (True, False)])
def test_fixed_right_boundary_can_tolerate_exposure_only_with_three_matching_fruit_views(miss, wrist_changes, expected):
    watch = miss.s.retry_watch
    stamp = 110.
    state = np.zeros(54)
    state[7] = .052
    right = state[27:].copy()
    tips = miss.s.grip.left_tips(state)
    watch.motion.clear()
    for t in np.linspace(stamp - 1.7, stamp, 18):
        watch.motion.append((t, tips, right))
    rgb = np.zeros((100, 100, 3), np.uint8)
    rgb[36:65, 36:65, 0] = 200
    earlier = [rgb.copy() for _ in range(3)]
    current = [np.clip(img.astype(int) + 27, 0, 255).astype(np.uint8) for img in earlier]
    if wrist_changes:
        current[2] = np.roll(current[2], 35, axis=1)
    watch.confirmed = {"box": BOX, "cutoff": stamp - 2, "tips": tips, "right": right, "images": earlier}
    meta = {"target_stamp": stamp, "samples": {n: {"stamp": stamp} for n in ("right_arm", "right_hand")}}
    proof = watch.claim(stamp, current, state, meta, miss.s.grip, session.target_visible)
    if expected:
        assert proof["live_visual_check"] == "fruit_in_three_views_and_stationary_right" and proof["fixed_right_only"]
    else:
        assert proof is None
