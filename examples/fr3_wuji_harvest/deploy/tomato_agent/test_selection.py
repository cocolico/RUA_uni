"""Offline RTC selection tests. No sensors, models or actuators are opened."""

import itertools
import random
import unittest
from unittest.mock import patch

import numpy as np

from deploy.tomato_agent.selection import fresh_snapshot, select_fresh_samples
from experiments.weight_motion_eval.reference import deployment_module

observation = deployment_module("observation")


def fill(store, key, stamp, *, received=1.0, number=0):
    if key in observation.IMAGE_KEYS:
        value = np.full((2, 2, 3), number, dtype=np.uint8)
    else:
        value = np.full(len(observation.joint_names(key)), number, dtype=np.float32)
    item = observation.Sample(stamp, received, value, "test_original_stamp", received)
    store.buffers[key].append(item)
    return item


def make_store():
    store = observation.ObservationBuffer()
    store.clock_offset = 0.0
    for key in store.buffers:
        fill(store, key, .940 if key == "cam0" else .975)
    return store


def snapshot(store, **kwargs):
    return fresh_snapshot(store, now_wall=1.0, now_mono=1.0, **kwargs)


class SelectionTests(unittest.TestCase):
    def test_retains_seven_source_native_alignment_when_receipt_has_headroom(self):
        # Each pair is (selected age ms, latest age ms) rounded from the
        # successful chunk 0002 receipt of the 2026-12-06 15:43 run.
        ages = {
            "left_arm": (56.44, 1.49), "left_hand": (59.49, 19.49),
            "right_arm": (54.32, 4.35), "right_hand": (59.08, 19.08),
            "cam0": (56.76, 56.76), "cam1": (43.78, 43.78), "cam2": (45.73, 45.73),
        }
        store = observation.ObservationBuffer()
        for key, (selected, latest) in ages.items():
            fill(store, key, 1. - selected / 1000)
            if latest < selected:
                fill(store, key, 1. - latest / 1000)
        _, native = store.snapshot(now_wall=1., now_mono=1.)
        _, repaired = snapshot(store)
        self.assertEqual(repaired, native)
        self.assertAlmostEqual(repaired["skew_seconds"], .01571)

    def test_preserves_native_camera_anchor_when_matching_older_wrist(self):
        store = make_store()
        store.buffers["cam1"].clear()
        wrist = fill(store, "cam1", .939)
        fill(store, "cam1", .965)
        _, native = store.snapshot(now_wall=1., now_mono=1.)
        _, repaired = snapshot(store)
        self.assertEqual(repaired["samples"]["cam1"]["stamp"], wrist.stamp)
        self.assertEqual(repaired, native)
        self.assertEqual(repaired["target_stamp"], .94)

    def test_selects_fresh_alternative_with_original_values_stamps_and_live_prompt(self):
        store = make_store()
        store.buffers["cam1"].clear()
        fill(store, "cam1", .929, number=1)
        wrist = fill(store, "cam1", .970, number=2)
        before = {key: tuple(history) for key, history in store.buffers.items()}
        old_obs, old_meta = store.snapshot(now_wall=1.0, now_mono=1.0)
        self.assertGreater(old_meta["samples"]["cam1"]["age_seconds"], .07)
        with patch.object(observation, "PROMPT", "pick the tomato truss"):
            obs, meta = snapshot(store)
        self.assertEqual(obs["prompt"], "pick the tomato truss")
        self.assertIs(obs["observation/left_wrist_image"], wrist.value)
        self.assertEqual(meta["samples"]["cam1"]["stamp"], wrist.stamp)
        self.assertEqual(meta["samples"]["cam1"]["stamp_basis"], wrist.basis)
        self.assertEqual(meta["samples"]["cam1"]["producer_received_wall"], wrist.producer_received)
        self.assertEqual(meta["target_stamp"], old_meta["target_stamp"])
        self.assertEqual(obs["observation/state"].shape, old_obs["observation/state"].shape)
        self.assertEqual(set(meta["samples"]), set(observation.SOURCES))
        for key in before:
            self.assertEqual(tuple(store.buffers[key]), before[key])

    def test_same_target_can_become_ready_after_joint_arrives(self):
        store = make_store()
        store.buffers["right_hand"].clear()
        fill(store, "right_hand", .928)
        _, old = store.snapshot(now_wall=1., now_mono=1.)
        diag = {}
        self.assertIsNone(snapshot(store, diagnostics=diag))
        self.assertEqual(diag["reason"], "no_fresh_sample:right_hand")
        self.assertAlmostEqual(diag["latest"]["right_hand"]["age_ms"], 72)
        fill(store, "right_hand", .965)
        _, new = snapshot(store, diagnostics=diag)
        self.assertEqual(old["target_stamp"], new["target_stamp"])
        self.assertEqual(new["samples"]["right_hand"]["stamp"], .965)
        self.assertEqual(diag, {})

    def test_future_sample_excluded_and_true_latest_preserved(self):
        store = make_store()
        future = fill(store, "cam1", 1.005)
        _, meta = snapshot(store)
        self.assertEqual(meta["samples"]["cam1"]["stamp"], .975)
        self.assertEqual(meta["latest"]["cam1"]["stamp"], future.stamp)
        self.assertLess(meta["latest"]["cam1"]["age_seconds"], 0)
        store.buffers["cam1"].clear()
        store.buffers["cam1"].append(future)
        self.assertIsNone(snapshot(store))

    def test_live_state_clock_jump_missing_and_strict_skew(self):
        store = make_store()
        store.buffers["right_arm"].clear()
        fill(store, "right_arm", .970, received=.840)
        diag = {}
        self.assertIsNone(snapshot(store, diagnostics=diag))
        self.assertEqual(diag["reason"], "stale_latest:right_arm")
        fill(store, "right_arm", .980)
        store.clock_offset = .1
        self.assertIsNone(snapshot(store, diagnostics=diag))
        self.assertEqual(diag["reason"], "clock_jump")
        store.clock_offset = 0.
        store.max_skew = .01
        self.assertIsNone(snapshot(store, diagnostics=diag))
        self.assertEqual(diag["reason"], "timestamp_skew")
        store.buffers["cam0"].clear()
        self.assertIsNone(snapshot(store, diagnostics=diag))
        self.assertEqual(diag["reason"], "missing:cam0")
        self.assertIsNone(diag["latest"]["cam0"])
        store.clock_offset = .1
        self.assertIsNone(snapshot(store, diagnostics=diag))
        self.assertEqual(diag["reason"], "clock_jump")
        self.assertIsNone(diag["latest"]["cam0"])

    def test_uses_newest_minimum_and_admits_a_feasible_tight_budget(self):
        store = make_store()
        store.buffers["cam0"].clear()
        fill(store, "cam0", .931)
        _, meta = snapshot(store)
        self.assertAlmostEqual(max(x["age_seconds"] for x in meta["samples"].values()), .069)
        self.assertIsNone(snapshot(store, budget_seconds=.068))
        fill(store, "cam0", .949)
        _, meta = snapshot(store)
        self.assertAlmostEqual(max(x["age_seconds"] for x in meta["samples"].values()), .051)

    def test_alignment_matches_exhaustive_search_for_variable_skew(self):
        rng = random.Random(1147)
        for _ in range(120):
            histories = {}
            for name in ("cam0", "cam1", "cam2"):
                histories[name] = [
                    observation.Sample(t, 1., None, "sample") for t in sorted(rng.sample(range(925, 1005), 4))
                ]
            skew = rng.choice([0, 4, 10, 80])
            selection = select_fresh_samples(
                histories, now_wall=1000, now_mono=1., max_age=70, max_skew=skew,
                live_limits=dict.fromkeys(histories, 200), image_sources=(),
            )
            feasible = []
            for items in itertools.product(*histories.values()):
                stamps = [item.stamp for item in items]
                if min(stamps) >= 930 and max(stamps) <= 1000 and max(stamps) - min(stamps) <= skew:
                    feasible.append((min(stamps), -(max(stamps) - min(stamps))))
            if not feasible:
                self.assertIsNone(selection)
            else:
                stamps = [item.stamp for item in selection.values()]
                self.assertEqual((min(stamps), -(max(stamps) - min(stamps))), max(feasible))


if __name__ == "__main__":
    unittest.main()
