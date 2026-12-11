"""Run the station's sensor and controller launchers under a single owner."""

import os
import queue
import sys
import time
import uuid
from collections import OrderedDict
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np


class Sensors:
    completed = 0

    def __init__(self, conn, limits, allow_motion=False):
        from deploy.tomato_agent.grip import Grip
        from deploy.tomato_agent.pick_attempts import PickAttempts
        from deploy.tomato_agent.retry_watch import RetryWatch

        self.pipe, self.limits, self.writable = conn, limits, allow_motion
        self.grip, self.attempts, self.watch = (
            Grip(limits),
            PickAttempts(),
            RetryWatch(),
        )
        self.references = OrderedDict()
        self.used_attempts = set()
        self.last_ref = None
        self.used = set()
        self.ready = False
        self.closing = False
        self.pending = None
        self.capture_due = False
        self.after_ack = 0.0
        self.preview = None

    def __call__(self, store, obs, meta, directory):
        from deploy.fr3_wuji.camera_health import image_metrics
        from deploy.tomato_agent.sensing import VIEWS

        q = obs["observation/state"]
        rgb = {c: obs[key] for c, _, key in VIEWS}
        if self.preview is not None:
            self.preview.offer(rgb, meta["target_stamp"])
        self.attempts.observe(obs, meta, self.grip, VIEWS)
        attempt = self.attempts.queue[-1] if self.attempts.queue else None
        if attempt is not None and (
            self.watch.seed is None or attempt.number != self.watch.seed.number
        ):
            self.watch.clear()
            self.watch.seed = attempt
        self.watch.observe(obs, meta, self.grip, VIEWS)
        stamp = meta["target_stamp"]
        evidence = {"frame_id": str(stamp), "attempt_number": None}
        if (
            attempt is not None
            and 8 <= stamp - attempt.end <= 60
            and self.watch.stable(stamp)
        ):
            evidence.update(
                attempt_number=attempt.number,
                measured_close_reopen=attempt.description(),
            )
        if not self.ready:
            for name, pixels in rgb.items():
                image_metrics(pixels, name)
            if self.writable and not self.controller_ready:
                return
            self.pipe.send(
                ("ready", np.column_stack((self.limits["lower"], self.limits["upper"])))
            )
            self.ready = True
        if (
            self.pending
            or self.closing
            or (not self.capture_due and not self.pipe.poll())
        ):
            return
        op, *args = ("capture",) if self.capture_due else self.pipe.recv()
        if op == "close":
            if self.writable:
                self.incoming.put_nowait("finish")
                self.closing = True
            else:
                self.completed = 1
            return
        if time.time() - stamp > 0.25 or time.time() < stamp:
            raise ValueError("Sensor snapshot expired")
        if op == "capture":
            if (
                min(
                    meta["samples"][k]["stamp"]
                    for k in (
                        "left_arm",
                        "left_hand",
                        "right_arm",
                        "right_hand",
                        "cam0",
                        "cam1",
                        "cam2",
                    )
                )
                <= self.after_ack
            ):
                self.capture_due = True
                return
            self.capture_due = False
            self.references[str(stamp)] = (q.copy(), evidence, rgb)
            while len(self.references) > 64:
                self.references.popitem(last=False)
            self.pipe.send(("ok", (q, rgb, stamp, evidence)))
        elif op == "step" and self.writable:
            from deploy.tomato_agent.pick_attempts import (
                same_cluster_views,
                same_withdrawal_views,
            )
            from deploy.tomato_agent.sensing import target_visible

            from .target import check_attempt

            target, ref, constraint = args

            def reject(message):
                self.pipe.send(
                    (
                        "ok",
                        {
                            "execution_status": "rejected",
                            "steps_executed": 0,
                            "duration_s": 0.0,
                            "stop_reason": message,
                        },
                    )
                )

            if ref not in self.references or not 0 <= stamp - float(ref) <= (
                1.0 if self.last_ref != ref else 12
            ):
                return reject("stale_proposal")
            if self.last_ref != ref:
                self.camera_check()
                for name, pixels in rgb.items():
                    image_metrics(pixels, name)
            before, initial, _ = self.references[ref]
            if self.last_ref != ref and np.max(np.abs(before - q)) > 0.025:
                return reject("pose_changed")
            pivot = constraint.get("motion") == "pivot"
            if "motion" in constraint:
                if self.last_ref == ref or not np.array_equal(target, before):
                    return reject("invalid_primitive_seed")
                if constraint == {"motion": "hold"}:
                    constraint = {}
                elif pivot:
                    direction = constraint["direction"]
                    constraint = constraint["target"]
                else:
                    return reject("unknown_primitive")
            if constraint:
                try:
                    check_attempt(initial, constraint)
                except ValueError:
                    return reject("attempt_mismatch")
                identity = (constraint["fruit_id"], constraint["attempt_number"])
                box = constraint["head_box"]
                if self.last_ref != ref:
                    seen = self.references.get(constraint["observation_ref"])
                    if (
                        not seen
                        or seen[1]["attempt_number"] != identity[1]
                        or not 0 <= stamp - float(constraint["observation_ref"]) <= 18
                    ):
                        return reject("planner_review_expired")
                    previous = [seen[2][c] for c, _, _ in VIEWS]
                    current = [rgb[c] for c, _, _ in VIEWS]
                    if (
                        identity[0] in self.used
                        or identity[1] in self.used_attempts
                        or evidence["attempt_number"] != identity[1]
                        or not target_visible(box, rgb["cam0"])
                        or not (
                            same_withdrawal_views(previous, current, box)
                            or same_cluster_views(previous, current, box)
                        )
                    ):
                        return reject("target_not_reconfirmed")
                    withdrawal = list(attempt.frames[-1][2])
                    if not (
                        same_withdrawal_views(withdrawal, current, box)
                        or same_cluster_views(withdrawal, current, box)
                    ):
                        return reject("withdrawal_views_changed")
                    if pivot:
                        from deploy.tomato_agent.sensing import left_wrist_near_fruit

                        if left_wrist_near_fruit(rgb["cam1"]) or not self.watch.stable(
                            stamp
                        ):
                            return reject("pivot_clearance_veto")
                        try:
                            dest = self.grip.roll(q, direction)
                        except (RuntimeError, ValueError):
                            return reject("pivot_kinematics_rejected")
                        target = q.astype(float, copy=True)
                        target[27:34] = dest
                        if (
                            not np.isfinite(target).all()
                            or np.any(target < self.limits["lower"])
                            or np.any(target > self.limits["upper"])
                        ):
                            return reject("pivot_limits")
                    self.used.add(identity[0])
                    self.used_attempts.add(identity[1])
                if not pivot and not np.allclose(
                    target[27:], before[27:], atol=1e-7, rtol=0
                ):
                    return reject("right_hold_changed")
            self.last_ref = ref
            self.pending = uuid.uuid4().hex
            packet = (self.pending, target, time.monotonic() + 0.25)
            self.incoming.put_nowait((*packet, 1.0) if pivot else packet)
        else:
            raise ValueError("Unknown or unavailable station operation")

    def poll(self, *args):
        pass


def controlled_consumer(pipe, preview=None):
    from deploy.fr3_wuji_fast.consumer import FastConsumer
    from deploy.fr3_wuji_fast.control import worker
    from deploy.fr3_wuji_fast.timeline import checked_chunk, prepare_initial
    from deploy.fr3_wuji_slow.core import Admission

    from .station_timeline import StationTimeline

    class Controlled(FastConsumer, Sensors):
        def __init__(self, *args, **kwargs):
            FastConsumer.__init__(self, *args, **kwargs)
            Sensors.__init__(self, pipe, self.limits, True)
            self.preview = preview
            self.controller_ready = False

        def poll(self, *args):
            if not self.process:
                return
            while True:
                try:
                    event = self.status.get_nowait()
                except queue.Empty:
                    break
                kind = event["event"]
                if kind == "complete":
                    self.completed = 1
                    self.report.update(state="complete", result=event)
                if kind == "failed":
                    raise RuntimeError(event["error"])
                if kind == "chunk_started":
                    self.controller_ready = True
                if kind == "planner_sample_ack":
                    if event["id"] != self.pending:
                        raise RuntimeError("Unexpected controller receipt identity")
                    self.after_ack = time.time()
                    self.pipe.send(
                        (
                            "ok",
                            {
                                "execution_status": "completed",
                                "steps_executed": 1,
                                "duration_s": event["duration_s"],
                                "frame_sequence": event["sequence"],
                                "submission_id": self.pending,
                                "measured_positions": event["measured"],
                                "issued_positions": event["issued"],
                                "receipt_semantics": "device submission acknowledged, target attainment unverified",
                            },
                        )
                    )
                    self.pending = None
            if not self.completed and not self.process.is_alive():
                raise RuntimeError("Station control worker exited")

        def consume(self, store, obs, meta, directory):
            self.poll()
            if not self.process:
                self.camera_check()
                from deploy.fr3_wuji.camera_health import image_metrics
                from deploy.tomato_agent.sensing import VIEWS

                for name, _, key in VIEWS:
                    image_metrics(obs[key], name)
                now = time.monotonic()
                fb = self.devices.feedback(now)
                # Acquire at measured pose only. No autonomous Pi05 prediction is requested.
                since = now - max(
                    time.time() - sample["stamp"] for sample in meta["samples"].values()
                )
                admission = Admission(
                    since,
                    now,
                    now,
                    uuid.uuid4().hex,
                    self.model["checkpoint_manifest_sha256"],
                    0,
                )
                if not 0 <= now - since <= 0.07:
                    return
                chunk = checked_chunk(
                    np.tile(fb.positions, (50, 1)), admission, 1, self.limits
                )
                first = prepare_initial(
                    chunk,
                    fb.positions,
                    self.limits,
                    self.config_path,
                    now,
                    arm_motion_limits="legacy",
                )
                self.process = self.context.Process(
                    target=worker,
                    args=(
                        self.devices.sock,
                        self.devices.counter,
                        self.devices.finish_policy,
                        first,
                        self.limits,
                        self.options,
                        self.incoming,
                        self.status,
                        self.stop_flag,
                        str(self.output),
                        StationTimeline,
                    ),
                )
                self.process.start()
                self.devices.sock.close()
                self.devices.closed = True
            Sensors.__call__(self, store, obs, meta, directory)

    return Controlled


def main():
    from experiments.weight_motion_eval.reference import (
        deployment_module,
        reference_limits,
    )

    fd, out, mode, start = sys.argv[1:]
    pipe = Connection(int(fd))
    camera = ["--start-cameras"] if start == "1" else []
    preview = None
    if os.environ.get("RUA_PREVIEW") == "1":
        from .preview import Preview

        preview = Preview(Path(out))
    try:
        if mode == "execute":
            from deploy.fr3_wuji_54d_fullft_rtc import execute
            from deploy.fr3_wuji_fast import deploy

            os.environ.pop("PI05_TOMATO_AGENT_MODEL", None)
            # This isolated process constructs one controller and keeps the station owner lock.
            deploy.FastConsumer = controlled_consumer(pipe, preview)
            native_output = (
                Path(os.environ["PI05_SOURCE"])
                / "logs/weight_motion_eval"
                / ("rua-" + uuid.uuid4().hex)
            )
            execute.main(
                [
                    "--execute",
                    "--supervised-trial",
                    "--rounds",
                    "1000",
                    "--finish-policy",
                    "disable",
                    "--broker-mode",
                    "serial",
                    "--arm-motion-limits",
                    "legacy",
                    "--max-initial-arm-delta",
                    "0.3",
                    "--checkpoint",
                    os.environ["TOMATO_CHECKPOINT"],
                    "--output",
                    str(native_output),
                    "--wuji-right-address",
                    os.environ["WUJI_RIGHT_ADDRESS"],
                    *camera,
                ]
            )
        else:
            limits, _ = reference_limits()
            consumer = Sensors(pipe, limits)
            consumer.preview = preview
            deployment_module("observe").main(
                [
                    "--arm-source",
                    "direct",
                    "--hand-source",
                    "sdk",
                    "--wuji-right-address",
                    os.environ["WUJI_RIGHT_ADDRESS"],
                    "--duration",
                    "3600",
                    "--output",
                    str(Path(out) / "observations"),
                    *camera,
                ],
                consumer=consumer,
                single_shot=True,
            )
    except BaseException as exc:
        try:
            pipe.send(("error", str(exc)))
        except OSError:
            pass
        raise
    finally:
        if preview is not None:
            preview.close()
        pipe.close()


if __name__ == "__main__":
    main()
