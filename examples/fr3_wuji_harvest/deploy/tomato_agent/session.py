"""Event-driven local planning alongside Fast RTC. The controller remains the sole device writer."""

import base64
from collections import deque
from contextlib import contextmanager
import json
import os
from pathlib import Path
import queue
import select
import subprocess
import sys
import threading
import time
import uuid

import cv2
import numpy as np

from deploy.fr3_wuji_runtime.cpu_layout import VISION_CPUS, pin_current_thread, preferred_cpus

from .actor_phase import DEFAULT_CHUNKS, build_tools, pick_arguments
from .pick_attempts import PickAttempts, REVIEW_AGE_S, same_box
from .retry_watch import RetryWatch
from .target import target_instruction
from .vision import checked

VIEWS = (
    ("cam0", "head", "observation/image"),
    ("cam1", "left_wrist", "observation/left_wrist_image"),
    ("cam2", "right_wrist", "observation/right_wrist_image"),
)
VISION_PYTHON = os.environ.get("TOMATO_VISION_PYTHON", sys.executable)
MAX_REVIEW_AGE_SECONDS = REVIEW_AGE_S


def target_visible(box, image):
    if box is None:
        return False
    h, w = image.shape[:2]
    x, y, x2, y2 = np.rint(np.array(box) * [w, h, w, h] / 1000).astype(int)
    if min(x2 - x, y2 - y) < 3:
        return False
    roi = image[y:y2, x:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    red = (
        ((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 168))
        & (hsv[:, :, 1] > 65)
        & (hsv[:, :, 2] > 45)
    )
    return bool(
        red.mean() >= 0.10
        and red[
            len(roi) // 4 : 3 * len(roi) // 4 + 1, (x2 - x) // 4 : 3 * (x2 - x) // 4 + 1
        ].mean()
        >= 0.18
    )


def left_wrist_near_fruit(rgb):
    # A close red fruit occupies substantial central area in this station's left wrist view.
    # This veto can contradict a VLM clearance claim; absence alone never establishes clearance.
    h, w = rgb.shape[:2]
    patch = rgb[h // 4 : 4 * h // 5 : 2, w // 4 : 3 * w // 4 : 2]
    hue, sat, val = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV))
    red, green = patch[:, :, 0].astype(float), patch[:, :, 1].astype(float)
    foreground = (
        ((hue < 10) | (hue > 170)) & (sat > 110) & (val > 55) & (red > 1.7 * green)
    )
    return bool(foreground.mean() > 0.07)


class Vision:
    def __init__(self, model_dir, output):
        self.log = (output / "agent-vision.stderr").open("w")
        env = {
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "1",
            "OPENCV_FOR_THREADS_NUM": "1",
        }
        self.work = queue.Queue(1)
        self.results = queue.Queue()
        self.closed = threading.Event()
        self.policy_fd = None
        try:
            # The policy thread only sets/clears a level signal. It never waits
            # for the visual model or a token boundary.
            self.policy_fd = os.eventfd(0, os.EFD_NONBLOCK | os.EFD_CLOEXEC)
            self.proc = subprocess.Popen(
                [
                    "taskset", "-c", ",".join(map(str, preferred_cpus(VISION_CPUS))),
                    VISION_PYTHON,
                    "-B",
                    str(Path(__file__).with_name("vision.py")),
                    str(model_dir),
                    str(self.policy_fd),
                ],
                pass_fds=(self.policy_fd,),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.log,
                text=True,
                env=env,
            )
            if (
                not select.select([self.proc.stdout], [], [], 120)[0]
                or not json.loads(self.proc.stdout.readline())["ready"]
            ):
                raise RuntimeError(
                    "Local Qwen did not become ready; see agent-vision.stderr"
                )
            self.thread = threading.Thread(target=self.loop, daemon=True)
            self.thread.start()
        except BaseException:
            self.close()
            raise

    @contextmanager
    def policy_priority(self):
        os.eventfd_write(self.policy_fd, 1)
        try:
            yield
        finally:
            os.eventfd_read(self.policy_fd)

    def loop(self):
        try:
            pin_current_thread(VISION_CPUS)
            while not self.closed.is_set():
                try:
                    basis, context, frames = self.work.get(timeout=0.2)
                except queue.Empty:
                    continue
                encoding_started = time.monotonic()
                views = []
                for stamp, states, images, stamps in frames:
                    for (_, name, _), image, t in zip(
                        VIEWS, images, stamps, strict=True
                    ):
                        ok, jpg = cv2.imencode(
                            ".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                        )
                        if not ok:
                            raise ValueError("JPEG encoding failed")
                        views.append(
                            dict(stamp=t, view=name, jpg=base64.b64encode(jpg).decode())
                        )
                encode_seconds = time.monotonic() - encoding_started
                self.proc.stdin.write(
                    json.dumps({"context": context, "views": views}) + "\n"
                )
                self.proc.stdin.flush()
                if not select.select([self.proc.stdout], [], [], 60)[0]:
                    raise RuntimeError("Local Qwen decision timed out")
                result = json.loads(self.proc.stdout.readline())
                review = context.get("attempt_review") or context.get("retry_check")
                if review is not None:
                    result["review_number"] = review["number"]
                result["encode_s"] = round(encode_seconds, 3)
                result["left_wrist_near_fruit"] = left_wrist_near_fruit(
                    frames[-1][2][1]
                )
                row = result.get("answer")
                if row is not None and row["target"] is not None:
                    result["head_target_visible"] = target_visible(
                        row["target"], frames[-1][2][0]
                    )
                self.results.put((basis, frames[-1][0], result))
        except BaseException as exc:
            self.results.put((None, None, {"error": repr(exc)}))

    def close(self):
        self.closed.set()
        proc = getattr(self, "proc", None)
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(4)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            if hasattr(self, "thread"):
                self.thread.join(2)
            proc.stdin.close()
            proc.stdout.close()
        if self.policy_fd is not None:
            os.close(self.policy_fd)
            self.policy_fd = None
        self.log.close()


def _route_next_consumer():
    # The 54D launcher constructs one Session, then one consumer, under the
    # station owner lock. This hook affects only that execution process.
    from deploy.fr3_wuji_fast import deploy as fast_deploy

    original = fast_deploy.FastConsumer

    def restore():
        if fast_deploy.FastConsumer is create:
            fast_deploy.FastConsumer = original

    def create(devices, ws, model, limits, output, options, config_path, **kwargs):
        restore()
        consumer_class = original
        if options.get("mode") == "rtc":
            from .rtc_dispatch import AgentRtcConsumer

            consumer_class = AgentRtcConsumer
        return consumer_class(devices, ws, model, limits, output, options, config_path, **kwargs)

    fast_deploy.FastConsumer = create
    return restore


class Session:
    def __init__(self, model_dir, output, limits):
        from .grip import Grip

        self.grip = Grip(limits)
        self.tools = build_tools(self._dispatch, self._dispatch_pick)
        self._planned_request = self.actor_phase = self.inspect_number = None
        self.output = output
        self.frames = deque(maxlen=3)
        self.history = deque(maxlen=8)
        self.vision = Vision(model_dir, output)
        self.pick_attempts = PickAttempts()
        self.retry_watch = RetryWatch()
        self.single_retry = False
        self.last_rejected_boundary = None
        self.fruit_serial = 0
        self.fixed_right_retry = False
        self.invalid_reviews = 0
        self.pending_attempt = None
        self.last_attempt_cutoff = self.last_scene_stamp = self.last_transfer_stamp = 0.0
        self.verified_misses = self.recovery_requests = self.actor_requests = self.actor_submissions = 0
        self.last_verified_miss = self.last_actor_result = None
        self.pending = False
        self.basis = "native"
        self.phase = "native"
        self.ticket = self.intent = self.positions = self.target = self.fruit = None
        self.inspect_target = None
        self.recovery = False
        self.keep_truss = False
        self.expected_keep_truss = False
        self.delivered = self.dropped = self.bare = 0
        self.carry = False
        self.carried_fruit = None
        self.assigned_resolved = False
        self.last_event = None
        self.failed_fruit = None
        self.finished = False
        self.attempts = {}
        self.deferred = set()
        self.last_sample = self.after = 0.0
        self.rotated = False
        self.held_watch_stamp = None
        self._restore_consumer = _route_next_consumer()
        print("【Agent】正在旁路观察三路画面和左手实测轨迹，等待可复核的夹取。", flush=True)

    def log(self, kind, **data):
        with (self.output / "agent-events.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    {"wall": time.time(), "kind": kind, **data}, ensure_ascii=False
                )
                + "\n"
            )

    def _dispatch(self, **msg):
        from uni_robot_agent.tools.toolkit import ToolOutput

        if self._planned_request != msg:
            return ToolOutput(success=False, error="No matching pending station decision", extra={"no_execution": True})
        self.pipe.put_nowait(msg)
        return ToolOutput(extra={"status": "queued", "id": msg["id"]})

    def _dispatch_pick(self, instruction, constraints, max_chunks=DEFAULT_CHUNKS, **scope):
        from uni_robot_agent.tools.toolkit import ToolOutput

        # Only the current held-scene decision may mint a pick for its ticket.
        # The serial tool executor validates the public schema before this check.
        msg = self._planned_request
        if self.phase != "held" or msg is None or self.actor_phase is not None:
            return ToolOutput(success=False, error="No verified held target awaiting a pick", extra={"no_execution": True})
        if (constraints["fruit_id"] != msg["fruit"] or constraints["head_box"] != msg["target"]
                or instruction != target_instruction(msg["target"])):
            return ToolOutput(success=False, error="Actor target differs from the held decision", extra={"no_execution": True})
        result = self._dispatch(**msg)
        self.actor_phase = {"id": msg["id"], "ticket": self.ticket, "fruit": msg["fruit"],
                            "head_box": list(msg["target"]), "instruction": instruction,
                            "recovery_mode": "one_fixed_right_retry" if self.single_retry else "repeated_misses",
                            "first_chunk": self.inspect_number, "max_chunks": max_chunks,
                            "last_installed_chunk": None}
        return result

    def send(self, op, **args):
        msg = dict(op=op, id=uuid.uuid4().hex, ticket=self.ticket, basis=self.basis, **args)
        tool, arguments = "harvest", msg
        if op == "pick":
            if self.inspect_number is None:
                raise RuntimeError("Targeted pick has no settled policy boundary")
            tool = "actor_act"
            arguments = pick_arguments(args["fruit"], args["target"], self.delivered)
        self._planned_request = msg
        try:
            result = self.tools.call(tool, arguments).output
        finally:
            self._planned_request = None
        if not result.success:
            raise RuntimeError(result.error)
        if op == "inspect":
            self.inspect_number = args["number"]
            self.retry_watch.clear()
            if args.get("reason") == "recover":
                self.recovery_requests += 1
        elif op == "pick":
            self.assigned_resolved = False
            self.actor_requests += 1
        self.log("tool_request", tool=tool, request=msg, tool_result=result.to_dict(),
                 **({"arguments": arguments} if tool == "actor_act" else {}))
        detail = (
            "右手保持持串，由 Pi05 根据新观测继续左手采摘"
            if args.get("keep_truss")
            else str(args.get("fruit", ""))
        )
        if op == "inspect" and args.get("evidence"):
            proof = args["evidence"]
            if proof.get("method") == "single_miss_rechecked":
                detail = f"{proof['fruit']} 抓空后，新三路画面再次确认，右手保持，允许一次左手重摘"
            else:
                detail = f"接管复核 {proof['fruit']}，第 {proof['first']['number']} 和 {proof['second']['number']} 次夹取均有视觉及轨迹证据"
        elif op == "pick" and args.get("reason") == "verified_target_with_fixed_right":
            detail = f"右手保持，由 Pi05 对 {args['fruit']} 重新规划左手采摘"
        print(f"【Agent】请求 {op} " + detail, flush=True)
        self.phase = "waiting"
        self.expected, self.expected_op = msg["id"], op
        self.expected_keep_truss = op == "resume" and args.get("keep_truss") is True
        self.history.append(
            {"request": op, "target": args.get("fruit"), "box": args.get("target")}
        )
        self.frames.clear()
        self.pick_attempts.reset()
        self.intent = None

    def receipt(self, event):
        self.log("executor", receipt=event)
        if event["id"] != getattr(self, "expected", None) or event["op"] != self.expected_op:
            raise RuntimeError("Agent receipt does not match dispatched request")
        if self.expected_keep_truss and event.get("keep_truss") is not True:
            raise RuntimeError("Executor did not confirm the requested right-side hold")
        status = event["status"]
        if status not in {"accepted", "settled", "rejected", "submitted"}:
            raise RuntimeError(f"Unknown Agent receipt status {status}")
        actor = self.actor_phase
        if actor is not None and event["op"] == "pick":
            if (event.get("actor_target") != actor["head_box"] or event.get("actor_fruit") != actor["fruit"]
                    or event.get("ticket") != actor["ticket"] or event.get("policy_chunk") != actor["first_chunk"]
                    or event.get("right_hold_commanded") is not True):
                raise RuntimeError("Executor receipt differs from the targeted actor phase")
            if status == "submitted":
                if actor["last_installed_chunk"] is not None:
                    raise RuntimeError("Duplicate targeted policy submission receipt")
                self.actor_submissions += 1
                actor["last_installed_chunk"] = actor["first_chunk"]
                self.log("actor_phase", status="submitted", sequence=event.get("sequence"), **actor)
        if actor is not None and ((event["op"] == "inspect" and status == "settled")
                                  or (event["op"] == "pick" and status == "rejected")):
            self._close_actor("pick_rejected" if status == "rejected" else self.reason, status)
        if status == "accepted":
            if event["op"] == "finish":
                self.finished = True
            return
        self.basis = event["id"]
        self.ticket = event["ticket"]
        self.after = time.time()
        self.frames.clear()
        self.held_watch_stamp = None
        if status in ("settled", "rejected"):
            self.phase = "held"
            print(
                f"【Agent】执行回执 {event['op']} · {status}，等待新的三路画面",
                flush=True,
            )
            self.positions = event["positions"]
            if event["op"] == "roll" and status == "settled":
                self.rotated = True
        elif status == "submitted":
            self.phase = "native"
            self.recovery = event["op"] == "pick"
            self.keep_truss = self.recovery or (event["op"] == "resume" and event.get("keep_truss") is True)
            if not self.recovery:
                self.single_retry = False
                if self.keep_truss and self.fruit and not self.assigned_resolved:
                    self.deferred.add(self.fruit)
                self.fruit = self.target = self.failed_fruit = None
        self.history.append(
            {"executor": event["op"], "result": status, "reason": event.get("reason")}
        )

    def _close_actor(self, reason, status):
        actor = self.actor_phase
        last = actor["last_installed_chunk"]
        installed = 0 if last is None else last - actor["first_chunk"] + 1
        self.log("actor_phase", status=status, stop_reason=reason, confirmed_installed_chunks=installed, **actor)
        self.last_actor_result = {"tool": "actor_act", "phase_id": actor["id"], "fruit": actor["fruit"],
                                  "head_box": actor["head_box"], "executor_status": status, "stop_reason": reason,
                                  "confirmed_installed_chunks": installed}
        self.history.append(self.last_actor_result)
        self.actor_phase = None

    def _request_roll(self, direction, fruit, box):
        try:
            dest = self.grip.roll(self.positions, 1 if direction == "roll_plus" else -1)
        except ValueError as exc:
            self.history.append({"executor": "roll", "result": "rejected", "reason": str(exc)})
            self.log("rejected_plan", reason=str(exc))
            return
        self.send("roll", right_arm=dest, seed=self.positions[27:34], target=box, fruit=fruit)

    def decision(
        self, row, stamp, visible, wrist_near=False, *, review=None, target_check=None, reviewed_wrist_near=None,
        focused=None, review_reason=None, reviewed_visible=None
    ):
        event = row["event"]
        clear = row["left_clear"] and not wrist_near
        withdrawal_clear = row["left_clear"] and not (
            wrist_near if reviewed_wrist_near is None else reviewed_wrist_near
        )
        on_truss = row["remaining"] == "fruit" and row["right_holding"]
        # A slowly returned judgment describes its own withdrawal frame. The
        # request boundary below independently checks the live, potentially occluded view.
        evidence_visible = reviewed_visible if focused == "attempt" and review is not None and reviewed_visible is not None else visible
        localized = evidence_visible and row["target"] is not None and row["fruit_id"] is not None
        actionable = localized and row["next"] in {"pick", "roll_plus", "roll_minus"}
        prior_fruit = self.fruit
        deposited = event == "deposited" and self.carry
        saw_drop = event == "dropped" and self.last_event != "dropped"
        dropped = saw_drop and (self.carry or self.recovery)
        current_scene = stamp >= self.last_scene_stamp
        judging_progress = current_scene and (self.phase == "native"
                                              or (self.phase == "held" and self.reason == "actor_review"))
        if judging_progress and event == "carrying" and not row["left_clear"]:
            if not self.carry:
                self.carried_fruit = self.fruit
            self.carry = True
        if judging_progress and (deposited or dropped):
            self.delivered += int(deposited)
            self.dropped += int(dropped)
            self.carry = False
            resolved = self.carried_fruit or self.fruit
            if resolved:
                self.deferred.discard(resolved)
                self.assigned_resolved = resolved == self.fruit
            self.carried_fruit = None
        if current_scene and (deposited or event in {"carrying", "dropped", "bare", "finished"}):
            self.last_transfer_stamp = stamp
        seed = self.retry_watch.seed
        if (seed is not None and current_scene and (event in {"carrying", "dropped", "bare", "finished"}
                or deposited or (localized and target_check == "intended" and row["fruit_id"] != seed.fruit))):
            self.retry_watch.clear()
        if current_scene:
            self.last_scene_stamp = stamp
            self.last_event = event
            bare = row["remaining"] == "bare" and row["target"] is None and event in {"bare", "finished"}
            self.bare = self.bare + 1 if bare else 0
        self.history.append(
            {
                "event": event,
                "remaining": row["remaining"],
                "fruit": row["fruit_id"],
                "evidence": row["evidence"],
            }
        )
        finish = (
            event == "finished"
            and self.bare >= 2
            and self.delivered > 0
            and not self.carry
            and not self.deferred
            and not row["right_holding"]
            and clear
        )
        release_truss = self.bare >= 2 and not self.carry and not self.deferred
        if self.phase == "native":
            end_retry = self.recovery and (deposited or dropped or (self.bare >= 2 and not self.carry))
            if finish or end_retry or (self.keep_truss and release_truss):
                self.pick_attempts.reset()
                self.intent = "finish" if finish else "resume"
            else:
                gate = self.pick_attempts
                self.intent = None
                failed = False
                consistent = (
                    on_truss and localized
                    and event in {"working", "stalled", "miss"}
                    and (not self.fruit or self.fruit == row["fruit_id"])
                    and (not self.recovery or self.target is None or same_box(self.target, row["target"]))
                )
                if review is not None:
                    visual_miss = event == "miss" and target_check == "failed_same_attached"
                    if consistent and visual_miss and focused == "attempt":
                        fresh_target = gate.fruit is None
                        if gate.identify(review, row["fruit_id"], row["target"]) and fresh_target:
                            self.fruit_serial = max(self.fruit_serial, int(gate.fruit[1:]))
                            self.log("recovery_target", fruit=gate.fruit, box=gate.box, source_stamp=stamp)
                    matched = consistent and gate.matches(row["fruit_id"], row["target"])
                    failed = matched and visual_miss and (withdrawal_clear or focused == "attempt")
                    review.fixed_right_only = failed and focused == "attempt" and not (withdrawal_clear and clear)
                    if failed and review.number > gate.reviewed and review.generation == gate.generation:
                        self.verified_misses += 1
                        self.last_verified_miss = {"fruit": review.fruit, "box": review.box,
                                                   "attempt": review.number, "source_stamp": stamp}
                        if focused == "attempt" and not self.recovery and not self.carry and stamp >= self.last_transfer_stamp:
                            self.retry_watch.remember(review)
                    if (not failed and self.retry_watch.seed is not None
                            and review.number >= self.retry_watch.seed.number):
                        self.retry_watch.clear()
                    comparison = gate.confirm(review, failed)
                    if not failed and review_reason is None:
                        review_reason = ("source_fruit_not_visible" if not evidence_visible else
                                         "target_or_scene_changed" if not matched else "outcome_not_confirmed")
                    self.log(
                        "attempt_review", attempt=review.description(), visually_confirmed=failed,
                        motion_comparison=comparison, reason=review_reason, fixed_right_only=review.fixed_right_only,
                    )
                    note = "视觉确认目标果仍在串上" if failed else "视觉未确认同一目标抓空"
                    print(f"【Agent】复核第 {review.number} 次实测夹取，{note}", flush=True)
                    if (gate.fruit is not None and not matched and
                            (localized or event in {"carrying", "deposited", "dropped"}
                             or (focused == "attempt" and not self.recovery))):
                        gate.reset()
                elif consistent and target_check == "intended":
                    if not gate.matches(row["fruit_id"], row["target"]):
                        gate.bind(row["fruit_id"], row["target"])
                        self.fruit_serial = max(self.fruit_serial, int(gate.fruit[1:]))
                        self.log("recovery_target", fruit=gate.fruit, box=gate.box, source_stamp=stamp)
                elif (event == "deposited" and not deposited and target_check == "intended" and localized
                      and on_truss and gate.proof is None and gate.matches(row["fruit_id"], row["target"])
                      and gate.awaiting_repeat(stamp)):
                    # A basket claim without a preceding carry is not a resolved target. A fresh,
                    # local failed withdrawal remains eligible for a second independent review.
                    self.log("unpaired_deposit", fruit=gate.fruit, source_stamp=stamp)
                elif event in {"working", "stalled", "uncertain", "miss", "wrong_target"} and not localized:
                    # An unlocalized overview cannot interrupt the motion recorder or authorize a handoff.
                    gate.proof = None
                else:
                    if gate.fruit is not None or event in {"carrying", "deposited", "dropped", "bare", "finished"}:
                        gate.reset()
                if (consistent and actionable and gate.proof is not None and not (self.single_retry and self.recovery)
                        and (withdrawal_clear or (failed and gate.proof["fixed_right_only"]))):
                    self.intent = "recover"
                    self.inspect_target = row["target"]
            if self.intent:
                self.intent_stamp = stamp
            return
        if self.phase != "held":
            return
        # Count distinct visual reviews from the same settled pose. An
        # intervening unknown scene or an actionable plan breaks the pair.
        previous_watch = self.held_watch_stamp
        self.held_watch_stamp = None
        if finish:
            self.send("finish")
        elif self.reason == "actor_review":
            same_attached = (not self.carry and not self.assigned_resolved and clear and on_truss and localized
                             and row["fruit_id"] == self.fruit and same_box(self.inspect_target, row["target"])
                             and target_check == "intended" and event in {"working", "stalled", "miss"})
            if same_attached and not self.single_retry and row["next"] == "pick":
                self.target = row["target"]
                self.send("pick", target=self.target, fruit=self.fruit, reason="target_reconfirmed_after_actor_phase")
            elif same_attached and not self.fixed_right_retry and not self.single_retry and row["next"] in {"roll_plus", "roll_minus"}:
                self.reason = "recover"
                self.rotated = False
                self._request_roll(row["next"], self.fruit, row["target"])
            else:
                self.send("resume", keep_truss=not release_truss, reason="fresh_review_after_actor_phase")
        elif self.reason == "recover" and self.fixed_right_retry:
            if focused != "held":
                return
            if (on_truss and localized and target_check == "intended" and event == "working" and row["next"] == "pick"
                    and row["fruit_id"] == self.fruit and same_box(self.inspect_target, row["target"])):
                self.target = row["target"]
                self.attempts[self.fruit] = self.attempts.get(self.fruit, 0) + 1
                self.send("pick", target=self.target, fruit=self.fruit, reason="verified_target_with_fixed_right")
            else:
                self.send("resume", keep_truss=True, reason="target_not_confirmed_after_settling")
        elif self.reason == "recover" and (not clear or event in {"carrying", "deposited", "dropped"}):
            # The native chunk can move the left hand during the drain to the hold boundary.
            self.send("resume", keep_truss=self.keep_truss or on_truss)
        elif self.reason == "resume":
            self.send("resume", keep_truss=self.keep_truss and not release_truss)
        elif self.reason == "finish":
            if row["remaining"] == "fruit":
                self.send("resume", keep_truss=self.keep_truss or on_truss)
        elif (
            self.reason == "recover"
            and clear and on_truss and not self.carry
            and event in {"working", "stalled", "miss", "wrong_target"}
            and not actionable
        ):
            if previous_watch is not None and 0 < stamp - previous_watch <= MAX_REVIEW_AGE_SECONDS:
                self.send("resume", keep_truss=True, reason="two_reviews_without_actionable_target")
            else:
                self.held_watch_stamp = max(stamp, previous_watch) if previous_watch is not None else stamp
        elif (
            self.reason == "recover" and clear and on_truss and actionable
            and event in {"working", "stalled", "miss", "wrong_target"}
        ):
            fruit, box = row["fruit_id"], row["target"]
            if (not self.rotated and fruit == self.failed_fruit and self.inspect_target is not None
                    and not same_box(self.inspect_target, box)):
                self.send("resume", keep_truss=True, reason="target_moved_during_handoff")
                return
            if (
                prior_fruit
                and fruit != prior_fruit
                and self.attempts.get(prior_fruit, 0) == 1
                and prior_fruit not in self.deferred
            ):
                self.send("resume", keep_truss=True, reason="different_fruit_during_handoff")
                return
            next_skill = row["next"]
            if (
                next_skill == "pick"
                and self.attempts.get(fruit, 0) == 1
                and not self.rotated
            ):
                next_skill = "roll_plus"
                self.history.append(
                    {"plan": "change roll angle before retry of the same fruit"}
                )
            if next_skill in ("roll_plus", "roll_minus"):
                self._request_roll(next_skill, fruit, box)
            elif next_skill == "pick":
                if prior_fruit and prior_fruit != fruit:
                    self.deferred.add(prior_fruit)
                self.target, self.fruit = box, fruit
                self.attempts[fruit] = self.attempts.get(fruit, 0) + 1
                self.send("pick", target=box, fruit=fruit)

    def observe(self, obs, meta, consumer):
        self.pipe = consumer.incoming
        stamp = meta["target_stamp"]
        if self.phase == "native":
            self.pick_attempts.observe(obs, meta, self.grip, VIEWS)
            self.retry_watch.observe(obs, meta, self.grip, VIEWS)
        try:
            basis, cutoff, result = self.vision.results.get_nowait()
        except queue.Empty:
            pass
        else:
            self.pending = False
            review, self.pending_attempt = self.pending_attempt, None
            if "error" in result:
                raise RuntimeError(result["error"])
            if "invalid" in result:
                self.invalid_reviews += 1
                if self.invalid_reviews == 1 or self.invalid_reviews % 5 == 0:
                    print(f"【Agent】连续 {self.invalid_reviews} 条视觉回执无法解析：{result['invalid']}", flush=True)
            else:
                self.invalid_reviews = 0
            self.log("vision", basis=basis, source_stamp=cutoff, result=result)
            if (
                basis == self.basis
                and self.phase in ("native", "held")
                and (self.phase != "held" or cutoff > self.after)
                and 0 <= stamp - cutoff <= MAX_REVIEW_AGE_SECONDS
                and (result.get("focused_review") != "attempt" or review is not None)
                and (result.get("focused_review") != "held" or (self.phase == "held" and self.fixed_right_retry))
                and (
                    review is None or (
                        self.phase == "native" and review.generation == self.pick_attempts.generation
                        and review.frames[-1][0] == cutoff and result.get("review_number") == review.number
                    )
                )
                and "answer" in result
            ):
                if result.get("focused_review") == "retry_check":
                    if self.phase == "native" and not self.recovery and not self.carry:
                        self.retry_watch.review(result, cutoff)
                else:
                    self.decision(
                        checked(result["answer"]),
                        cutoff,
                        (
                            result.get("head_target_visible", False)
                            and target_visible(
                                result["answer"]["target"], obs["observation/image"]
                            )
                        ),
                        wrist_near=(
                            result.get("left_wrist_near_fruit", True)
                            or left_wrist_near_fruit(obs["observation/left_wrist_image"])
                        ),
                        review=review, target_check=result.get("target_check"),
                        reviewed_wrist_near=result.get("left_wrist_near_fruit", True),
                        focused=result.get("focused_review"), review_reason=result.get("review_reason"),
                        reviewed_visible=result.get("head_target_visible", False),
                    )
            elif basis == self.basis and (review is None or review.generation == self.pick_attempts.generation):
                if self.pick_attempts.fruit is not None:
                    self.pick_attempts.reset()
                self.held_watch_stamp = None
                if self.intent == "recover":
                    self.intent = None
        request = consumer.request
        actor = self.actor_phase
        if (actor is not None and self.phase == "native" and self.recovery and request
                and consumer.process and not request.get("agent_restart")):
            # Worker emits infer(N) only after installing N-1. Count each admitted chunk
            # once even if many camera callbacks observe the same pending request.
            number = request["number"]
            stop_at = actor["first_chunk"] + actor["max_chunks"]
            last = actor["last_installed_chunk"]
            if number > stop_at or last is None or number - 1 < last:
                raise RuntimeError("Policy request is outside the targeted actor phase")
            actor["last_installed_chunk"] = number - 1
            if number == stop_at:
                reason = "actor_review"
                if self.intent in {"resume", "finish"} and 0 <= stamp - self.intent_stamp <= MAX_REVIEW_AGE_SECONDS:
                    reason = self.intent
                self.reason = reason
                self.inspect_target = self.target
                self.send("inspect", number=number, reason=reason)
                consumer.request = None
                return
        if (
            self.phase in ("native", "held")
            and stamp - self.last_sample >= 0.9
            and stamp > self.after
        ):
            self.last_sample = stamp
            stamps = [meta["samples"][c]["stamp"] for c, _, _ in VIEWS]
            if min(stamps) > self.after:
                self.frames.append((stamp, None, [obs[k] for _, _, k in VIEWS], stamps))
            ready = len(self.frames) >= 3 and not self.pending
            review = self.pick_attempts.next_review(stamp, self.last_attempt_cutoff) if ready and self.phase == "native" else None
            retry = None
            if (ready and review is None and self.phase == "native" and not self.carry
                    and not self.recovery and not self.intent):
                retry = self.retry_watch.request(self.frames, stamp)
            if (ready and (review is not None or retry is not None or self.phase != "native"
                           or not self.pick_attempts.awaiting_repeat(stamp))):
                context = {
                    "mode": self.phase,
                    "last_receipts_and_observations": list(self.history),
                    "goal": "recover and finish the same truss",
                    "target": self.fruit,
                    "last_head_box": self.target,
                    "last_adjustment_confirmed": self.rotated,
                    "attempts": dict(self.attempts),
                    "deferred": sorted(self.deferred),
                    "confirmed_deliveries": self.delivered,
                }
                frames = review.frames if review is not None else (self.frames[0], self.frames[-1])
                if review is not None:
                    context["attempt_review"] = review.description()
                    if review.fruit is None and self.recovery and self.target is not None:
                        context["attempt_review"].update(fruit_id=self.fruit, head_box=self.target)
                    context["new_fruit_id"] = self.fruit or f"F{self.fruit_serial + 1}"
                elif retry is not None:
                    context["retry_check"], frames = retry
                elif self.phase == "held" and self.reason == "recover" and self.fixed_right_retry:
                    context["held_target"] = {"fruit_id": self.fruit, "head_box": self.inspect_target}
                elif self.phase == "held" and self.reason in {"recover", "actor_review"} and self.fruit and self.inspect_target:
                    context["tracked_fruit"] = {"fruit_id": self.fruit, "head_box": self.inspect_target}
                elif self.pick_attempts.fruit is not None:
                    context["tracked_fruit"] = {"fruit_id": self.pick_attempts.fruit, "head_box": self.pick_attempts.box}
                if self.phase == "held" and self.reason == "actor_review":
                    context["actor_review"] = {"fruit": self.fruit, "head_box": self.inspect_target,
                                               "right_must_stay_fixed": self.fixed_right_retry}
                self.vision.work.put_nowait((self.basis, context, frames))
                self.pending_attempt = review
                if review is not None:
                    self.last_attempt_cutoff = frames[-1][0]
                self.pending = True
        request = consumer.request
        if (
            self.phase == "native"
            and self.intent
            and request
            and consumer.process
            and not request.get("agent_restart")
        ):
            if not 0 <= stamp - self.intent_stamp <= MAX_REVIEW_AGE_SECONDS:
                self.intent = None
                return
            if self.intent == "recover":
                fixed_right = bool(self.pick_attempts.proof and self.pick_attempts.proof.get("fixed_right_only"))
                head_visible = target_visible(self.inspect_target, obs["observation/image"])
                if not head_visible and fixed_right:
                    # Pi05 keeps the boundary during occlusion. Only an unexpired,
                    # matching live withdrawal can later request a right-fixed retry.
                    return
                if (
                    (left_wrist_near_fruit(obs["observation/left_wrist_image"]) and not fixed_right)
                    or not head_visible
                ):
                    self.pick_attempts.reset()
                if not self.pick_attempts.permits(
                    stamp, [obs[key] for _, _, key in VIEWS], obs["observation/state"], self.grip, meta
                ):
                    if self.pick_attempts.proof is None:
                        self.intent = None
                    return
            self.reason = self.intent
            if self.reason == "recover":
                self.single_retry = False
            self.rotated = False
            self.fixed_right_retry = self.reason == "recover" and self.pick_attempts.proof["fixed_right_only"]
            if self.reason == "recover":
                self.fruit = self.failed_fruit = self.pick_attempts.fruit
                self.assigned_resolved = False
                self.attempts.setdefault(self.fruit, 1)
                # Two visually confirmed empty withdrawals supersede an old carrying
                # observation. A missed release never earns a delivery or drop count.
                if self.carry:
                    self.carry = False
                    self.carried_fruit = None
                    self.pick_attempts.proof["previous_carry_outcome_unobserved"] = True
                self.send("inspect", number=request["number"], reason=self.reason,
                          evidence=self.pick_attempts.proof)
            else:
                self.send("inspect", number=request["number"], reason=self.reason)
            consumer.request = None
        elif (self.phase == "native" and not self.recovery and not self.carry and not self.intent
              and self.retry_watch.confirmed is not None and request and consumer.process
              and not request.get("agent_restart")):
            diagnostics = {}
            fruit = self.retry_watch.seed.fruit
            evidence = self.retry_watch.claim(
                stamp, [obs[key] for _, _, key in VIEWS], obs["observation/state"], meta, self.grip,
                target_visible, diagnostics=diagnostics
            )
            if evidence is None:
                key = (fruit, request["number"], diagnostics["reason"])
                if self.last_rejected_boundary != key:
                    self.last_rejected_boundary = key
                    self.log("retry_boundary", fruit=fruit, number=request["number"], source_stamp=stamp, **diagnostics)
                return
            self.single_retry = self.fixed_right_retry = True
            self.reason = "recover"
            self.rotated = self.assigned_resolved = False
            self.fruit = self.failed_fruit = evidence["fruit"]
            self.inspect_target = evidence["box"]
            self.attempts.setdefault(self.fruit, 1)
            self.send("inspect", number=request["number"], reason="recover", evidence=evidence)
            self.retry_watch.used.add(evidence["fruit"])
            consumer.request = None

    def finish(self, completed):
        self._restore_consumer()
        self.vision.close()
        if self.actor_phase is not None:
            self._close_actor("run_completed" if completed else "run_interrupted", "run_ended")
        result = {
            "verdict": "视觉确认整串完成" if self.finished and completed else "待复核",
            "confirmed_basket_events": self.delivered,
            "drop_events": self.dropped,
            "deferred": sorted(self.deferred),
            "verified_failed_attempts": self.verified_misses,
            "recovery_inspections_queued": self.recovery_requests,
            "actor_phases_queued": self.actor_requests,
            "actor_phases_submitted": self.actor_submissions,
            "last_verified_miss": self.last_verified_miss,
            "single_retry_inspections": sorted(self.retry_watch.used),
            "last_actor_result": self.last_actor_result,
        }
        (self.output / "agent-outcome.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        )
