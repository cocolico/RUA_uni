"""Admit pending Agent RTC requests from the live seven-source buffer."""

import math
import sys
import time

from deploy.fr3_wuji.camera_health import image_metrics
from deploy.fr3_wuji_fast.consumer import FastConsumer, OBSERVATION_SEND_BUDGET_SECONDS
from deploy.fr3_wuji_fast.timeline import SOURCE_HZ

from .selection import fresh_snapshot


class AgentRtcConsumer(FastConsumer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._window_key = self._last_selection = self._polled_target = None
        self.report["agent_rtc_observation"] = {"requests_seen": 0, "last_window": None}

    def _followup(self):
        return (
            self.agent is not None
            and not self.completed
            and self.request is not None
            and self.options.get("mode") == "rtc"
            and self.request["number"] > 1
            and not self.request.get("agent_restart")
        )

    def poll(self, store=None, output=None):
        if store is None:
            return super().poll()
        # observe.main calls this before snapshot() and target_stamp deduplication.
        # FastConsumer calls poll() without a store while it owns a request.
        try:
            super().poll(store, output)
            self._polled_target = None
            if self._followup():
                self._poll_followup(store, output)
        except BaseException as error:
            # This path is outside the original consumer.__call__ error guard.
            self.stop_flag.set()
            self.report.update(state="failed", error=f"{type(error).__name__}: {error}")
            print("【执行失败】" + self.report["error"], file=sys.stderr, flush=True)
            try:
                self.save_report()
            except OSError as report_error:
                print("【报告写入失败】" + str(report_error), file=sys.stderr, flush=True)
            raise

    def _window_for(self, request):
        key = request["number"], request["rtc_token"]
        audit = self.report["agent_rtc_observation"]
        if key != self._window_key:
            self._window_key, self._last_selection = key, None
            audit["requests_seen"] += 1
            audit["last_window"] = {
                "request_number": key[0],
                "token": key[1],
                "outcome": "pending",
                "polls": 0,
                "candidate_attempts": 0,
                "unavailable_by_reason": {},
                "unavailable_polls": [],
            }
        return audit["last_window"]

    def _poll_followup(self, store, output):
        request = self.request
        number = request["number"]
        window = self._window_for(request)
        window["polls"] += 1
        elapsed = time.monotonic() - request["rtc_reference_time"]
        window["reference_elapsed_ms"] = round(elapsed * 1000, 3)
        steps = len(request["rtc_previous_actions"])
        window["required_delay_steps"] = max(self.rtc_delay_steps)
        window["remaining_reference_steps"] = max(0, math.ceil(steps - elapsed * SOURCE_HZ - 1e-10))
        if elapsed < 0 or not window["remaining_reference_steps"]:
            window["outcome"] = "reference_unavailable"
            raise ValueError(
                f"RTC reference unavailable before observation dispatch "
                f"(request {number}, elapsed {elapsed * 1000:.1f} ms)"
            )

        diagnostics = {}
        snapshot = fresh_snapshot(
            store, budget_seconds=OBSERVATION_SEND_BUDGET_SECONDS, diagnostics=diagnostics
        )
        if snapshot is None:
            reason = diagnostics["reason"]
            counts = window["unavailable_by_reason"]
            counts[reason] = counts.get(reason, 0) + 1
            # Keep bounded, per-source evidence in memory until the normal report
            # flush. No synchronous per-poll disk traffic on the inference thread.
            trace = window["unavailable_polls"]
            if len(trace) >= 256:
                del trace[0]
            trace.append({"reference_ms": window["reference_elapsed_ms"], **diagnostics})
            return

        obs, metadata = snapshot
        selected = metadata["samples"]
        signature = tuple((source, sample["stamp"]) for source, sample in selected.items())
        if signature == self._last_selection:
            return
        self._last_selection = signature
        self._polled_target = metadata["target_stamp"]
        window["candidate_attempts"] += 1
        # Age tests, checked target, packet, expiry, reply receipt and IPC ownership all
        # stay in the deployed consumer. A retry polls the buffer again before sending.
        rejections = self.rtc_dispatch_rejections
        super().consume(store, obs, metadata, output)
        if self.rtc_dispatch_rejections > rejections:
            window["last_packet_rejection"] = {
                **self.rtc_last_dispatch_issue,
                "selected": {
                    s: {"stamp": v["stamp"], "age_at_selection_ms": round(v["age_seconds"] * 1000, 3)}
                    for s, v in selected.items()
                },
            }
        elif self.request is not request:
            # An inspect handoff also consumes the pending request without policy inference.
            window["outcome"] = (
                "admitted"
                if (self.output / f"chunk-{number:04d}" / "admission.json").is_file()
                else "agent_handoff"
            )

    def consume(self, store, obs, metadata, directory):
        # Normal camera-anchor callbacks still feed the planner during a wait. Only
        # poll(store) admits RTC followups, so this callback cannot submit one twice.
        self.poll()
        if self.agent is not None and self.options.get("mode") == "rtc" and not self.completed:
            if self._followup() or self.request is None:
                if metadata["target_stamp"] == self._polled_target:
                    return
                window = self._window_for(self.request) if self._followup() else None
                self.agent.observe(obs, metadata, self)
                if window is not None and self.request is None:
                    window["outcome"] = "agent_handoff"
                elif self._followup() and self.check_camera_images:
                    # Preserve preflight and content checks on ordinary camera
                    # callbacks even when a stale wrist or joint blocks dispatch.
                    if getattr(self, "camera_check", None) is not None:
                        self.camera_check()
                    for source, key in (
                        ("cam0", "observation/image"),
                        ("cam1", "observation/left_wrist_image"),
                        ("cam2", "observation/right_wrist_image"),
                    ):
                        image_metrics(obs[key], source)
                return
        return super().consume(store, obs, metadata, directory)
