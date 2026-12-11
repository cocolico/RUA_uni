"""Three-view fruit evidence and bounded operations for harvest episodes."""

from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image

from uni_robot_agent.execution.scheduler import ToolExecutionPolicy
from uni_robot_agent.services.environment.contracts import CaptureRequest
from uni_robot_agent.tools.hybrid.execution import execute_prefix
from uni_robot_agent.tools.scene.perception import snapshot_images
from uni_robot_agent.tools.toolkit import (
    ActionOutcome,
    ToolOutput,
    ToolProvider,
    ToolSpec,
    bind_tools,
    schema,
)

BOX = {
    "type": "array",
    "minItems": 4,
    "maxItems": 4,
    "items": {"type": "integer", "minimum": 0, "maximum": 1000},
}
OBSERVE = (
    ToolSpec(
        "inspect_attempt",
        "Capture all three views and report the station's measured close/reopen and stable attempt evidence. An attempt is not a confirmed miss.",
        schema({}),
        True,
    ),
    ToolSpec(
        "select_tomato",
        "Select a red candidate in cam0. Optionally restrict to a reviewed head_box region (xyxy, 0..1000). Check images for identity and attachment. Set basket_box to the basket interior for later comparison. Use returned constraints only after reviewing a measured miss.",
        schema(
            {
                "head_box": BOX,
                "basket_box": BOX,
                "fruit_id": {"type": "string", "pattern": "^F[1-9][0-9]{0,2}$"},
            }
        ),
        True,
    ),
    ToolSpec(
        "verify_pick",
        "Compare the selected fruit and left wrist against the selection snapshot. Returns visual evidence, never a task verdict.",
        schema({}),
        True,
    ),
    ToolSpec(
        "verify_delivery",
        "Check for a new fruit inside the selected basket region after pick evidence and wrist clearance. Review images before counting.",
        schema({}),
        True,
    ),
)
MOTION = (
    ToolSpec(
        "hold_right_hand",
        "Submit the current measured pose once, including right fingers and arm. Left stays stationary too. Hold ends at the next motion. This does not establish grasp.",
        schema({}),
    ),
    ToolSpec(
        "roll_truss",
        "Request one bounded 3 degree pinch pivot. Requires select_tomato on a stable attempt. Supply reviewed_frame from that selection and confirm a held truss and clear left hand only after inspecting all views. Without evidence returns blocked without moving.",
        schema(
            {
                "direction": {"type": "integer", "enum": [-1, 1]},
                "reviewed_frame": {"type": "string", "minLength": 1},
                "right_grasped": {"type": "boolean"},
                "left_clear": {"type": "boolean"},
            },
            ("direction",),
        ),
    ),
)


def tool_policies(writable):
    return {
        s.name: ToolExecutionPolicy(
            resource_key="episode",
            concurrency="exclusive",
            mutates_world=not s.readonly,
            replan_observation=s.readonly,
        )
        for s in OBSERVE + (MOTION if writable else ())
    }


def region(box, image):
    h, w = image.shape[:2]
    a, b, c, d = np.rint(np.array(box) * [w, h, w, h] / 1000).astype(int)
    if min(c - a, d - b) < 3:
        raise ValueError(
            "Expected an ordered xyxy region covering at least three pixels per axis"
        )
    return image[b:d, a:c]


def red_mask(rgb):
    import cv2

    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    return (((h < 12) | (h > 168)) & (s > 65) & (v > 45)).astype(np.uint8)


def candidates(rgb):
    import cv2

    mask = red_mask(rgb)
    h, w = mask.shape
    stats = cv2.connectedComponentsWithStats(mask, connectivity=8)[2]
    found = []
    for x, y, dx, dy, area in stats[1:]:
        if (
            min(dx, dy) < 6
            or max(dx, dy) > min(dx, dy) * 2
            or area < 50
            or area < 0.38 * dx * dy
            or area > h * w * 0.08
        ):
            continue
        box = (
            np.rint(np.array([x, y, x + dx, y + dy]) * 1000 / [w, h, w, h])
            .astype(int)
            .tolist()
        )
        found.append((int(area), box))
    return [box for _, box in sorted(found, reverse=True)[:32]]


def inside(box, roi):
    a, b, c, d = box
    x, y, u, v = roi
    return x <= (a + c) / 2 <= u and y <= (b + d) / 2 <= v


@dataclass
class Selection:
    box: list[int]
    frame: str
    version: int
    baseline: np.ndarray
    wrist: float
    basket: list[int] | None
    target: dict | None
    picked_version: int | None = None
    delivered: bool = False


class HarvestTools(ToolProvider):
    provider_id = "harvest"

    def __init__(self, episode, binding=None):
        self.episode = episode
        self.binding = binding
        self.selection = None

    def get_tools(self):
        specs = OBSERVE + (MOTION if self.binding is not None else ())
        return bind_tools(
            specs,
            provider_id=self.provider_id,
            handlers={s.name: getattr(self, s.name) for s in specs},
            invoke=self.episode.invoke,
        )

    def _capture(self):
        self.episode.require_active()
        return self.episode.env.capture(CaptureRequest())

    def _observe(self):
        m = self._capture()
        images = snapshot_images(
            self.episode.env, m, mirror=self.episode.artifact_mirror
        )
        meta = m["state"]["metadata"]
        output = ToolOutput(
            images=images,
            extra={
                "snapshot_id": m["snapshot_id"],
                "image_cameras": [i.name for i in images],
                "state_version": m["state_version"],
                "frame_id": meta["frame_id"],
                "attempt_number": meta.get("attempt_number"),
                "measured_close_reopen": meta.get("measured_close_reopen"),
                "source": meta.get("source", "station"),
            },
        )
        return output

    def inspect_attempt(self):
        return self._observe()

    @staticmethod
    def _features(output):
        views = {
            i.name: np.asarray(Image.open(BytesIO(i.data)).convert("RGB"))
            for i in output.images
            if i.name in ("cam0", "cam1")
        }
        wrist = region([250, 250, 750, 800], views["cam1"])
        return views["cam0"], float(red_mask(wrist).mean())

    def select_tomato(self, head_box=None, basket_box=None, fruit_id="F1"):
        self.selection = None
        out = self._observe()
        head, wrist = self._features(out)
        for box in (head_box, basket_box):
            if box is not None:
                region(box, head)
        boxes = [
            b
            for b in candidates(head)
            if (not head_box or inside(b, head_box))
            and (not basket_box or not inside(b, basket_box))
        ]
        data = out.extra
        data.update(candidates=boxes, selected=None, constraints=None)
        if not boxes:
            return out
        box = boxes[0]
        target = None
        if data["attempt_number"] is not None:
            target = {
                "fruit_id": fruit_id,
                "head_box": box,
                "attempt_number": data["attempt_number"],
                "observation_ref": data["frame_id"],
            }
        self.selection = Selection(
            box,
            data["frame_id"],
            data["state_version"],
            head,
            wrist,
            basket_box,
            target,
        )
        data.update(
            selected=box, fruit_id=fruit_id, constraints=target, basket_box=basket_box
        )
        return out

    def _verify(self, delivery):
        out = self._observe()
        d = out.extra
        d.update(verdict="unknown", reason="no_selection")
        s = self.selection
        if not s:
            return out
        head, wrist = self._features(out)
        d.update(reference_frame=s.frame, left_wrist_red_fraction=wrist)
        if (
            d["source"] == "recorded_rgb"
            or d["state_version"] <= s.version
            or np.array_equal(head, s.baseline)
        ):
            d.update(reason="no_independent_post_action_rgb")
            return out
        remaining = float(red_mask(region(s.box, head)).mean())
        d.update(target_red_fraction=remaining)
        if not delivery:
            if remaining >= 0.18:
                s.picked_version = None
                d.update(verdict="still_visible", reason="red_at_target")
            elif remaining < 0.05 and wrist > max(0.07, s.wrist + 0.04):
                s.picked_version = d["state_version"]
                d.update(
                    verdict="pick_supported",
                    reason="target_cleared_and_wrist_red_increased",
                )
            else:
                d.update(reason="insufficient_grasp_evidence")
        elif s.delivered:
            d.update(reason="already_reported")
        elif (
            not s.basket
            or s.picked_version is None
            or d["state_version"] <= s.picked_version
        ):
            d.update(reason="need_basket_and_prior_pick_then_motion")
        else:
            before, after = [
                len(candidates(region(s.basket, img))) for img in (s.baseline, head)
            ]
            d.update(
                basket_before=before, basket_after=after, reason="no_clear_release"
            )
            if after == before + 1 and wrist < 0.04 and remaining < 0.05:
                s.delivered = True
                d.update(
                    verdict="delivery_supported",
                    reason="one_more_basket_candidate_and_wrist_clear",
                )
        return out

    def verify_pick(self):
        return self._verify(False)

    def verify_delivery(self):
        return self._verify(True)

    def _submit(self, m, constraints):
        row = self.binding.measured_row(m, constraints)
        r = execute_prefix(
            self.episode, self.binding, [row], expected_state_version=m["state_version"]
        )
        ok = r.completed_samples == 1 and r.status == "completed" and not r.error
        detail = r.public()
        error = detail.pop("error")
        return ToolOutput(
            success=ok,
            error=None if ok else error or r.stop_reason,
            extra=detail,
            action=ActionOutcome(
                complete=ok,
                executed="unknown"
                if r.status == "unknown"
                else "some"
                if r.execution_started
                else "none",
            ),
        )

    def hold_right_hand(self):
        return self._submit(self._capture(), {"motion": "hold"})

    def roll_truss(
        self, direction, reviewed_frame=None, right_grasped=False, left_clear=False
    ):
        s = self.selection
        m = self._capture()
        meta = m["state"]["metadata"]
        if (
            not s
            or not s.target
            or reviewed_frame != s.frame
            or not (right_grasped and left_clear)
            or s.version != m["state_version"]
            or s.target["attempt_number"] != meta.get("attempt_number")
            or meta.get("source") == "recorded_rgb"
        ):
            return ToolOutput(
                extra={
                    "execution_status": "blocked",
                    "no_execution": True,
                    "executed_actions": 0,
                    "stop_reason": "requires_current_reviewed_grasp_clearance_and_measured_attempt",
                }
            )
        self.selection = None
        return self._submit(
            m, {"motion": "pivot", "direction": direction, "target": s.target}
        )
