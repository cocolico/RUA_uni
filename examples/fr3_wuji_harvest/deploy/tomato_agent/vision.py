"""Local Qwen subprocess. Only pixels, observation times and task history enter here."""

import base64
import io
import json
import os
from pathlib import Path
import select
import sys
import time

if __package__:
    from . import attempt_vision
else:
    import attempt_vision

TASK = """You observe a real dual-arm tomato harvest. The right hand holds one truss; the left picks and deposits individual fruit in the LEFT basket. Only a bare truss belongs back on the RIGHT plate, with right hand released. Never count a fallen fruit as delivered. Never abandon the final attached fruit. Images are chronological, head/left wrist/right wrist at each time. Use all views and history; occlusion means unknown. Output one JSON object:
{"event":"working|stalled|miss|wrong_target|carrying|deposited|dropped|bare|finished|uncertain","remaining":"fruit|bare|unknown","left_clear":true,"right_holding":true,"candidate":3,"fruit_id":"F1","target_check":"intended|failed_same_attached|unconfirmed","next":"watch|roll_plus|roll_minus|pick","evidence":"brief visual reason"}
Choose exactly one value per field. The last image is a numbered sheet of crops from the latest head image. Each yellow circle marks one red region. Choose its integer candidate number only if the object inside the circle is an ATTACHED tomato on the truss held by the right hand. Cross-check the wrist views. Reject red wires, objects on the table, in the basket or on the plate. If uncertain use candidate null and fruit_id null. Numbers identify this image only. Reuse the ID of the same physical fruit; retain deferred identities. left_clear means left hand withdrawn from the fruit and stem with clearance for small roll. 'carrying' exclusively means the LEFT hand is visibly carrying a detached fruit toward the basket. A right hand holding a truss is not carrying a detached fruit. If any left finger is contacting the fruit or stem, left_clear is false. Distinguish reaching from a real failed grasp followed by withdrawal. 'stalled' requires persistent lack of progress. 'deposited' requires release INTO the basket, 'finished' requires clearly bare stem on the right plate and right hand released, visible in multiple views. When control is held, choose a small roll if stem orientation obstructs detachment, and pick only if left approach has space. roll_plus/minus are opposite rotations about right tool longitudinal axis. Choose one changed approach after failure before deferring, return to deferred fruit when accessible. Do not invent a fruit or a release from absence alone.
On a regular review use target_check "intended" only when the selected attached fruit is identifiable as the fruit the left hand is actually aiming for or the existing assigned picking target. Otherwise use "unconfirmed". If present, a cyan outline on the head views shows the last known location of the intended fruit. A head_box is [left, top, right, bottom] on a 0–1000 head-image scale. Always verify physical identity across views; the outline can be empty or cover a different fruit.
An attempt_review has three chronological sets of head, left wrist and right wrist frames: before closing, at closest pinch and after reopening. Use target_check "failed_same_attached" and event "miss" only if the left hand visibly tried the referenced fruit, withdrew empty and that same fruit is still attached. Judge only this attempt. Finger motion, elapsed time or a previous miss cannot establish this outcome. For a different target, a delivery, a drop or an obscured release use "unconfirmed". On a confirmed miss, recommend a bounded roll or a targeted pick if the current views support it, even in native mode. Choose "watch" if you cannot justify either action."""


def mark_reference(head, box):
    from PIL import ImageDraw

    w, h = head.size
    x, y, z, t = [round(value * extent / 1000) for value, extent in zip(box, (w, h, w, h), strict=True)]
    marked = head.copy()
    ImageDraw.Draw(marked).rectangle(
        (max(0, x - 4), max(0, y - 4), min(w - 1, z + 4), min(h - 1, t + 4)),
        outline=(20, 220, 240), width=2,
    )
    return marked


def checked(row):
    events = {
        "working",
        "stalled",
        "miss",
        "wrong_target",
        "carrying",
        "deposited",
        "dropped",
        "bare",
        "finished",
        "uncertain",
    }
    if (
        not isinstance(row, dict)
        or row.get("event") not in events
        or row.get("remaining") not in {"fruit", "bare", "unknown"}
    ):
        raise ValueError("invalid visual event")
    if any(type(row.get(k)) is not bool for k in ("left_clear", "right_holding")):
        raise ValueError("invalid hand evidence")
    if row.get("next") not in {
        "watch",
        "roll_plus",
        "roll_minus",
        "pick",
    } or not isinstance(row.get("evidence"), str):
        raise ValueError("invalid plan")
    box, fruit = row["target"], row["fruit_id"]
    if box is None:
        if fruit is not None:
            raise ValueError("unlocalized fruit")
    else:
        import re

        if (
            not isinstance(box, list)
            or len(box) != 4
            or any(type(v) is not int or not 0 <= v <= 1000 for v in box)
            or not box[0] < box[2]
            or not box[1] < box[3]
            or not isinstance(fruit, str)
            or not re.fullmatch(r"F[1-9][0-9]{0,2}", fruit)
        ):
            raise ValueError("invalid head-image target")
    return row


def regular_result(raw, boxes, reference=None):
    """Keep usable observations, without turning malformed replies into motion authority."""
    try:
        row = json.loads(raw.removeprefix("```json").removesuffix("```").strip())
        if not isinstance(row, dict):
            raise ValueError("expected a visual object")
        candidate = row.pop("candidate")
        relation = row.pop("target_check", "unconfirmed")
        if candidate is not None and (type(candidate) is not int or candidate not in boxes):
            raise ValueError("unknown fruit candidate")
        repairs = []
        if row.get("event") == "watch":
            row.update(event="uncertain", next="watch")
            relation = "unconfirmed"
            repairs.append("watch_is_observation_only")
        box = boxes.get(candidate)
        if "fruit_id" not in row or (row["fruit_id"] is None and box is not None):
            if (reference and box is not None and reference.get("head_box") is not None
                    and attempt_vision.same_box(reference["head_box"], box)):
                row["fruit_id"] = reference["fruit_id"]
            else:
                box = row["fruit_id"] = None
                row["next"], relation = "watch", "unconfirmed"
            repairs.append("missing_identity")
        row["target"] = box
        result = {"answer": checked(row), "candidate": candidate, "candidates": boxes,
                  "target_check": relation if relation == "intended" else "unconfirmed"}
        if repairs:
            result.update(normalized=repairs, raw=raw)
        return result
    except (TypeError, ValueError, KeyError) as exc:
        return {"invalid": str(exc), "raw": raw, "candidates": boxes}


def candidate_sheet(head):
    """Propose red fruit centers; neighbouring peaks can represent touching fruit."""
    import cv2
    import numpy as np
    from PIL import Image

    image = np.asarray(head)
    h, w = image.shape[:2]
    hue, sat, val = cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2HSV))
    mask = np.uint8(((hue < 13) | (hue > 166)) & (sat > 68) & (val > 40))
    d = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    maxima = np.uint8(
        (d >= 3.4) & (d >= cv2.dilate(d, np.ones((9, 9), np.uint8)) - 0.01)
    )
    n, labels = cv2.connectedComponents(maxima)
    points = []
    for k in range(1, n):
        ys, xs = np.nonzero(labels == k)
        i = np.argmax(d[ys, xs])
        y, x = int(ys[i]), int(xs[i])
        r = int(np.ceil(d[y, x]))
        if 3 <= r <= 28:
            points.append((x, y, r))
    # Very busy scenes are ambiguous. Never silently renumber or select another fruit.
    if not points or len(points) > 28:
        return {}, None
    points.sort(key=lambda p: (p[1] // 24, p[0]))
    boxes = {}
    tiles = np.zeros(((len(points) + 3) // 4 * 116, 4 * 120, 3), np.uint8)
    for i, (x, y, r) in enumerate(points, 1):
        x1, y1, x2, y2 = (
            max(0, x - r),
            max(0, y - r),
            min(w, x + r + 1),
            min(h, y + r + 1),
        )
        boxes[i] = (
            np.rint(np.array([x1 / w, y1 / h, x2 / w, y2 / h]) * 1000)
            .astype(int)
            .tolist()
        )
        reach = max(38, 4 * r)
        pad = cv2.copyMakeBorder(
            image, reach, reach, reach, reach, cv2.BORDER_REPLICATE
        )
        crop = cv2.resize(pad[y : y + 2 * reach + 1, x : x + 2 * reach + 1], (116, 92))
        a, b = divmod(i - 1, 4)
        tile = tiles[a * 116 : (a + 1) * 116, b * 120 : b * 120 + 116]
        tile[:92] = crop
        cv2.circle(
            tile,
            (58, 46),
            max(5, round(50 * r / reach)),
            (255, 235, 12),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            tile,
            str(i),
            (48, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return boxes, Image.fromarray(tiles)


class YieldToPolicy:
    """Pause between decoder steps while the local Pi05 request is in flight."""

    def __init__(self, fd):
        self.fd = fd
        self.parent = os.getppid()
        self.paused_s = 0.0
        self.first_token_at = None

    def wait(self):
        if self.fd is None or not select.select([self.fd], [], [], 0)[0]:
            return
        began = time.monotonic()
        while select.select([self.fd], [], [], 0)[0]:
            if os.getppid() != self.parent:
                raise EOFError("Policy client exited during visual inference")
            time.sleep(0.002)
        self.paused_s += time.monotonic() - began

    def __call__(self, input_ids, scores):
        if self.first_token_at is None:
            self.first_token_at = time.monotonic()
        self.wait()
        return scores


def main():
    os.setpriority(os.PRIO_PROCESS, 0, max(5, os.getpriority(os.PRIO_PROCESS, 0)))
    gate = YieldToPolicy(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    from PIL import Image
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if __package__:
        from .vision_projection import use_packed_patch_projection
    else:
        from vision_projection import use_packed_patch_projection

    torch.set_num_threads(min(2, len(os.sched_getaffinity(0))))
    torch.set_num_interop_threads(1)
    print(f"Qwen CPUs {sorted(os.sched_getaffinity(0))}, nice {os.getpriority(os.PRIO_PROCESS, 0)}",
          file=sys.stderr, flush=True)
    path = Path(sys.argv[1]).resolve(strict=True)
    opts = dict(local_files_only=True, trust_remote_code=False)
    processor = AutoProcessor.from_pretrained(path, **opts)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        path,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        **opts,
    ).eval()
    packed_projection = use_packed_patch_projection(model)
    print(f"Qwen packed image projection {packed_projection}", file=sys.stderr, flush=True)
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        request_started = time.monotonic()
        packet = json.loads(line)
        content = [
            {"type": "text", "text": json.dumps(packet["context"], ensure_ascii=False)}
        ]
        images = []
        for row in packet["views"]:
            content += [
                {"type": "text", "text": f"{row['view']} t={row['stamp']:.3f}"},
                {"type": "image"},
            ]
            images.append(
                Image.open(
                    io.BytesIO(base64.b64decode(row["jpg"], validate=True))
                ).convert("RGB")
            )
        heads = [im for im, row in zip(images, packet["views"], strict=True) if row["view"] == "head"]
        boxes, sheet = candidate_sheet(heads[-1])
        context = packet["context"]
        audit, held = context.get("attempt_review"), context.get("held_target")
        retry = context.get("retry_check")
        focused = audit is not None or held is not None or retry is not None
        reference = held or retry or audit or context.get("tracked_fruit")
        prompt = TASK
        if context.get("actor_review"):
            prompt += (" The executor settled after a bounded picking phase. Use the fresh views to check the "
                       "assigned fruit and the left hand now. The tool receipt confirms motion only. Report "
                       "carrying, an observed basket release, or a drop when visible. For the same attached "
                       "fruit report intended and pick if another left approach is justified. Recommend a roll "
                       "only with visible clearance and permission to move the right hand; use watch if uncertain.")
        if focused:
            box = reference["head_box"]
            fruit = reference.get("fruit_id") or context.get("new_fruit_id")
            key = (attempt_vision.locate_held(boxes, box) if held is not None or retry is not None
                   else attempt_vision.propose(heads, boxes, box))
            if retry is not None and key is not None:
                # The reference fruit must have one compatible candidate in each new head view.
                earlier_boxes, _ = candidate_sheet(heads[-2])
                if attempt_vision.locate_held(earlier_boxes, boxes[key]) is None:
                    key = None
            if key is None:
                result = attempt_vision.verdict("C", None, None, fruit, held is not None or retry is not None)
                if retry is not None:
                    result["focused_review"] = "retry_check"
                result.update(review_reason="no_unique_visible_motion_target" if audit is not None else "target_not_relocated",
                              candidates=boxes)
                print(json.dumps(result), flush=True)
                continue
            box = boxes[key]
            prompt = attempt_vision.HELD_QUESTION if held is not None else attempt_vision.ATTEMPT_QUESTION
            if retry is not None:
                prompt = attempt_vision.RETRY_QUESTION
            content[0] = {"type": "text", "text": "Synchronized views, in chronological order."}
            content.extend([{"type":"text","text":"Enlarged head views in the same order. Cyan marks only the target."},
                            {"type":"image"}])
            images.append(attempt_vision.closeups(heads, box))
        elif reference:
            images = [
                mark_reference(im, reference["head_box"]) if row["view"] == "head" else im
                for im, row in zip(images, packet["views"], strict=True)
            ]
        if not focused and sheet is not None:
            content += [
                {
                    "type": "text",
                    "text": "Latest head camera candidate crops. Select only an attached fruit in its yellow circle.",
                },
                {"type": "image"},
            ]
            images.append(sheet)
        elif not focused:
            content.append(
                {
                    "type": "text",
                    "text": "No reliably separable head candidates. Use candidate null and fruit_id null.",
                }
            )
        text = processor.apply_chat_template(
            [{"role": "system", "content": prompt}, {"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        gate.first_token_at = None
        gate.paused_s = 0.0
        inputs = processor(
            text=[text],
            images=images,
            return_tensors="pt",
            images_kwargs={"min_pixels": 4096, "max_pixels": 131072},
        )
        prepared = time.monotonic()
        gate.wait()
        inputs = inputs.to("cuda:0")
        with torch.inference_mode():
            ids = model.generate(**inputs, do_sample=False, max_new_tokens=8 if focused else 220, logits_processor=[gate])[
                0, inputs.input_ids.shape[-1] :
            ]
        raw = processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
        if focused:
            result = attempt_vision.verdict(raw, key, box, fruit, held is not None or retry is not None)
            if retry is not None:
                result["focused_review"] = "retry_check"
            result["candidates"] = boxes
        else:
            result = regular_result(raw, boxes, reference)
        result["yielded_to_policy_s"] = round(gate.paused_s, 3)
        result["preprocess_s"] = round(prepared - request_started, 3)
        result["decode_s"] = round(time.monotonic() - prepared, 3)
        result["tokens"] = ids.shape[0]
        result["first_token_s"] = round(gate.first_token_at - prepared, 3) if gate.first_token_at else None
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
