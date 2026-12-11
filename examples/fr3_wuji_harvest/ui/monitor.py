"""Read local episode artifacts. Never run archived code or send environment requests."""

import time
from dataclasses import dataclass, field
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from PIL import Image

from uni_robot_agent.tools.fruit_vision import candidates
from uni_robot_agent.ui.web.reader import JsonLines, read_json

CAMERAS = ("cam0", "cam1", "cam2")
KEYS = (
    "observation/image",
    "observation/left_wrist_image",
    "observation/right_wrist_image",
)
TOOLS = {
    "list_skills": "查询技能",
    "read_skill": "读取技能",
    "capture_scene": "观察现场",
    "view_env_state": "读取状态",
    "select_tomato": "选择番茄",
    "inspect_attempt": "检查采摘尝试",
    "roll_truss": "旋转果串",
    "hold_right_hand": "保持当前姿态",
    "actor_act": "执行动作",
    "verify_pick": "核验采摘",
    "verify_delivery": "核验投放",
    "finish": "提交本轮结果",
}
VERDICTS = {
    "still_visible": "目标仍可见",
    "pick_supported": "疑似采摘",
    "delivery_supported": "疑似投放",
    "unknown": "证据不足",
}
REASONS = {
    "no_selection": "未选择目标",
    "no_independent_post_action_rgb": "缺少动作后新画面",
    "already_reported": "已记录过",
    "need_basket_and_prior_pick_then_motion": "缺少篮框或前序采摘证据",
}
MEDIA_ERRORS = (OSError, ValueError, KeyError, BadZipFile, EOFError, TypeError)


def load_views(path, live=False):
    with np.load(path, allow_pickle=False) as data:
        keys = CAMERAS if live else KEYS
        if not live and (
            data["observation/state"].shape != (54,)
            or not np.isfinite(data["observation/state"]).all()
        ):
            raise ValueError("需要 54 维关节状态")
        views = {}
        for i, key in enumerate(keys):
            arr = data[key]
            scale = 2 if live else 1
            if (
                arr.shape != ((400 if i == 0 else 480) // scale, 640 // scale, 3)
                or arr.dtype != np.uint8
            ):
                raise ValueError("相机数据尺寸或类型错误")
            views[CAMERAS[i]] = Image.fromarray(arr)
        stamp = float(data["stamp"]) if live else None
        return views, stamp


def proposal(image):
    try:
        return candidates(np.asarray(image))
    except ImportError:
        return None


def read_image(run, ref):
    path = (run / ref).resolve()
    if not path.is_relative_to(run.resolve()) or path.suffix.lower() not in (
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
    ):
        raise ValueError("无效的图像路径")
    with Image.open(path) as img:
        return img.convert("RGB")


def describe(name, out, success):
    if not success or out.get("error"):
        return "失败", "error"
    if out.get("execution_status") == "blocked":
        return "已拦截 · 未执行", "warn"
    if name == "select_tomato":
        return (
            f"已选 {out.get('fruit_id', '')} " if out.get("selected") else "无匹配目标"
        ), "ok"
    if name == "actor_act":
        execution = out.get("execution") or {}
        if execution.get("execution_uncertain"):
            return "执行状态未知", "warn"
        return f"{execution.get('acknowledged_commands', 0)} 条回执", "ok"
    if name.startswith("verify_"):
        verdict = out.get("verdict", "unknown")
        reason = REASONS.get(out.get("reason"))
        return (reason or VERDICTS.get(verdict, verdict)), (
            "warn" if verdict == "unknown" else "ok"
        )
    if name == "inspect_attempt":
        attempt = out.get("attempt_number")
        return (f"第 {attempt} 次尝试" if attempt else "无有效尝试记录"), "ok"
    return "已完成", "ok"


@dataclass
class View:
    lines: list = field(default_factory=list)
    images: dict = field(default_factory=dict)
    boxes: list | None = None
    selected: list | None = None
    fruit: str = ""
    picks: set = field(default_factory=set)
    deliveries: set = field(default_factory=set)
    failures: int = 0
    waiting: list = field(default_factory=list)
    selection_id: str = ""
    last_selection: dict | None = None
    current: str = ""
    review_id: str = ""

    def apply(self, event):
        self.review_id = ""
        name = event["tool_name"]
        stamp = time.strftime("%H:%M:%S", time.localtime(event["timestamp"]))
        uid = event["call_id"]
        if event["type"] == "ToolCall":
            self.waiting.append((uid, name, stamp))
            return
        self.waiting = [i for i in self.waiting if i[0] != uid]
        out = event.get("output") or {}
        detail, style = describe(name, out, event.get("success"))
        self.lines.append((stamp, name, detail, style))
        frames = {
            i["name"]: i["path"]
            for i in event.get("images") or []
            if i.get("name") in CAMERAS and i.get("path")
        }
        if frames:
            if frames.get("cam0") != self.images.get("cam0"):
                self.selected = self.boxes = None
            self.images = frames
        if style == "error":
            self.failures += 1
            return
        if name == "select_tomato":
            self.boxes = out.get("candidates", [])
            self.selected = out.get("selected")
            self.fruit = out.get("fruit_id", "")
            self.selection_id = uid if self.selected else ""
            self.last_selection = event if self.selected else None
        if self.selection_id and out.get("verdict") == "pick_supported":
            self.picks.add(self.selection_id)
        if self.selection_id and out.get("verdict") == "delivery_supported":
            self.deliveries.add(self.selection_id)
            self.review_id = self.selection_id


class EpisodeMonitor:
    def __init__(self, root):
        self.root = Path(root)
        self.reader = JsonLines(self.root / "trajectory.jsonl")
        self.steps = []
        self.code_key = None
        self.code = ""
        self.filename = ""

    def refresh(self):
        changed = self.reader.refresh()
        if changed:
            events = sorted(self.reader.records, key=lambda r: r.get("event_seq", 0))
            self.steps = [
                e
                for e in events
                if e.get("type") in ("ToolCall", "ToolResult")
                and e.get("tool_name") in TOOLS
            ]
        scratch = self.root / "scratch"
        try:
            scripts = [
                f
                for f in scratch.rglob("*.py")
                if f.is_file()
                and not f.is_symlink()
                and f.resolve().is_relative_to(scratch.resolve())
            ]
            if scripts:
                path = max(scripts, key=lambda f: f.stat().st_mtime_ns)
                key = (path, path.stat().st_mtime_ns)
                if key != self.code_key:
                    with path.open(encoding="utf8", errors="replace") as stream:
                        self.code = stream.read(150000)
                    self.code_key = key
                    self.filename = path.name
                    changed = True
        except OSError:
            pass
        return changed

    def view(self, limit=None):
        view = View()
        for e in self.steps[:limit]:
            view.apply(e)
        for _, name, stamp in view.waiting:
            view.current = name
            view.lines.append((stamp, name, "调用中", "active"))
        return view


def history(base):
    for path in sorted(base.glob("*/agent/*/trajectory.jsonl"), reverse=True):
        result = read_json(path.with_name("result.json"))
        config = result.get("config", {})
        device = (
            result.get("episode_identity", {})
            .get("metadata", {})
            .get("physical_hardware")
        )
        kind = (
            "未记录"
            if device is None
            else "录制回放"
            if not device
            else "真机只读"
            if result.get("tool_profile") == "readonly"
            else "真机执行"
        )
        status = (
            "中断 / 未结束"
            if not result
            else "运行异常"
            if result.get("error")
            else "未提交结果"
            if not result.get("agent_finished")
            else "回放验证通过"
            if read_json(path.with_name("replay_verification.json")).get("verified")
            is True
            else "回放已结束"
            if device is False
            else {None: "未核实", True: "任务成功", False: "任务失败"}[
                result.get("task_success")
            ]
        )
        yield (
            path.parent,
            (
                time.strftime(
                    "%Y-%m-%d  %H:%M:%S", time.localtime(path.stat().st_mtime)
                ),
                kind,
                config.get("interaction_mode", "—"),
                status,
            ),
        )
