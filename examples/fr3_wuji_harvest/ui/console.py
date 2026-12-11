"""Single-task desktop workspace for the FR3/Wuji deployment."""

import json
import os
import queue
import signal
import subprocess
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from dialogs import PATHS, advanced, settings, show_history
from monitor import (
    MEDIA_ERRORS,
    EpisodeMonitor,
    View,
    load_views,
    proposal,
    read_image,
    read_json,
)
from processes import KINDS, MODES, NAMES, Supervisor
from widgets import (
    BG,
    FONT,
    GREEN,
    INK,
    LINE,
    MINT,
    MONO,
    NAVY,
    RED,
    SUB,
    WHITE,
    Cameras,
    Code,
    Feed,
    button,
    card,
    label,
    logo,
)

HARVEST = "Pick tomatoes from the truss into the left basket, then return and release the empty truss."
OBSERVE = (
    "Inspect the three camera views. Report visible tomatoes and describe both hands."
)
SMOKE = "验证选果、保持、动作和结果核验流程，仅执行两步虚拟 Pi05 动作。"


class Console:
    def __init__(self, root):
        self.root = root
        root.title("番茄采摘工作台   /   Uni-Robot-Agent")
        root.geometry(
            f"{min(1280, root.winfo_screenwidth() - 32)}x{min(884, root.winfo_screenheight() - 80)}"
        )
        root.minsize(1010, 675)
        root.configure(bg=BG)
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "Treeview",
            font=(FONT, 10),
            rowheight=32,
            background=WHITE,
            fieldbackground=WHITE,
            borderwidth=0,
        )
        style.configure(
            "Treeview.Heading", font=(FONT, 10, "bold"), background=BG, foreground=SUB
        )
        style.map(
            "Treeview",
            background=[("selected", MINT)],
            foreground=[("selected", GREEN)],
        )
        for orientation in ("Vertical", "Horizontal"):
            style.configure(
                orientation + ".TScrollbar",
                arrowsize=10,
                background="#becdd5",
                troughcolor="#e8eef1",
                borderwidth=0,
            )
        self.events = queue.Queue()
        self.supervisor = Supervisor(lambda *e: self.events.put(e), self.confirm)
        self.prefs = settings()
        self.kind = tk.StringVar(value=KINDS[0])
        self.task = tk.StringVar(value=HARVEST)
        self.instructions = [HARVEST, OBSERVE, HARVEST]
        self.busy = self.stopping = self.closing = self.historical = self.playing = (
            False
        )
        self.states = dict.fromkeys(("planner", "policy", "actor", "env"), "未启动")
        self.monitor = self.directory = None
        self.mode = MODES[0]
        self.notes = []
        self.view = View()
        self.images = {}
        self.source = ""
        self.stamp = self.last_preview = self.started = None
        self.preview_snapshot = False
        self.log_lines = []
        self.log = None
        self.op = None
        self.status = tk.StringVar(value="等待启动")
        self.build()
        self.apply_settings()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(70, self.poll)
        root.after(250, self.update_view)

    def build(self):
        head = tk.Frame(self.root, bg=NAVY, padx=22, pady=12)
        head.pack(fill="x")
        logo(head).pack(side="left", padx=(0, 9))
        label(head, "番茄采摘工作台", 15, WHITE, True).pack(side="left")
        label(head, "    /    FR3  ×  Wuji", 10, "#9bb9c8").pack(side="left")
        self.nav = []
        for title, cmd in (
            ("高级设置", lambda: advanced(self)),
            ("详细日志", self.logs),
            ("历史记录", lambda: show_history(self)),
        ):
            b = button(head, title, cmd, "nav", pady=5)
            b.pack(side="right", padx=(8, 0))
            self.nav.append(b)
        main = tk.Frame(self.root, bg=BG)
        main.pack(fill="both", expand=True, padx=20, pady=(13, 14))
        main.columnconfigure(0, weight=1)
        main.rowconfigure(2, weight=12, minsize=180)
        main.rowconfigure(4, weight=10, minsize=150)

        self.launch_panel = card(main, padx=15, pady=11)
        self.launch_panel.grid(row=0, column=0, sticky="ew")
        panel = self.launch_panel
        panel.columnconfigure(1, weight=1)
        switch = tk.Frame(panel, bg=BG, padx=3, pady=3)
        switch.grid(row=0, column=0, sticky="w")
        self.modes = []
        for i, kind in enumerate(KINDS):
            b = button(switch, kind, lambda idx=i: self.switch(idx), padx=16, pady=4)
            b.pack(side="left")
            self.modes.append(b)
        self.profile = label(panel, "", 9, SUB)
        self.profile.grid(row=0, column=1, sticky="w", padx=13)
        self.start_button = button(
            panel, "▶  启动任务", self.start, "primary", size=11, padx=28, pady=8
        )
        self.start_button.grid(row=0, column=2, sticky="e")
        self.stop_button = button(
            panel, "■  停止任务", self.stop, "danger", size=11, padx=21, pady=8
        )
        self.stop_button.grid(row=0, column=3, sticky="e", padx=(10, 0))
        taskrow = tk.Frame(panel, bg=WHITE)
        taskrow.grid(row=1, columnspan=4, sticky="ew", pady=(10, 0))
        self.task_title = label(taskrow, "任务指令", 10, SUB, True)
        self.task_title.pack(side="left", padx=(1, 12))
        self.toggle = button(
            taskrow, "自定义任务", self.toggle_fixed, "text", pady=3, padx=6
        )
        self.task_box = tk.Entry(
            taskrow,
            relief="flat",
            textvariable=self.task,
            font=(FONT, 10),
            bg=WHITE,
            readonlybackground="#f5f8f9",
            fg=INK,
            highlightbackground=LINE,
            highlightcolor=GREEN,
            highlightthickness=1,
        )
        self.task_box.pack(side="left", fill="x", expand=True, ipady=5)

        self.history_bar = card(main, padx=13, pady=9)
        self.history_title = label(self.history_bar, "", 11, bold=True)
        self.history_title.pack(side="left")
        button(self.history_bar, "返回工作台", self.leave_history, "primary").pack(
            side="right"
        )
        self.review_button = button(self.history_bar, "人工核验", self.review)
        self.review_button.pack(side="right", padx=8)
        self.play_button = button(self.history_bar, "▶ 播放", self.play)
        self.play_button.pack(side="left", padx=12)
        self.position = label(self.history_bar, "", 9, SUB, width=9)
        self.position.pack(side="right")
        self.slider = tk.Scale(
            self.history_bar,
            orient="horizontal",
            from_=0,
            to=1,
            resolution=1,
            showvalue=False,
            highlightthickness=0,
            bg=WHITE,
            troughcolor=BG,
            activebackground=GREEN,
            sliderlength=16,
            width=12,
            bd=0,
            command=self.seek,
        )
        self.slider.pack(side="left", fill="x", expand=True, padx=(0, 10))
        self.slider.bind("<ButtonPress-1>", lambda _: self.pause())

        row = tk.Frame(main, bg=BG)
        row.grid(row=1, column=0, sticky="ew", pady=(8, 7))
        self.status_label = label(row, "", 10, GREEN, True, textvariable=self.status)
        self.status_label.pack(side="left")
        self.timer = label(row, "", 9, SUB)
        self.timer.pack(side="left", padx=(8, 0))
        self.badges = {}
        for name in reversed(self.states):
            badge = label(row, "", 9, SUB)
            badge.pack(side="right", padx=(14, 0))
            self.badges[name] = badge
        self.cams = Cameras(main)
        self.cams.panel.grid(row=2, column=0, sticky="nsew")
        mid = tk.Frame(main, bg=BG)
        mid.grid(row=3, column=0, sticky="ew", pady=(8, 11))
        row = tk.Frame(mid, bg=BG)
        row.pack(fill="x", pady=(0, 8))
        self.caption = label(row, "", 9, SUB)
        self.caption.pack(side="left")
        self.snap = button(
            row, "选果快照", self.toggle_snapshot, padx=7, pady=1, size=9
        )
        self.legend = label(row, "", 9, SUB)
        self.legend.pack(side="right")
        counters = card(mid, pady=7)
        counters.pack(fill="x")
        self.numbers = []
        for i, (t, color) in enumerate(
            [
                ("当前候选", INK),
                ("疑似采摘", INK),
                ("疑似投放", INK),
                ("人工确认", GREEN),
                ("工具失败", RED),
            ]
        ):
            if i:
                tk.Frame(counters, bg=LINE, width=1).pack(side="left", fill="y", pady=3)
            box = tk.Frame(counters, bg=WHITE)
            box.pack(side="left", expand=True)
            label(box, t, 10, SUB).pack(side="left", padx=(0, 14))
            num = label(box, "—", 15, color, True)
            num.pack(side="left")
            self.numbers.append(num)
        bottom = tk.Frame(main, bg=BG)
        bottom.grid(row=4, column=0, sticky="nsew")
        bottom.rowconfigure(0, weight=1)
        bottom.columnconfigure(0, weight=11, uniform="panels")
        bottom.columnconfigure(1, weight=10, uniform="panels")
        self.feed = Feed(bottom)
        self.feed.panel.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.code = Code(
            bottom,
            lambda: self.open_dir(
                self.monitor.root if self.monitor else self.supervisor.output
            ),
        )
        self.code.panel.grid(row=0, column=1, sticky="nsew", padx=(6, 0))

    @property
    def index(self):
        return KINDS.index(self.kind.get())

    @property
    def fixed(self):
        return self.index == 0 and self.prefs["fixed"]

    def apply_settings(self):
        self.supervisor.paths = {
            "RUA_UI_" + k: self.prefs[k]
            for k, (_, env) in PATHS.items()
            if self.prefs[k] and self.prefs[k] != os.getenv(env)
        }
        self.supervisor.limit = self.prefs["limit"]
        self.supervisor.preview = self.prefs["preview"]
        self.cams.annotation = self.prefs["boxes"]
        self.cams.visible = self.prefs["preview"]
        self.mode = self.prefs["mode"]
        self.switch(self.index, reset=True)

    def toggle_fixed(self):
        self.prefs["fixed"] = not self.prefs["fixed"]
        self.switch(0, reset=True)

    def switch(self, idx, reset=False):
        if self.busy or self.stopping or self.historical:
            return
        if not reset and self.supervisor.active("env"):
            return
        if self.task_box.cget("state") == "normal":
            self.instructions[self.index] = self.task.get()
        self.kind.set(KINDS[idx])
        for i, b in enumerate(self.modes):
            b.configure(
                bg=(GREEN if i != 2 else RED) if i == idx else BG,
                fg=WHITE if i == idx else SUB,
            )
        self.toggle.pack_forget()
        if idx == 0:
            self.toggle.configure(text="自定义任务" if self.fixed else "固定验证")
            self.toggle.pack(side="right", padx=(9, 0))
        self.task_title.configure(text="固定验证" if self.fixed else "任务指令")
        self.task.set(
            (
                SMOKE
                if self.mode == MODES[0]
                else "直接调用 Pi05，核对两步虚拟动作及执行回执。"
            )
            if self.fixed
            else self.instructions[idx]
        )
        self.start_button.configure(bg=RED if idx == 2 else GREEN)
        strategy = "Code as Policy" if self.mode == MODES[0] else "Tool Calling"
        self.profile.configure(
            text=f"{strategy}   /   " + ("只读" if idx == 1 else "Hybrid")
        )
        self.clear_view()
        self.status_label.configure(fg=RED if idx == 2 else GREEN)
        self.status.set(("回放待机", "只读待机", "真机待机 · 需要现场确认")[idx])
        self.note(
            (
                "录制回放不连接真机。首次启动需等待模型预热。",
                "只读取传感器，不下发运动。",
                "物理控制器将在确认后启动。软件停止不能替代急停。",
            )[idx]
        )
        self.lock()

    def clear_view(self):
        self.view = View()
        self.notes = []
        self.monitor = self.directory = self.stamp = self.last_preview = None
        self.preview_snapshot = False
        self.images = {}
        self.source = ""
        self.initial_boxes = None
        self.record_error = ""
        self.last_images = {}
        self.confirmed = set()
        self.timer.configure(text="")
        if not self.historical and self.index == 0:
            try:
                path = Path(self.prefs["record"]).expanduser()
                self.images, _ = load_views(path)
                self.source = "录制帧  ·  " + path.name
                self.initial_boxes = proposal(self.images["cam0"])
            except MEDIA_ERRORS:
                self.record_error = (
                    "请在高级设置中选择有效的三路 RGB 与 54 维状态录制文件"
                )
                self.source = self.record_error
        self.code.show("", "", self.mode)
        self.present()

    def note(self, msg, tag="note"):
        self.notes.append((time.strftime("%H:%M:%S"), msg, tag))
        self.feed.show(self.notes, self.view)

    def lock(self):
        busy = self.busy or self.stopping
        env = self.supervisor.active("env")
        for b in self.modes + [self.toggle]:
            b.configure(state="disabled" if busy or env else "normal")
        self.task_box.configure(state="readonly" if busy or self.fixed else "normal")
        self.start_button.configure(state="disabled" if busy else "normal")
        self.stop_button.configure(
            state="normal" if (self.busy or env) and not self.stopping else "disabled"
        )
        self.nav[0].configure(state="disabled" if busy or self.historical else "normal")
        self.nav[2].configure(state="disabled" if busy or env else "normal")
        self.paint_states()

    def paint_states(self):
        for n, b in self.badges.items():
            state = self.states[n]
            color = (
                GREEN
                if state == "已就绪"
                else "#98540a"
                if state in ("启动中", "停止中")
                else RED
                if state.startswith("退出 ")
                else SUB
            )
            b.configure(
                text="" if self.historical else f"●  {NAMES[n]}  {state}", fg=color
            )

    def confirm(self, op):
        reply = queue.Queue()
        self.events.put(("confirm", op, reply))
        while not self.supervisor.cancel.is_set():
            try:
                return reply.get(timeout=0.2)
            except queue.Empty:
                pass
        return False

    def start(self, op=None):
        if self.busy or self.stopping or self.historical:
            return
        op = op or ("smoke" if self.fixed else "run")
        if op in ("run", "smoke", "env"):
            if op == "run" and not self.task.get().strip():
                self.status.set("请填写任务指令")
                return
            if not self.supervisor.active("env"):
                self.clear_view()
            if self.record_error:
                self.status.set("录制文件不可用")
                self.note(self.record_error, "error")
                return
        if op == "env" and self.fixed:
            self.toggle_fixed()
        self.busy = True
        self.op = op
        self.started = time.monotonic()
        self.supervisor.cancel.clear()
        self.lock()
        args = (
            op,
            self.index,
            self.mode,
            self.prefs["record"],
            self.task.get().strip(),
            self.prefs["cameras"],
        )
        self.status_label.configure(fg=GREEN)
        self.status.set("正在准备")
        self.note("开始" + NAMES.get(op, "服务操作"), "active")

        def work():
            try:
                self.supervisor.execute(*args)
                msg = {
                    "smoke": "回放验证通过",
                    "run": "任务已结束",
                    "env": "环境已就绪",
                    "test": "离线测试通过",
                    "check": "工位检查通过",
                }.get(op, "操作完成")
                self.events.put(("done", op, msg))
            except InterruptedError:
                self.events.put(("done", op, "已取消"))
            except Exception as exc:  # noqa: BLE001 - deliver worker errors to the UI
                self.events.put(("error", op, str(exc)))

        threading.Thread(target=work, daemon=True).start()

    def stop(self, all_services=False):
        if self.stopping:
            return
        self.stopping = True
        self.supervisor.cancel.set()
        self.status.set("正在停止全部服务" if all_services else "正在停止任务")
        self.lock()

        def cleanup():
            try:
                if all_services:
                    self.supervisor.stop_all()
                else:
                    self.supervisor.stop_task()
                self.events.put(
                    (
                        "stopped",
                        "all" if all_services else "task",
                        "全部已停止" if all_services else "任务已停止",
                    )
                )
            except Exception as exc:  # noqa: BLE001 - keep window open on cleanup failure
                self.events.put(("stop_error", "", str(exc)))

        threading.Thread(target=cleanup, daemon=True).start()

    def close(self):
        self.closing = True
        self.stop(True)

    def open_dir(self, path):
        if Path(path).is_dir():
            subprocess.Popen(["xdg-open", str(path)])
        else:
            self.status.set("目录尚未创建")

    def logs(self):
        if self.historical:
            self.history_logs()
            return
        if self.log and self.log.winfo_exists():
            self.log.winfo_toplevel().lift()
            return
        win = tk.Toplevel(self.root, bg=BG)
        win.title("详细日志  ·  当前工作台")
        win.geometry("920x560")
        top = tk.Frame(win, bg=BG, pady=9, padx=12)
        top.pack(fill="x")
        button(top, "服务日志目录", lambda: self.open_dir(self.supervisor.logs)).pack(
            side="right"
        )
        button(
            top,
            "本轮运行目录",
            lambda: self.open_dir(
                self.monitor.root if self.monitor else self.supervisor.output
            ),
        ).pack(side="right", padx=8)
        label(top, "终端输出", 11, bold=True).pack(side="left")
        self.log = ScrolledText(
            win,
            bg=NAVY,
            fg="#d6ebf4",
            font=(MONO, 10),
            wrap="word",
            padx=12,
            pady=8,
            bd=0,
        )
        self.log.pack(fill="both", expand=True)
        self.log.insert("end", "".join(self.log_lines))
        self.log.see("end")
        self.log.configure(state="disabled")
        win.protocol("WM_DELETE_WINDOW", win.destroy)

    def history_logs(self):
        run = self.monitor.root
        win = tk.Toplevel(self.root, bg=BG)
        win.title("历史任务日志")
        win.geometry("920x560")
        top = tk.Frame(win, bg=BG, pady=9, padx=12)
        top.pack(fill="x")
        button(top, "打开运行目录", lambda: self.open_dir(run)).pack(side="right")
        label(top, "任务指令与工具回执", 11, bold=True).pack(side="left")
        output = ScrolledText(
            win,
            bg=NAVY,
            fg="#d6ebf4",
            font=(MONO, 10),
            wrap="word",
            padx=12,
            pady=10,
            bd=0,
        )
        output.pack(fill="both", expand=True)
        result = read_json(run / "result.json")
        output.insert(
            "end",
            "任务指令\n"
            + result.get("instruction", "")
            + "\n\nAgent 报告\n"
            + (result.get("agent_message") or "无报告")
            + "\n",
        )
        for event in self.monitor.steps:
            if event["type"] == "ToolResult":
                output.insert(
                    "end",
                    "\n"
                    + event["tool_name"]
                    + "\n"
                    + json.dumps(event.get("output"), ensure_ascii=False, indent=2)
                    + "\n",
                )
        output.configure(state="disabled")

    def append_logs(self, lines):
        if not lines:
            return
        self.log_lines.extend(lines)
        self.log_lines = self.log_lines[-3000:]
        if self.log and self.log.winfo_exists():
            w = self.log
            end = w.yview()[1] > 0.98
            w.configure(state="normal")
            w.insert("end", "".join(lines))
            if int(w.index("end-1c").split(".")[0]) > 3500:
                w.delete("1.0", "601.0")
            if end:
                w.see("end")
            w.configure(state="disabled")

    def poll(self):
        lines = []
        for _ in range(240):
            try:
                event, name, msg = self.events.get_nowait()
            except queue.Empty:
                break
            if event == "log":
                lines.append(f"[{NAMES.get(name, name)}] {msg}\n")
            elif event == "state":
                if name in self.states:
                    self.states[name] = msg
                    self.paint_states()
                    if msg == "已就绪":
                        self.note(NAMES[name] + " 已就绪", "ok")
                    if msg.startswith("退出 "):
                        self.note(f"{NAMES[name]} 异常退出，请检查日志", "error")
                    if name == "env" and not self.busy:
                        self.lock()
            elif event == "stage":
                self.status.set(msg)
                self.note(msg, "active")
            elif event == "confirm":
                if self.stopping or self.closing:
                    msg.put(False)
                else:
                    self.status.set("等待真机确认")
                    msg.put(
                        messagebox.askyesno(
                            "确认启用真机",
                            "物理控制器将启动并保持当前姿态。"
                            + (
                                "\nAgent 将控制双臂和灵巧手。\n" + self.task.get()
                                if name == "run"
                                else ""
                            )
                            + "\n\n请确认现场有人监护、工作区已清空、硬件急停可用。",
                            default="no",
                            icon="warning",
                            parent=self.root,
                        )
                    )
            elif event == "path":
                self.directory = Path(msg)
                lines.append(f"[运行目录] {msg}\n")
            else:
                if event.startswith("stop"):
                    self.stopping = False
                    if event == "stop_error":
                        self.closing = False
                    elif self.closing and name == "task":
                        self.stop(True)
                        continue
                else:
                    self.busy = False
                    self.started = None
                    try:
                        self.refresh_episode()
                    except MEDIA_ERRORS as exc:
                        self.note(f"读取结果失败 · {str(exc)[:40]}", "warn")
                if event == "error" or event == "stop_error":
                    lines.append("[错误] " + msg + "\n")
                    self.note(msg[:54], "error")
                if not self.stopping:
                    self.status.set(msg[:36])
                    self.status_label.configure(fg=RED if "error" in event else GREEN)
                if not self.stopping and not self.busy:
                    if self.closing:
                        self.root.destroy()
                        return
                    self.lock()
        self.append_logs(lines)
        self.root.after(75, self.poll)

    def refresh_episode(self):
        if self.historical or not self.directory:
            return
        if self.monitor is None:
            agent = next(self.directory.glob("agent/*/trajectory.jsonl"), None)
            if agent:
                self.monitor = EpisodeMonitor(agent.parent)
                if self.op == "smoke":
                    self.states["env"] = "已就绪"
                    self.paint_states()
        if self.monitor and self.monitor.refresh():
            self.view = self.monitor.view()
            self.present()
            if self.busy and not self.stopping:
                self.status.set("正在调用工具" if self.view.current else "Agent 运行中")
        if not self.busy and self.op == "smoke":
            self.states["env"] = "已退出"
            self.paint_states()

    def update_view(self):
        try:
            if self.started:
                elapsed = int(time.monotonic() - self.started)
                self.timer.configure(text=f"{elapsed // 60:02d}:{elapsed % 60:02d}")
            if not self.historical and self.directory:
                self.refresh_episode()
                if (
                    self.index
                    and self.prefs["preview"]
                    and self.supervisor.active("env")
                ):
                    path = self.directory / "env/preview.npz"
                    if path.is_file() and path.stat().st_mtime_ns != self.last_preview:
                        self.last_preview = path.stat().st_mtime_ns
                        self.images, self.stamp = load_views(path, True)
                        self.source = "实时预览  ·  " + time.strftime(
                            "%H:%M:%S", time.localtime(self.stamp)
                        )
                        self.present()
                if (
                    self.stamp
                    and (
                        not self.supervisor.active("env")
                        or time.time() - self.stamp > 2
                    )
                    and not self.preview_snapshot
                ):
                    self.caption.configure(
                        text="画面已停止更新  ·  "
                        + time.strftime("%H:%M:%S", time.localtime(self.stamp)),
                        fg=RED,
                    )
        except MEDIA_ERRORS as exc:
            self.caption.configure(text=f"预览暂不可用  ·  {str(exc)[:62]}", fg=RED)
        self.root.after(280, self.update_view)

    def toggle_snapshot(self):
        self.preview_snapshot = not self.preview_snapshot
        self.present()

    def present(self):
        v = self.view
        self.feed.show(self.notes, v)
        if self.monitor:
            self.code.show(self.monitor.filename, self.monitor.code, self.mode)
        self.snap.pack_forget()
        if v.last_selection and self.prefs["preview"]:
            self.snap.configure(
                text="返回当前画面" if self.preview_snapshot else "选果快照  ↗"
            )
            self.snap.pack(side="left", padx=12)
        else:
            self.preview_snapshot = False
        frames = v.images
        boxes, selected, fruit = v.boxes, v.selected, v.fruit
        images = self.images
        source = self.source
        if self.preview_snapshot:
            sel = v.last_selection
            frames = {r["name"]: r["path"] for r in sel["images"]}
            data = sel["output"]
            boxes, selected, fruit = (
                data["candidates"],
                data["selected"],
                data["fruit_id"],
            )
            source = "选果时刻  ·  " + time.strftime(
                "%H:%M:%S", time.localtime(sel["timestamp"])
            )
        if self.stamp and not self.preview_snapshot:
            frames = {}
            selected = None
            boxes = (
                proposal(images["cam0"])
                if self.cams.visible and "cam0" in images
                else None
            )
        elif frames and self.monitor:
            images = {}
            if not self.preview_snapshot:
                source = "历史观测" if self.historical else "工具观测快照"
            for key, ref in frames.items():
                try:
                    if key not in self.last_images or self.last_images[key][0] != ref:
                        self.last_images[key] = (
                            ref,
                            read_image(self.monitor.root, ref),
                        )
                    images[key] = self.last_images[key][1]
                except MEDIA_ERRORS:
                    source = "部分图像不可用"
        if boxes is None and not self.historical and not self.index:
            boxes = self.initial_boxes
        if not self.cams.visible:
            source = "预览已关闭"
        self.cams.set(images, boxes, selected, fruit)
        self.caption.configure(text=source[:62] or "等待三路同步画面", fg=SUB)
        self.legend.configure(
            text=(
                "黄色框 · 候选     绿色框 · 选定目标      "
                if boxes and self.cams.annotation
                else ""
            )
            + "双击画面放大"
            if self.cams.visible
            else ""
        )
        for item, num in zip(
            self.numbers,
            [
                len(boxes) if boxes is not None else "—",
                len(v.picks),
                len(v.deliveries),
                len(self.confirmed & v.deliveries),
                v.failures,
            ],
            strict=True,
        ):
            item.configure(text=str(num))
        if self.historical:
            self.review_button.configure(
                text="撤销确认" if v.review_id in self.confirmed else "人工核验",
                state="normal"
                if v.review_id
                and self.reviewable
                and not self.preview_snapshot
                and not self.playing
                else "disabled",
            )

    def replay(self, path):
        if self.busy or self.supervisor.active("env"):
            return
        self.pause()
        self.historical = True
        self.reviewable = False
        self.launch_panel.grid_remove()
        self.history_bar.grid(row=0, column=0, sticky="ew")
        self.clear_view()
        self.monitor = EpisodeMonitor(path)
        self.monitor.refresh()
        result = read_json(path / "result.json")
        self.mode = result.get("config", {}).get("interaction_mode", MODES[0])
        self.reviewable = (
            result.get("episode_identity", {})
            .get("metadata", {})
            .get("physical_hardware")
            is True
        )
        self.confirmed = set(
            read_json(path / "operator_counts.json").get("confirmed", [])
        )
        stamp = time.strftime(
            "%m-%d  %H:%M:%S",
            time.localtime((path / "trajectory.jsonl").stat().st_mtime),
        )
        self.history_title.configure(text="只读回放  /  " + stamp)
        self.status.set(
            "历史任务  ·  按调用顺序回放"
            if self.monitor.steps
            else "历史任务  ·  本轮未调用工具，可查看详细日志"
        )
        self.status_label.configure(fg=GREEN)
        state = "normal" if self.monitor.steps else "disabled"
        self.play_button.configure(state=state)
        self.slider.configure(to=max(1, len(self.monitor.steps)), state=state)
        self.slider.set(len(self.monitor.steps))
        self.seek(len(self.monitor.steps))
        self.lock()

    def seek(self, value):
        if not self.historical or not self.monitor:
            return
        pos = int(value)
        self.position.configure(text=f"{pos} / {len(self.monitor.steps)}")
        self.preview_snapshot = False
        self.view = self.monitor.view(pos)
        self.present()

    def pause(self):
        self.playing = False
        if self.historical:
            self.present()
        self.play_button.configure(text="▶ 播放")
        if getattr(self, "play_id", None):
            self.root.after_cancel(self.play_id)
            self.play_id = None

    def play(self):
        if self.playing:
            return self.pause()
        self.playing = True
        self.play_button.configure(text="Ⅱ 暂停")
        if self.slider.get() >= len(self.monitor.steps):
            self.slider.set(0)
        self.advance()

    def advance(self):
        self.play_id = None
        if (
            not self.historical
            or not self.playing
            or self.slider.get() >= len(self.monitor.steps)
        ):
            return self.pause()
        self.slider.set(self.slider.get() + 1)
        self.play_id = self.root.after(800, self.advance)

    def leave_history(self):
        self.pause()
        self.historical = False
        self.history_bar.grid_remove()
        self.launch_panel.grid()
        self.apply_settings()

    def review(self):
        if not self.historical or not self.reviewable:
            return
        # Local reviewer labels never enter the environment or change official outcomes.
        uid = self.view.review_id
        if not uid or self.preview_snapshot or self.playing:
            return
        undo = uid in self.confirmed
        if not messagebox.askyesno(
            "人工核验",
            (
                "撤销当前投放记录的人工确认？"
                if undo
                else "已独立核实当前这次疑似投放确实入篮？"
            )
            + "\n此标记仅用于本地统计，不改变任务判定。",
            default="no",
        ):
            return
        confirmed = self.confirmed ^ {uid}
        path = self.monitor.root / "operator_counts.json"
        try:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"confirmed": sorted(confirmed)}))
            tmp.replace(path)
        except OSError as exc:
            messagebox.showerror("未保存", str(exc))
            return
        self.confirmed = confirmed
        self.present()


if __name__ == "__main__":
    root = tk.Tk()
    app = Console(root)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: root.after_idle(app.close))
    root.mainloop()
