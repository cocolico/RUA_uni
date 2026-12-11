"""Desktop launcher for the original Uni-Robot-Agent station workflow."""

import os
import queue
import signal
import subprocess
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from processes import KINDS, MODES, NAMES, Supervisor

BG = "#eef3f4"
INK = "#15343e"
TEAL = "#006e63"
MUTED = "#516a72"
RED = "#ac322a"
FONT = "Noto Sans CJK SC"


def label(parent, text, size=10, color=INK, bg="white", bold=False, **kw):
    return tk.Label(
        parent,
        text=text,
        font=(FONT, size, "bold" if bold else "normal"),
        fg=color,
        bg=bg,
        anchor="w",
        **kw,
    )


def button(parent, text, command, accent=None):
    return tk.Button(
        parent,
        text=text,
        command=command,
        font=(FONT, 10, "bold"),
        bg=accent or "#e7eff1",
        fg="white" if accent else INK,
        activebackground="#d3e9e5",
        activeforeground=INK,
        relief="flat",
        bd=0,
        padx=12,
        pady=6,
        cursor="hand2",
        highlightthickness=0,
    )


class Console:
    def __init__(self, root):
        self.root = root
        root.title("番茄采摘工作台  ·  Uni-Robot-Agent")
        root.geometry("1100x780")
        root.minsize(960, 690)
        root.configure(bg=BG)
        self.events = queue.Queue()
        self.supervisor = Supervisor(lambda *e: self.events.put(e))
        self.busy = self.closing = self.stopping = False
        self.buttons = {}
        self.badges = {}
        self.record = tk.StringVar(value=os.getenv("HARVEST_RECORD", ""))
        self.cameras = tk.BooleanVar(value=False)
        self.task = tk.StringVar(
            value="Pick tomatoes from the truss into the left basket, then return and release the empty truss."
        )
        self.status = tk.StringVar(value="就绪   ·   默认使用虚拟回放")
        self.mode = tk.StringVar(value=MODES[0])
        self.kind = tk.StringVar(value=KINDS[0])
        head = tk.Frame(root, bg=INK, padx=24, pady=14)
        head.pack(fill="x")
        label(head, "番茄采摘工作台", 16, "white", INK, True).pack(side="left")
        label(head, "   /   FR3 × Wuji     Uni-Robot-Agent", 10, "#afced1", INK).pack(
            side="left"
        )
        button(head, "停止全部", self.stop, RED).pack(side="right")
        main = tk.Frame(root, bg=BG)
        main.pack(fill="both", expand=True, padx=20, pady=16)
        left = tk.Frame(main, bg="white", padx=15, pady=12)
        left.pack(side="left", fill="y", padx=(0, 14))
        label(left, "服务与诊断", 12, bold=True).pack(fill="x", pady=(0, 6))
        for op, title in (
            ("planner", "Qwen4  规划"),
            ("policy", "Pi05  运动策略"),
            ("actor", "Actor  动作服务"),
            ("env", "启动环境"),
            ("run", "运行 Agent"),
            ("smoke", "一键回放验证"),
        ):
            row = tk.Frame(left, bg="white")
            row.pack(fill="x", pady=4)
            self.action(row, op, title, TEAL if op == "smoke" else None).pack(
                side="left"
            )
            self.badges[op] = label(row, "未启动", 9, MUTED, width=9)
            self.badges[op].pack(side="right", padx=(9, 0))
        ttk.Separator(left).pack(fill="x", pady=12)
        for op, title in (
            ("models", "启动三项模型服务"),
            ("close_env", "关闭环境"),
            ("check", "检查工位配置"),
            ("test", "运行离线测试"),
        ):
            self.action(left, op, title).pack(fill="x", pady=4)
        button(
            left, "打开运行目录", lambda: self.open_dir(self.supervisor.output)
        ).pack(fill="x", pady=4)
        button(left, "打开服务日志", lambda: self.open_dir(self.supervisor.logs)).pack(
            fill="x", pady=4
        )
        right = tk.Frame(main, bg=BG)
        right.pack(side="left", fill="both", expand=True)
        setup = tk.Frame(right, bg="white", padx=17, pady=12)
        setup.pack(fill="x")
        setup.columnconfigure(1, weight=1)
        label(setup, "任务配置", 12, bold=True).grid(
            row=0, column=0, sticky="w", pady=(0, 6)
        )
        bar = tk.Frame(setup, bg="white")
        bar.grid(row=0, column=1, columnspan=2, sticky="e")
        self.controls = []
        for variable, values in [(self.kind, KINDS), (self.mode, MODES)]:
            combo = ttk.Combobox(
                bar,
                textvariable=variable,
                values=values,
                width=16,
                state="readonly",
                font=(FONT, 10),
            )
            combo.pack(side="left", padx=(8, 0))
            self.controls.append(combo)
        for i, (title, var) in enumerate(
            (("录制文件", self.record), ("任务指令", self.task)), 1
        ):
            label(setup, title, color=MUTED).grid(
                row=i, column=0, sticky="w", padx=(0, 15)
            )
            entry = tk.Entry(
                setup,
                textvariable=var,
                font=(FONT, 10),
                relief="flat",
                bg=BG,
                fg=INK,
                highlightthickness=1,
                highlightbackground="#d9e5e7",
                highlightcolor=TEAL,
            )
            entry.grid(row=i, column=1, columnspan=i, pady=6, ipady=5, sticky="ew")
            self.controls.append(entry)
        self.browse = button(setup, "选择文件", self.choose)
        self.browse.grid(row=1, column=2, padx=(8, 0))
        self.camera_check = tk.Checkbutton(
            setup,
            text="由工位启动相机",
            variable=self.cameras,
            font=(FONT, 9),
            fg=INK,
            bg="white",
            activebackground="white",
        )
        self.camera_check.grid(row=3, column=0, columnspan=2, sticky="w")
        self.notice = label(setup, "", 9, TEAL)
        self.notice.grid(row=4, column=0, columnspan=3, sticky="w")
        self.kind.trace_add("write", self.mode_changed)
        self.mode_changed()
        row = tk.Frame(right, bg=BG)
        row.pack(fill="x", pady=(12, 7))
        label(row, "终端输出", 11, INK, BG, True).pack(side="left")
        label(row, "", 10, TEAL, BG, textvariable=self.status).pack(side="right")
        self.log = ScrolledText(
            right,
            bg="#102832",
            fg="#d7e6e8",
            font=("DejaVu Sans Mono", 10),
            wrap="word",
            bd=0,
            highlightthickness=0,
            padx=12,
            pady=10,
            height=10,
            state="disabled",
        )
        self.log.pack(fill="both", expand=True)
        self.log.tag_configure("cmd", foreground="#83e1c8")
        self.log.tag_configure("error", foreground="#ffad99")
        self.write(
            "点击「一键回放验证」会自动启动模型并检查固定测试任务。首次预热需要几分钟。"
        )
        self.write(
            "「运行 Agent」使用上方任务指令，按所选环境自动启动依赖。每轮独立保存程序和回执。"
        )
        self.write("「停止全部」只停止本窗口启动的进程。软件停止不能替代工位急停。")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(80, self.poll)

    def mode_changed(self, *_):
        idx = KINDS.index(self.kind.get())
        self.notice.configure(
            text=(
                "回放使用录制图像和虚拟关节，不连接真机。",
                "只读模式会连接工位传感器，不下发运动。",
                "真机执行会启用物理控制器。请先确认工作区安全并准备急停。",
            )[idx],
            fg=RED if idx == 2 else TEAL,
        )
        self.camera_check.configure(state="normal" if idx else "disabled")
        self.buttons["run"].configure(bg=RED if idx == 2 else TEAL, fg="white")
        self.buttons["smoke"].configure(state="normal" if idx == 0 else "disabled")

    def action(self, parent, name, title, accent=None):
        b = button(parent, title, lambda: self.start(name), accent)
        self.buttons[name] = b
        return b

    def choose(self):
        path = filedialog.askopenfilename(filetypes=[("Station recording", "*.npz")])
        if path:
            self.record.set(path)

    def open_dir(self, path):
        if Path(path).is_dir():
            subprocess.Popen(["xdg-open", str(path)])
        else:
            self.write("目录尚未创建，请等待任务启动。")

    def write(self, text, tag=""):
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n", tag)
        if int(self.log.index("end-1c").split(".")[0]) > 2500:
            self.log.delete("1.0", "501.0")
        self.log.see("end")
        self.log.configure(state="disabled")

    def lock_form(self, locked):
        for w in [
            *self.buttons.values(),
            *self.controls,
            self.browse,
            self.camera_check,
        ]:
            w.configure(
                state="disabled"
                if locked
                else "readonly"
                if isinstance(w, ttk.Combobox)
                else "normal"
            )
        if not locked:
            self.mode_changed()

    def start(self, op):
        if self.busy or self.stopping:
            return
        kind = KINDS.index(self.kind.get())
        if (
            op in ("env", "run")
            and kind == 2
            and not messagebox.askyesno(
                "确认真机操作",
                "将启动物理控制器并保持当前姿态。"
                + (" Agent 将按任务指令控制双臂和灵巧手。" if op == "run" else "")
                + "\n请确认现场有人监护、工作区已清空、急停可用。继续吗？",
                default="no",
                icon="warning",
            )
        ):
            return
        args = (
            op,
            kind,
            self.mode.get(),
            self.record.get().strip(),
            self.task.get().strip(),
            self.cameras.get(),
        )
        self.busy = True
        self.supervisor.cancel.clear()
        self.lock_form(True)
        self.status.set("运行中   ·   " + self.buttons[op].cget("text"))

        def worker():
            try:
                self.supervisor.execute(*args)
                self.events.put(
                    ("done", op, "回放验证通过" if op == "smoke" else "操作完成")
                )
            except InterruptedError:
                self.events.put(("done", op, "已取消"))
            except Exception as exc:  # noqa: BLE001 - display worker failures on the Tk thread
                self.events.put(("error", op, str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def stop(self):
        if self.stopping:
            return
        self.stopping = True
        self.lock_form(True)
        self.status.set("正在停止服务…")
        self.supervisor.cancel.set()

        def cleanup():
            try:
                self.supervisor.stop_all()
                self.events.put(("stopped", "", "已停止"))
            except Exception as exc:  # noqa: BLE001 - display worker failures on the Tk thread
                self.events.put(("stop_error", "", str(exc)))

        threading.Thread(target=cleanup, daemon=True).start()

    def close(self):
        self.closing = True
        self.stop()

    def poll(self):
        for _ in range(150):
            try:
                event, name, msg = self.events.get_nowait()
            except queue.Empty:
                break
            if event in ("log", "path"):
                if msg:
                    self.write(
                        f"[{NAMES[name]}] {msg}",
                        "cmd" if msg.startswith("$") or event == "path" else "",
                    )
            elif event == "state":
                if name in self.badges:
                    self.badges[name].configure(
                        text=msg, fg=TEAL if msg == "已就绪" else MUTED
                    )
            else:
                if event.startswith("stop"):
                    self.stopping = False
                    if event == "stop_error":
                        self.closing = False
                else:
                    self.busy = False
                self.status.set(msg[:42])
                self.write(msg, "error" if "error" in event else "cmd")
                if not self.busy and not self.stopping:
                    if self.closing:
                        self.root.destroy()
                        return
                    self.lock_form(False)
        self.root.after(80, self.poll)


if __name__ == "__main__":
    root = tk.Tk()
    app = Console(root)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: root.after_idle(app.close))
    root.mainloop()
