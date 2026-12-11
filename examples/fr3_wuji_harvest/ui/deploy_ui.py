#!/usr/bin/env python3
"""Desktop launcher for the local Pi05 FR3/Wuji deployment."""

import fcntl
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import threading
import time
import tkinter as tk
from tkinter import filedialog, font, messagebox, ttk
import uuid

import evo_profile


REPO = Path(os.environ["PI05_SOURCE"]).expanduser().resolve()
CHECKPOINT = os.environ.get("TOMATO_CHECKPOINT", "")
VISION_MODEL = os.environ.get("TOMATO_VISION_MODEL", "")
PREFERENCES = Path(os.environ.get("XDG_CONFIG_HOME", Path.home()/".config"))/"pi05-tomato"/"models.json"


def saved_models():
    try:
        data = json.loads(PREFERENCES.read_text())
        return {key:value for key,value in data.items() if key in {"checkpoint","vision"} and isinstance(value,str) and value}
    except (OSError, ValueError, AttributeError):
        return {}


def save_models(checkpoint, vision):
    PREFERENCES.parent.mkdir(parents=True,exist_ok=True)
    temporary = PREFERENCES.with_suffix(f".{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps({"checkpoint":str(checkpoint),"vision":vision},ensure_ascii=False))
    temporary.replace(PREFERENCES)


def checked_vision(raw):
    folder = Path(raw).expanduser().resolve()
    if not raw or json.loads((folder/"config.json").read_text()).get("model_type") != "qwen3_vl":
        raise ValueError("请选择本地 Qwen3-VL 模型目录。")
    index = folder/"model.safetensors.index.json"
    shards = set(json.loads(index.read_text()).get("weight_map",{}).values()) if index.exists() else {"model.safetensors"}
    if not shards or not all(Path(s).name==s and (folder/s).is_file() for s in shards):
        raise ValueError("视觉模型目录的 safetensors 权重不完整。")
    return folder
URI = "ws://127.0.0.1:8007"
RIGHT_HAND = os.environ.get("WUJI_RIGHT_ADDRESS")
TASKS = {"check": "配置检查", "smoke": "合成测试", "observe": "只读推理", "home": "回番茄 Home", "execute": "真机执行"}
GROUPS = {"left_arm": "左臂", "right_arm": "右臂", "left_hand": "左手", "right_hand": "右手"}
MOTION_TASKS = {"home", "execute"}
READY_LINE = "server listening on 127.0.0.1:8007"


def selected_path(raw):
    path = Path(raw).expanduser().resolve()
    return evo_profile.CHECKPOINT if path == evo_profile.ROOT else path


def evo_command(action):
    return ["bash", "deploy/fr3_wuji/run.sh", "-B", str(Path(evo_profile.__file__)), action]


def model_command(checkpoint):
    if checkpoint == evo_profile.CHECKPOINT:
        return evo_command("connect")
    return [
        "bash", "deploy/fr3_wuji_54d_fullft_rtc/serve.sh",
        "--checkpoint", str(checkpoint), "--host", "127.0.0.1", "--port", "8007",
    ]


def task_command(task, checkpoint, output, start_cameras, rounds=1, mode="serial"):
    if task in {"observe", "home", "execute"} and not RIGHT_HAND:
        raise ValueError("请设置工位的 WUJI_RIGHT_ADDRESS。")
    hand = ["--wuji-right-address", RIGHT_HAND] if RIGHT_HAND else []
    camera = ["--start-cameras"] if start_cameras else []
    save = ["--output", str(output)]
    evo = checkpoint is not None and checkpoint == evo_profile.CHECKPOINT
    if task == "smoke" and evo:
        return ["bash", str(evo_profile.ROOT / "client.sh"), "--uri", evo_profile.URI, "--verify-rtc"]
    if task == "check" and evo:
        return ["bash", str(evo_profile.ROOT / "robot.sh"), "--check", "--broker-mode", mode, "--rounds", str(rounds)]
    if task == "check":
        return [*model_command(checkpoint), "--check-only"]
    if task == "observe":
        recorder = (evo_command("observe") if evo else
                    ["bash", "deploy/fr3_wuji/run.sh", "deploy/fr3_wuji/record_inference.py"])
        return [
            *recorder, "--uri", evo_profile.URI if evo else URI, "--arm-source", "direct", "--hand-source", "sdk",
            *hand, *camera, "--duration", "30", *save,
        ]
    if task == "home":
        return ["bash", "deploy/fr3_wuji_home/home.sh", "--home", "tomato", *hand, *save]
    if task == "execute":
        if evo:
            return [
                "bash", str(evo_profile.ROOT / "robot.sh"), "--execute", "--supervised-trial",
                "--uri", evo_profile.URI, *camera, "--broker-mode", mode, "--rounds", str(rounds), *save,
            ]
        return [
            "bash", "deploy/fr3_wuji_54d_fullft_rtc/run.sh", "--checkpoint", str(checkpoint),
            "--uri", URI, *hand, *camera, "--execute", "--supervised-trial",
            "--broker-mode", mode, "--rounds", str(rounds), "--arm-motion-limits", "legacy",
            "--max-initial-arm-delta", "0.3", "--finish-policy", "disable", *save,
        ]
    raise ValueError(f"Unknown task: {task}")


class Job:
    def __init__(self, kind, command, events, output=None, env=None):
        self.kind = kind
        self.output = output
        self.stopping = False
        self.process = subprocess.Popen(
            command, cwd=REPO, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
            env={**os.environ, "PYTHONUNBUFFERED": "1", **(env or {})}, start_new_session=True,
        )
        threading.Thread(target=self._collect, args=(events,), daemon=True).start()

    def _collect(self, events):
        with self.process.stdout as stream:
            for line in stream:
                events.put((self, "line", line.rstrip("\r\n")))
        events.put((self, "exit", self.process.wait()))

    def stop(self):
        if self.stopping or self.process.poll() is not None:
            return
        self.stopping = True
        try:
            os.killpg(self.process.pid, signal.SIGINT)
        except ProcessLookupError:
            pass


def read_diagnostics(output):
    report = json.loads((output / "inference-report.json").read_text(encoding="utf-8"))
    expired = report.get("expired_at_return_count", 0)
    missing = report.get("return_state_unavailable_count", 0)
    groups = report.get("groups", {})
    over = {name: info["range_violation_values"] for name, info in groups.items()
            if info["range_violation_values"]}
    jumps = [
        f"{GROUPS[name]} {data['first_delta_return_state_max_rad']:.3f}"
        for name, data in groups.items() if "first_delta_return_state_max_rad" in data
    ]
    limits = "、".join(f"{GROUPS[name]} {count}" for name, count in over.items()) or "0"
    summary = f"{report['completed']} 次推理 · 越界值 {limits} · 返回过期 {expired} · 缺反馈 {missing}"
    if jumps:
        summary += "\n首步最大跳变（rad）  " + "  /  ".join(jumps)
    if report["status"] != "recorded":
        summary = "只读采集未完成 · " + summary
    return summary


class DeployApp:
    def __init__(self, root):
        self.root = root
        self.events = queue.Queue()
        self.model = self.task = None
        self.ready = self.closing = False
        self.last_output = None
        prefs = saved_models()
        self.checkpoint = tk.StringVar(value=prefs.get("checkpoint",str(CHECKPOINT)))
        self.vision = tk.StringVar(value=prefs.get("vision",str(VISION_MODEL)))
        self.agent = tk.BooleanVar(value=False)
        self.record = tk.BooleanVar(value=True)
        self.cameras = tk.BooleanVar(value=True)
        self.evo = selected_path(self.checkpoint.get()) == evo_profile.CHECKPOINT
        self.rounds = tk.StringVar(value="2" if self.evo else "1")
        self.mode = tk.StringVar(value="rtc")
        self.model_status = tk.StringVar(value="未启动")
        self.task_status = tk.StringVar(value="空闲")
        self.diagnostics = tk.StringVar(value="只读推理结束后显示关节越界、时效与首步跳变。")
        self.build()
        self.checkpoint.trace_add("write", self.checkpoint_changed)
        self.refresh()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(75, self.poll)

    def build(self):
        self.root.title("Pi05 · 番茄工位")
        self.root.geometry("1040x720")
        self.root.minsize(910, 650)
        self.root.configure(background="#edf2f6")
        families = set(font.families(self.root))
        family = next((name for name in ("Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans")
                       if name in families), "TkDefaultFont")
        self.root.option_add("*Font", (family, 11))
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", font=(family, 11), background="#edf2f6", foreground="#152d40")
        style.configure("Title.TLabel", font=(family, 23, "bold"))
        style.configure("Muted.TLabel", foreground="#425d70")
        style.configure("TButton", padding=(12, 8))
        style.configure("Start.TButton", foreground="#ffffff", background="#145d75")
        style.map("Start.TButton", background=[("disabled", "#829ca7"), ("active", "#0e495d")])
        style.configure("Stop.TButton", foreground="#8c2d2d", background="#fbe9e9")
        style.map("Stop.TButton", background=[("disabled", "#edf2f6"), ("active", "#f4cdcd")])

        body = ttk.Frame(self.root, padding=(24, 18))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(6, weight=1)
        ttk.Label(body, text="Pi05 番茄工位", style="Title.TLabel").grid(row=0, sticky="w")
        ttk.Label(
            body, text="FR3 双臂 · Wuji 双手 · 三路 RGB", style="Muted.TLabel",
        ).grid(row=1, sticky="w", pady=(0, 14))

        settings = ttk.LabelFrame(body, text="模型与执行设置", padding=(12, 9))
        settings.grid(row=2, sticky="ew")
        settings.columnconfigure(1, weight=1)
        ttk.Label(settings, text="Checkpoint").grid(row=0, column=0, padx=(0, 8), pady=(0, 8))
        self.path_entry = ttk.Entry(settings, textvariable=self.checkpoint)
        self.path_entry.grid(row=0, column=1, sticky="ew", pady=(0, 8))
        self.browse = ttk.Button(settings, text="选择目录", command=self.browse_checkpoint)
        self.browse.grid(row=0, column=2, padx=(8, 0), pady=(0, 8))
        self.camera_toggle = ttk.Checkbutton(settings, text="由界面启动相机", variable=self.cameras)
        self.camera_toggle.grid(row=1, column=0, columnspan=2, sticky="w")
        options = ttk.Frame(settings)
        options.grid(row=1, column=1, columnspan=2, sticky="e")
        ttk.Label(options, text="执行模式").pack(side="left", padx=(0, 7))
        self.mode_box = ttk.Combobox(
            options, textvariable=self.mode, state="readonly", values=("serial", "rtc", "rtg"), width=8,
        )
        self.mode_box.pack(side="left", padx=(0, 15))
        ttk.Label(options, text="动作块数").pack(side="left", padx=(0, 7))
        self.rounds_box = ttk.Spinbox(options, from_=1, to=1000, width=6, textvariable=self.rounds)
        self.rounds_box.pack(side="left")

        ttk.Label(settings,text="Agent 视觉模型").grid(row=2,column=0,sticky="w")
        self.vision_entry = ttk.Entry(settings,textvariable=self.vision)
        self.vision_entry.grid(row=2,column=1,sticky="ew")
        self.vision_browse = ttk.Button(settings,text="选择目录",command=self.browse_vision)
        self.vision_browse.grid(row=2,column=2,padx=(8,0))
        switches = ttk.Frame(settings)
        switches.grid(row=3,columnspan=3,sticky="w")
        self.agent_toggle = ttk.Checkbutton(switches,text="Agent 自动辅助采摘",variable=self.agent,command=self.agent_changed)
        self.agent_toggle.pack(side="left")
        self.record_toggle = ttk.Checkbutton(switches,text="保存三路录像",variable=self.record)
        self.record_toggle.pack(side="left",padx=15)
        buttons = ttk.Frame(body)
        buttons.grid(row=3, sticky="ew", pady=(11, 8))
        self.model_button = ttk.Button(buttons, text="启动模型", command=self.toggle_model, style="Start.TButton")
        self.model_button.pack(side="left", padx=(0, 6))
        self.task_buttons = {}
        for task, label in TASKS.items():
            button = ttk.Button(buttons, text=label, command=lambda key=task: self.start_task(key))
            button.pack(side="left", padx=(0, 6))
            self.task_buttons[task] = button
        self.stop_button = ttk.Button(
            buttons, text="停止当前任务", command=self.stop_task, style="Stop.TButton",
        )
        self.stop_button.pack(side="right")

        statuses = ttk.Frame(body)
        statuses.grid(row=4, sticky="ew", pady=(0, 8))
        ttk.Label(statuses, text="模型  ").pack(side="left")
        ttk.Label(statuses, textvariable=self.model_status).pack(side="left", padx=(0, 20))
        ttk.Label(statuses, text="任务  ").pack(side="left")
        ttk.Label(statuses, textvariable=self.task_status).pack(side="left")
        ttk.Label(body, textvariable=self.diagnostics, style="Muted.TLabel", wraplength=850).grid(
            row=5, sticky="w", pady=(0, 9),
        )

        console = ttk.LabelFrame(body, text="运行日志", padding=8)
        console.grid(row=6, sticky="nsew")
        console.columnconfigure(0, weight=1)
        console.rowconfigure(0, weight=1)
        self.log_view = tk.Text(
            console, bg="#142631", fg="#e2edf2", font=(family, 10), state="disabled",
            wrap="none", borderwidth=0, padx=10, pady=8, height=9,
        )
        self.log_view.grid(row=0, column=0, sticky="nsew")
        yscroll = ttk.Scrollbar(console, command=self.log_view.yview)
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll = ttk.Scrollbar(console, orient="horizontal", command=self.log_view.xview)
        xscroll.grid(row=1, column=0, sticky="ew")
        self.log_view.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        self.folder_button = ttk.Button(body, text="打开最近输出", command=self.open_output)
        self.folder_button.grid(row=7, sticky="e", pady=(8, 0))

    def refresh(self):
        busy = self.task is not None
        can_edit = not self.closing and not busy
        self.path_entry.configure(state="normal" if can_edit and self.model is None else "readonly")
        self.browse.configure(state="normal" if can_edit and self.model is None else "disabled")
        for widget in (self.vision_entry,self.vision_browse,self.agent_toggle,self.record_toggle):
            widget.configure(state="normal" if can_edit else "disabled")
        self.camera_toggle.configure(state="normal" if can_edit else "disabled")
        self.rounds_box.configure(state="normal" if can_edit else "disabled")
        self.mode_box.configure(state="readonly" if can_edit else "disabled")
        if self.evo:
            model_label = "断开模型" if self.model else "启动 / 连接模型"
        else:
            model_label = "停止模型" if self.model else "启动模型"
        self.model_button.configure(
            text=model_label,
            state="normal" if can_edit and not (self.model and self.model.stopping) else "disabled",
        )
        for task, button in self.task_buttons.items():
            needs_model = task in {"smoke", "observe", "execute"}
            available = can_edit and (not needs_model or self.ready) and (task != "smoke" or self.evo)
            button.configure(state="normal" if available else "disabled")
        self.stop_button.configure(state="normal" if busy and not self.task.stopping else "disabled")
        self.folder_button.configure(
            state="normal" if self.last_output and self.last_output.is_dir() else "disabled",
        )

    def agent_changed(self):
        if self.agent.get() and self.rounds.get() in {"1","2"}:
            self.rounds.set("1000")
        elif not self.agent.get() and self.rounds.get()=="1000":
            self.rounds.set("2" if self.evo else "1")

    def checkpoint_changed(self, *_):
        try:
            evo = selected_path(self.checkpoint.get().strip()) == evo_profile.CHECKPOINT
        except (OSError, RuntimeError):
            evo = False
        if evo != self.evo:
            self.evo = evo
            self.mode.set("rtc" if evo else "serial")
            self.rounds.set("1000" if self.agent.get() else ("2" if evo else "1"))
            self.refresh()

    def browse_checkpoint(self):
        selected = filedialog.askdirectory(parent=self.root, initialdir=self.checkpoint.get(), mustexist=True)
        if selected:
            self.checkpoint.set(selected)
            save_models(selected,self.vision.get())

    def browse_vision(self):
        selected = filedialog.askdirectory(parent=self.root,initialdir=self.vision.get(),mustexist=True)
        if selected:
            self.vision.set(selected)
            save_models(self.checkpoint.get(),selected)

    def checked_checkpoint(self):
        raw = self.checkpoint.get().strip()
        if not raw:
            raise ValueError("请选择 checkpoint 根目录。")
        path = selected_path(raw)
        if not (path / "params").is_dir() or not (path / "assets").is_dir():
            raise ValueError(f"该目录应包含 params/ 与 assets/\n{path}")
        return path

    def log(self, context, message):
        follow = self.log_view.yview()[1] >= 0.99
        self.log_view.configure(state="normal")
        self.log_view.insert("end", f"{time.strftime('%H:%M:%S')}  [{context}] {message}\n")
        if int(self.log_view.index("end-1c").split(".")[0]) > 2500:
            self.log_view.delete("1.0", "101.0")
        self.log_view.configure(state="disabled")
        if follow:
            self.log_view.see("end")

    def toggle_model(self):
        if self.model:
            self.stop_model()
            self.refresh()
            return
        try:
            checkpoint = self.checked_checkpoint()
            self.model = Job("model", model_command(checkpoint), self.events)
        except (OSError, ValueError, RuntimeError) as error:
            messagebox.showerror("无法启动模型", str(error), parent=self.root)
            return
        self.diagnostics.set("只读推理结束后显示关节越界、时效与首步跳变。")
        self.model_status.set("正在加载和预热…")
        self.log("模型", f"正在加载 {checkpoint}")
        self.refresh()

    def start_task(self, task):
        if self.task or self.closing:
            return
        if task in {"smoke", "observe", "execute"} and not self.ready:
            return
        if task == "smoke" and not self.evo:
            return
        try:
            checkpoint = self.checked_checkpoint() if task != "home" else None
            env = {"PI05_TOMATO_AGENT_MODEL":"","PI05_RECORD_EVO":"0","PI05_RECORD_ENABLED":"1" if self.record.get() else "0"}
            if task == "execute":
                if self.agent.get():
                    if self.evo:
                        raise ValueError("Evo 服务使用固定任务指令。请选择支持选果的 54D 采摘权重，例如 12.3/20000/bundle。")
                    env["PI05_TOMATO_AGENT_MODEL"] = str(checked_vision(self.vision.get().strip()))
                save_models(checkpoint,self.vision.get().strip())
            rounds = 1
            if task == "execute" or (self.evo and task == "check"):
                rounds = int(self.rounds.get())
                if not 1 <= rounds <= 1000:
                    raise ValueError("动作块数须为 1–1000 的整数。")
        except (OSError, ValueError, RuntimeError) as error:
            messagebox.showerror("请检查设置", str(error), parent=self.root)
            return

        if task in MOTION_TASKS:
            detail = ("将驱动双臂和双手回到 tomato Home。"
                      if task == "home" else
                      f"将驱动双臂和双手，{self.mode.get()} 模式，最多 {rounds} 个动作块。\n"
                      "请确认已检查当前姿态下的只读推理结果。")
            if not messagebox.askyesno(
                TASKS[task], detail + "\n请清空工作区、现场值守，并确保可立即使用物理停止装置。",
                default=messagebox.NO, parent=self.root,
            ):
                return

        output = None
        if task not in {"check", "smoke"}:
            folder = "fr3_wuji" if task == "observe" else "weight_motion_eval"
            name = f"ui-{task}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
            output = REPO / "logs" / folder / name
        try:
            command = task_command(task, checkpoint, output, self.cameras.get(), rounds, self.mode.get())
            if task == "execute" and self.evo and self.record.get():
                env["PI05_RECORD_EVO"] = "1"
                command = ["bash","deploy/fr3_wuji_54d_fullft_rtc/record_run.sh",*command[2:]]
            self.task = Job(task, command, self.events, output, env=env)
        except (OSError, ValueError) as error:
            messagebox.showerror("无法启动任务", str(error), parent=self.root)
            return
        self.task_status.set(f"{TASKS[task]}进行中")
        if task == "observe":
            self.diagnostics.set("正在采集现场观测并记录推理结果…")
        message = "正在测试普通推理与 RTC 回执" if task == "smoke" else "正在验证 checkpoint"
        self.log(TASKS[task], f"输出目录 {output}" if output else message)
        self.refresh()

    def stop_task(self):
        if self.task and not self.task.stopping:
            self.task.stop()
            self.task_status.set("已请求停止，等待任务清理…")
            self.log(TASKS[self.task.kind], "已发送停止请求。")
            self.refresh()

    def stop_model(self):
        if self.model and not self.model.stopping:
            self.ready = False
            self.model.stop()
            self.model_status.set("正在断开…" if self.evo else "正在停止…")

    def open_output(self):
        if self.last_output and self.last_output.is_dir():
            opener = shutil.which("xdg-open")
            if opener is None:
                messagebox.showinfo("输出目录", str(self.last_output), parent=self.root)
                return
            try:
                subprocess.Popen([opener, str(self.last_output)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except OSError as error:
                messagebox.showerror("无法打开目录", str(error), parent=self.root)

    def finish(self, job, code):
        if job is self.model:
            self.model = None
            self.ready = False
            stopped = "已断开" if self.evo else "已停止"
            self.model_status.set(stopped if job.stopping or code == 0 else f"退出（{code}）")
            if self.task and self.task.kind in {"smoke", "observe", "execute"}:
                self.stop_task()
            return
        if job is not self.task:
            return
        self.task = None
        if job.output and job.output.is_dir():
            self.last_output = job.output
        if job.stopping:
            result = f"已退出（停止请求，返回码 {code}）"
        else:
            result = "完成" if code == 0 else f"失败（{code}）"
        if job.kind == "execute" and not job.stopping and code == 0:
            result = "动作流结束 · 采摘结果待复核"
            try:
                outcome = json.loads((job.output / "agent-outcome.json").read_text())
                result = f"{outcome['verdict']} · 已确认入盘 {outcome['confirmed_basket_events']} 次"
            except (OSError, ValueError, KeyError):
                pass
        self.task_status.set(f"{TASKS[job.kind]} · {result}")
        if job.kind == "observe":
            try:
                self.diagnostics.set(read_diagnostics(job.output))
            except (OSError, KeyError, ValueError, TypeError):
                self.diagnostics.set("未生成可读的推理诊断。请查看运行日志。")

    def poll(self):
        for _ in range(150):
            try:
                job, event, data = self.events.get_nowait()
            except queue.Empty:
                break
            label = "模型" if job.kind == "model" else TASKS[job.kind]
            if event == "line":
                self.log(label, data)
                ready_line = data == evo_profile.CONNECTED if self.evo else READY_LINE in data
                if job is self.model and ready_line and not job.stopping and job.process.poll() is None:
                    self.ready = True
                    self.model_status.set(f"就绪 · {evo_profile.URI if self.evo else URI}")
            else:
                self.log(label, f"进程已退出，返回码 {data}")
                self.finish(job, data)
        if self.closing and not self.task:
            self.stop_model()
            if not self.model:
                self.root.destroy()
                return
        self.refresh()
        self.root.after(75, self.poll)

    def close(self):
        self.closing = True
        self.stop_task()
        if not self.task:
            self.stop_model()
        self.refresh()


def main():
    root = tk.Tk()
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR") or Path.home() / ".cache")
    runtime.mkdir(parents=True, exist_ok=True)
    with (runtime / "pi05-tomato-deploy-ui.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            root.withdraw()
            messagebox.showinfo("Pi05 番茄工位", "部署界面已经在运行。", parent=root)
            root.destroy()
            return
        app = DeployApp(root)
        signal.signal(signal.SIGINT, lambda *_: root.after(0, app.close))
        signal.signal(signal.SIGTERM, lambda *_: root.after(0, app.close))
        root.mainloop()


if __name__ == "__main__":
    main()
