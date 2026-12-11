"""Manage launcher commands without owning device or policy logic."""

import errno
import json
import os
import shlex
import signal
import socket
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from urllib.request import ProxyHandler, build_opener
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[3]
LAUNCH = ROOT / "harvest.sh"
BASE = ROOT / ".local" / "console"
PORTS = {
    "planner": int(os.getenv("PLANNER_PORT", "18765")),
    "policy": 8007,
    "actor": 18762,
    "env": 18789,
}
NAMES = {
    "planner": "Qwen4",
    "policy": "Pi05",
    "actor": "Actor",
    "env": "环境",
    "run": "Agent",
    "check": "检查",
    "test": "测试",
    "smoke": "回放",
}
MODES = ("code_as_policy", "tool_calling")
KINDS = ("录制回放", "真机只读", "真机执行")


def fresh_dir():
    return BASE / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:7])


def request(port, path):
    opener = build_opener(ProxyHandler({}))
    with opener.open(f"http://127.0.0.1:{port}/{path}", timeout=1) as f:
        return json.load(f)


def listening(port):
    # Probe without sending a malformed WebSocket handshake to the policy server.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE:
                return True
            raise
    return False


class Supervisor:
    def __init__(self, emit, confirm=None):
        self.confirm = confirm
        self.paths = {}
        self.limit = 50
        self.preview = True
        self.emit = emit
        self.jobs = {}
        self.warmed = set()
        self.lock = threading.RLock()
        self.cancel = threading.Event()
        self.logs = fresh_dir()
        self.logs.mkdir(parents=True)
        self.output = self.logs
        self.env_key = None
        self.episode_id = None

    def active(self, name):
        with self.lock:
            return name in self.jobs and self.jobs[name].poll() is None

    def launch(self, name, *args):
        with self.lock:
            if self.cancel.is_set():
                raise InterruptedError
            if self.active(name):
                raise RuntimeError(f"{NAMES[name]} 已运行")
            if name in PORTS and listening(PORTS[name]):
                raise RuntimeError(f"端口 {PORTS[name]} 已占用，请先关闭外部服务。")
            cmd = [str(LAUNCH), name, *map(str, args)]
            self.emit("log", name, "$ " + shlex.join(cmd))
            proc = subprocess.Popen(
                cmd,
                cwd=ROOT,
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                env={
                    **os.environ,
                    **self.paths,
                    "PYTHONUNBUFFERED": "1",
                    "RUA_PREVIEW": str(int(self.preview and name == "env")),
                },
            )
            self.warmed.discard(name)
            self.jobs[name] = proc
            self.emit("state", name, "启动中" if name in PORTS else "运行中")
            threading.Thread(target=self.read, args=(name, proc), daemon=True).start()
            return proc

    def read(self, name, proc):
        with (self.logs / f"{name}.log").open("a") as f, proc.stdout:
            for line in proc.stdout:
                f.write(line)
                f.flush()
                if name != "planner" or "error" in line.lower():
                    self.emit("log", name, line.rstrip())
        code = proc.wait()
        with self.lock:
            if self.jobs.get(name) is proc:
                self.emit(
                    "state",
                    name,
                    "已退出" if code == 0 or self.cancel.is_set() else f"退出 {code}",
                )

    def ready(self, name):
        if name == "policy":
            return listening(PORTS[name])
        if name == "planner":
            return request(PORTS[name], "health").get("status") == "ok"
        if name == "actor":
            return request(PORTS[name], "info").get("model") == "pi05"
        key = (self.output / "env/episode-id.txt").read_text().strip()
        info = request(PORTS[name], "info")
        if (
            key
            and info["episode_id"] == key
            and info["lifecycle"] == "active"
            and info["metadata"]["physical_hardware"] == (self.env_key[0] != 0)
            and ("coordinated_control" in info["capabilities"])
            == (self.env_key[0] != 1)
        ):
            self.episode_id = key
            return True
        raise RuntimeError("环境身份或控制权限不匹配")

    def wait_ready(self, *names):
        pending = set(names)
        start = time.monotonic()
        while pending:
            if self.cancel.is_set():
                raise InterruptedError
            for name in tuple(pending):
                if not self.active(name):
                    raise RuntimeError(f"{NAMES[name]} 启动失败，请查看日志")
                if time.monotonic() - start > (
                    480 if name in ("planner", "policy") else 200
                ):
                    raise TimeoutError(f"{NAMES[name]} 启动超时")
                try:
                    if self.ready(name):
                        with self.lock:
                            self.warmed.add(name)
                        pending.remove(name)
                        self.emit("state", name, "已就绪")
                except (OSError, ValueError):
                    continue
            if pending:
                self.cancel.wait(0.5)

    def stop(self, name):
        with self.lock:
            if not self.active(name):
                return
            p = self.jobs[name]
            self.emit("state", name, "停止中")
            try:
                os.killpg(
                    p.pid,
                    signal.SIGINT
                    if name in ("env", "run", "smoke")
                    else signal.SIGTERM,
                )
            except ProcessLookupError:
                return
        try:
            p.wait(timeout=110 if name == "env" else 12)
        except subprocess.TimeoutExpired:
            if name == "env":
                raise RuntimeError("工位未确认退出，请检查控制器状态")
            os.killpg(p.pid, signal.SIGKILL)
            p.wait(timeout=5)

    def stop_task(self):
        self.cancel.set()
        for name in ("run", "smoke", "env", "test", "check"):
            self.stop(name)
        for name in ("actor", "policy", "planner"):
            if name not in self.warmed:
                self.stop(name)

    def stop_all(self):
        self.cancel.set()
        for name in (
            "run",
            "smoke",
            "env",
            "actor",
            "policy",
            "planner",
            "test",
            "check",
        ):
            self.stop(name)

    def models(self, readonly=False):
        names = ["planner"] if readonly else ["planner", "policy", "actor"]
        for name in names:
            if not self.active(name):
                self.launch(name)
        self.wait_ready(*names)

    def wait_job(self, name, *args):
        proc = self.launch(name, *args)
        code = proc.wait()
        if self.cancel.is_set():
            raise InterruptedError
        if code:
            if name in ("run", "smoke"):
                results = list(self.output.glob("agent/*/result.json"))
                if results:
                    result = json.loads(results[0].read_text())
                    if result.get(
                        "failure_category"
                    ) == "agent_stopped_early" and not result.get("agent_finished"):
                        raise RuntimeError(
                            "Agent 提前结束，未提交任务结果。请查看轨迹。"
                        )
            raise RuntimeError(f"{NAMES[name]} 退出码 {code}，请查看日志")

    def execute(self, op, kind, mode, record, task, cameras):
        if mode not in MODES or kind not in range(3):
            raise ValueError("无效的任务配置")
        if op.startswith(("stop_", "restart_")):
            verb, name = op.split("_", 1)
            if name not in ("planner", "policy", "actor") or self.active("env"):
                raise RuntimeError("请先关闭环境")
            self.stop(name)
            if verb == "restart":
                self.launch(name)
                self.wait_ready(name)
            return
        if op in ("check", "test"):
            return self.wait_job(op)
        if op in ("planner", "policy", "actor"):
            if not self.active(op):
                self.launch(op)
            return self.wait_ready(op)
        if op == "models":
            return self.models()
        if op == "close_env":
            return self.stop("env")
        if op not in ("smoke", "env", "run"):
            raise ValueError(op)
        if op == "smoke" and kind != 0:
            raise ValueError("固定回放仅可用于录制数据")
        if op == "smoke" or kind == 0:
            record = str(Path(record).expanduser().resolve())
            if not Path(record).is_file() or not record.endswith(".npz"):
                raise ValueError("请选择包含三路 RGB 与关节状态的 NPZ 文件")
        self.emit("stage", op, "检查工位配置")
        self.wait_job("check")
        self.emit("stage", op, "准备运行服务")
        if op == "smoke":
            if self.active("env"):
                raise RuntimeError("请先关闭当前环境，再启动独立回放")
            self.models()
            self.output = fresh_dir()
            self.emit("path", "smoke", str(self.output))
            self.emit("stage", op, "启动回放验证")
            return self.wait_job("smoke", record, self.output, mode)
        key = (kind, record if not kind else cameras)
        if self.active("env") and self.env_key != key:
            raise RuntimeError("模式或数据已改变，请先关闭当前环境")
        try:
            if op == "run" or kind == 2:
                self.models(readonly=kind == 1)
            if kind == 2 and (
                self.cancel.is_set() or not self.confirm or not self.confirm(op)
            ):
                raise InterruptedError
            if not self.active("env"):
                self.emit("stage", op, "准备任务环境")
                self.env_key = key
                self.output = fresh_dir()
                self.emit("path", "env", str(self.output))
                options = (
                    ["--record", record, "--simulate"]
                    if kind == 0
                    else ["--live-readonly" if kind == 1 else "--supervised-execute"]
                )
                if kind and cameras:
                    options.append("--start-cameras")
                self.launch(
                    "env",
                    *options,
                    "--output-dir",
                    self.output / "env",
                    "--port",
                    PORTS["env"],
                )
            self.wait_ready("env")
            if op == "env":
                return
            self.emit("stage", op, "Agent 正在规划")
            prefix = [
                "This is a virtual replay with static images. Perform the requested task now using the available tools. Do not just acknowledge the request. Submit finish with status give_up when done. Never claim physical success. ",
                "Read-only inspection. No motion. Describe current observations and finish give_up. ",
                "",
            ][kind]
            self.wait_job(
                "run",
                "readonly" if kind == 1 else "hybrid",
                "--run-id",
                self.episode_id,
                "--env-url",
                f"http://127.0.0.1:{PORTS['env']}",
                "--provider-url",
                f"http://127.0.0.1:{PORTS['planner']}/v1",
                "--output-dir",
                self.output / "agent",
                "--interaction-mode",
                mode,
                "--instruction",
                prefix + task,
                "--episode-timeout-s",
                300,
                "--wuji-action-limit",
                str(self.limit),
                "--max-turns",
                12,
            )
            results = list(self.output.glob("agent/*/result.json"))
            if len(results) != 1 or json.loads(results[0].read_text()).get("error"):
                raise RuntimeError("Agent 未正常结束，请查看本轮结果")
        except BaseException:
            if not self.cancel.is_set():
                self.stop("env")
            raise
        self.stop("env")
