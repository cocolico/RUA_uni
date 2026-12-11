"""Isolate the prepared Pi05 runtime in one supervised child process."""

import os
from multiprocessing.connection import Connection
from pathlib import Path
import signal
import socket
import subprocess
import threading

import numpy as np


class LiveStation:
    physical = True

    def __init__(self, output, execute, start_cameras):
        root = Path(os.environ["PI05_SOURCE"]).resolve()
        repo = Path(__file__).resolve().parents[3]
        self.writable = execute
        self.lock = threading.Lock()
        self.closed = False
        a, b = socket.socketpair()
        self.conn = Connection(a.detach())
        self.log = (output / "station.log").open("wb")
        try:
            # Keep the station interpreter's installed policy/robot packages first.
            command = [
                "bash",
                "-c",
                'source "$1/deploy/fr3_wuji/env.sh"; export PYTHONPATH="$2:$1"; shift 2; exec "$@"',
                "station",
                str(root),
                str(repo),
                str(root / ".venv/bin/python"),
                "-B",
                "-m",
                "uni_robot_agent.integrations.fr3_wuji_tomato.station_owner",
                str(b.fileno()),
                str(output),
                "execute" if execute else "readonly",
                str(int(start_cameras)),
            ]
            self.proc = subprocess.Popen(
                command,
                pass_fds=(b.fileno(),),
                cwd=root,
                start_new_session=True,
                stdout=self.log,
                stderr=subprocess.STDOUT,
            )
            b.close()
            if not self.conn.poll(150):
                raise RuntimeError("Station startup timed out")
            status, data = self.conn.recv()
            if status != "ready":
                raise RuntimeError(f"Station startup failed: {data}")
            self.limits = np.asarray(data)
        except BaseException:
            b.close()
            self.close()
            raise

    def rpc(self, op, *args):
        with self.lock:
            self.conn.send((op, *args))
            if not self.conn.poll(12):
                # Interrupt the station owner immediately on lost acknowledgement.
                # Its native finally blocks stop the worker before sensor teardown.
                if self.proc.poll() is None:
                    self.proc.send_signal(signal.SIGINT)
                self.close()
                raise RuntimeError("Station reply unavailable; execution unknown")
            status, value = self.conn.recv()
            if status != "ok":
                raise RuntimeError(str(value))
            return value

    def snapshot(self):
        return self.rpc("capture")

    def step(self, q, reference, constraints):
        return self.rpc("step", q, reference, constraints)

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if hasattr(self, "proc") and self.proc.poll() is None:
                try:
                    self.conn.send(("close",))
                    self.proc.wait(timeout=45)
                except (OSError, subprocess.TimeoutExpired):
                    self.proc.send_signal(signal.SIGINT)
                    try:
                        self.proc.wait(timeout=40)
                    except subprocess.TimeoutExpired:
                        self.proc.terminate()
                        self.proc.wait(timeout=10)
        finally:
            self.conn.close()
            self.log.close()
