"""Optional best-effort preview from synchronized sensor samples, without extra captures."""

import queue
import threading
import time

import numpy as np


class Preview:
    def __init__(self, directory):
        self.path = directory / "preview.npz"
        self.frames = queue.Queue(maxsize=1)
        self.next_frame = 0.0
        self.worker = None
        self.closed = threading.Event()

    def offer(self, rgb, stamp):
        now = time.monotonic()
        if self.closed.is_set() or now < self.next_frame or self.frames.full():
            return
        self.next_frame = now + 0.25
        # The controller process is already running before the first sensor callback.
        if self.worker is None:
            self.worker = threading.Thread(target=self._write, daemon=True)
            self.worker.start()
        self.frames.put_nowait((stamp, {k: v[::2, ::2].copy() for k, v in rgb.items()}))

    def _write(self):
        tmp = self.path.with_suffix(".tmp")
        while not self.closed.is_set():
            try:
                stamp, frames = self.frames.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                with tmp.open("wb") as stream:
                    np.savez(stream, stamp=stamp, **frames)
                tmp.replace(self.path)
            except OSError:
                # Storage failures must not propagate to the sensor loop.
                self.closed.set()

    def close(self):
        self.closed.set()
        if self.worker is not None:
            self.worker.join(timeout=0.5)
