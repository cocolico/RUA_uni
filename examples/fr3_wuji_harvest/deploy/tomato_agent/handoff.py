"""Chunk-boundary control protocol. No perception, IK, logging I/O or new device owner here."""

import numpy as np


class Handoff:
    def __init__(self):
        self.phase = "native"
        self.ticket = None
        self.command = None
        self.after_submit = None
        self.since = None
        self.started_at = None
        self.roll_count = 0

    def receipt(self, status, now, **extra):
        if self.command["op"] == "resume" and self.command.get("keep_truss") is True:
            extra["keep_truss"] = True
        if self.command["op"] == "pick" and self.command.get("fruit") is not None:
            extra.update(actor_target=self.command["target"], actor_fruit=self.command["fruit"],
                         policy_chunk=self.restart_number, right_hold_commanded=True)
        return dict(
            event="agent_receipt",
            id=self.command["id"],
            op=self.command["op"],
            ticket=self.ticket,
            status=status,
            at=now,
            **extra,
        )

    def consume(self, msg, timeline, fb, limits, now, notify):
        op = msg["op"]
        if op == "inspect":
            if (
                self.phase != "native"
                or timeline.pending_since is None
                or msg["number"] != timeline.number + 1
            ):
                raise ValueError("Unexpected Agent handoff boundary")
            self.command = msg
            self.ticket = msg["id"]
            self.started_at = now
            self.roll_count = 0
            timeline.pending_since = timeline.pending_rtc = None
            self.phase = "drain"
        else:
            if (
                self.phase != "held"
                or msg.get("ticket") != self.ticket
                or msg.get("basis") != self.command["id"]
            ):
                raise ValueError("Unbound Agent command or observation")
            self.command = msg
            if op == "roll":
                dest = np.asarray(msg["right_arm"], float)
                if (
                    dest.shape != (7,)
                    or not np.isfinite(dest).all()
                    or self.roll_count >= 4
                    or np.max(np.abs(self.anchor[27:34] - dest)) > 0.13
                    or np.max(np.abs(fb.positions[27:34] - msg["seed"])) > 0.008
                    or np.any(dest < limits["lower"][27:34])
                    or np.any(dest > limits["upper"][27:34])
                ):
                    notify(
                        self.receipt(
                            "rejected",
                            now,
                            positions=fb.positions.tolist(),
                            reason="roll envelope or seed",
                        )
                    )
                    return
                self.roll_count += 1
                self.fingers = fb.positions[34:].copy()
                self.old = self.anchor.copy()
                self.anchor[27:34] = dest
                self.roll_start = now
                self.phase = "roll"
            elif op in ("pick", "resume"):
                hold_right = op == "pick" or msg.get("keep_truss") is True
                timeline.right_hold = self.anchor[27:].copy() if hold_right else None
                self.phase = "restart"
                target = msg.get("target") if op == "pick" else None
                restart = timeline.restart_request(now, self.anchor, target)
                self.restart_number = restart["number"]
                notify(restart)
            elif op == "finish":
                self.phase = "finish"
            else:
                raise ValueError("Unknown Agent operation")
        notify(self.receipt("accepted", now))

    def sample(self, timeline, now):
        if self.phase == "drain":
            q, dq = timeline.sample(now)
            if timeline.exhausted(now):
                self.anchor = q.copy()
                self.phase = "settling"
            return q, dq
        if self.phase == "roll":
            u = min(1.0, (now - self.roll_start) / 2.0)
            delta = self.anchor - self.old
            if u == 1.0:
                self.phase = "settling"
            return self.old + delta * (u**3 * (10 - 15 * u + 6 * u * u)), delta * (
                15 * u * u * (1 - u) ** 2
            )
        return self.anchor.copy(), np.zeros(54)

    def submitted(self, fb, now, settled, notify):
        if self.after_submit:
            notify(self.receipt("submitted", now, sequence=self.after_submit))
            self.after_submit = None
        if (
            self.command
            and self.command["op"] == "roll"
            and self.phase in {"roll", "settling"}
        ):
            if np.max(np.abs(fb.positions[34:] - self.fingers)) > 0.06:
                raise RuntimeError("Right fingers moved during grip-preserving roll")
        if self.phase != "settling":
            return
        if not settled(fb, self.anchor) or (
            self.command["op"] == "roll"
            and np.max(np.abs(fb.positions[27:34] - self.anchor[27:34])) > 0.008
        ):
            self.since = None
            return
        self.since = now if self.since is None else self.since
        if now - self.since >= 0.35:
            self.phase = "held"
            self.since = None
            notify(self.receipt("settled", now, positions=fb.positions.tolist()))
