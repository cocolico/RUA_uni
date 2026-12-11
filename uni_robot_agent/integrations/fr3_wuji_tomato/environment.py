"""Prepared devices-2 service for recorded, live read-only and supervised stations."""

import argparse
import json
import time
from collections import OrderedDict
from pathlib import Path
from uuid import uuid4

import numpy as np

from uni_robot_agent.services.environment.contracts import (
    CameraDescription,
    RequestRejected,
)
from uni_robot_agent.services.environment.device_contracts import (
    DeviceDescription,
    DeviceEnvironmentDescription,
    DeviceEpisodeInfo,
    DeviceState,
    ObservedControlStep,
)
from uni_robot_agent.services.environment.snapshots import (
    CameraFrame,
    CapturedObservation,
)

from .protocol import CAMERAS, CONTROL_DT, DEVICE_SPECS, IMAGE_KEYS, IMAGE_SHAPES, TASK
from .target import check_attempt


class RecordedStation:
    """Recorded RGB/state. Optional loopback only acknowledges virtual samples."""

    physical = False

    def __init__(self, path, simulate, limits=None):
        self.writable = simulate
        with np.load(path, allow_pickle=False) as data:
            self.q = data["observation/state"].copy()
            self.rgb = {c: data[k].copy() for c, k in IMAGE_KEYS.items()}
        if simulate and limits is None:
            raise ValueError("Virtual execution requires the station joint limits")
        self.limits = limits
        self.tick = 0

    def snapshot(self):
        return (
            self.q.copy(),
            self.rgb,
            time.time(),
            {"frame_id": f"record-{self.tick}", "source": "recorded_rgb"},
        )

    def step(self, q, reference, constraints):
        self.q = q.copy()
        self.tick += 1
        return {
            "execution_status": "completed",
            "steps_executed": 1,
            "duration_s": CONTROL_DT,
            "simulated": True,
            "physical_motion": False,
        }

    def close(self):
        pass


class StationAdapter:
    def __init__(self, station, episode_id, evaluation=None):
        self.evaluation = evaluation
        self.station, self.episode_id = station, episode_id
        self.steps, self.finished = 0, False
        self.references = OrderedDict()
        self.unknown = False
        limits = np.asarray(station.limits)
        if station.limits is not None and (
            limits.shape != (54, 2)
            or not np.isfinite(limits).all()
            or np.any(limits[:, 0] >= limits[:, 1])
        ):
            raise ValueError("Invalid 54D station limits")
        self.description = DeviceEnvironmentDescription(
            world_frame="world",
            devices=[
                DeviceDescription(
                    name=n,
                    kind=k,
                    joint_names=list(j),
                    joint_units=dict.fromkeys(j, "rad"),
                    joint_limits=limits[a:b].tolist()
                    if station.limits is not None
                    else [],
                )
                for n, k, j, a, b in DEVICE_SPECS
            ]
            + [
                DeviceDescription(
                    name="robot",
                    kind="assembly",
                    capabilities=["coordinated_control", "observed_control"]
                    if station.writable
                    else [],
                )
            ],
            cameras=[
                CameraDescription(name=c, has_depth=False, has_calibration=False)
                for c in CAMERAS
            ],
            metadata={
                "action_binding": "fr3_wuji_joint54",
                "physical_hardware": station.physical,
                "finish_statuses": ["success", "failure", "give_up"],
                "control_frequency_hz": 30,
                "camera_roles": dict(
                    zip(CAMERAS, ("head", "left_wrist", "right_wrist"))
                ),
            },
        )
        self.refresh()

    def refresh(self):
        q, rgb, ts, evidence = self.station.snapshot()
        if (
            np.shape(q) != (54,)
            or not np.isfinite(q).all()
            or any(
                rgb[c].shape != IMAGE_SHAPES[c] or rgb[c].dtype != np.uint8
                for c in CAMERAS
            )
        ):
            raise ValueError("Invalid synchronized station sample")
        self.q, self.rgb, self.ts, self.evidence = np.asarray(q), rgb, ts, evidence

    def read_state(self):
        if self.station.physical and not self.finished:
            self.refresh()
        return self._captured_state()

    def _captured_state(self):
        return DeviceState(
            devices={
                n: {
                    "joint_positions_rad": dict(
                        zip(j, self.q[a:b].tolist(), strict=True)
                    )
                }
                for n, _, j, a, b in DEVICE_SPECS
            },
            state_version=self.steps,
            completed_commands=self.steps,
            measured_at=self.ts,
            ended=self.finished,
            metadata=self.evidence,
        )

    def capture(self, cameras=None, *, high_resolution=False):
        names = list(CAMERAS) if cameras is None else cameras
        if not names or len(set(names)) != len(names) or set(names) - set(CAMERAS):
            raise RequestRejected("Unknown or duplicate camera")
        self.refresh()
        ref = self.evidence["frame_id"]
        self.references[ref] = (self.q.copy(), dict(self.evidence), self.ts)
        while len(self.references) > 64:
            self.references.popitem(last=False)
        return CapturedObservation(
            self.episode_id,
            self.steps,
            self.ts,
            self._captured_state().model_dump(mode="json"),
            {c: CameraFrame(rgb=self.rgb[c]) for c in names},
            terminated=self.finished,
        )

    def flatten(self, cmd):
        if self.finished or self.unknown or not self.station.writable:
            raise RequestRejected("Station does not admit motion")
        if (
            not isinstance(cmd, ObservedControlStep)
            or cmd.reference not in self.references
            or cmd.device != "robot"
            or abs(cmd.duration_s - CONTROL_DT) > 1e-9
            or cmd.heights
            or cmd.velocities
            or set(cmd.joints) != {n for n, *_ in DEVICE_SPECS}
        ):
            raise RequestRejected("Expected a complete observed Wuji sample")
        q = []
        for n, _, j, a, b in DEVICE_SPECS:
            if set(cmd.joints[n]) != set(j) or any(
                cmd.joints[n][i].unit != "rad" for i in j
            ):
                raise RequestRejected(f"Unexpected joint layout on {n}")
            q.extend(cmd.joints[n][i].position for i in j)
        q = np.asarray(q)
        if np.any(q < self.station.limits[:, 0]) or np.any(
            q > self.station.limits[:, 1]
        ):
            raise RequestRejected("Sample exceeds station limits")
        measured, evidence, _ = self.references[cmd.reference]
        scope = cmd.constraints
        if "motion" in scope:
            if not np.array_equal(q, measured):
                raise RequestRejected(
                    "Station primitives require the unmodified measured seed"
                )
            if scope == {"motion": "hold"}:
                return q
            if (
                scope["motion"] != "pivot"
                or set(scope) != {"motion", "direction", "target"}
                or type(scope["direction"]) is not int
                or scope["direction"] not in (-1, 1)
                or not self.station.physical
            ):
                raise RequestRejected("Unsupported station primitive")
            check_attempt(evidence, scope["target"])
        elif scope:
            check_attempt(evidence, scope)
            if not np.allclose(q[27:], measured[27:], atol=1e-7, rtol=0):
                raise RequestRejected("Targeted phase must hold measured right joints")
        return q

    def validate_device(self, command):
        self.flatten(command)

    def preview_device(self, command):
        self.validate_device(command)
        return {"validated": True}

    def execute_device(self, command, *, cancellation):
        q = self.flatten(command)
        if cancellation.is_set():
            return {
                "execution_status": "rejected",
                "steps_executed": 0,
                "duration_s": 0,
                "stop_reason": "cancelled",
            }
        try:
            reply = self.station.step(q, command.reference, command.constraints)
            if (
                reply["execution_status"] == "completed"
                and reply.get("steps_executed") == 1
            ):
                self.steps += 1
            elif reply["execution_status"] != "rejected":
                self.unknown = True
            if cancellation.is_set():
                reply["stop_reason"] = "cancelled_after_current_sample"
            self.refresh()
        except Exception:
            self.unknown = True
            raise
        return reply

    def interrupt_device(self, device):
        return {"accepted": device == "robot", "stops_after_current_step": True}

    def finish(self, reason, status=None):
        self.finished = True
        result = {
            "task_success": None,
            "reason": reason,
            "completion_claimed": status,
            "evaluation": "requires independent verification",
            "acknowledged_samples": self.steps,
        }
        if self.evaluation and self.evaluation.is_file():
            try:
                review = json.loads(self.evaluation.read_text())
                if (
                    review["episode_id"] != self.episode_id
                    or type(review["task_success"]) is not bool
                    or not isinstance(review["evidence"], str)
                    or not review["evidence"].strip()
                ):
                    raise ValueError(
                        "Expected this episode ID, boolean task_success and independent evidence"
                    )
                result.update(
                    task_success=review["task_success"],
                    evaluation="external_review",
                    evidence=review["evidence"],
                )
            except (KeyError, ValueError, TypeError, OSError) as exc:
                result["evaluation_error"] = str(exc)
        return result

    def close(self):
        self.station.close()


def main():
    from uni_robot_agent.artifacts.store import ArtifactStore
    from uni_robot_agent.services.environment.routes import build_router
    from uni_robot_agent.services.environment.service import EnvironmentService
    from uni_robot_agent.services.hosting import create_app, serve

    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--record", type=Path)
    g.add_argument("--live-readonly", action="store_true")
    g.add_argument("--supervised-execute", action="store_true")
    p.add_argument(
        "--limits-json",
        type=Path,
        help="Station runtime JSON with limits.lower and limits.upper",
    )
    p.add_argument(
        "--simulate",
        action="store_true",
        help="Virtual steps on a recorded image set only",
    )
    p.add_argument(
        "--evaluation",
        type=Path,
        help="Optional operator verdict JSON, read only at finalization",
    )
    p.add_argument("--start-cameras", action="store_true")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--port", type=int, default=18789)
    args = p.parse_args()
    if args.simulate and args.record is None:
        p.error("--simulate requires --record")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.record:
        limits = None
        if args.limits_json:
            values = json.loads(args.limits_json.read_text())["limits"]
            limits = np.column_stack((values["lower"], values["upper"]))
        elif args.simulate:
            import os
            import subprocess

            root = Path(os.environ["PI05_SOURCE"]).resolve()
            raw = subprocess.check_output(
                [
                    root / ".venv/bin/python",
                    "-B",
                    "-c",
                    (
                        "from experiments.weight_motion_eval.reference import reference_limits; "
                        "import json; d,_=reference_limits(); print(json.dumps([d[k].tolist() for k in ('lower','upper')]))"
                    ),
                ],
                cwd=root,
                env={**os.environ, "PYTHONPATH": str(root)},
            )
            limits = np.array(json.loads(raw)).T
        station = RecordedStation(args.record, args.simulate, limits)
    else:
        from .native import LiveStation

        station = LiveStation(output, args.supervised_execute, args.start_cameras)
    try:
        adapter = StationAdapter(station, uuid4().hex, args.evaluation)
        (output / "episode-id.txt").write_text(adapter.episode_id + "\n")
        info = DeviceEpisodeInfo(
            protocol_version="devices-2",
            tool_schema_version="devices-2",
            episode_id=adapter.episode_id,
            task=TASK,
            integration="fr3_wuji_tomato",
            environment=adapter.description,
            capabilities=["published_observations"]
            + (["coordinated_control", "observed_control"] if station.writable else []),
            metadata={
                "physical_hardware": station.physical,
                "finish_statuses": ["success", "failure", "give_up"],
            },
        )
        service = EnvironmentService(adapter, info, ArtifactStore(output / "artifacts"))
        try:
            service.initialize()
            serve(create_app(build_router(service)), host="127.0.0.1", port=args.port)
        finally:
            service.close()
    finally:
        station.close()


if __name__ == "__main__":
    main()
