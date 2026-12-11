"""Bind 54D FR3 + Wuji OpenPI predictions to coordinated device control steps."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

from uni_robot_agent.services.actor.contracts import (
    ActorObservation,
    NumericChunk,
    validate_vector,
)
from uni_robot_agent.services.actor.images import encode_image
from uni_robot_agent.services.environment.device_contracts import (
    CoordinatedControlStep,
    DeviceEpisodeInfo,
    DeviceRequest,
    JointPositionTarget,
    ObservedControlStep,
)
from uni_robot_agent.tools.hybrid.contracts import (
    HybridCapabilities,
    Proposal,
    StepOutcome,
)
from uni_robot_agent.tools.hybrid.decisions import validate_decision

from .protocol import (
    CAMERAS,
    CONTROL_DT,
    DEVICE_SPECS,
    LAYOUT,
    actor_profile,
)


class WujiBinding:
    name = "fr3_wuji_joint54"
    max_chunks = 12
    reviewer_supported = True
    reviewer_prompt = (
        Path(__file__).resolve().parents[2]
        / "resources/prompts/actor/hybrid_decision.md"
    )

    def __init__(self, description, actor_info):
        if (
            not isinstance(description, DeviceEpisodeInfo)
            or description.integration != "fr3_wuji_tomato"
        ):
            raise ValueError(
                "Wuji binding requires a prepared fr3_wuji_tomato device episode"
            )
        self.description = description
        self.info = actor_info
        environment = description.environment
        self.devices = {item.name: item for item in environment.devices}
        expected_devices = {"robot", *(name for name, *_ in DEVICE_SPECS)}
        if set(self.devices) != expected_devices:
            raise ValueError(
                "Wuji requires left_arm, left_hand, right_arm, right_hand and robot assembly"
            )
        assembly = self.devices["robot"]
        if (
            assembly.kind != "assembly"
            or "coordinated_control" not in assembly.capabilities
        ):
            raise ValueError("Wuji requires a coordinated_control robot assembly")
        self.limits: dict[str, np.ndarray] = {}
        for dev_name, dev_kind, joints, _start, _stop in DEVICE_SPECS:
            device = self.devices[dev_name]
            if device.kind != dev_kind or tuple(device.joint_names) != joints:
                raise ValueError(
                    f"Wuji device {dev_name!r} joint layout differs from the 54D contract"
                )
            if device.joint_units != dict.fromkeys(joints, "rad"):
                raise ValueError(f"Wuji device {dev_name!r} joints must use rad units")
            limits = np.asarray(device.joint_limits, dtype=float)
            if (
                limits.shape != (len(joints), 2)
                or not np.isfinite(limits).all()
                or np.any(limits[:, 0] > limits[:, 1])
            ):
                raise ValueError(
                    f"Wuji device {dev_name!r} requires finite actuator limits"
                )
            self.limits[dev_name] = limits
        self.profile = actor_info.profile
        if self.profile != actor_profile():
            raise ValueError(
                "Actor must declare the exact 54D fr3_wuji_joint54 profile"
            )
        if not set(CAMERAS) <= {camera.name for camera in environment.cameras}:
            raise ValueError(
                "Required fr3_wuji_tomato cameras (head, left_wrist, right_wrist) are unavailable"
            )
        self.capabilities = HybridCapabilities(
            groups=("left", "right"),
            constraint_schema={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "observation_ref": {"type": "string", "minLength": 1},
                    "fruit_id": {"type": "string", "pattern": "^F[1-9][0-9]{0,2}$"},
                    "attempt_number": {"type": "integer", "minimum": 1},
                    "head_box": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 0, "maximum": 1000},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                },
            },
            default_actions=12,
            max_actions=self.profile.action_horizon,
            default_max_chunks=6,
        )

    @property
    def action_horizon(self) -> int:
        return self.profile.action_horizon

    def validate_scope(self, active_groups, constraints):
        if (
            not isinstance(active_groups, list)
            or not active_groups
            or not all(isinstance(group, str) for group in active_groups)
            or len(set(active_groups)) != len(active_groups)
            or not set(active_groups) <= set(self.capabilities.groups)
        ):
            raise ValueError(
                "active_groups must name distinct declared groups from ('left', 'right')"
            )
        from .target import validate_target

        if constraints:
            validate_target(constraints)
            if active_groups != ["left"]:
                raise ValueError("A targeted recovery requires left only")
        elif set(active_groups) != {"left", "right"}:
            raise ValueError("Normal acquisition requires both sides")
        return {"active_groups": list(active_groups), "target": dict(constraints)}

    def encode_scoped_observation(self, inputs, instruction, scope):
        import json

        target = scope["target"]
        if target:
            from .target import check_attempt

            check_attempt(inputs.manifest["state"]["metadata"], target)
        return self.encode_observation(
            inputs, json.dumps({"target": target}, sort_keys=True)
        )

    def _measured_joints(self, manifest) -> dict[str, dict[str, float]]:
        devices_state = manifest["state"]["devices"]
        result: dict[str, dict[str, float]] = {}
        for dev_name, _kind, joints, _start, _stop in DEVICE_SPECS:
            measured = devices_state[dev_name]["joint_positions_rad"]
            if set(measured) != set(joints):
                raise ValueError(
                    f"Measured joints for {dev_name!r} differ from declared layout"
                )
            values = [float(measured[name]) for name in joints]
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Measured joints for {dev_name!r} must be finite")
            result[dev_name] = dict(zip(joints, values, strict=True))
        return result

    def encode_observation(self, inputs, instruction):
        measured = self._measured_joints(inputs.manifest)
        state = [
            measured[dev_name][joint]
            for dev_name, _kind, joints, _start, _stop in DEVICE_SPECS
            for joint in joints
        ]
        validate_vector(state, self.profile.observation_fields, "observation")
        encoded = {}
        for name in CAMERAS:
            with Image.open(inputs.images[name]) as image:
                encoded[name] = encode_image(np.asarray(image.convert("RGB")))
        return ActorObservation(instruction=instruction, state=state, images=encoded)

    def decode_prediction(self, prediction, manifest, images, scope):
        if not isinstance(prediction, NumericChunk):
            raise TypeError("fr3_wuji_tomato requires numeric actor predictions")
        raw = np.asarray(prediction.actions, dtype=float)
        expected_shape = (self.action_horizon, len(self.profile.action_fields))
        if raw.shape != expected_shape or not np.isfinite(raw).all():
            raise ValueError(
                f"Expected finite {expected_shape} fr3_wuji_tomato action matrix"
            )
        measured = self._measured_joints(manifest)
        measured_vec = np.asarray(
            [
                measured[dev_name][joint]
                for dev_name, _kind, joints, _start, _stop in DEVICE_SPECS
                for joint in joints
            ],
            dtype=float,
        )
        scoped = raw.copy()
        active = set(scope["active_groups"])
        rows = []
        clipped = 0
        for values in scoped:
            validate_vector(values.tolist(), self.profile.action_fields, "action")
            if "left" not in active:
                values[0:27] = measured_vec[0:27]
            if "right" not in active:
                values[27:54] = measured_vec[27:54]
            joints_map = {}
            for dev_name, dev_kind, joints, start, stop in DEVICE_SPECS:
                limits = self.limits[dev_name]
                requested = values[start:stop].copy()
                if dev_kind == "arm" and np.any(
                    (requested < limits[:, 0]) | (requested > limits[:, 1])
                ):
                    raise ValueError(f"Arm prediction outside {dev_name} limits")
                applied = np.clip(requested, limits[:, 0], limits[:, 1])
                clipped += int(np.count_nonzero(requested != applied))
                values[start:stop] = applied
                joints_map[dev_name] = {
                    joint: JointPositionTarget(position=float(val), unit="rad")
                    for joint, val in zip(joints, applied.tolist(), strict=True)
                }
            command = ObservedControlStep(
                reference=manifest["state"]["metadata"]["frame_id"],
                constraints=scope["target"],
                device="robot",
                duration_s=CONTROL_DT,
                joints=joints_map,
            )
            self._validate_command(command)
            rows.append(command.model_dump(mode="json"))
        return Proposal(
            rows=rows,
            state_version=manifest["state"]["state_version"],
            current_state=manifest["state"]["devices"],
            images=images,
            raw_actions=raw,
            scoped_actions=scoped,
            metadata={
                "action_kind": "absolute_54d_dual_fr3_wuji_joint_positions",
                "episode_started": manifest["state"]["completed_commands"] > 0,
                "target_limit_policy": "reject_arm_outliers_clip_hand_targets",
                "clipped_values": clipped,
                "inactive_group_policy": "hold_captured_measured_joints",
            },
        )

    def preview(self, proposal, environment):
        scoped = np.asarray(proposal.scoped_actions, dtype=float)
        current = []
        for dev_name, _kind, joints, _start, _stop in DEVICE_SPECS:
            current.extend(
                float(proposal.current_state[dev_name]["joint_positions_rad"][j])
                for j in joints
            )
        current_vec = np.asarray(current, dtype=float)
        summary = {}
        for dev_name, _kind, _joints, start, stop in DEVICE_SPECS:
            deltas = scoped[:, start:stop] - current_vec[start:stop]
            summary[dev_name] = {
                "max_abs_delta_rad": round(float(np.max(np.abs(deltas))), 4),
                "end_abs_delta_rad": round(float(np.max(np.abs(deltas[-1]))), 4),
            }
        return {
            "horizon_steps": len(proposal.rows),
            "duration_s": round(len(proposal.rows) * CONTROL_DT, 4),
            "per_device_delta_summary": summary,
            "clipped_values": proposal.metadata["clipped_values"],
            "interpretation": (
                "Requested absolute 30 Hz joint targets for dual FR3 arms and Wuji hands; "
                "not predicted contact, stem fracture, or task success."
            ),
        }

    def review_context(self, proposal, scope):
        return {
            "current_state": proposal.current_state,
            "preview": proposal.preview,
            "scope": scope,
            "episode_started": proposal.metadata["episode_started"],
            "layout": list(LAYOUT),
        }

    def validate_decision(self, decision, context, actions_per_chunk):
        return validate_decision(decision, context, actions_per_chunk)

    def plan(self, proposal, decision, scope):
        if decision["mode"] == "stop":
            return []
        if (
            decision["mode"] != "student"
            or type(decision["steps"]) is not int
            or not 1 <= decision["steps"] <= len(proposal.rows)
        ):
            raise ValueError(
                "fr3_wuji_tomato only permits a bounded student prefix or stop"
            )
        rows = proposal.rows[: decision["steps"]]
        for row in rows:
            self._validate_command(ObservedControlStep.model_validate(row))
        return rows

    def _validate_command(self, command: CoordinatedControlStep):
        if (
            command.device != "robot"
            or command.velocities
            or command.heights
            or not np.isclose(command.duration_s, CONTROL_DT, atol=1e-10, rtol=0)
            or set(command.joints) != {name for name, *_ in DEVICE_SPECS}
        ):
            raise ValueError(
                "A coordinated sample must address all four FR3/Wuji devices for one 30 Hz step"
            )
        for dev_name, _kind, joints, _start, _stop in DEVICE_SPECS:
            targets = command.joints[dev_name]
            if set(targets) != set(joints):
                raise ValueError(
                    f"A coordinated sample must address every joint of {dev_name!r}"
                )
            limits = self.limits[dev_name]
            for joint, (lo, hi) in zip(joints, limits, strict=True):
                target = targets[joint]
                if target.unit != "rad" or not lo <= target.position <= hi:
                    raise ValueError(
                        f"Target for {dev_name}.{joint} is outside its declared actuator range"
                    )

    def measured_row(self, manifest, constraints):
        measured = self._measured_joints(manifest)
        command = ObservedControlStep(
            reference=manifest["state"]["metadata"]["frame_id"],
            constraints=constraints,
            device="robot",
            duration_s=CONTROL_DT,
            joints={
                name: {
                    j: JointPositionTarget(position=v, unit="rad")
                    for j, v in side.items()
                }
                for name, side in measured.items()
            },
        )
        return command.model_dump(mode="json")

    def compile_row(self, row, state):
        command = ObservedControlStep.model_validate(row)
        self._validate_command(command)
        return command

    def dispatch(self, environment, command, expected_state_version):
        return environment.device_step(
            DeviceRequest(
                command=command, expected_state_version=expected_state_version
            )
        )

    def outcome(self, reply, command):
        feedback, status = reply.feedback, reply.execution_status
        count = feedback["steps_executed"]
        if (
            type(count) is not int
            or count not in (0, 1)
            or (status == "completed" and count != 1)
        ):
            raise ValueError(
                "A completed coordinated receipt must establish exactly one native sample"
            )
        return StepOutcome(
            status=status,
            completed_samples=int(status == "completed"),
            execution_started=count > 0,
            duration_s=feedback["duration_s"],
            stop_reason="native_terminal"
            if reply.state_after.ended
            else feedback.get("stop_reason"),
            feedback=feedback,
        )


def create_binding(name, args, description, actor_info):
    if name not in (None, WujiBinding.name):
        raise ValueError("Select fr3_wuji_joint54 for this actor profile")
    from dataclasses import replace

    binding = WujiBinding(description, actor_info)
    limit = getattr(args, "wuji_action_limit", binding.action_horizon)
    if not 1 <= limit <= binding.action_horizon:
        raise ValueError("Invalid Wuji action prefix bound")
    binding.capabilities = replace(
        binding.capabilities,
        max_actions=limit,
        default_actions=min(limit, binding.capabilities.default_actions),
    )
    return binding
