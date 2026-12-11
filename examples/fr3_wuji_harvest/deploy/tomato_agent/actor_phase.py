"""Bind the upstream hybrid tool contract to the station's existing policy stream."""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
import os
import sys

from .target import target_instruction


# The station checks exactly 50 rows per policy reply. RTC can replace a
# remainder early. Selecting a shorter arbitrary prefix would break its timing.
HORIZON = 50
DEFAULT_CHUNKS = 6
MAX_CHUNKS = 12


def pick_arguments(fruit, box, delivered):
    return {
        "instruction": target_instruction(box),
        "active_groups": ["left_arm", "left_hand"],
        "constraints": {"fruit_id": fruit, "head_box": list(box), "hold_right": True},
        "actions_per_chunk": HORIZON,
        "max_chunks": DEFAULT_CHUNKS,
        "task_progress": {
            "verified_completed": [f"{delivered} observed basket deliveries"],
            "currently_attempting": f"Pick {fruit} with the left hand",
            "remaining": ["Place the detached fruit in the left basket", "Check the truss again"],
        },
    }


def build_tools(dispatch, actor_act):
    station = Path(__file__).resolve().parents[2]
    upstream = str(station.parents[1])
    if upstream not in sys.path:
        sys.path.insert(0, upstream)
    # The station runs its own policy interpreter. Use the existing TY bridge
    # dependencies as a fallback without replacing its installed policy packages.
    if any(find_spec(package) is None for package in ("httpx", "jsonschema")):
        version = f"python{sys.version_info.major}.{sys.version_info.minor}"
        venv = Path(os.environ.get("TOMATO_BRIDGE_VENV", station / "evo_actor" / ".venv"))
        deps = venv / "lib" / version / "site-packages"
        if not deps.is_dir():
            raise RuntimeError(f"Install the TY bridge requirements in {venv} for {version}")
        if str(deps) not in sys.path:
            sys.path.append(str(deps))

    from uni_robot_agent.execution.serial import SerialToolExecutor
    from uni_robot_agent.tools.hybrid.contracts import HybridCapabilities
    from uni_robot_agent.tools.hybrid.provider import tool_specs
    from uni_robot_agent.tools.toolkit import Toolkit, ToolSpec, bind_tools, schema

    berry = {"type": "string", "pattern": "^F[1-9][0-9]{0,2}$"}
    box = {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 1000},
           "minItems": 4, "maxItems": 4}
    target = schema({"fruit_id": berry, "head_box": box, "hold_right": {"const": True}},
                    ("fruit_id", "head_box", "hold_right"))
    caps = HybridCapabilities(groups=("left_arm", "left_hand"), constraint_schema=target,
                              default_actions=HORIZON, max_actions=HORIZON, default_max_chunks=DEFAULT_CHUNKS)

    class StationBinding:
        capabilities = caps
        action_horizon = HORIZON

    actor, = tool_specs(StationBinding())
    props = actor.input_schema["properties"]
    props["active_groups"]["minItems"] = 2
    props["actions_per_chunk"]["minimum"] = HORIZON
    props["max_chunks"]["maximum"] = MAX_CHUNKS
    actor.input_schema["required"].append("constraints")
    actor = replace(actor, description=(
        "Queue a bounded Pi05 phase for one visually verified attached tomato. Keep the right arm and hand "
        "holding the truss. Each admitted prediction uses a fresh observation and the station's 50-row "
        "horizon. The RTC executor can replace its unused remainder. Read submission and settled feedback "
        "and review the new scene at the chunk limit. A queued phase does not confirm a pick."
    ))
    text = {"type": "string", "minLength": 1}
    arm = {"type": "array", "minItems": 7, "maxItems": 7, "items": {"type": "number"}}
    direct = ToolSpec("harvest", "Inspect a chunk boundary, roll a settled truss, resume Pi05, or finish.",
                      schema({"op": {"enum": ["inspect", "roll", "resume", "finish"]}, "id": text,
                              "basis": text, "ticket": {"type": ["string", "null"]},
                              "number": {"type": "integer", "minimum": 1}, "reason": text,
                              "evidence": {"type": "object"}, "right_arm": arm, "seed": arm,
                              "fruit": berry, "target": box, "keep_truss": {"type": "boolean"}},
                             ("op", "id", "basis", "ticket")))
    direct.input_schema["oneOf"] = [
        {"properties": {"op": {"const": op}}, "required": fields}
        for op, fields in (("inspect", ["number"]), ("roll", ["right_arm", "seed", "fruit", "target"]),
                           ("resume", []), ("finish", []))
    ]
    toolkit = Toolkit()
    toolkit.register_tools(bind_tools([actor, direct], provider_id="fr3_wuji",
                                     handlers={"actor_act": actor_act, "harvest": dispatch}))
    return SerialToolExecutor(toolkit)
