"""Run instructions and independent acceptance checks for a recorded episode."""

import json
import sys
from pathlib import Path

CAP_TASK = """Virtual recording regression only. Write a Python file policy.py in scratch with the native shell and execute it using the documented Robot API. Keep it short. Execute the file once only. Never restart it or repeat a submitted call. Print each receipt. Use the exact top-level fields roll.data["execution_status"] == "blocked", hold.data["execution_status"] == "completed" and verification.data["verdict"] == "unknown". No nested fields or generic status keys. In this order:
1. inspect_attempt(), select_tomato(), then roll_truss(direction=1) as a negative test with no visual confirmation. Require execution_status blocked and stop if it is not blocked.
2. hold_right_hand() once. Only if the hold completed, call actor_act once with active_groups ["left","right"], actions_per_chunk=2, max_chunks=1, instruction="normal harvest", constraints={}.
3. Call verify_pick() and verify_delivery(). These are fixed RGB frames, so both should be unknown. Call finish(status="give_up",summary=...) in the program. Do not claim physical success. No other motions."""
DIRECT_TASK = """Virtual recorded-scene plumbing test only. Call actor_act exactly once with active_groups left and right, actions_per_chunk 2, max_chunks 1, instruction normal harvest, empty constraints. Inspect execution counts and finish with give_up. Recorded RGB cannot establish harvest success."""


def check(root, mode):
    import numpy as np

    summaries = list(root.glob("agent/*/actor_sessions/*/summary.json"))
    if len(summaries) != 1:
        raise ValueError(f"Expected one actor phase, found {len(summaries)}")
    path = summaries[0].parents[2]

    def read(name):
        return json.loads((path / name).read_text())

    actor = json.loads(summaries[0].read_text())
    outcome = read("native_outcome.json")
    run = read("result.json")
    cap = mode == "code_as_policy"
    if (
        run["error"]
        or run["train_partial"]
        or run["config"]["interaction_mode"] != mode
        or outcome["task_success"] is not None
        or outcome["completion_claimed"] != "give_up"
        or outcome["acknowledged_samples"] != 2 + int(cap)
        or (
            actor["executed_actions"],
            actor["acknowledged_commands"],
            actor["execution_uncertain"],
        )
        != (2, 2, False)
    ):
        raise ValueError(f"Unexpected episode outcome in {path}")
    if actor["error"] or actor["artifact_error"] or len(actor["chunks"]) != 1:
        raise ValueError("Expected one fully recorded Pi05 prediction")
    chunk = actor["chunks"][0]
    feedback = chunk["feedback"]
    if (
        feedback["simulated"] is not True
        or feedback["physical_motion"] is not False
        or chunk["observed_state_version"] != int(cap)
        or chunk["after_state_version"] != int(cap) + 2
    ):
        raise ValueError("Expected consecutive virtual state versions")
    with np.load(summaries[0].with_name("00.npz"), allow_pickle=False) as prediction:
        for key in ("raw_actions", "scoped_actions"):
            matrix = prediction[key]
            if matrix.shape != (50, 54) or not np.isfinite(matrix).all():
                raise ValueError(f"Invalid trajectory in {key}")
    if cap:
        files = list((path / "scratch").rglob("*.py"))
        if not any(
            "Robot(" in f.read_text() and "actor_act" in f.read_text() for f in files
        ):
            raise ValueError("No generated Robot policy found")
        events = map(json.loads, (path / "trajectory.jsonl").read_text().splitlines())
        required = [
            "inspect_attempt",
            "select_tomato",
            "roll_truss",
            "hold_right_hand",
            "actor_act",
            "verify_pick",
            "verify_delivery",
            "finish",
        ]
        calls = [
            e
            for e in events
            if e["type"] == "ToolResult" and e["tool_name"] in required
        ]
        if [e["tool_name"] for e in calls] != required or not all(
            e["success"] for e in calls
        ):
            raise ValueError(
                "Missing, repeated or unsuccessful tool in generated policy"
            )
        data = {e["tool_name"]: e["output"] for e in calls}
        if (
            data["inspect_attempt"]["source"] != "recorded_rgb"
            or data["roll_truss"]["execution_status"] != "blocked"
            or data["roll_truss"]["no_execution"] is not True
            or data["hold_right_hand"]["executed_actions"] != 1
            or data["hold_right_hand"]["simulated"] is not True
            or data["hold_right_hand"]["physical_motion"] is not False
            or any(
                data[t]["verdict"] != "unknown"
                for t in ("verify_pick", "verify_delivery")
            )
        ):
            raise ValueError("Unexpected evidence or motion in recorded episode")
        print(
            "Verified generated Python, six harvest tools, one virtual hold and blocked pivot."
        )
    (path / "replay_verification.json").write_text(
        json.dumps(
            {
                "verified": True,
                "interaction_mode": mode,
                "virtual_pi05_samples": 2,
                "virtual_holds": int(cap),
                "physical_motion": False,
            }
        )
    )
    print(
        f"Verified two virtual Pi05 samples, no physical success claim. Artifacts: {path}"
    )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        print(CAP_TASK if sys.argv[1] == "code_as_policy" else DIRECT_TASK)
    else:
        check(Path(sys.argv[2]), sys.argv[1])
