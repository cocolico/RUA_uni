"""Submit one recorded RGB and proprioception snapshot through the official ActorClient."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from uni_robot_agent.services.actor.client import ActorClient
from uni_robot_agent.services.actor.contracts import ActorObservation
from uni_robot_agent.services.actor.images import encode_image
from bridge import IMAGE_KEYS, IMAGE_SHAPES, checked_array, profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("--actor", default="http://127.0.0.1:18761")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_bytes())
    with np.load(args.record, allow_pickle=False) as saved:
        state = checked_array(saved["observation/state"], (54,), "recorded state")
        images = {}
        image_details = {}
        for cam, key in IMAGE_KEYS.items():
            img = saved[key]
            if img.shape != IMAGE_SHAPES[cam] or img.dtype != np.uint8:
                raise ValueError(f"Invalid recording for {key}")
            images[cam] = encode_image(img)
            image_details[cam] = {"source": key, "shape": list(img.shape), "dtype": str(img.dtype),
                                  "pixel_sha256": hashlib.sha256(img.tobytes()).hexdigest()}
        recorded_prompt = str(saved["prompt"]) if "prompt" in saved else None
    observation = ActorObservation(instruction=manifest["inference_prompt"], state=state.tolist(), images=images)
    args.output.mkdir(parents=True, exist_ok=False)
    client = ActorClient(args.actor, expected_profile=profile(),
                         checkpoint_sha256=manifest["files"]["params/manifest.ocdbt"])
    try:
        started = time.monotonic()
        reply = client.predict(observation)
        elapsed = time.monotonic() - started
        actions = checked_array(reply.actions, (50, 54), "HTTP action output")
        np.save(args.output / "actions.npy", actions, allow_pickle=False)
        report = {"actor": args.actor, "protocol": client.info.protocol, "model_id": reply.model_id,
                  "checkpoint_sha256": reply.checkpoint_sha256, "request_id": reply.request_id,
                  "record": str(args.record.resolve()), "record_sha256": hashlib.sha256(args.record.read_bytes()).hexdigest(),
                  "recorded_prompt": recorded_prompt, "inference_prompt": observation.instruction,
                  "state_shape": list(state.shape), "state_dtype": str(state.dtype), "state_finite": True,
                  "images": image_details, "actions_shape": list(actions.shape), "actions_finite": True,
                  "seconds": round(elapsed, 3), "evidence": reply.prediction.evidence}
    finally:
        client.close()
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
