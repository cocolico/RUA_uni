"""FR3/Wuji Evo inference-only backend for uni-robot-agent Actor v3."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from openpi_client import msgpack_numpy
from websockets.sync.client import connect

from observation import IMAGE_KEYS, IMAGE_SHAPES, STATE_ORDER, joint_names
from uni_robot_agent.services.actor.contracts import ActorField, ActorInfo, ActorProfile, NumericChunk
from uni_robot_agent.services.actor.images import decode_image
from uni_robot_agent.services.actor.routes import build_router
from uni_robot_agent.services.actor.service import ActorService
from uni_robot_agent.services.hosting import create_app, serve


DEFAULT_URI = "ws://127.0.0.1:8029"
GROUP_ORDER = ["left_arm_7", "left_hand_20", "right_arm_7", "right_hand_20"]
OUTPUT = "absolute_joint_positions_after_arm_delta_transform"


def profile():
    fields = [ActorField(name=name, unit="rad", semantics="joint_position", control_point=group)
              for group in STATE_ORDER for name in joint_names(group)]
    return ActorProfile(name="fr3_wuji_evo_joint54", cameras=list(IMAGE_KEYS),
                        observation_fields=fields, action_fields=fields, action_horizon=50,
                        control_frequency_hz=30, image_convention="RGB uint8 HWC: cam0 head, cam1 left wrist, cam2 right wrist")


def checked_array(value, shape, label):
    array = np.asarray(value)
    if array.shape != shape or array.dtype.kind != "f" or not np.isfinite(array).all():
        raise ValueError(f"{label} requires finite floats of shape {shape}, got {array.dtype} {array.shape}")
    return array


class EvoBackend:
    def __init__(self, uri, manifest_path):
        self.uri = uri
        data = manifest_path.read_bytes()
        manifest = json.loads(data)
        expected = {"state_dim": 54, "action_dim": 54, "action_horizon": 50, "source_hz": 30,
                    "output_semantics": OUTPUT, "model_action_order": GROUP_ORDER}
        if any(manifest.get(k) != v for k, v in expected.items()):
            raise ValueError("Evo manifest does not match FR3/Wuji physical profile")
        self.prompt = manifest["inference_prompt"]
        self.metadata = {
            "server_profile": "evo_recap_fr3_wuji_inference_only", "hardware_output": False,
            "warmed_up": True, "action_representation": OUTPUT, "action_order": GROUP_ORDER,
            "action_dim": 54, "action_horizon": 50, "source_hz": 30, "prompt": self.prompt,
            "checkpoint_manifest_sha256": manifest["files"]["params/manifest.ocdbt"],
            "training_step": manifest["training_step"], "normalization_sha256": manifest["normalization_sha256"],
        }
        self.info = ActorInfo(model="pi05", runtime="evo_openpi_ws", model_id=hashlib.sha256(data).hexdigest(),
                              checkpoint_sha256=self.metadata["checkpoint_manifest_sha256"],
                              model_config_name="pi05_fr3_wuji", profile=profile())

    def create_session(self):
        ws = connect(self.uri, compression=None, proxy=None, open_timeout=10, close_timeout=2,
                     max_size=32 * 1024 * 1024)
        try:
            metadata = msgpack_numpy.unpackb(ws.recv(timeout=15))
            for key, value in self.metadata.items():
                if metadata.get(key) != value or type(metadata[key]) is not type(value):
                    raise ValueError(f"Evo handshake mismatch: {key}")
            return ws
        except BaseException:
            ws.close()
            raise

    def close_session(self, state):
        state.close()

    def predict_batch(self, requests):
        if len(requests) != 1:
            raise ValueError("Evo accepts one request at a time")
        work = requests[0]
        obs = work.observation
        if obs.instruction != self.prompt:
            raise ValueError("This checkpoint requires its fixed manifest inference_prompt")
        state = np.asarray(obs.state, dtype=np.float32)
        checked_array(state, (54,), "state")
        payload = {"prompt": self.prompt, "observation/state": state}
        for camera, key in IMAGE_KEYS.items():
            pixels = decode_image(obs.images[camera])
            if pixels.shape != IMAGE_SHAPES[camera]:
                raise ValueError(f"{camera} requires {IMAGE_SHAPES[camera]}, got {pixels.shape}")
            payload[key] = pixels
        work.state.send(msgpack_numpy.packb(payload))
        raw = work.state.recv(timeout=120)
        if isinstance(raw, str):
            raise RuntimeError("Evo returned an upstream error: " + raw[:500])
        result = msgpack_numpy.unpackb(raw)
        actions = checked_array(result["actions"], (50, 54), "actions")
        return [NumericChunk(actions=actions.tolist(), evidence={"output_semantics": OUTPUT})]

    def close(self):
        pass  # ActorService closes each session-owned WebSocket.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", default=DEFAULT_URI)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18761)
    args = parser.parse_args()
    service = ActorService(EvoBackend(args.upstream, args.manifest), max_batch_size=1, max_sessions=1)
    try:
        serve(create_app(build_router(service), on_close=service.close), host="127.0.0.1", port=args.port)
    finally:
        service.close()


if __name__ == "__main__":
    main()
