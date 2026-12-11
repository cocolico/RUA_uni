"""Actor v3 service for the target-conditioned Pi05 station WebSocket."""

import argparse
import json
from pathlib import Path

import numpy as np
from uni_robot_agent.services.actor.contracts import ActorInfo, NumericChunk
from uni_robot_agent.services.actor.images import decode_image
from .protocol import actor_profile, CAMERAS, IMAGE_KEYS, IMAGE_SHAPES
from .target import validate_target


class Pi05Actor:
    def __init__(self, uri, checkpoint):
        from deploy.fr3_wuji_models.model_54d_fullft_rtc.serve import (
            checkpoint_contract,
            DEFAULT_PROMPT,
        )

        self.expected, _ = checkpoint_contract(checkpoint)
        self.prompt = DEFAULT_PROMPT
        self.uri = uri
        digest = self.expected["checkpoint_manifest_sha256"]
        self.info = ActorInfo(
            model="pi05",
            runtime="station_ws",
            model_id=digest,
            checkpoint_sha256=digest,
            model_config_name="fr3_wuji_54d",
            profile=actor_profile(),
        )

    def create_session(self):
        from openpi_client import msgpack_numpy
        from websockets.sync.client import connect

        ws = connect(
            self.uri,
            compression=None,
            proxy=None,
            open_timeout=8,
            close_timeout=2,
            max_size=32 * 1024 * 1024,
        )
        try:
            meta = msgpack_numpy.unpackb(ws.recv(timeout=10))
            if (
                any(meta.get(k) != v for k, v in self.expected.items())
                or meta.get("warmed_up") is not True
                or meta.get("tomato_target_box") != "cam0_xyxy_1000_v1"
            ):
                raise ValueError(
                    "Station identity, readiness or target interface mismatch"
                )
        except BaseException:
            ws.close()
            raise
        return ws

    def predict_batch(self, requests):
        from openpi_client import msgpack_numpy as codec

        if len(requests) != 1:
            raise ValueError("One policy stream per station")
        (work,) = requests
        obs = work.observation
        scope = json.loads(obs.instruction)
        if (
            not isinstance(scope, dict)
            or set(scope) != {"target"}
            or not isinstance(scope["target"], dict)
        ):
            raise ValueError("Expected station target conditioning")
        packet = {
            "prompt": self.prompt,
            "observation/state": np.asarray(obs.state, dtype=np.float32),
        }
        if (
            packet["observation/state"].shape != (54,)
            or not np.isfinite(packet["observation/state"]).all()
        ):
            raise ValueError("Expected finite 54D state")
        if scope["target"]:
            validate_target(scope["target"])
            packet["tomato_target_box"] = np.asarray(
                scope["target"]["head_box"], dtype=np.int32
            )
        for name in CAMERAS:
            pixels = decode_image(obs.images[name])
            if pixels.shape != IMAGE_SHAPES[name] or pixels.dtype != np.uint8:
                raise ValueError(f"Wrong station RGB for {name}")
            packet[IMAGE_KEYS[name]] = pixels
        work.state.send(codec.packb(packet))
        response = work.state.recv(timeout=10)
        if isinstance(response, str):
            raise ValueError("Policy server returned an error")
        actions = np.asarray(codec.unpackb(response)["actions"])
        if (
            actions.shape != (50, 54)
            or actions.dtype.kind != "f"
            or not np.isfinite(actions).all()
        ):
            raise ValueError("Expected a finite 50 x 54 joint prediction")
        return [
            NumericChunk(actions=actions.tolist(), evidence={"conditioning": scope})
        ]

    def close_session(self, state):
        state.close()

    def close(self):
        pass


def main():
    from uni_robot_agent.services.actor.routes import build_router
    from uni_robot_agent.services.actor.service import ActorService
    from uni_robot_agent.services.hosting import create_app, serve

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--upstream", default="ws://127.0.0.1:8007")
    parser.add_argument("--port", type=int, default=18762)
    args = parser.parse_args()
    service = ActorService(
        Pi05Actor(args.upstream, args.checkpoint), max_batch_size=1, max_sessions=1
    )
    try:
        serve(create_app(build_router(service)), host="127.0.0.1", port=args.port)
    finally:
        service.close()


if __name__ == "__main__":
    main()
