"""UI integration for the station's exported Evo actor."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(os.environ["TOMATO_EVO_ROOT"]).expanduser().resolve() if os.environ.get("TOMATO_EVO_ROOT") else None
CHECKPOINT = ROOT / "checkpoint" if ROOT else None
URI = "ws://127.0.0.1:8029"
CONNECTED = "Evo 模型身份和 RTC 预热状态已确认"
RECORDER_DIR = Path(os.environ["PI05_SOURCE"]) / "deploy" / "fr3_wuji"


def expected_metadata():
    manifest = json.loads((CHECKPOINT / "evo_actor_manifest.json").read_text())
    return {
        "checkpoint": str(CHECKPOINT),
        "server_profile": "evo_recap_fr3_wuji_inference_only",
        "checkpoint_manifest_sha256": manifest["files"]["params/manifest.ocdbt"],
        "normalization_sha256": manifest["normalization_sha256"],
        "training_step": manifest["training_step"],
        "action_representation": manifest["output_semantics"],
        "action_order": manifest["model_action_order"],
        "action_dim": manifest["action_dim"],
        "action_horizon": manifest["action_horizon"],
        "source_hz": manifest["source_hz"],
        "prompt": manifest["inference_prompt"],
        "hardware_output": False,
        "warmed_up": True,
        "rtc_warmed_up": True,
    }


def connect_model():
    from openpi_client import msgpack_numpy
    from websockets.sync.client import connect

    manager = ["bash", str(ROOT / "inference.sh")]
    subprocess.run([*manager, "start"], check=True)
    expected = expected_metadata()
    deadline = time.monotonic() + 600
    while True:
        try:
            ws = connect(URI, compression=None, proxy=None, open_timeout=5, close_timeout=1)
            break
        except ConnectionRefusedError:
            status = subprocess.run([*manager, "status"], stdout=subprocess.DEVNULL)
            if status.returncode or time.monotonic() >= deadline:
                raise RuntimeError(f"模型未就绪，请查看 {ROOT / 'runtime/server.log'}")
            time.sleep(1)
    with ws:
        metadata = msgpack_numpy.unpackb(ws.recv(timeout=10))
        for key, value in expected.items():
            if metadata.get(key) != value:
                raise ValueError(f"Evo 服务元数据不匹配：{key}")
        print(CONNECTED, flush=True)
        # Stay attached until the UI disconnects or the independent server exits.
        ws.recv()
        raise RuntimeError("模型连接收到意外消息")


def observe():
    sys.path.insert(0, str(RECORDER_DIR))
    import observation
    import record_inference

    expected = expected_metadata()
    observation.PROMPT = expected["prompt"]
    record_inference.main(expected_profile=expected)


if __name__ == "__main__":
    action = sys.argv.pop(1)
    if action == "connect":
        try:
            connect_model()
        except KeyboardInterrupt:
            pass
    elif action == "observe":
        observe()
    else:
        raise SystemExit(f"Unknown action: {action}")
