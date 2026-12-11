# FR3/Wuji tomato harvest

For the original Agent SDK and tool-driven Qwen4 planner, use the [planner deployment guide](PLANNER.md). This page covers the legacy UI and the shared station dependencies.

This checkout includes the local 54-joint tomato-harvesting adaptation on top of `main` at `a60cf70`. Pi05 predicts the normal pick-and-place motion. Qwen reviews head, left-wrist and right-wrist images. The station compares this visual evidence with measured fingertip motion before asking the controller for a recovery. The existing station controller owns the hardware commands.

| Where to look | What it contains |
| --- | --- |
| [Station UI](ui/deploy_ui.py) | Checkpoint and Qwen directory selection, launch settings, and the Agent checkbox. |
| [Session](deploy/tomato_agent/session.py), [pick attempts](deploy/tomato_agent/pick_attempts.py), [single-miss review](deploy/tomato_agent/retry_watch.py) | Handoff decisions, result review, and completion tracking. |
| [Tool registration](deploy/tomato_agent/actor_phase.py), [handoff](deploy/tomato_agent/handoff.py) | Upstream Hybrid `actor_act`, the station's `harvest` tool, command identity and controller receipts. |
| [Pi05 patch](patches/pi05-station.patch), [source hashes](patches/station-files.json) | Changes to 15 paths in the separate station deployment, including the RTC consumer, target prompt, diagnostics and control timing. |
| [Evo actor](evo_actor/) | Independent Actor v3 inference and recorded-observation replay for the fixed-prompt Evo model. |

## What the robot does

1. The UI selects the checkpoint. With the Agent enabled, the station starts a Qwen observer alongside the Pi05 policy. Fresh images and measured motion can identify two failed attempts on the same attached fruit with similar paths. A separate path allows one fixed-right retry after one measured miss, a later independent visual check, and a stable pose.
2. At a policy boundary, the station requests an inspection and checks the target again after the controller settles. Depending on the new evidence it can queue a targeted left-hand pick, allow a bounded right-hand roll when the left has cleared, or resume normal Pi05 control. Qwen supplies visual judgments. Pi05 supplies the joint targets for the targeted pick. The station registers the two tools with the upstream toolkit and serial executor.
3. A targeted phase normally allows up to six predictions of 50 rows each. RTC can replace a prediction's unused rows. A submission receipt records an accepted action. The vision review tracks basket placements and drops separately. A remaining or obscured last fruit keeps the job open. Completion requires a confirmed basket event and evidence for the empty truss being returned and released.

## Local dependencies

Use a prepared FR3/Wuji Pi05 station tree with its existing Python environment, camera/robot packages and limits. The [source hashes](patches/station-files.json) identify the expected versions of each Pi05 file before and after applying the station patch.

| Environment setting | Value |
| --- | --- |
| `PI05_SOURCE` | Absolute root of the prepared Pi05 tree. For a separate installation choose a private working copy under your own project directory. |
| `TOMATO_VISION_PYTHON` | Python interpreter with the station's Qwen and Torch dependencies. Defaults to the invoking Python. |
| `TOMATO_KINEMATICS_SOURCE` | Directory containing `fr3_wuji_eef_replay` if this package is not installed in the policy interpreter. |
| `TOMATO_ROBOT_URDF`, `TOMATO_CALIBRATION` | Absolute paths to the station's matching FR3/Wuji URDF and calibration YAML. |
| `WUJI_RIGHT_ADDRESS` | The configured address and port of the station's right hand. |
| `TOMATO_CHECKPOINT`, `TOMATO_VISION_MODEL` | Optional initial UI selections. Saved UI choices take precedence. Both folders can be chosen in the UI. |
| `TOMATO_BRIDGE_VENV` | Optional path to the existing bridge environment with compatible Python and framework dependencies. Defaults to `evo_actor/.venv` under this example. |
| `TOMATO_EVO_ROOT`, `OPENPI_CLIENT_SOURCE` | Optional Evo deployment root and OpenPI client source for the separate Evo profile. Supply the manifest using `--manifest` when calling the standalone Evo bridge or replay CLI. |

The branch resolves the framework from this checkout and reads workstation locations from these settings. Weights, virtual environments, raw recordings and run directories stay on the station.

## Verify without moving the robot

Open a terminal at the root of this branch. Set `PI05_SOURCE` to a prepared station tree that already contains the recorded Pi05 changes and set `TOMATO_BRIDGE_VENV` if the policy interpreter needs the bridge dependencies. Then run the following commands. They use simulated devices and recorded or synthetic inputs.

```bash
repo=$PWD
station="$repo/examples/fr3_wuji_harvest"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$station:$repo:${PI05_SOURCE:?Set PI05_SOURCE}"
"$PI05_SOURCE/.venv/bin/python" -B -c 'from deploy.tomato_agent import session; print(session.__file__)'
"$PI05_SOURCE/.venv/bin/python" -B -m pytest -q -p no:cacheprovider "$station/deploy/tomato_agent"
```

Check that the printed file belongs to this checkout. The harvesting modules use Pi05 as a namespace package. The deployment shell script resets `PYTHONPATH`, so pointing an editor at this folder alone does not change the station installation.

## Connect a separate prepared station copy

For deployment integration, set `PI05_SOURCE` to a dedicated station copy with its working dependencies and set `station` as above. The hash table uses a null before-hash for a newly added file. Use these read-only checks in the copy to identify its patch state.

```bash
git -C "$PI05_SOURCE" apply --check "$station/patches/pi05-station.patch"
git -C "$PI05_SOURCE" apply --reverse --check "$station/patches/pi05-station.patch"
```

If the forward check passes and the files match the before-hashes, apply the patch in the copy with `git -C "$PI05_SOURCE" apply "$station/patches/pi05-station.patch"`. If the reverse check passes and the after-hashes match, the station changes are already present. A mixed or different version needs file-by-file comparison against the hash table.

In the dedicated copy, `deploy/tomato_agent` must resolve to this checkout's module directory. If that path is free, use the following command. If an old link exists in the copy, inspect its destination first. Preserve the working installation's link.

```bash
ln -s "$station/deploy/tomato_agent" "$PI05_SOURCE/deploy/tomato_agent"
readlink -f "$PI05_SOURCE/deploy/tomato_agent"
```

With the station settings exported, open this checkout's legacy UI using `./harvest.sh legacy-ui` or `/usr/bin/python3 "$station/ui/deploy_ui.py"`. The launcher exposes separate configuration-check, observation and hardware-execution actions.

## Evo inference and recorded replay

Use the same Python major and minor version as the policy interpreter for the bridge environment. If needed, install the bridge dependencies from the root of the checkout with the following commands. Set `PI05_SOURCE` in the shell to the prepared station before running them.

```bash
bridge="$PWD/examples/fr3_wuji_harvest/evo_actor"
uv venv --python "$PI05_SOURCE/.venv/bin/python" "$bridge/.venv"
uv pip install --python "$bridge/.venv/bin/python" -r "$bridge/requirements.txt"
```

Install the station's compatible OpenPI client or set `OPENPI_CLIENT_SOURCE` in the local profile. With the existing Evo WebSocket inference service running, start the HTTP bridge in one terminal and submit a recorded observation from another.

```bash
./harvest.sh serve --manifest /path/to/evo_actor_manifest.json
./harvest.sh replay /path/to/observation.npz --manifest /path/to/evo_actor_manifest.json --output runs/replay-01
```

Choose a new output directory for each replay. The result contains `actions.npy` (50 rows of 54 absolute joint targets) and `report.json`. This endpoint accepts the checkpoint's fixed prompt and produces predictions without robot actuation. Targeted fruit recovery in the station UI requires a target-conditioned 54D checkpoint.

## Moving an existing TY station

Use a dedicated Pi05 deployment copy to leave an existing installation available. Keep the matching policy environment, native dependencies, device configuration, checkpoint and calibration on the workstation. When the copy was already patched for TY, compare its files against the manifest. The recorder in this checkout reads `TOMATO_EVO_ROOT` to locate the Evo robot launcher. If only that file differs, update the old literal path in its Evo branch to the expression in the patch, in the private copy only. Point that copy's harvest module link to this checkout. Run `./harvest.sh check` to check the file hashes and resolved module path, and `./harvest.sh test` for the hardware-free regressions. Weights, recordings, virtual environments, the private Pi05 tree and machine addresses are excluded from Git.
