# Run the original planner on the FR3/Wuji tomato station

The `fr3_wuji_tomato` integration runs through the upstream CLI, agent SDK, context, skills, scene tools, tool executor, Hybrid ActorRunner, prepared episode and trajectory recorder. Local Qwen4 is the planner. The target-conditioned Pi05 checkpoint predicts motor actions. The legacy desktop UI and fixed-prompt Evo replay remain separate.

## Prepare the software

From the checkout root, install the framework with `uv venv --python 3.11 .venv` and `uv pip install --python .venv/bin/python -e .`. The policy interpreter, SDKs, calibrated hardware configuration, and bridge environment described in the [station guide](README.md) are external dependencies. The standalone actor uses that bridge environment and the station OpenPI client.

Configure the private `.env.local` using [.env.example](../../.env.example). For Qwen4, provide a llama-server build supporting the model's architecture, the first GGUF shard and the matching vision projector. Keep both shards in the same directory. The verified workstation used llama.cpp build 13146 and the UD-IQ4_XS quantization. Model weights and native libraries are not distributed here.

Use the updated full station patch when preparing a fresh private Pi05 copy. For a copy already matching the initial RUA_uni station patch, apply only [the planner upgrade](patches/pi05-planner-upgrade.patch) in that copy after `git apply --check` passes. It adds an optional timeline factory and a callback after device submission. Default control behavior is unchanged. Link the copy's harvest module to this checkout. Run `./harvest.sh check` and `./harvest.sh test`. The legacy desktop link does not need to change.

## Reproduce a hardware-free episode

Start the following three commands in separate terminals from the checkout root. Wait until Qwen and Pi05 are ready, including Pi05 warmup. All three services bind to loopback by default.

```bash
./harvest.sh planner
./harvest.sh policy
./harvest.sh actor
```

In a fourth terminal, supply one station NPZ with synchronized RGB and state and choose a new output path. Its parent directory must exist.

```bash
./harvest.sh smoke /path/to/inference-0000.npz /path/to/new-replay-run
```

The smoke command creates a dedicated recorded environment, pins the expected episode identity, invokes the real planner and actor, checks for exactly two acknowledged virtual samples and shuts down the recorded environment. The virtual device updates joint state and reuses the recorded pictures. This checks protocol and inference behavior, not task success. The station's own limits are loaded for virtual execution. A portable standalone environment can take `--limits-json` with `limits.lower` and `limits.upper` arrays from the station runtime.

For a Qwen-only check, start the planner and use `./harvest.sh env --record /path/to/inference-0000.npz --output-dir /path/to/new-env`, then `./harvest.sh run readonly --instruction 'Inspect the head camera and describe the scene.'`. Each environment hosts one episode. Start a fresh one after finish.

## Connect the live station

For RGB and joint feedback without action tools, use `./harvest.sh env --live-readonly --output-dir /path/to/new-env` and `./harvest.sh run readonly`. This opens the station's actual sensor readers. Use the existing station setup for calibrated cameras, device addresses and measured joints.

Starting `./harvest.sh env --supervised-execute --output-dir /path/to/new-env` explicitly starts physical controllers, acquires the station lock and enters a bounded hold at measured pose. Start it only during a supervised hardware session. The existing model service must be ready. Use `--start-cameras` only when this process should own camera startup. With the planner and actor services running, `./harvest.sh run hybrid` starts the task. The original desktop launcher must not be running a simultaneous control session. Device admission, speed smoothing, tracking checks, per-frame deadlines, stop handling and shutdown stay with the native station. A missed sensor, expired command, failed device submission or unknown execution must not trigger a physical retry.

## What crosses the boundary

- Three RGB inputs are cam0 (head), cam1 (left wrist) and cam2 (right wrist). Joint order in radians is left arm 7, left hand 20, right arm 7, right hand 20.
- As in the Cherry Tomato simulation, the actor predicts 50 rows, the runner selects a bounded prefix and each sample has its own state-versioned command and receipt. The worker interpolates each sample on the native 100 Hz control loop and holds between commands. Planner mode does not overlap or replace unexecuted tails with RTC follow-up predictions. The legacy UI retains that capability. Transport and inference time affect end-to-end throughput.
- Normal execution uses both sides and the checkpoint task instruction. A targeted phase accepts only the left group, with a planner-reviewed frame ID, measured attempt number, fruit ID and head-camera box. The binding holds all 27 right-side joints. The station rechecks freshness, measured stability, prior withdrawal and current views before admitting recovery. Motion checks are admission evidence, not an independent fruit classifier. Each accepted single-miss recovery is limited to one proposal per fruit/attempt. A rejection returns control to the planner.
- After a native sample, the receipt identifies the actual controller frame and reports measured joints. It establishes submission; fruit detachment and delivery require separate evidence. A planner-selected `finish` is recorded separately from the official verdict. With no external review, task success remains unknown. Optionally pass `--evaluation FILE` when starting the environment. The operator can supply a JSON object with the current `episode_id` (in the environment output), boolean `task_success` and a nonempty `evidence` description before finalization.
- The launcher defaults to immediate tool feedback and no separate VLA reviewer. The original runner also supports its optional reviewer. An old proposal can expire while being reviewed. Use recorded runs to measure the full round-trip time before enabling this option on hardware.

Inspect `actor_sessions/*/summary.json`, the saved chunk predictions, `finish_request.json`, `native_outcome.json` and `result.json` in the original run output. The virtual replay and the native timed controller can be tested independently.
