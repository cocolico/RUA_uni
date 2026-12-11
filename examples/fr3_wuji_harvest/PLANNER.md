# Run the original planner on the FR3/Wuji tomato station

The `fr3_wuji_tomato` integration runs through the upstream CLI, agent SDK, context, skills, scene tools, tool executor, Hybrid ActorRunner, prepared episode and trajectory recorder. Local Qwen4 is the planner. The target-conditioned Pi05 checkpoint predicts motor actions. The legacy desktop UI and fixed-prompt Evo replay remain separate.

## Prepare the software

From the checkout root, install the framework with `uv venv --python 3.11 .venv` and `uv pip install --python .venv/bin/python -e '.[fr3_wuji]'`. The policy interpreter, SDKs, calibrated hardware configuration, and bridge environment described in the [station guide](README.md) are external dependencies. The standalone actor uses that bridge environment and the station OpenPI client.

Configure the private `.env.local` using [.env.example](../../.env.example). For Qwen4, provide a llama-server build supporting the model's architecture, the first GGUF shard and the matching vision projector. Keep both shards in the same directory. The verified workstation used llama.cpp build 13146 and the UD-IQ4_XS quantization. The launcher defaults to a 65,536-token context for generated code and receipts. Adjust `PLANNER_CONTEXT` to fit your GPU and task. Model weights and native libraries are not distributed here.

Use the updated full station patch when preparing a fresh private Pi05 copy. For a copy already matching the initial RUA_uni station patch, apply only [the planner upgrade](patches/pi05-planner-upgrade.patch) in that copy after `git apply --check` passes. It adds an optional timeline factory and a callback after device submission. Default control behavior is unchanged. Link the copy's harvest module to this checkout. Run `./harvest.sh check` and `./harvest.sh test`. The legacy desktop link does not need to change.

## Start from one window

Run `./harvest.sh ui` in the checkout or point a desktop launcher at this command. The console uses the system Python 3 with Tk, Bash and the framework interpreter. Set `HARVEST_RECORD` in the private `.env.local` to preselect a station recording. A recording is one NPZ with a 54-element `observation/state`, a 400 × 640 RGB `observation/image`, and two 480 × 640 RGB arrays named `observation/left_wrist_image` and `observation/right_wrist_image`. Use the original uint8 camera arrays. An action-only file from a motion log does not contain these inputs.

The console starts in recorded mode with Code as Policy selected. The first run can spend several minutes warming both Pi05 inference paths. The model process stays available for subsequent runs. The console owns only the processes it starts, checks service readiness and pins each prepared environment to its generated episode ID. Close separately launched services on the same ports before using it.

| Control | Launcher action |
|---|---|
| Replay verification | Start Qwen, Pi05 and Actor, then run `smoke` with a fixed regression task and a new output directory |
| Run Agent | Start missing dependencies, prepare the selected environment, pass the editable instruction and interaction mode to `run`, then close that episode |
| Model services | Start `planner`, `policy` and `actor` together or individually |
| Environment | Start `env` explicitly for one run or close it. Close it before switching data or modes |
| Configuration and offline tests | Run `check` or `test` |
| Run folder and logs | Open per-episode artifacts or the launcher's logs under `.local/console/` |
| Stop all | Cancel a pending launch, stop the agent and environment, then stop owned model processes |

The camera checkbox controls `--start-cameras` in live modes. Live read-only opens actual sensors. Supervised execution requires explicit confirmation and starts physical controllers, including when opening just the environment. Remain at the workcell with the hardware stop available. The software stop button is not an emergency stop. Use only trusted models, skills and inputs with the SDK shell. The Robot bridge is an execution interface, not a security sandbox. The previous RTC launcher remains available with `./harvest.sh legacy-ui`.

## What the generated policy controls

With `--interaction-mode code_as_policy` the planner writes and runs Python against the upstream [Robot API](../../docs/code-as-policy.md). It can inspect receipts, branch, request bounded actor phases, verify observations and finish. The 50 × 54 prediction comes from Pi05. The station computes pinch-pivot IK and interpolates the submitted motion. The public tool schema accepts no arbitrary joint array. The alternative `tool_calling` mode exposes the same episode capabilities directly.

| Operation | Evidence and control |
|---|---|
| `inspect_attempt()` | Returns the synchronized views, frame ID and measured close/reopen evidence when present. A stable attempt still needs a visual review. |
| `select_tomato(head_box=..., basket_box=..., fruit_id="F1")` | Selects a red connected component whose center is inside the optional head region and outside the optional basket. Use cam0 xyxy coordinates in 0..1000. The largest candidate is a suggestion. Red objects, touching fruit and previously delivered tomatoes can mislead it. Inspect all views. Carry the same ID for the same fruit. Only a measured attempt yields retry constraints. |
| `hold_right_hand()` | Submits one stationary sample from all measured joints. The left side stays still too. The next normal bilateral command can move either side. A targeted left-only retry freezes all right joints throughout its phase. |
| `roll_truss(direction=1, reviewed_frame=..., right_grasped=True, left_clear=True)` | Use +1 or -1 only after visually reviewing the selection and confirming both conditions. A fresh stable attempt and matching views are required. Native IK limits the pivot to three degrees over one second. A pivot consumes the recovery opportunity. A static recording cannot authorize it. |
| `verify_pick()` | Compares the selected head region and left wrist against the pre-action baseline. Reports still-visible, supporting or unknown evidence. |
| `verify_delivery()` | Requires prior pick evidence, a later action, wrist clearance and one additional candidate in the supplied basket interior. Repeated checks cannot count the same selection twice. |

The two motion operations are available only in Hybrid. The other four are also available in read-only mode. The checks use visual cues that can fail under occlusion, lighting or camera motion. Verify the images independently. No heuristic, model statement or command acknowledgement writes an official success verdict.

## Reproduce a hardware-free episode from the CLI

For manual control, start the following three commands in separate terminals from the checkout root. Wait until Qwen and Pi05 are ready, including Pi05 warmup. All three services bind to loopback by default.

```bash
./harvest.sh planner
./harvest.sh policy
./harvest.sh actor
```

In a fourth terminal, supply one station NPZ with synchronized RGB and state and choose a new output path. Its parent directory must exist.

```bash
./harvest.sh smoke /path/to/inference-0000.npz /path/to/new-replay-run code_as_policy
# Direct tool calls are the default for the two-argument CLI.
./harvest.sh smoke /path/to/inference-0000.npz /path/to/another-run tool_calling
```

The smoke command creates a dedicated recorded environment, pins the expected episode identity, invokes the real planner and actor, checks the finite 50 × 54 trajectory and exactly two acknowledged virtual Pi05 samples, and shuts down the recorded environment. The code mode also requires a generated Python file, six harvest operations in order, one additional virtual hold receipt, a blocked unconfirmed pivot and two unknown visual verdicts. Duplicate submissions fail verification. Review the program in the run’s `scratch/` folder and the receipts in `trajectory.jsonl`. A failed run should be diagnosed before starting a new episode. Never replay a submitted physical command to repair an incomplete log. The virtual device updates joint state and reuses the recorded pictures. This checks protocol and inference behavior, not task success. The station's own limits are loaded for virtual execution. A portable standalone environment can take `--limits-json` with `limits.lower` and `limits.upper` arrays from the station runtime.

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
