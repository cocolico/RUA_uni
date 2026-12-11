#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
station="$repo/examples/fr3_wuji_harvest"
usage() {
  printf '%s\n' 'Usage: ./harvest.sh {check|test|ui|legacy-ui|serve|replay|planner|env|actor|policy|run|smoke} [arguments]' \
    'smoke   Exercise the full Hybrid flow with recorded inputs (RECORD.npz NEW_OUTPUT_DIR [code_as_policy|tool_calling])' \
    'planner Start local Qwen4 (set LLAMA_SERVER, QWEN_GGUF and QWEN_MMPROJ)' \
    'env     Serve recordings, live read-only or supervised FR3/Wuji state' \
    'policy  Start the station Pi05 inference service (no device output)' \
    'actor   Serve the 54D target-conditioned Pi05 Actor v3 interface' \
    'run     Run the original Agent SDK (readonly or hybrid, then CLI arguments)' \
    'check   Verify the private station patch and deployment link (no hardware)' \
    'test    Run hardware-free regression tests using this checkout' \
    'ui      Open the integrated planner and station console' \
    'legacy-ui  Open the previous RTC station launcher' \
    'serve   Start the inference-only Evo HTTP bridge (requires --manifest)' \
    'replay  Replay a recording against the bridge (requires --manifest and --output)'
}
case "${1:-}" in
  -h|--help|'') usage; exit 0 ;;
  check|test|ui|legacy-ui|serve|replay|planner|env|actor|policy|run|smoke) action="$1"; shift ;;
  *) usage >&2; exit 2 ;;
esac
if [[ -f "$repo/.env.local" ]]; then
  set -a
  source "$repo/.env.local"
  set +a
fi
# The desktop passes individual path values, never shell snippets.
if [[ -n "${RUA_UI_GGUF:-}" ]]; then export QWEN_GGUF="$RUA_UI_GGUF"; fi
if [[ -n "${RUA_UI_MMPROJ:-}" ]]; then export QWEN_MMPROJ="$RUA_UI_MMPROJ"; fi
if [[ -n "${RUA_UI_CHECKPOINT:-}" ]]; then
  export TOMATO_CHECKPOINT="$RUA_UI_CHECKPOINT"
  unset ACTOR_SHA256
fi
harness="${RUA_PYTHON:-$repo/.venv/bin/python}"
case "$action" in
  ui) export PYTHONPATH="$repo"; exec /usr/bin/python3 "$station/ui/console.py" "$@" ;;
  smoke) exec bash "$station/replay_hybrid.sh" "$@" ;;
  planner)
    if [[ -n "${LLAMA_LIB_PATH:-}" ]]; then export LD_LIBRARY_PATH="$LLAMA_LIB_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi
    exec "${LLAMA_SERVER:-llama-server}" -m "${QWEN_GGUF:?Set QWEN_GGUF to the first shard}" \
      --mmproj "${QWEN_MMPROJ:?Set QWEN_MMPROJ}" --alias rua-qwen4 --host 127.0.0.1 \
      --port "${PLANNER_PORT:-18765}" -c "${PLANNER_CONTEXT:-65536}" -np 1 --jinja "$@" ;;
  env)
    export PYTHONPATH="$repo"
    exec "$harness" -m uni_robot_agent.integrations.fr3_wuji_tomato.environment "$@" ;;
  run)
    profile="${1:-readonly}"
    [[ "$#" == 0 ]] || shift
    case "$profile" in
      readonly) extra=() ;;
      hybrid) extra=(--action-model-binding fr3_wuji_joint54 --action-model-url "${ACTOR_URL:-http://127.0.0.1:18762}"
                     --action-model-checkpoint-sha256 "${ACTOR_SHA256:-$(sha256sum "${TOMATO_CHECKPOINT:?Set TOMATO_CHECKPOINT}/params/manifest.ocdbt" | cut -d' ' -f1)}"
                     --no-vla-review) ;;
      *) echo 'Select readonly or hybrid' >&2; exit 2 ;;
    esac
    export PYTHONPATH="$repo" UNI_ROBOT_AGENT_API_KEY="${UNI_ROBOT_AGENT_API_KEY:-local}"
    unset ALL_PROXY all_proxy
    export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
    exec "$harness" -m uni_robot_agent run --integration fr3_wuji_tomato --tool-profile "$profile" \
      --agent codex --provider-profile local_llama.chat_completions --model rua-qwen4 \
      --provider-url "${PLANNER_URL:-http://127.0.0.1:${PLANNER_PORT:-18765}/v1}" --env-url "${ENV_URL:-http://127.0.0.1:18789}" \
      --no-sam3 --tool-return-mode immediate "${extra[@]}" "$@" ;;
esac
: "${PI05_SOURCE:?Set PI05_SOURCE in .env.local or in the environment}"
export PI05_SOURCE PYTHONDONTWRITEBYTECODE=1
case "$action" in
  actor)
    export PYTHONPATH="$repo:$PI05_SOURCE${OPENPI_CLIENT_SOURCE:+:$OPENPI_CLIENT_SOURCE}"
    exec "${TOMATO_BRIDGE_VENV:-$station/evo_actor/.venv}/bin/python" -m uni_robot_agent.integrations.fr3_wuji_tomato.actor \
      --checkpoint "${TOMATO_CHECKPOINT:?Set TOMATO_CHECKPOINT}" "$@" ;;
  policy)
    exec bash "$PI05_SOURCE/deploy/fr3_wuji_54d_fullft_rtc/serve.sh" --checkpoint "${TOMATO_CHECKPOINT:?Set TOMATO_CHECKPOINT}" "$@" ;;
  check|legacy-ui)
    python3 "$station/check_station.py" "$PI05_SOURCE" || exit 1
    [[ "$action" == legacy-ui ]] || exit 0
    exec /usr/bin/python3 "$station/ui/deploy_ui.py" "$@" ;;
  test)
    cd "$repo"
    export PYTHONPATH="$station:$repo:$PI05_SOURCE"
    "$PI05_SOURCE/.venv/bin/python" -B -c \
      'from pathlib import Path; import sys; from deploy.tomato_agent import session; p=Path(session.__file__).resolve(); print(p); sys.exit(0 if p == Path(sys.argv[1]).resolve() else "Unexpected harvest module")' \
      "$station/deploy/tomato_agent/session.py"
    exec "$PI05_SOURCE/.venv/bin/python" -B -m pytest -q -p no:cacheprovider "$station/deploy/tomato_agent" "$@" ;;
  serve|replay)
    exec bash "$station/evo_actor/run.sh" "$action" "$@" ;;
esac
