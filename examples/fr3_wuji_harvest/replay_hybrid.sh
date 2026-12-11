#!/usr/bin/env bash
# Exercise the original planner and actor with recorded RGB and virtual device receipts.
set -euo pipefail
repo="$(cd -- "$(dirname -- "$0")/../.." && pwd -P)"
if [[ $# -lt 2 || $# -gt 3 ]]; then echo 'Usage: ./harvest.sh smoke RECORD.npz NEW_OUTPUT_DIR [code_as_policy|tool_calling]' >&2; exit 2; fi
mode="${3:-tool_calling}"
case "$mode" in code_as_policy|tool_calling) ;; *) exit 2 ;; esac
check="$repo/examples/fr3_wuji_harvest/replay_check.py"
record="$(realpath -e -- "$1")"
mkdir -- "$2"
out="$(realpath -- "$2")"
port="${REPLAY_PORT:-18890}"
"$repo/harvest.sh" env --simulate --record "$record" --output-dir "$out/env" --port "$port" >"$out/env.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
# Refuse to attach to a previous server with the same port.
ready=0
for ((i=0;i<120;i++)); do
  kill -0 "$pid" || { cat "$out/env.log" >&2; exit 1; }
  if [[ -s "$out/env/episode-id.txt" ]]; then
    id=$(<"$out/env/episode-id.txt")
    if curl --noproxy '*' -fsS "http://127.0.0.1:$port/info" 2>/dev/null | grep -Fq "$id"; then ready=1; break; fi
  fi
  sleep .25
done
[[ $ready == 1 ]] || { echo "Replay service unavailable. See $out/env.log" >&2; exit 1; }
"$repo/harvest.sh" run hybrid --env-url "http://127.0.0.1:$port" --run-id "$id" --output-dir "$out/agent" \
  --interaction-mode "$mode" --max-turns 12 --episode-timeout-s 300 --instruction "$(python3 "$check" "$mode")"
"${RUA_PYTHON:-$repo/.venv/bin/python}" "$check" "$mode" "$out"
