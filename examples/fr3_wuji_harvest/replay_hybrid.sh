#!/usr/bin/env bash
# Exercise the original planner and actor with recorded RGB and virtual device receipts.
set -euo pipefail
repo="$(cd -- "$(dirname -- "$0")/../.." && pwd -P)"
if [[ $# != 2 ]]; then echo 'Usage: ./harvest.sh smoke RECORD.npz NEW_OUTPUT_DIR' >&2; exit 2; fi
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
  --max-turns 8 --episode-timeout-s 240 --instruction \
  'Virtual recorded-scene plumbing test only. Call actor_act exactly once with active_groups left and right, actions_per_chunk 2, max_chunks 1, instruction normal harvest, empty constraints. Inspect execution counts and finish with give_up. Recorded RGB cannot establish harvest success.'
python3 - "$out" <<'PY'
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
summaries = list(root.glob("agent/*/actor_sessions/*/summary.json"))
if len(summaries) != 1:
    sys.exit(f"Expected one actor phase, found {len(summaries)}")
result = json.loads(summaries[0].read_text())
if (result["executed_actions"], result["acknowledged_commands"], result["execution_uncertain"]) != (2, 2, False):
    sys.exit(f"Replay check failed. See {summaries[0]}")
print(f"Verified two virtual device receipts in {summaries[0]}")
PY
