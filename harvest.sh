#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
station="$repo/examples/fr3_wuji_harvest"
usage() {
  printf '%s\n' 'Usage: ./harvest.sh {check|test|ui|serve|replay} [arguments]' \
    'check   Verify the private station patch and deployment link (no hardware)' \
    'test    Run hardware-free regression tests using this checkout' \
    'ui      Open the station UI after verifying the installation' \
    'serve   Start the inference-only Evo HTTP bridge (requires --manifest)' \
    'replay  Replay a recording against the bridge (requires --manifest and --output)'
}
case "${1:-}" in
  -h|--help|'') usage; exit 0 ;;
  check|test|ui|serve|replay) action="$1"; shift ;;
  *) usage >&2; exit 2 ;;
esac
if [[ -f "$repo/.env.local" ]]; then
  set -a
  source "$repo/.env.local"
  set +a
fi
: "${PI05_SOURCE:?Set PI05_SOURCE in .env.local or in the environment}"
export PI05_SOURCE PYTHONDONTWRITEBYTECODE=1
case "$action" in
  check|ui)
    python3 "$station/check_station.py" "$PI05_SOURCE" || exit 1
    [[ "$action" == ui ]] || exit 0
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
