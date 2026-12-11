#!/usr/bin/env bash
set -euo pipefail
dir="$(cd -- "$(dirname -- "$0")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1
repo="$(cd -- "$dir/../../.." && pwd)"
venv="${TOMATO_BRIDGE_VENV:-$dir/.venv}"
export PYTHONPATH="${URA_SOURCE:-$repo}:${PI05_SOURCE:?Set PI05_SOURCE}/deploy/fr3_wuji${OPENPI_CLIENT_SOURCE:+:$OPENPI_CLIENT_SOURCE}${PYTHONPATH:+:$PYTHONPATH}"
case "${1:-}" in
  serve) shift; exec "$venv/bin/python" -B "$dir/bridge.py" "$@" ;;
  replay) shift; exec "$venv/bin/python" -B "$dir/replay.py" "$@" ;;
  *) echo "Usage: bash run.sh {serve|replay} [arguments]" >&2; exit 2 ;;
esac
