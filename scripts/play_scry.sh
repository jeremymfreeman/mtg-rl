#!/usr/bin/env bash
# Play against Scry in phase-rs's browser interface, with a panel showing what it is thinking.
#
#   scripts/play_scry.sh                                            # latest multi-deck checkpoint
#   scripts/play_scry.sh --checkpoint runs/multi5/rl_vectors/iter_0520.pt
#
# Starts the move server (scripts/play_server.py; arguments are passed to it) and the browser client
# (ui/serve.mjs) at http://localhost:5173. Start a game against the AI there: Scry plays the AI seat whatever
# difficulty is picked. One-time setup of the client: scripts/setup_ui.sh. Ctrl+C stops both.
# --no-open (first) leaves the browser alone.
set -euo pipefail

OPEN=1
if [ "${1:-}" = "--no-open" ]; then
  OPEN=0
  shift
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CLIENT="$ROOT/engine/phase/client"

if [ ! -f "$CLIENT/src/wasm/engine_wasm_bg.wasm" ] || [ ! -d "$CLIENT/node_modules" ]; then
  echo "Web client not built; run scripts/setup_ui.sh first" >&2
  exit 1
fi

cd "$ROOT"
PYTHON="$ROOT/.venv/Scripts/python.exe"
[ -x "$PYTHON" ] || PYTHON="$ROOT/.venv/bin/python"

"$PYTHON" scripts/play_server.py "$@" &
SERVER=$!
stop() {
  # The venv's python.exe is a launcher on Windows: take its child down with it.
  if [ -r "/proc/$SERVER/winpid" ]; then
    taskkill //T //F //PID "$(cat "/proc/$SERVER/winpid")" >/dev/null 2>&1 || true
  else
    kill "$SERVER" 2>/dev/null || true
  fi
}
trap stop EXIT

if [ "$OPEN" = 1 ]; then
  ( sleep 8; start "" http://localhost:5173/ 2>/dev/null || true ) &
fi
node ui/serve.mjs
