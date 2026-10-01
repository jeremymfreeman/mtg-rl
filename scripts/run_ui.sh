#!/usr/bin/env bash
# Start phase-rs's browser interface (play against the AI with full card art) at http://localhost:5173.
# One-time setup: scripts/setup_ui.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CLIENT="$ROOT/engine/phase/client"

if [ ! -f "$CLIENT/src/wasm/engine_wasm_bg.wasm" ] || [ ! -d "$CLIENT/node_modules" ]; then
  echo "Web client not built; run scripts/setup_ui.sh first" >&2
  exit 1
fi

cd "$CLIENT"
( sleep 6; start "" http://localhost:5173/ 2>/dev/null || true ) &
exec pnpm dev --port 5173
