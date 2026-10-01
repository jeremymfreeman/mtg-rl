#!/usr/bin/env bash
# Run AI-vs-AI games in the phase-rs engine from the command line.
#
# Examples:
#   scripts/run_duel.sh --list-matchups
#   scripts/run_duel.sh --verbose --seed 42                  # one game, full action trace
#   scripts/run_duel.sh --batch 20 --seed 42 --difficulty Hard
#   scripts/run_duel.sh --matchup red-vs-green --batch 50
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINE="$ROOT/engine/phase"
[ -f "$ROOT/scripts/local.env" ] && . "$ROOT/scripts/local.env"
BIN="${MTGRL_TARGET_DIR:-$ENGINE/target/ai}/server-release/ai-duel"
[ -x "$BIN" ] || BIN="$BIN.exe"

if [ ! -x "$BIN" ]; then
  echo "ai-duel not built; run scripts/build_engine.sh first" >&2
  exit 1
fi

exec "$BIN" "$ENGINE/client/public" "$@"
