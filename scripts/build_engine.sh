#!/usr/bin/env bash
# Build the phase-rs engine (pinned submodule) and generate its card data.
#
# Requirements (Windows): rustup, Visual Studio Build Tools (C++ workload), jq, curl, Git Bash.
# The Rust nightly version is pinned by engine/phase/rust-toolchain.toml and installed by rustup.
#
# Usage: scripts/build_engine.sh [--skip-card-data]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINE="$ROOT/engine/phase"
export PATH="$HOME/.cargo/bin:$PATH"

if [ ! -f "$ENGINE/Cargo.toml" ]; then
  echo "engine/phase is empty; run: git submodule update --init" >&2
  exit 1
fi

cd "$ENGINE"

if [ "${1:-}" != "--skip-card-data" ]; then
  # Downloads MTGJSON and writes client/public/card-data.json, decks.json, coverage data.
  ./scripts/gen-card-data.sh
  # gen-card-data regenerates two tracked engine inputs from the newest MTGJSON. Put back the pinned
  # versions so the submodule stays at the pinned commit (and cargo doesn't rebuild the whole engine).
  git checkout -- crates/engine/data/known-tokens.toml crates/engine/data/mtgjson-vintage
fi

# Native AI-vs-AI simulator, built into its own target dir (same as upstream scripts/ai-duel.sh).
# server-release = native speed profile (opt 2, thin LTO); the workspace --release profile is tuned
# for WASM binary size (opt 'z', fat LTO) and is slower to build and to run.
CARGO_TARGET_DIR="$ENGINE/target/ai" cargo build --profile server-release --bin ai-duel

# The engine needs a deep stack (upstream assumes 16 MB). Windows gives the main thread 1 MB, so
# ai-duel overflows on the first game; raise the reserve in the exe header with MSVC's editbin.
BIN="$ENGINE/target/ai/server-release/ai-duel.exe"
if [ -f "$BIN" ]; then
  EDITBIN="$(find "/c/Program Files (x86)/Microsoft Visual Studio" "/c/Program Files/Microsoft Visual Studio" \
    -path '*Hostx64/x64/editbin.exe' 2>/dev/null | head -1)"
  if [ -z "$EDITBIN" ]; then
    echo "editbin.exe not found; ai-duel.exe will overflow its stack" >&2
    exit 1
  fi
  "$EDITBIN" //nologo //STACK:67108864 "$(cygpath -w "$BIN")"
fi
echo "Built: $ENGINE/target/ai/server-release/ai-duel"
