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
fi

# Native AI-vs-AI simulator, built into its own target dir (same as upstream scripts/ai-duel.sh).
# server-release = native speed profile (opt 2, thin LTO); the workspace --release profile is tuned
# for WASM binary size (opt 'z', fat LTO) and is slower to build and to run.
CARGO_TARGET_DIR="$ENGINE/target/ai" cargo build --profile server-release --bin ai-duel
echo "Built: $ENGINE/target/ai/server-release/ai-duel"
