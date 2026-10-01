#!/usr/bin/env bash
# One-time setup of phase-rs's browser interface. Needs scripts/build_engine.sh to have generated card data.
#
# Requirements: Node 22+, pnpm 9.15.9 (`npm i -g pnpm@9.15.9`), the wasm32 target (installed by the pinned
# toolchain), and wasm-bindgen-cli matching the engine's Cargo.lock (0.2.121 at the current pin; the phase-rs
# README still says 0.2.114, which fails with a schema-version mismatch).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINE="$ROOT/engine/phase"
export PATH="$HOME/.cargo/bin:$PATH"
cd "$ENGINE"

WANT="$(grep -A1 '^name = "wasm-bindgen"$' Cargo.lock | sed -n 's/version = "\(.*\)"/\1/p')"
if [ "$(wasm-bindgen --version 2>/dev/null | awk '{print $2}')" != "$WANT" ]; then
  (cd / && cargo install -f wasm-bindgen-cli --version "$WANT" --locked)
fi

# Card art / printing / set-icon data for the UI (several hundred MB of Scryfall downloads).
# The locale-image script can fail for some languages; that only affects non-English card art.
./scripts/gen-scryfall-images.sh & ./scripts/gen-scryfall-token-images.sh & ./scripts/gen-scryfall-printings.sh &
./scripts/gen-scryfall-sets.sh & ./scripts/gen-scryfall-locale-images.sh || true
wait

(cd client && pnpm install --frozen-lockfile)
(cd lobby-worker && npm ci)

./scripts/build-wasm.sh
# build-wasm regenerates a tracked .d.ts whose doc comments drift from the pinned copy; keep the submodule clean.
git checkout -- client/src/wasm/engine_wasm.d.ts

echo "Done. Start the UI with scripts/run_ui.sh"
