# Progress

Tracks where the project is against the 10-week plan in the proposal. Newest status at the top.

## Current status (2026-09-30): Week 1, engine setup

The phase-rs engine is built but has not played a game yet. The AI-vs-AI simulator binary is compiled; the
card data it needs is still being generated.

## Done

### Environment (Windows 11)
- Installed rustup; the nightly toolchain pinned by phase-rs (`nightly-2026-04-19`) is installed.
- Installed Visual Studio 2022 Build Tools (C++ workload), needed by Rust's MSVC linker.
- Installed GitHub CLI and `jq` (used by the card-data script). Python 3.11.9 was already present.

### Repo
- Created this repo and pushed it (private) to https://github.com/jeremymfreeman/mtg-rl.
- Added phase-rs as a git submodule at `engine/phase`, pinned to commit `61e85507` (release v0.98.0,
  2026-09-30). That covers the "pinned commit" item in the Week 1 plan.
- `scripts/build_engine.sh`: generates card data and builds the simulator.
- `scripts/run_duel.sh`: runs AI-vs-AI games from the command line (`--batch`, `--verbose`, `--seed`,
  `--difficulty`, `--matchup`, `--list-matchups`).
- `.gitattributes` keeps `.sh` files LF so they also run on Linux/Colab.

### Engine build
- Built `ai-duel`, phase-rs's headless AI-vs-AI simulator:
  `engine/phase/target/ai/server-release/ai-duel.exe`. The first build took about 41 minutes; rebuilds
  are incremental.
- Used the `server-release` cargo profile (opt-level 2, thin LTO) instead of `--release`. In this workspace
  `--release` is tuned for WASM binary size (opt 'z', fat LTO, 1 codegen unit), which is slower to build and
  to run natively.
- Downloaded MTGJSON data (AtomicCards, Meta, CardTypes, SetList, token sets) into
  `engine/phase/data/mtgjson/`.

### Findings about phase-rs
- There is no Python binding. The engine is exposed only through WASM (`engine-wasm`) and a WebSocket
  server (`phase-server`), so the PyO3 bridge in Week 2 has to be written from scratch.
- `crates/phase-ai/src/bin/ai_duel.rs` is the best reference for driving a game natively: it loads the card
  database, builds decks, and steps the game with `phase_ai::auto_play::driver_step` /
  `run_ai_actions`. The Python environment should wrap the same calls.
- The built-in AI has five difficulty tiers (VeryEasy to VeryHard). These are the benchmark opponents.
- `scripts/train_eval_weights.py` and `data/learned-weights.json` show that phase-rs already fits its
  evaluation weights from game data. Worth reading before designing our own value features.

### Problems hit
- Running the card-data build at the same time as the simulator build crashed with
  `STATUS_DLL_INIT_FAILED` (Windows ran out of resources). A second attempt was stopped for low system
  memory (~16 GB machine). The current run limits cargo to 4 parallel jobs (`CARGO_BUILD_JOBS=4`) and
  reuses the downloaded MTGJSON files (`MTGJSON_SKIP_REFRESH=1`).

## Next steps

### Finish Week 1
1. Let card-data generation finish:
   `CARGO_BUILD_JOBS=4 MTGJSON_SKIP_REFRESH=1 engine/phase/scripts/gen-card-data.sh` (run from
   `engine/phase`). It should write `card-data.json`, `decks.json` and `coverage-data.json` to
   `engine/phase/client/public/`.
2. Smoke test: `scripts/run_duel.sh --list-matchups`, then `scripts/run_duel.sh --verbose --seed 42`.
3. Measure throughput: `scripts/run_duel.sh --batch 100 --seed 1` and record games per minute at each
   difficulty.
4. Standard coverage: use `coverage-data.json` plus MTGJSON legality to count how many of the Standard-legal
   cards the engine fully supports, and list which meta decks in `decks.json` are 100% supported.
5. Write the results in this file and commit.

### Week 2: Python bridge
- Add a `bindings/` Rust crate using PyO3/maturin that depends on the `engine` and `phase-ai` crates by path.
  Keep the API small: `new_game(deck_a, deck_b, seed)`, `legal_actions()`, `apply(action)`,
  `clone()`, `observation(player)`, `is_terminal()`/`winner()`.
- Wrap it as a Gymnasium environment in `mtgrl/` with an action mask over the legal moves.
- Get random-agent vs. random-agent games running end to end, then random vs. phase-rs AI.
- Set up a Python 3.11 venv and `requirements.txt` (torch, gymnasium, numpy, pandas, matplotlib, pytest,
  maturin).

### Housekeeping
- The commits so far use `jeremymatthew.freeman@calbaptist.edu`. Add that email to the GitHub account or set a
  different one for this repo (`git config user.email ...`).
