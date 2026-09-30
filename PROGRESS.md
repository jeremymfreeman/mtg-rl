# Progress

Tracks where the project is against the 10-week plan in the proposal. Newest status at the top.

## Current status (2026-09-30): Week 1 done

The engine works. Full AI-vs-AI Standard games run from the command line, and 7 of the 10 current Standard
meta decks use only cards the engine supports. Next is the Python bridge (Week 2).

## Week 1 results

**First game.** `scripts/run_duel.sh --verbose --seed 42` plays Red Aggro vs Green Midrange to completion
(Green wins on turn 16, ~5 s).

**Throughput** (built-in AI vs itself, `red-vs-green`, 20 games, one game at a time, 12-thread laptop):

| AI difficulty | Avg game time | Games / min | Avg turns | P0 / P1 wins |
|---------------|---------------|-------------|-----------|--------------|
| VeryEasy      | 2.5 s         | ~23         | 13.4      | 10 / 10      |
| Medium        | 8.0 s         | ~7.4        | 12.6      | 8 / 12       |

Nearly all of the time is the built-in AI searching, not the rules engine. Random or lightweight agents should
be much faster, and games can run in parallel across cores.

**Card coverage** (engine's `coverage-summary.json`, MTGJSON data as of 2026-09-30):

| Pool     | Cards  | Supported | Coverage |
|----------|--------|-----------|----------|
| Standard | 5,429  | 5,298     | 97.6%    |
| All      | 35,864 | 32,081    | 89.5%    |

The Standard pool is now 5,429 cards, up from the 4,887 in the proposal. The count moved with new sets.

**Standard meta decks** (MTGGoldfish feed bundled with phase-rs, `client/public/feeds/mtggoldfish-standard.json`):

| Deck                | Main-deck cards supported |
|---------------------|---------------------------|
| Izzet Spellementals | all                       |
| Mono-Green Landfall | all                       |
| Dimir Midrange      | all                       |
| Boros Dragons       | all                       |
| Dimir Excruciator   | all                       |
| Azorius Control     | all                       |
| Mardu Discard       | all                       |
| Jund Sacrifice      | missing Rottenmouth Viper |
| 4c Control          | missing Unholy Annex // Ritual Chamber |
| Boros Dwarves       | missing Dain's Company, Kili the Resourceful, Mjolnir, Hammer of Thor |

The 7 fully supported decks cover the "6-8 real Standard decks" in the Week 3 plan.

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
  memory (~16 GB machine). What worked: build one thing at a time and limit cargo to 4 parallel jobs
  (`CARGO_BUILD_JOBS=4`); `MTGJSON_SKIP_REFRESH=1` reuses the downloaded MTGJSON files. Card-data generation
  finished and wrote ~35,810 cards to `engine/phase/client/public/card-data.json`.
- `ai-duel.exe` crashed on the first game with "thread 'main' has overflowed its stack". The engine assumes a
  16 MB stack (upstream sets `RUST_MIN_STACK` for spawned threads), but Windows gives the main thread 1 MB.
  Fixed without rebuilding by raising the stack reserve in the exe to 64 MB with MSVC's `editbin /STACK`;
  `scripts/build_engine.sh` now does this after every build. **The PyO3 bindings will hit the same problem:**
  run engine calls on a worker thread with a large stack (`std::thread::Builder::stack_size`) rather than on
  Python's main thread.
- `gen-card-data.sh` also rewrites two tracked engine files (`crates/engine/data/known-tokens.toml`,
  `crates/engine/data/mtgjson-vintage`) from the newest MTGJSON. That leaves the submodule modified and
  makes cargo rebuild the engine (~40 min). `scripts/build_engine.sh` now restores the pinned versions after
  generating card data.

## Next steps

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
