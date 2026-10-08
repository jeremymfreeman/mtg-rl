# Progress

Tracks where the project is against the 10-week plan in the proposal. Newest status at the top.

## Where we are (2026-10-08)

Weeks 1–2 done. The engine runs natively, from Python, and in the browser.
- **CLI sim:** `scripts/run_duel.sh` (AI vs AI, ~1 s per VeryEasy game).
- **Python:** `mtgrl_engine` bindings + `mtgrl` package (agents, Gymnasium env). 9 tests pass. Random vs random
  ~90 games/min on one core; hidden info is hidden in observations.
- **Browser UI:** `scripts/run_ui.sh` → http://localhost:5173 (one-time `scripts/setup_ui.sh`).
- **Not started:** search agents, the model, training, evaluation harness.

## How to resume

```bash
cd /b/Repos/mtg-rl && source .venv/Scripts/activate
pytest tests                                   # bindings + env still work
scripts/run_duel.sh --verbose --seed 42        # Green wins on turn 16
git config core.hooksPath .githooks            # once per clone: enforces conventional commits
```

Rebuild only if needed: `cd bindings && maturin develop --profile server-release` (after editing
`bindings/src/lib.rs`), `scripts/build_engine.sh` (after moving the engine pin).

## Next steps

Agent design: at each decision, sample the opponent's hidden cards (determinization), run tree search on each
sample guided by a policy/value network, play the most-visited move, report its win %. Reward is +1 win / −1
loss only, so the win % stays calibrated.

1. **Speed.** Parallel game runner (one process per core, one `CardDb` each). Build the state/action features
   in Rust instead of passing ~125 KB of JSON per step. Measure `apply` / `copy` cost.
2. **Evaluation harness.** Win rate vs engine AI VeryEasy..VeryHard (~400 games each, paired seeds, seats
   swapped, with confidence intervals). Calibration: Brier score, log-loss, reliability chart. Matchup table
   for the 7 supported decks.
3. **Baselines, no learning.** (A) flat Monte Carlo with rollouts, (B) A + determinization, (C) ISMCTS.
   phase-rs's evaluator (`data/learned-weights.json`) can cut rollouts short.
4. **Model.** Install torch. Small transformer over the visible cards (one learned embedding per card name,
   ~1–3M params). Policy head scores each legal action (variable count, replaces the fixed 256-slot mask);
   value head outputs P(win).
5. **Imitation bootstrap.** ~50k engine-AI games (Medium/Hard, all deck pairs). Targets: the AI's move and the
   game result.
6. **Search + network, then self-play.** (D) ISMCTS guided by the network; (E) self-play where search visit
   counts become the policy targets.

Hardware: the desktop (Ryzen 7 9800X3D, RTX 3070 Ti 8 GB, 31 GB RAM). Simulation is CPU-bound; skip Colab.

Open decisions:
- Start with one mirror match (e.g. Mono-Green vs Mono-Green) before all 7 decks? Recommended.
- Does the course require an RL component? If yes, step 6 (self-play) is required, not a stretch goal.

Housekeeping: add `jeremymatthew.freeman@calbaptist.edu` to the GitHub account so commits link to the profile.
Commits use [Conventional Commits](https://www.conventionalcommits.org) (`feat`, `fix`, `docs`, `build`,
`chore`, ...), enforced by `.githooks/commit-msg`.

## Week 2 results

**Python API** (`bindings/src/lib.rs`): `CardDb(path)`, `matchups()`, `Game.from_matchup` /
`Game.from_decklists`, `acting_player`, `waiting_for`, `legal_actions` (engine `GameAction` JSON),
`apply(index)` / `apply_json`, `run_ai(seats, difficulty)`, `ai_suggest`, `copy`, `reseed_ai`,
`observation_json(player)` (opponent's hand and both libraries hidden; verified), `state_json`,
`is_terminal`, `winner`, `turn`.

**Throughput through Python** (red-vs-green, one process, 16-thread desktop):

| P0 vs P1                       | Games / min | Avg turns | P0 / P1 wins |
|--------------------------------|-------------|-----------|--------------|
| random vs random (20 games)    | ~91         | 17.8      | 5 / 15       |
| random vs VeryEasy (20)        | ~77         | 12.7      | 0 / 20       |
| random vs Medium (20)          | ~49         | 11.1      | 0 / 20       |
| VeryEasy vs VeryEasy (10)      | ~45         | 13.6      | 7 / 3        |
| VeryEasy vs Medium, Mono-Green vs Dimir (6) | ~12.5 | 13.7 | 0 / 6     |

`MtgEnv` is slower (~1.3 s per random-vs-random episode) because each step serializes and parses the full
~125 KB observation JSON. That's fine for now; a compact feature encoder in Rust is the fix when it matters.

**Findings**
- The engine's flat legal-action list sometimes includes an action that `apply` rejects. Seen with an
  `ActivateAbility` whose sacrifice cost had nothing eligible to sacrifice: 7 of 9,476 random actions in
  Izzet vs Azorius. The state is unchanged on rejection, so the agents and the env mask the index and
  choose again (`info["rejected"]` in the env).
- During simultaneous decisions (both players' mulligans) the engine lists each pending player's
  identical options. The bindings remove the duplicates.
- `CardDb.has_card` is true for cards the engine loads but doesn't implement. Deck support checks use
  `coverage-data.json` instead (`mtgrl.engine.deck_gaps`); cards absent from that report count as unsupported.
  That reproduces the Week 1 table (7 of 10 meta decks fully supported).
- Engine calls run on a worker thread with a 64 MB stack (see the Week 1 stack overflow). Spawning a thread
  per call is cheap next to engine work; a persistent worker is an option if it shows up in profiles.

## Second machine setup (2026-10-01)

On a second machine (16 threads, 31 GB RAM) the repo was first in OneDrive, and the machine had no Rust, jq or MSVC.
- Installed rustup and jq via winget, plus the MSVC x64 tools and the Windows 11 SDK into the existing
  VS 2022 Community. The pinned nightly is installed.
- Moved the repo out of OneDrive to `B:/Repos/mtg-rl` (C: had ~23 GB free; B: has ~750 GB). GitHub is the only
  sync. Build output is back in the default `engine/phase/target/` and the venv is `.venv/` (Python 3.14),
  both gitignored. `scripts/build_engine.sh` and `scripts/run_duel.sh` still accept `MTGRL_TARGET_DIR` from a
  gitignored `scripts/local.env` for machines where the repo has to sit in a synced folder.
- The full build took ~15 minutes of compiling here (vs ~41), plus the MTGJSON download. `run_duel.sh --verbose --seed 42`
  reproduces the Week 1 game (Green wins on turn 16). A VeryEasy game averages ~1.1 s.
- Standard coverage with the 2026-10-01 MTGJSON is unchanged: 5,298 / 5,429 (97.6%).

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

### Week 2: Python bridge
- `bindings/`: standalone cargo workspace (own `Cargo.lock` seeded from the engine's, same pinned nightly,
  same `server-release` profile), built with maturin as an abi3-py311 wheel.
- `mtgrl/engine.py` (db loading, matchups, MTGGoldfish feed decks, support check), `mtgrl/agents.py`
  (`RandomAgent`, `EngineAgent`, `play_game`), `mtgrl/env.py` (`MtgEnv`, action mask, opponent policy).
- `scripts/play_games.py`, `tests/test_engine.py`, `requirements.txt`.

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
