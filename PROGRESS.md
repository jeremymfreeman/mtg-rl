# Progress

Tracks where the project is against the 10-week plan in the proposal. Newest status at the top.

## Where we are (2026-10-08): card vectors, and playing decks Scry never saw

**Goal:** train on some cards and have Scry play well with cards it never trained on.

**Card vectors** (`scripts/build_card_vectors.py` -> `data/card_vectors.npz`, 4 MB, committed). One row for each
of the 5,429 Standard-legal card faces and 688 token types:
- **Text:** Qwen3-Embedding-8B (best open embedding model that runs locally; full bf16, partly offloaded to
  RAM) embeds a gameplay description of the card: type line, cost, colors, P/T, rules text with its own name
  replaced by "this card", and an instruction to embed by gameplay role. PCA to 256 dims over the Standard pool
  (keeps 93.6% of the variance). Nearest neighbors are functional: Sazh's Chocobo -> Bristly Bill (both landfall
  +1/+1 counters); Surrak -> Gnarlback Rhino (trample, draw when targeted); Burst Lightning -> Shock, Sear.
- **Exact rules:** a multi-hot over 1,337 tokens from the engine's parsed rules (keywords, trigger modes, effect
  / cost / target types, counter types, mana produced).
- **Extras:** colors, legendary, token.

Scry's card encoder (`mtgrl/model.py`, `card_features="vectors"`) projects text + rules + extras, plus a per-card
ID embedding that starts at zero and is dropped half the time in training. A card Scry never trained on gets
exactly its description. Old checkpoints load in the previous hashed-name mode.

**Generalization experiment.** Imitation-trained on 5 decks (Izzet Spellementals, Dimir Midrange, Boros
Dragons, Dimir Excruciator, Mardu Discard; 2,988 Easy-vs-Easy games, 315k decisions). Evaluated vs the Easy AI
in the mirror of 2 decks it never saw (160 games each, same seeds for every agent, 95% CI):

| Agent | Mono-Green Landfall (1 card shared with training) | Azorius Control (4 shared) |
|---|---|---|
| Random legal moves | 5.0% (3–10) | 30.6% (24–38) |
| Scry trained only on Mono-Green (specialist) | 73.5% (its own deck) | 22.3% (16–29), 76 of 157 games stuck in loops |
| Scry, card names only (5 decks) | 14.4% (10–21) | 51.0% (43–59) |
| **Scry, card vectors (5 decks)** | **30.6% (24–38)** | **47.5% (40–55)** |

Card vectors double the win rate on the deck with nothing familiar (CIs don't overlap). Where a few cards are
shared (Azorius), both play at about the AI's level. Results: `results/heldout_*.json`.

**RL on the 5 training decks, evaluated on the held-out ones** (`results/multi5_learning_curve.png`; vs Easy,
100 games per point, so differences under ~10 points are noise):

| PPO iteration | Azorius (held out) | Mono-Green (held out) | Izzet (trained) | Training win rate |
|---|---|---|---|---|
| 0 (imitation) | 43% | 27% | 31% | – |
| 5 | 63% (53–72) | 30% | 40% | 45% |
| 10 | **65% (55–74)** | 21% | 33% | 45% |

RL on other decks improved one unseen deck a lot (Azorius +22 points, outside the CIs) and hasn't moved the
other yet. Pairing matters: the first attempt paired random decks (cross-matchups) and didn't learn at all
(training win rate flat, greedy play on Izzet fell 31% -> 6%); cross-matchup results mostly reflect which deck
is favored, which Scry can't see. Mirror pairing (`--pairing mirror`, each deck against itself) learns.

**Plateau and the value fix (2026-10-12).** That run stopped at iteration 60 when the PC was shut down
(23:59 on 2026-10-08). The training win rate rose 39% -> 54% by iteration 35, then stayed flat through 60; the
held-out gains above didn't hold (Azorius back to 38–44% from iteration 20 on). The value head was the weak
spot: its Brier score on fresh training games sat at ~0.24, the same as always predicting the base rate, so GAE
gave early decisions almost no credit. Trained on the final result for 3 epochs, it memorizes each batch's
games. Training it on the TD(λ) return instead (`--value-target lambda`, standard PPO) fixed that right away:

| Iterations (224 games each) | Value target | Fresh-game value Brier |
|---|---|---|
| 51–60 | game result | 0.23–0.28 (mean ~0.24) |
| 62–65 | TD(λ) return | 0.202, 0.184, 0.176, 0.189 |

(Iteration 61 is 0.263: its predictions came before the first update.) The run continues from iteration 60 with
the lambda target until ~20:53 on 2026-10-12 (12 hours from 08:53; pid in `runs/logs/rl-multi5.pid`, log
`runs/logs/rl-multi5-long.log`, eval every 10 iterations on 150 games per deck). The untouched iteration-60
state is in `runs/multi5/rl_vectors_iter60_backup`. Refresh with
`python scripts/plot_results.py --run runs/multi5/rl_vectors --calibration none --prefix multi5_ --held-out "Mono-Green Landfall" "Azorius Control"`.

**Engine issues found with more decks** (all handled): some games make the engine panic or loop forever inside
one call (~0.4% of games); games now run with a per-game timeout (pebble pool kills and replaces the worker)
and engine failures are dropped instead of scored. Some decisions have 300+ legal actions (combinatorial
attacks/blocks), so batches are split by width (training step 1,070 ms -> 78 ms).

## Mono-Green mirror results (2026-10-08)

Weeks 1–2 (engine, Python bridge) plus the learning pipeline are done. The agent learns the **Mono-Green
Landfall mirror** by playing phase-rs's built-in AI over and over, and it improves against every difficulty
measured.

**Win rate on fixed evaluation seeds** (160 games each, greedy play, seats alternated, 95% Wilson CI):

| Agent | vs VeryEasy | vs Easy | vs Medium | vs Hard |
|---|---|---|---|---|
| Random legal moves | 7.5% | 7.0% | – | – |
| Monte Carlo search, no learning (2 sampled worlds, 20-action playouts, 30 games) | – | 50% (33–67) | – | – |
| Imitation of the Easy AI (RL iteration 0) | 58.8% (51–66) | 59.4% (52–67) | 61.9% (54–69) | 49.4% (42–57) |
| **After 15 PPO iterations (~3,400 games vs the AI)** | **78.8% (72–84)** | **71.9% (64–78)** | **71.9% (64–78)** | **66.9% (59–74)** |

Built-in AI against itself in this mirror (100 games each): VeryEasy vs Easy 51.5%, VeryEasy vs Medium 52%,
Easy vs Medium 52%. The difficulties up to Medium are about equal here, so **Hard is the meaningful target**.

**Calibration of the predicted win %** (`results/calibration.png`, iteration-15 model, 400 games vs
VeryEasy/Easy on separate seeds). The value head ranks positions well but is ~5× overconfident: when it says
~2% the agent still wins ~43% of the time. Platt scaling fit on half the games and tested on the other half:

| First decision of each turn (held-out games) | Raw value head | After Platt scaling (a=0.19, b=1.02) | Always predict the base rate |
|---|---|---|---|
| Brier score | 0.209 | **0.151** | 0.189 |
| Expected calibration error | 0.179 | **0.033** | – |

Plots: `results/learning_curve.png`, `results/training_win_rate.png`, `results/calibration.png`. Raw numbers:
`results/rl_evals.jsonl`, `results/rl_metrics.jsonl`, `results/*.json`.

That RL run (`runs/rl/`) reached Hard at iteration 19 and is paused at iteration 20 to free the machine for
the card-vector work; `python scripts/train_rl.py --resume --hours 8` continues it.

## How the agent works

- **Model (Scry):** ~1.2M-parameter transformer over the cards the agent can see (`Game.encode`: public zones + own
  hand; never libraries or the opponent's hand). One learned embedding per card name (hashed), plus per-card
  numbers (tapped, power, counters, zone, ...). The policy scores each legal action from its type, the cards it
  mentions and a few numbers, so any number of actions works. The value head outputs P(win).
- **Imitation warm start:** 2,500 Easy-vs-Easy games, 587k decisions. Copies the AI's move 80.8% of the time.
- **RL (PPO):** each iteration plays 224 games against the built-in AI with sampled moves, then updates. The
  reward is only the game result (+1/−1), so the win % stays a probability; aborted games count as losses so
  stalling can't pay. GAE (λ 0.95) over the agent's own decisions; the value head is trained on the outcome, or on the TD(λ)
  return (`--value-target lambda`, used from multi-deck iteration 61).
- **Throughput:** 14 worker processes, each with a card database cut to the mirror deck (363 entries; plays
  byte-identically to the full database, tested). About 3 minutes per iteration against Easy.
- **Monte Carlo baseline:** for each legal move, sample hidden cards (`Game.determinize`, phase-ai's
  determinization), play briefly at random, score the position with a board heuristic.

## How to resume

```bash
cd /b/Repos/mtg-rl && source .venv/Scripts/activate
pytest tests                                          # 19 tests: bindings, env, encoder, model, PPO, card vectors
tail -f runs/logs/rl-multi5-long.log                  # watch the multi-deck RL run, if it's still going
python scripts/train_rl.py --out runs/multi5/rl_vectors --resume --hours 12 --value-target lambda --pairing mirror \
    --decks "Izzet Spellementals" "Dimir Midrange" "Boros Dragons" "Dimir Excruciator" "Mardu Discard" \
    --eval-decks "Mono-Green Landfall" "Azorius Control" "Izzet Spellementals" --eval-opponents Easy \
    --eval-games 150 --eval-every 10
python scripts/train_rl.py --resume --hours 8         # continue the Mono-Green run (runs/rl)
python scripts/plot_results.py                        # refresh results/*.png from runs/rl
```

Stop a run with `taskkill /T /F /PID <pid in runs/logs/rl.pid or rl-multi5.pid>`. Use `/T`: the venv's `python.exe` is a
launcher, and killing only its PID leaves the 14 workers running.

Runs, data and checkpoints live in `runs/` (gitignored): `runs/imitation/` (data 1.4 GB, model),
`runs/rl/` (`latest.pt`, `iter_XXXX.pt` every 10 iterations, `metrics.jsonl`, `evals.jsonl`, `state.json`).

## Next steps

1. **Read the overnight held-out RL curve** (`runs/multi5/rl_vectors`). Then run the same mirror RL from the
   names-only imitation model (`runs/multi5/imitation_hash.pt`) as the control, so the report can say whether
   card vectors help RL transfer, not just imitation. Use 200+ eval games per point for tighter intervals.
2. **More training decks.** Generalization should grow with the number of different cards Scry trains on. The
   7 MTGGoldfish decks are what's bundled; more Standard decklists (other feeds, or decks built from the
   Standard pool) would give far more card variety. Each new deck needs to be fully supported (`deck_gaps`).
3. **Value calibration at the source.** The value head memorizes games (validation value Brier gets worse after
   one epoch); imitation now keeps the best epoch. Next: train value on a few decisions per game, or a TD(λ)
   target, then re-check with `scripts/calibrate.py` (Platt scaling already fixes the reported win %).
4. **Search on top of the network** (determinized lookahead/ISMCTS with the policy as prior and value as
   evaluator). Engine steps cost ~10 ms, so the learned value is what makes search affordable.
5. **Hard / VeryHard** on held-out decks as the final benchmark.

Hardware: the desktop (Ryzen 7 9800X3D, RTX 3070 Ti 8 GB, 31 GB RAM). Simulation is CPU-bound; skip Colab.
Memory note: Windows commit space runs out with 14 workers on the full card database; the subset database
fixes that.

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
