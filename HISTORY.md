# History

What changed, which runs were made, what they showed, and why decisions went the way they did. Oldest first.
Current status and next steps are in [PROGRESS.md](PROGRESS.md); how the system works is in
[README.md](README.md). Win rates are vs phase-rs's built-in AI with 95% Wilson intervals; run data lives in
`runs/` (gitignored) and copies of the important numbers in `results/`.

## 2026-09-30: engine running (Week 1)

- Created the repo with phase-rs as a submodule at `engine/phase`, pinned to `61e85507` (v0.98.0, 2026-09-30).
- Built `ai-duel`, phase-rs's headless AI-vs-AI simulator, with the `server-release` profile (opt-level 2, thin
  LTO). The workspace's `--release` profile is tuned for WASM size and is slower both to build and to run natively.
  First build: ~41 minutes on the laptop.
- **Stack overflow on the first game.** The engine assumes a 16 MB stack, but the Windows main thread gets 1 MB.
  Fixed by raising the exe's stack reserve to 64 MB with `editbin /STACK`, which `scripts/build_engine.sh` now
  runs after every build.
- **Build crashes.** Building card data and the simulator at the same time crashed (`STATUS_DLL_INIT_FAILED`,
  out of memory). Fix: one build at a time, `CARGO_BUILD_JOBS=4`, `MTGJSON_SKIP_REFRESH=1`.
- **Card-data side effect.** `gen-card-data.sh` rewrites two tracked engine files, which dirties the submodule and
  forces a ~40-minute rebuild. `build_engine.sh` restores the pinned versions afterwards.
- Card coverage: Standard 5,298 / 5,429 (97.6%); all cards 32,081 / 35,864 (89.5%). Of the 10 MTGGoldfish
  Standard meta decks, 7 are fully supported: Izzet Spellementals, Mono-Green Landfall, Dimir Midrange, Boros
  Dragons, Dimir Excruciator, Azorius Control, Mardu Discard.
- First game: `scripts/run_duel.sh --verbose --seed 42` plays Red Aggro vs Green Midrange to the end (Green wins
  on turn 16).
- Throughput (AI vs itself, one game at a time): VeryEasy ~2.5 s/game, Medium ~8 s/game. Nearly all of that is the
  AI's search, not the rules engine.

## 2026-10-01: Python bridge (Week 2) and second machine

- **Bindings.** phase-rs has no Python API (only WASM and a WebSocket server), so `bindings/` is a new PyO3 crate
  (`mtgrl_engine`, abi3-py311). Every engine call runs on a worker thread with a 64 MB stack, for the same
  reason as the stack overflow above.
- Added `mtgrl/engine.py`, `agents.py` (random and built-in AI agents) and `env.py` (a Gymnasium env with an
  action mask), plus `scripts/play_games.py` and the tests.
- **Engine quirks found:**
  - Now and then the engine lists a legal action that `apply` rejects (7 of 9,476 random actions); the state
    stays unchanged. Callers ban that index and choose again.
  - In simultaneous decisions (both players' mulligans) the engine lists duplicate options; the bindings remove
    them.
  - `CardDb.has_card` is true for cards the engine loads but doesn't implement. Deck support is checked against
    `coverage-data.json` instead (`deck_gaps`).
- Throughput through Python, one process: random vs random ~91 games/min, random vs VeryEasy ~77, random vs
  Medium ~49, VeryEasy vs VeryEasy ~45.
- `MtgEnv` took ~1.3 s per random-vs-random game, because every step serialized a ~125 KB JSON observation.
  That was noted at the time and later fixed with the compact Rust encoder (2026-10-08).
- Second machine (Ryzen 7 9800X3D, RTX 3070 Ti 8 GB, 31 GB RAM): moved the repo out of OneDrive to
  `B:/Repos/mtg-rl` because cargo output is ~10 GB and C: was nearly full. GitHub is the only sync. The build
  took ~15 minutes here.
- Added scripts for phase-rs's browser UI (`setup_ui.sh`, `run_ui.sh`).

## 2026-10-08: learning pipeline, Mono-Green mirror

**Code** (commits `8313b9f`..`f4e0060`):
- `Game.encode` in Rust: what a player can see, as numbers (17 global features, the phase, and 25 features per
  visible object). This replaced JSON parsing on the hot path. Also added `Game.determinize` (resamples the
  opponent's hidden cards, from phase-ai) and `random_playout`.
- Subset card database for worker processes: each worker loads only the decks in play (363 entries for the
  Mono-Green mirror). That's ~50 MB per process instead of ~1 GB; with 14 workers on the full database, Windows
  ran out of commit space. Tested to play byte-identically to the full database.
- Scry, the policy/value transformer (1.24M parameters, hashed card names); a worker pool; imitation and PPO
  training; an evaluation harness; plots. All are described in the README.
- Conventional Commits from here on, enforced by `.githooks/commit-msg`.

**Imitation warm start.** 2,500 Easy-vs-Easy Mono-Green mirror games gave 587,446 decisions. Scry copies the
AI's move 80.8% of the time (top-1). That figure is from a decision-level validation split; later runs hold out
whole games (`7bf6782`), because decisions from one game share its outcome label and that leaks the value target.

**Baselines** (vs Easy, Mono-Green mirror):

| Agent | Win rate |
|---|---|
| Random legal moves (200 games) | 7.0% (vs VeryEasy 7.5%) |
| Flat Monte Carlo search, no learning (2 sampled worlds, 20-action playouts, 30 games) | 50% (33–67) |
| Built-in AI vs itself (100 games each) | VeryEasy–Easy 51.5%, VeryEasy–Medium 52%, Easy–Medium 52% |

Difficulties up to Medium are about equal in this mirror, so Hard is the meaningful target.

**RL run `runs/rl`** (PPO from the imitation model, 224 games per iteration, opponent moves up after 3 iterations
at ≥60%). Greedy play, 160 games per point:

| Iteration | vs VeryEasy | vs Easy | vs Medium | vs Hard |
|---|---|---|---|---|
| 0 (imitation) | 58.8% (51–66) | 59.4% (52–67) | 61.9% (54–69) | 49.4% (42–57) |
| 5 | 70.0% | 66.9% | – | – |
| 10 | 76.2% | 71.9% | – | – |
| 15 | **78.8% (72–84)** | **71.9% (64–78)** | **71.9% (64–78)** | **66.9% (59–74)** |

The opponent moved up to Medium at iteration 16 and to Hard at 19. Iterations took ~3 min vs Easy, ~12.5 min vs
Medium and ~41 min vs Hard. The run was paused at iteration 20 to free the machine.

**Calibration** (iteration-15 snapshot, 400 games vs VeryEasy/Easy). The value head ranks positions well but is
~5× overconfident: when it predicts ~2%, the agent still wins ~43% of the time. Platt scaling, fit on half the
games and scored on the other half (first decision of each turn):

| | Raw | Platt (a=0.19, b=1.02) | Always the base rate |
|---|---|---|---|
| Brier | 0.209 | **0.151** | 0.189 |
| ECE | 0.179 | **0.033** | – |

## 2026-10-08: card vectors and decks Scry never saw

**Goal:** train on some cards and still play well with cards never seen in training.

- **Card vectors** (`scripts/build_card_vectors.py` -> `data/card_vectors.npz`, 6,118 rows: 5,429 Standard card
  faces, 688 token types, and an "unknown" row):
  - Text: a Qwen3-Embedding-8B embedding of a gameplay description of the card, with its own name replaced by
    "this card", reduced by PCA to 256 dims (93.6% of variance kept). Nearest neighbors are functional, e.g.
    Burst Lightning -> Shock, Sear.
  - Rules: a multi-hot over 1,337 tokens from the engine's parsed rules.
  - Extras: colors, legendary, token.
- **Card encoder.** Scry's card encoder projects the vectors, plus a per-card ID embedding that starts at zero and
  is dropped 50% of the time in training, so a card never seen in training is described purely by what it
  does. Model size: 1.70M parameters, of which 0.78M are the per-card ID embeddings.
- **Multi-deck imitation.** 5 training decks (Izzet Spellementals, Dimir Midrange, Boros Dragons, Dimir
  Excruciator, Mardu Discard): 3,000 Easy-vs-Easy games, 12 dropped for engine failures, 314,791 decisions.
  - The value head overfits after one epoch: validation Brier 0.190 at epoch 1, then 0.199 and 0.205. Training
    now keeps the best validation epoch (`965ef27`).
  - Best epoch: top-1 72.3% and Brier 0.190 with card vectors; 71.1% and 0.188 with hashed names only.
- **Engine failures with more decks.** About 0.4% of games panic inside the engine (`stack.rs:109`, "resolution
  abandonment cannot clear a buried ability continuation") or loop forever inside one call. Each game now has a
  timeout; the pebble pool kills and replaces a hung worker. Games with engine failures are dropped rather than
  scored.
- **Wide decisions.** Some decisions have 300+ legal actions (combinations of attackers and blockers). Batches are
  now split by width (`budget_batches`), which cut a training step from 1,070 ms to 78 ms.

**Held-out decks** (imitation models, vs Easy, mirror of a deck never trained on, 160 games each with the same
seeds for every agent):

| Agent | Mono-Green Landfall (1 card shared with training) | Azorius Control (4 shared) |
|---|---|---|
| Random legal moves | 5.0% (3–10) | 30.6% (24–38) |
| Mono-Green specialist (RL snapshot) | 73.5% (its own deck) | 22.3% (16–29); 76 of 157 games stuck in loops |
| Scry, names only, 5 decks | 14.4% (10–21) | 51.0% (43–59) |
| **Scry, card vectors, 5 decks** | **30.6% (24–38)** | **47.5% (40–55)** |

Card vectors double the win rate on the deck with nothing familiar, and the intervals don't overlap.

**Multi-deck RL, random deck pairing** (`runs/multi5/rl_vectors_cross`, 10 iterations): it didn't learn. The
training win rate stayed between 33% and 43%, and greedy play on Izzet fell from 31% to 6%. With cross-matchups the
result mostly reflects which deck is favored, which Scry can't see. Abandoned in favor of mirror pairing
(`--pairing mirror`, each training deck against itself).

**Multi-deck RL, mirror pairing** (`runs/multi5/rl_vectors`, from the card-vector imitation model, vs Easy,
224 games per iteration). Evals are greedy, 100 games per point (±~10 points):

| Iteration | Mono-Green (held out) | Azorius (held out) | Izzet (trained) |
|---|---|---|---|
| 0 | 27% | 43% | 31% |
| 5 | 30% | 63% | 40% |
| 10 | 21% | **65%** | 33% |
| 15 | 28% | 61% | 31% |
| 20 | 30% | 43% | 50% |
| 25 | 28% | 42% | 30% |
| 30 | 23% | 60% | 38% |
| 35 | 33% | 42% | 41% |
| 40 | 31% | 44% | 49% |
| 45 | 44% | 38% | 38% |
| 50 | 31% | 40% | 51% |
| 55 | 40% | 43% | 42% |
| 60 | 46% | – | – |

Training win rate (sampled actions), averaged over 5-iteration blocks:

| Iterations | 1–5 | 6–10 | 11–15 | 16–20 | 21–25 | 26–30 | 31–35 | 36–40 | 41–45 | 46–50 | 51–55 | 56–60 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Win rate | 38.7% | 42.5% | 44.8% | 46.8% | 46.9% | 50.2% | 54.1% | 54.6% | 52.7% | 55.1% | 53.0% | 53.0% |

The run was meant to go 8 hours but stopped at iteration 60, at 23:59, when the PC was shut down during
iteration 60's eval. That is why iteration 60 has only one eval.

## 2026-10-12: value-head fix and the long run

**Diagnosis.**
- From iteration 35 the training win rate was flat at ~54%.
- On fresh training games, the value head's Brier score was ~0.24 (0.23–0.28 over iterations 51–60). Always
  predicting the base rate scores 0.249, so the value head carried almost no information.
- With a near-constant value, GAE gives a decision t steps before the end of the game only λ^t of the credit
  (0.95^40 ≈ 0.13), so early-game play barely learned.
- Cause: the value head was trained on the final result for 3 PPO epochs over ~45 decisions per game that all
  share one label, so it memorizes the batch's games. Fresh-game Brier got worse during RL (~0.22 at
  iteration 1).

**Change** (`4c72340`). `--value-target lambda` trains the value head on the TD(λ) return (advantage + old
value; the usual PPO value target) instead of the final result. That target varies within a game and leans on
later value estimates. The default is still `outcome`, so older runs reproduce. Plots mark the iteration where
the target changed (`52579f2`).

**Bookkeeping.**
- `state.json` still said iteration 59, because the shutdown hit before it was saved. It was set to 60 (seed
  13,440) so the resume doesn't repeat iteration 60.
- The untouched iteration-60 state (model, optimizer, state, logs) is kept in
  `runs/multi5/rl_vectors_iter60_backup`.
- The resume command in PROGRESS.md was missing `--pairing mirror`; fixed.

**Long run.** The run resumed from iteration 60 with the lambda target for 12 hours (08:53–~20:53), evaluated
every 10 iterations on 150 games per deck. Fresh-game value Brier dropped right away:

| Iteration | 61* | 62 | 63 | 64 | 65 | 66 | 67 | 68 | 69 | 70 |
|---|---|---|---|---|---|---|---|---|---|---|
| Value Brier | 0.263 | 0.202 | 0.184 | 0.176 | 0.189 | 0.179 | 0.188 | 0.176 | 0.183 | 0.182 |
| Training win rate | 49.8% | 55.4% | 55.4% | 50.7% | 49.5% | 54.1% | 53.8% | 54.3% | 52.9% | 61.7% |

\* Iteration 61's predictions came before the first update with the new target.

First eval after the change (iteration 70, 150 games): Mono-Green 32% (25–40), Azorius 45.5% (38–54), Izzet
54.7% (47–62). Izzet, a trained deck, is its best greedy result so far (previous best 51% at iteration 50); the
held-out decks are within noise of before.

**Nightly runs.**
- `scripts/nightly_rl.ps1` resumes the run from 22:00 to 06:45 and refreshes `results/multi5_*`.
  `scripts/schedule_nightly.ps1` registers it in Task Scheduler as "mtg-rl nightly training", daily at 22:00.
- To make unattended stops safe, `train_rl.py` now writes `state.json` (and the optimizer) atomically, right
  after each checkpoint and before the evals. The Oct 8 shutdown, which hit during an eval, can no longer cause a
  repeated iteration.
