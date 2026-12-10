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

**Rest of the long run (iterations 61–208).** Training stayed ahead of the opponent and the curriculum moved it
up twice: Easy → Medium after iteration 90 and Medium → Hard after iteration 161 (3 straight iterations at
≥60%). Against Hard it settled at ~55–57%. The run stopped at iteration 208 (20:58).

| Iterations | 61–70 | 71–80 | 81–90 | 91–100 | 121–130 | 151–160 | 181–190 | 201–208 |
|---|---|---|---|---|---|---|---|---|
| Opponent | Easy | Easy | Easy | Medium | Medium | Medium | Hard | Hard |
| Training win rate | 53.8% | 58.5% | 60.4% | 57.2% | 57.6% | 57.3% | 57.0% | 57.7% |
| Value Brier | 0.192 | 0.178 | 0.171 | 0.162 | 0.148 | 0.145 | 0.156 | 0.170 |

Greedy evals vs Easy (150 games per deck; aborted games count as losses):

| Iteration | 70 | 100 | 130 | 160 | 190 | 200 |
|---|---|---|---|---|---|---|
| Mono-Green (held out) | 32.0% | 30.7% | 32.0% | 33.3% | 38.0% | 40.7% |
| Azorius (held out) | 45.5% | 67.1% | 83.8% | 82.3% | 86.5% | 65.8% |
| Izzet (trained) | 54.7% | 61.3% | 68.7% | 63.3% | 58.7% | 56.7% |
| Izzet aborted | 0 | 0 | 4 | 9 | 20 | 21 |

Azorius, a held-out deck, went from 45% to 80–87% and its games got shorter (~41 → ~28 turns). Mono-Green stayed
flat. Izzet's aborted games started climbing from iteration 130.

## 2026-10-13: first nightly run and the cast-cancel loop

**Nightly run.** The scheduled task started at 22:00 as planned and ran iterations 208 → 267 against Hard
(exit code 0 at 06:51, plots refreshed). Training held at ~57–59% vs Hard with value Brier ~0.15, but the greedy
evals fell apart:

| Iteration | 210 | 220 | 230 | 240 | 250 | 260 |
|---|---|---|---|---|---|---|
| Mono-Green | 36.0% | 34.0% | 27.3% | 30.0% | 30.0% | 21.3% |
| Azorius | 61.0% | 68.0% | 76.5% | 60.1% | 70.9% | 58.8% |
| Izzet | 51.3% | 51.3% | 49.3% | 54.0% | 46.0% | 39.3% |
| Aborted (Izzet / Azorius / Mono-Green) | 44 / 3 / 0 | 43 / 3 / 2 | 49 / 0 / 1 | 40 / 19 / 0 | 55 / 9 / 0 | 71 / 29 / 9 |

**Cause.** Replaying the iteration-260 Izzet eval games: 15 of 24 hit the 1,500-decision cap, all in the same
loop. Scry casts a spell, the cast ends in `CancelCast` and the game returns to the same priority state, so the
greedy policy casts it again. Two variants:
- Forced: the spell is listed as castable, but its mode choice offers only `CancelCast` (no legal mode).
- Chosen: Scry picks the target, then picks `CancelCast` at the X-value choice.

Sampled training games escape the loop by chance (≤1 aborted game per iteration), so training never paid for it;
greedy evals play the same top move every time. As the policy sharpened under Hard, more eval games got stuck,
and they count as losses. That explains most of Izzet's decline, but not all of Azorius's: at iterations 200–220
it lost 20 points with only 3 aborts per eval and longer games (~36 turns vs ~29).

**Fix** (`d8e38c5`).
- `_play_vs_engine` remembers casts that ended in `CancelCast` and bans them at the priority state they came
  from, until that state (turn + legal actions) changes. This applies to training and evals.
- Banned actions are now stored in `decision.meta` and masked in `collate`. Before, PPO recomputed log-probs
  without the mask the policy had sampled under (this already happened for engine-rejected actions).
- Metrics rows carry `cancel_guard`, and plots mark the iteration it starts.
- Two new tests (21 pass); the loop test fails on the old code.

Check: the same Izzet eval seeds with iteration 267 and the fix: 48 games, 0 aborted, 70.8% won.

**Which spells.** In 3 of 4 looping games it was Get Out ("Counter target creature or enchantment spell" or
"Return one or two target creatures and/or enchantments you own to your hand"). With no such spell on the stack
and none of Scry's own creatures or enchantments in play, neither mode has a legal target, but the engine still
lists the cast at priority and only finds out at the mode choice. Scry can't tell from the action that it's a
dead end, and in sampled training it costs nothing (the game just comes back), so nothing taught it to avoid it.
The 4th was Traumatic Critique (X damage, draw 2, discard 1) with X at most 1, where Scry chose `CancelCast` over
X = 0 or 1.

**Dead-end probe.** Rather than parse each spell's targeting rules (which the engine already implements), every
cast or activation listed at a priority state is tried once on a copy of the game. If the only follow-up is
`CancelCast`, it is hidden from Scry for that state. This handles Get Out-style casts before Scry sees them; the
ban-after-cancel rule still covers casts Scry cancels itself. Cost: ~7 ms per probe, ~0.33 probes per agent
decision (~10% more time per decision). In 6 Izzet games, 23 of 365 probed casts were dead ends.

## 2026-10-14: Hard-only tracking and the second nightly run

**Hard only.** With three opponents in the plots it was hard to see whether anything improved, so from now on the
multi-deck run is trained and judged against Hard only (`36bc5e9`). The nightly evals play 150 games per held-out
deck against Hard every 10 iterations, and the plots filter to one opponent (`plot_results.py --opponent`).

**Comparison stopped.** A daytime run to evaluate iterations 0, 160 and 267 against Hard (300 games per deck) was
stopped by Claude Code because the PC ran out of memory. Hard-AI eval workers took ~1.5 GB each (~22.5 GB for 16
processes, even with the small card database), and free commit memory fell to ~1 GB. It produced no results, so
there is still no iteration-0 baseline against Hard.

**Nightly run.** Iterations 267 → 302 (exit code 0 at 06:46), the first night with the loop fix and dead-end
probe. Training against Hard stayed flat: 59.9%, 58.4%, 57.9% and 56.6% over iterations 268–277, 278–287, 288–297
and 298–302, value Brier ~0.145. Greedy evals against Hard (150 games per deck; Azorius drops 4–6 engine errors):

| Iteration | 270 | 280 | 290 | 300 |
|---|---|---|---|---|
| Mono-Green | 42.7% | 42.0% | 37.3% | 46.7% |
| Azorius | 76.6% | 76.0% | 72.9% | 83.3% |
| Izzet | 68.0% | 62.7% | 66.0% | 67.3% |
| Aborted | 0 | 1 | 1 | 0 |

- The loop is gone: 2 aborted games in 1,779, against 109 in about 450 at iteration 260 vs Easy.
- Nothing moved beyond noise (95% intervals are about ±8 points per deck).
- The value head is calibrated on the training deck in the eval (Izzet, ECE 0.03–0.05) but not on the held-out
  decks (Mono-Green ECE 0.25–0.40, Azorius 0.23–0.36).
- Cost: each Hard eval took 69–92 minutes, about 5.4 of the 8.75 hours. The night ran 35 iterations instead of
  59; the training iterations themselves averaged 347 s (412 s the night before).

## 2026-10-15: third nightly run

Iterations 302 → 340, same settings as the night before (14 workers, Hard evals every 10). Valorant and other
apps were open at the start and free commit memory was down to ~0.3 GB; iterations 303–312 averaged 505 s against
~345 s the night before, and later ones 375–400 s. The training process finished its last eval at 07:48, but the
wrapper script died before logging the exit (task result 0xC000013A, cause unknown), so the plots were refreshed
by hand.

Training against Hard: 60.7%, 60.3%, 61.4% and 57.9% over iterations 303–312, 313–322, 323–332 and 333–340
(57–60% the night before). Greedy evals against Hard (150 games per deck):

| Iteration | 310 | 320 | 330 | 340 |
|---|---|---|---|---|
| Mono-Green | 45.3% | 44.0% | 47.3% | 37.3% |
| Azorius | 79.7% | 70.3% | 77.4% | 91.1% |
| Izzet | 66.0% | 72.0% | 68.7% | 67.3% |

Averaged over each night's four evals (~600 games per deck, about ±4 points), Mono-Green went from 42.2% to
43.5%, Azorius from 77.2% to 79.6% and Izzet from 66.0% to 68.5%: all slightly up, none beyond noise.

**Iteration-0 baseline against Hard.** The starting checkpoint (`iter_0000.pt`, before any RL) played the same
450 eval games as the nightly evals (`train_rl.evaluate`: 150 per deck, seeds 50,000,000 + i, greedy), with 5
workers to stay within memory (`runs/multi5/compare/hard_iter0.py`):

| Deck | Iteration 0 | Iterations 270–340 (8 evals, mean) | Change |
|---|---|---|---|
| Mono-Green (held out) | 45.3% (68/150) | 42.8% | −2.5 |
| Azorius (held out) | 55.2% (79/143) | 78.4% | +23.2 |
| Izzet (trained) | 31.3% (47/150) | 67.3% | +36.0 |

RL clearly helped against Hard on the trained deck and on one held-out deck, and not at all on Mono-Green. None
of the five training decks plays like Mono-Green (creatures and landfall), so that deck may need its style in
training. The value head's calibration on Mono-Green got worse with training (ECE 0.11 at iteration 0, 0.25–0.40
later); on Azorius it was poor from the start (0.34). The 270–340 evals are flat, so the gains came earlier; when
exactly is unknown (no Hard evals before iteration 270).

## 2026-10-15/16: memory, rules, and 31 training decks

Goal from here: the strongest Scry that still plays by the rules a player has to follow.

**Worker memory.** Each game worker took ~1.5 GB, so 14 workers plus the user's apps kept running the PC out of
memory (training slowed, background jobs were killed). Measured in one worker: importing numpy committed 500 MB
(OpenBLAS reserves a buffer per core) and importing torch another 850 MB (the CUDA build loads its CUDA
libraries, which a CPU-only worker never uses). Workers now import from `.venv-cpu` (CPU-only torch) with a
single-threaded OpenBLAS: 1,575 MB -> 394 MB in the test, 350-500 MB in the run. 12 test games played move for
move the same as before.

**No hidden information in the dead-end probe.** The probe tried casts on a full copy of the game. Legal targets
only depend on what a player can see, but to guarantee it the probe now runs on a copy with the opponent's hand
and library resampled. Same answers in all 1,320 states checked (160 dead-end casts); 4.9 -> 11.3 ms per state.

**More decks.** Only 7 Standard decks were fully supported, and Scry trained on 5. phase-rs's other feeds
(Pioneer, Modern, Pauper, Legacy, Vintage, starter decks) add 35 fully supported decks, but 358 of their cards
had no card vector. `scripts/extend_card_vectors.py` embedded them with the same model (Qwen3-Embedding-8B) and
put them through the existing PCA (a linear map fit from the saved full embeddings, which reproduces the stored
vectors to within 0.004): 6,118 -> 6,480 rows, existing rows unchanged. Checkpoints grow their card table on load
(zero ID embeddings for new cards). Nearest old cards look right (Counterspell: Cancel, Negate; Elvish Mystic:
Llanowar Elves).

Each new deck played 6 games of Scry vs Hard (`runs/decks/screen.py`). No engine errors; 26 were kept and 9
dropped: Jeskai Energy (a timeout, 2 at the caps, 366 s a game), Boros Ponza and Goryo's Vengeance (2-3 of 6 at
the game caps), Blue Control (2 at the caps), and Lands, EPIC Storm, Ruby Storm, Jund Wildfire, Izzet Phoenix
(120-200 s a game). Training now uses 31 decks: the 5 Standard decks plus the 26. Mono-Green and Azorius stay
held out.

**Evals.** Every 20 iterations with 100 games per deck (was every 10 with 150), to roughly double the training
per night.

The run of 2026-10-15 22:00 was stopped by request at iteration 346 (6 iterations). Training restarted at 00:59
on 2026-10-16 from iteration 346 with the 31 decks.

**First night on the wider pool (2026-10-16, iterations 346 -> 360).** Several restarts to fix what the new decks
exposed, all committed: GPU memory in PPO updates (boards of 70+ cards), a 10-minute timeout for hung training
games, longest-first game scheduling (iterations within ~6-18% of the ideal), and a 3 GB memory guard per worker
after a Pioneer Rakdos Sacrifice game looped inside the engine and grew to 8.5 GB. Decks dropped from the pool for
hanging or looping: Legacy Izzet Delver, Vintage Doomsday, Pioneer Rakdos Sacrifice, Modern Izzet Prowess (27
decks from the 22:00 run on). Windows Update restarted the PC at 05:00, during the iteration-360 eval (only
Mono-Green finished: 41%).

| Iterations | Training win rate (all decks) | Value Brier | Seconds per iteration |
|---|---|---|---|
| 347-351 | 26.0% | 0.230 | 1,177 |
| 352-356 | 28.7% | 0.182 | 679 |
| 357-360 | 28.2% | 0.173 | 664 |

The drop from ~59% is the deck mix: on the 5 original decks Scry won 59.4% in iterations 327-346 and 59.5% in
352-360; the 26 new decks averaged 22.1%. Aggro mirrors are the weak spot (iterations 355-360): Starter White
Weenie 0%, Pauper White Aggro 1%, Pauper Mono Red Madness 2%, Starter Red Deck Wins 3%, Pioneer Mono-Red
Prowess 9%, Starter Green Stompy 10%.

**Deck curriculum (from iteration 361).** Training on all 31 (then 28, then 27) decks at once gave each deck ~7
games an iteration, and the decks Scry loses every game with gave it nothing to learn from. The run now trains 2
decks at a time (`mtgrl/curriculum.py`, `--curriculum`):
- 75% of each iteration's games go to the 2 focus decks; each climbs its own opponent ladder (it starts at Hard
  if it already wins >=45% there, Medium from 15%, otherwise Easy; up a level at a 60% average over 2 iterations).
- A focus deck is done when its average win rate against Hard over 3 iterations reaches 70%; one that isn't done
  after 40 iterations goes to the back of the queue and keeps its level.
- The other 25% are review games of every other deck against Hard, so the earlier decks aren't forgotten; they
  also keep each deck's recent Hard win rate current, which sets its starting level.
- Order: the 5 Standard decks, then the 22 others, each from the highest recent win rate against Hard to the
  lowest. First in focus: Dimir Excruciator (70%) and Izzet Spellementals (68%).
- The training plot shows the review games during the curriculum (results/multi5_curriculum.png has the focus
  decks).

## 2026-10-17/18: first night of the curriculum

**Faster play.** Since 2026-10-16 (`perf(model)`), the network projects the card table once and reuses it during
play instead of on every decision (43 -> 1.2 ms a decision). Iterations 361-380 averaged 437 s (282-617 s,
depending on the focus decks), against 664 s for 357-360 on the full pool; the change and the deck mix both count.

**Run of 2026-10-17 22:00 (iterations 360 -> 380, 2.4 h of training).**
- Dimir Excruciator was done at iteration 363 (74% against Hard over 3 iterations) and Izzet Spellementals at 376
  (71%, up from 64% at 361).
- Mardu Discard came into focus at Hard (49-70% an iteration, 64% at 380), then Dimir Midrange at Medium (50-62%).
- Review games against Hard: 28% (361-370), 33% (371-380); ~55 games an iteration, and the done decks are now
  among them, so this isn't a clean measure of forgetting.
- 11 of ~4,460 training games failed and were dropped: Legacy Doomsday timeouts, Pauper Mono Red Madness at the
  3 GB memory guard, and two engine panics in `stack.rs` ("resolution abandonment cannot clear a buried ability
  continuation").
- The PC was shut down from the Start menu at 01:20, during the iteration-380 eval:

| Deck | Iteration 380 vs Hard | Iterations 270–340 (mean) |
|---|---|---|
| Mono-Green (held out) | 41.0% (41/100), ECE 0.16 | 42.8% |
| Azorius (held out) | 83.5% (81/97), ECE 0.37 | 78.4% |
| Izzet (trained) | not finished | 67.3% |

Resumed 2026-10-18 14:32 from iteration 380 with `nightly_rl.ps1 -Force -MaxHours 18`, which runs to 06:45 (the
22:00 run then skips). `-MaxHours` is new: the 9-hour cap would have ended a daytime start at ~23:30, with the 22:00
run already skipped.

## 2026-10-18/19: second curriculum run

The run started at 14:32 from iteration 380 ended at 00:40 on 2026-10-19, during iteration 434, when the PC was
shut down from the Start menu: 53 iterations, 11,711 training games (161 failed).
- Mardu Discard was set aside at iteration 403 (57% against Hard after 40 iterations) and Dimir Midrange at 416
  (50%). Boros Dragons came into focus at Medium (403) and moved up to Hard at 416.
- Pauper: Grixis Affinity came into focus at Hard at 417 and was done at 433 (71%). Its games made iterations
  417-433 slow (1,245 s on average, against 302-426 s before) and caused most failures (timeouts and the 3 GB
  memory guard): 92 of 2,912 games in 421-433.
- Review games against Hard: 35.3% (381-400), 40.3% (401-420), 37.3% (421-433).

| Deck | Iteration 400 vs Hard | Iteration 420 vs Hard |
|---|---|---|
| Mono-Green (held out) | 42% | 35% |
| Azorius (held out) | 86% | 86% |
| Izzet (trained) | 57% | 56% |

## 2026-10-24: a 19-hour run, and a paired comparison

`nightly_rl.ps1` has a `-StopAt` time (default 06:45), so a run can end at a set time. Resumed at 01:04 from
iteration 433 with `-Force -MaxHours 20 -StopAt 20:00`; it ended at 20:05 at iteration 522: 89 iterations,
19,829 training games (107 failed), 2.08 million decisions. Discord, Spotify, Steam, Riot Client and SignalRGB were
closed first (free memory 12 -> 21.6 GB).

**Curriculum.** 7 of the 27 decks are now done.

| Deck | Result |
|---|---|
| Vintage: Dredge | done at 440 (71% against Hard) |
| Pioneer: Jeskai Lessons | Medium -> Hard at 442, done at 459 (72%) |
| Boros Dragons | set aside at 443 (42% against Hard after 40 iterations) |
| Starter: Azorius Flyers | set aside at 483 (17% against Medium) |
| Modern: Esper Blink | set aside at 499 (62% against Hard) |
| Pioneer: Azorius Control | Medium -> Hard at 491, done at 502 (72%) |
| Legacy: Doomsday | done at 504 (76%); its games took iterations 500-504 to ~2,000 s each |
| Vintage: Sphere Shops, Legacy: Oops! All Spells | in focus at the end, ~50% and ~55-60% against Hard |

Review games against Hard (every deck not in focus, ~56 an iteration): 40.9% (434-450), 41.8% (451-467), 46.2%
(468-484), 42.6% (485-500), 41.0% (501-522), against 30.8% when the curriculum started (361-380). Failed games
fell from 92 of 2,912 (421-433, Grixis Affinity in focus) to 32 of 4,928 (501-522).

**Hard evals during the run** (100 games per deck, about ±10 points):

| Iteration | 440 | 460 | 480 | 500 | 520 |
|---|---|---|---|---|---|
| Mono-Green (held out) | 45% | 49% | 47% | 47% | 47% |
| Azorius (held out) | 79% | 67% | 75% | 81% | 78% |
| Izzet (trained) | 51% | 49% | 52% | 32% | 42% |

The value head's calibration on Azorius got much better during the run: ECE 0.31-0.48 at iterations 380-440, 0.23
at 460, 0.14 at 480 and 0.04-0.08 at 500 and 520 (Pioneer Azorius Control, a similar deck, was in focus from 483).

**Paired comparison, iteration 433 vs 522.** 300 games per deck against Hard with the nightly evals' seeds
(50,000,000 + i, seat i % 2, greedy), so game i of one checkpoint pairs with game i of the other; 14 workers, 177
minutes (`runs/multi5/compare/oct24/compare.py`; each game in `results/multi5_paired_433_522.jsonl`). Four Azorius
games of 433 and five of 522 failed (engine errors, and one at the 3 GB memory guard); 291 Azorius games pair.

| Deck | Iteration 433 | Iteration 522 | Difference (95% CI) | Games turned into wins / losses |
|---|---|---|---|---|
| Mono-Green (held out) | 43.0% | 52.0% | +9.0 (+2.9 to +15.1) | 58 / 31 |
| Azorius (held out) | 83.1% | 82.7% | -1.0 (-7.2 to +5.1) | 40 / 43 |
| Izzet (trained) | 58.0% | 49.0% | -9.0 (-15.5 to -2.5) | 37 / 64 |

- **Mono-Green improved**, outside the noise, and is above 50% against Hard for the first time (45.3% at iteration
  0, 42.8% on average at 270-340). Which of the day's training did it is not known.
- **Izzet is being forgotten.** It was done at iteration 376; since then it is one of ~25 review decks sharing ~56
  games an iteration, about 2 games each. Its eval win rate went 67% (340) -> 56% (420) -> 49% here. Options: a
  bigger review share for done decks, or putting a done deck back in focus when its review win rate drops.
- **Azorius is unchanged.**

## 2026-10-25/26: a 23-hour run, and iterations 0, 522 and 682 side by side

**Iteration 0 vs 433 vs 522** (played 10-24 23:28 to 10-25 01:53, the same 300 deals per deck as above; each game
in `results/multi5_paired_0_522_682.jsonl`). Iteration 0 is `iter_0000.pt`, the imitation model before any RL.

| Deck | Iteration 0 | Iteration 433 | Iteration 522 | 522 - 0 (95% CI) |
|---|---|---|---|---|
| Azorius (held out) | 54.5% | 83.1% | 82.7% | +27.8 (+20.5 to +35.0) |
| Mono-Green (held out) | 47.0% | 43.0% | 52.0% | +5.0 (-1.6 to +11.6) |
| Izzet (trained) | 33.0% | 58.0% | 49.0% | +16.0 (+9.5 to +22.5) |

**The run.** `nightly_rl.ps1 -StopAt none` runs until it is stopped (commit c3f1bdb). Resumed at 11:03 on 10-25
from iteration 522 with `-Force -MaxHours 168 -StopAt none`; ended by `taskkill` at 10:30 on 10-26, as asked (exit
code 1 is the kill; the iteration in progress was lost). 160 iterations (522 -> 682), ~8.8 minutes each, 35,712
training games (128 failed), 2.78 million decisions. The multi-deck run is now at 151,892 training games (876
failed) and 11.2 million decisions.

**Curriculum.** One more deck done, 8 of 27. The decks now coming off the queue are harder: six of the nine that
were in focus were set aside after 40 iterations, three of them still at Medium.

| Deck | Result |
|---|---|
| Legacy: Oops! All Spells | done at 528 (71% against Hard) |
| Vintage: Sphere Shops | set aside at 542 (68% against Hard) |
| Modern: Affinity | Medium -> Hard at 546, set aside at 568 (55% against Hard) |
| Pioneer: Abzan Greasefang | Medium -> Hard at 556, set aside at 582 (44% against Hard) |
| Pauper: Mono Red Rally | started at Hard (568), set aside at 608 (64%) |
| Pioneer: Izzet Prowess | set aside at 622 (42% against Medium) |
| Legacy: Eldrazi | set aside at 648 (40% against Medium) |
| Pauper: Elves | set aside at 662 (42% against Medium) |
| Pauper: Madness Burn, Starter: Green Stompy | in focus at the end: 62% against Hard (Hard from 665), 43% against Easy |

Review games against Hard: 41.0% (501-522), 44.8% (523-540), 44.5% (541-560), 44.4% (561-580), 45.5% (581-600),
46.5% (601-620), 44.9% (621-640), 48.6% (641-660), 47.7% (661-682). The value head's Brier score on training games
stayed at ~0.16.

**Hard evals during the run** (100 games per deck, about ±10 points):

| Iteration | 540 | 560 | 580 | 600 | 620 | 640 | 660 | 680 |
|---|---|---|---|---|---|---|---|---|
| Mono-Green (held out) | 56% | 48% | 46% | 40% | 40% | 43% | 45% | 50% |
| Azorius (held out) | 85% | 70% | 71% | 79% | 78% | 78% | 77% | 78% |
| Izzet (trained) | 36% | 42% | 42% | 47% | 37% | 42% | 43% | 35% |

**Paired comparison, iterations 0, 522 and 682** (300 games per deck against Hard, same seeds; 93 minutes for the
682 games).

| Deck | Iteration 0 | Iteration 522 | Iteration 682 | 682 - 522 (95% CI) | 682 - 0 (95% CI) |
|---|---|---|---|---|---|
| Azorius (held out) | 54.5% | 82.7% | 77.4% | -5.2 (-11.4 to +1.1) | +23.0 (+15.2 to +30.9) |
| Mono-Green (held out) | 47.0% | 52.0% | 48.0% | -4.0 (-10.0 to +2.0) | +1.0 (-5.6 to +7.6) |
| Izzet (trained) | 33.0% | 49.0% | 44.1% | -4.7 (-10.9 to +1.5) | +11.4 (+5.2 to +17.5) |
| All three, pooled | 44.7% | 61.1% | 56.4% | -4.6 (-8.2 to -1.1) | +11.6 (+7.6 to +15.6) |

- **The training decks kept improving and the eval decks slipped.** Review win rate rose ~7 points, but all three
  eval decks lost 4-5 points against 522; pooled, the drop is outside the noise. Iteration 522 is the best measured
  checkpoint on the eval decks (a copy is in `runs/multi5/compare/oct24/iter_0522.pt`).
- **Against iteration 0, RL still helps** on Azorius and Izzet; on Mono-Green the gain is within the noise.
- **Next:** keep the checkpoint with the best held-out evals rather than the latest; a bigger review share for done
  decks (Izzet, done at 376, is still drifting); a lower learning rate for the late curriculum.

## 2026-10-26/28: training on the lab machine, and search on top of the network

**Setup.** The run moved to a lab machine (`run_snapshot.py restore` from commit ff3f43a) and resumed from iteration
682 with 8 workers at `nice 5` (`runs/search_eval/train.sh`, in `results/search_eval/`), sharing the CPU with the
search evaluation below (14 workers). It stopped at its deadline at 10:14 on 10-28, at iteration 875: 193
iterations, 43,089 training games (143 failed), ~10.2 minutes of training per iteration against ~6.9 on the desktop
(522-682). The worker count changes speed only: games are seeded, so the same seed plays the same game with any
number of workers. `stack.rs:109` ("resolution abandonment cannot clear a buried ability continuation") is still
the most common engine panic (98 in the error log). Logs: `results/logs_2026-10-28/`.

**Curriculum.** Two more decks done, 10 of 27: Pauper: Madness Burn at 694 (71% against Hard) and Pauper: Mono Red
Madness at 731 (76%). Set aside after 40 iterations: Starter: Green Stompy (37% against Easy), Pioneer: Mono-Red
Prowess (58% Hard), Starter: Red Deck Wins (54% Hard), Pauper: White Aggro (46% Medium), Starter: White Weenie
(52% Medium), Mardu Discard (64% Hard), Dimir Midrange (48% Hard), Boros Dragons (45% Hard), Starter: Azorius
Flyers (36% Medium). In focus at the end: Modern: Esper Blink and Vintage: Sphere Shops, both ~50-60% against Hard.

Review games against Hard: 45.9% on average over 523-682 (desktop), 50.2% over 683-875 (48.7% for 683-722, 51.5%,
49.7%, 51.3%, 49.6% for the next 40-iteration blocks). Value Brier on training games 0.167 (0.156 for 523-682).

**Hard evals during the run** (100 games per deck, about ±10 points):

| Iteration | 700 | 720 | 740 | 760 | 780 | 800 | 820 | 840 | 860 | Mean 700-860 | Mean 540-680 (desktop) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Mono-Green (held out) | 35% | 24% | 41% | 46% | 44% | 56% | 36% | 46% | 43% | 41.2% | 46.0% |
| Azorius (held out) | 88% | 80% | 81% | 74% | 78% | 75% | 80% | 83% | 78% | 79.7% | 77.0% |
| Izzet (trained) | 27% | 39% | 45% | 44% | 31% | 32% | 41% | 40% | 37% | 37.3% | 40.5% |

The pattern of 522-682 continued: the training decks keep improving and the eval decks don't. Iteration 522 is still
the best measured checkpoint on the eval decks.

**Search** (`mtgrl/search.py`, `--agent search` in `scripts/evaluate.py`). Information-set MCTS with PUCT: each
simulation samples a world the agent can't tell from the real one (`Game.search_world`: the opponent's hand and
library resampled from their decklist, the agent's own unknown library order reshuffled, the engine's RNG
reseeded), the policy gives the priors, and the value scores the leaves. Thinking time is 20 s + 12 s per turn
number, at most 180 s a turn and 60 s a decision; that came to ~57 simulations and ~10 s a decision.

**Network vs network + search**, iteration 522 against Easy, 100 games per deck per batch on the same seeds for
both agents (seed 70,000,000 + 1000 × batch), 5 batches, 14 workers (`runs/search_eval/campaign.sh`, each batch in
`results/search_eval/b*/`, table from `scripts/search_summary.py`). The campaign was stopped during Azorius batch 4,
so Azorius has 4 batches.

| Deck | Network | Network + search | Difference | Thinking per turn (mean / max) | Search changed the move |
|---|---|---|---|---|---|
| Azorius Control | 84.0% (80-87%, n=394) | 94.5% (92-96%, n=399) | +10.5 | 119 s / 199 s | 5% |
| Izzet Spellementals | 49.0% (45-53%, n=500) | 61.6% (57-66%, n=500) | +12.6 | 76 s / 192 s | 6% |
| Mono-Green Landfall | 53.8% (49-58%, n=500) | 57.4% (53-62%, n=500) | +3.6 | 88 s / 248 s | 7% |
| All three, pooled | ~60.6% | ~69.5% | ~+8.9 | | |

- **Against Easy here vs Hard on the desktop.** Without search, iteration 522 scored nearly the same against Easy
  here (84.0 / 49.0 / 53.8%) as against Hard in the desktop's paired comparison (82.7 / 49.0 / 52.0%), as expected
  from the built-in levels playing about equally on these decks. Search hasn't been run against Hard yet.
- **Search is the biggest gain since RL started**, ~9 points pooled; 193 more training iterations gave none on
  these decks. Changing only 5-7% of the moves is enough, so those few decisions matter.
- **It's slow**: ~1.5-2 minutes a turn against ~2 s for the network alone.
- **The value head is underconfident in close positions** (Mono-Green, first decision of each turn: predicted
  0.16 -> 48% actual wins, 0.25 -> 59%, 0.45 -> 74%; ECE 0.19). Search scores its leaves with this value, so its
  errors become search errors.

**Win rate by deck, at the start vs now** (training games; the original 5 decks from iterations 1-10, against
Easy, which plays about like Hard; the 22 decks added at 347 from iterations 347-360, against Hard; "now" is
iterations 836-875, against Hard except Starter: Azorius Flyers, partly against Medium). Each deck has only ~2
review games an iteration, so each "now" figure rests on ~70-80 games, about ±11 points.

| Deck | Start | Now | Change |
|---|---|---|---|
| Legacy: Doomsday | 26.4% | 73.8% | +47.4 |
| Vintage: Dredge | 37.9% | 72.1% | +34.2 |
| Pauper: Mono Red Madness | 1.7% | 63.3% | +61.6 |
| Pioneer: Azorius Control | 30.7% | 62.9% | +32.2 |
| Dimir Excruciator | 44.3% | 62.3% | +18.0 |
| Legacy: Oops! All Spells | 22.6% | 60.4% | +37.8 |
| Pauper: Mono Red Rally | 14.8% | 54.2% | +39.4 |
| Vintage: Sphere Shops | 23.3% | 53.3% | +30.0 |
| Mardu Discard | 37.8% | 53.0% | +15.2 |
| Pauper: Grixis Affinity | 35.8% | 51.3% | +15.5 |
| Legacy: Eldrazi | 18.3% | 51.1% | +32.8 |
| Modern: Esper Blink | 37.6% | 50.5% | +12.9 |
| Dimir Midrange | 33.1% | 50.1% | +17.0 |
| Modern: Affinity | 23.7% | 49.3% | +25.6 |
| Pauper: Madness Burn | 6.5% | 49.2% | +42.7 |
| Starter: Red Deck Wins | 1.4% | 48.9% | +47.5 |
| Pauper: Elves | 12.2% | 46.6% | +34.4 |
| Boros Dragons | 40.9% | 46.6% | +5.7 |
| Pioneer: Jeskai Lessons | 39.1% | 43.6% | +4.5 |
| Izzet Spellementals | 47.1% | 43.6% | -3.5 |
| Pioneer: Mono-Red Prowess | 4.5% | 40.4% | +35.9 |
| Pioneer: Abzan Greasefang | 21.6% | 39.3% | +17.7 |
| Pauper: White Aggro | 0.5% | 35.2% | +34.7 |
| Starter: White Weenie | 0.0% | 32.5% | +32.5 |
| Starter: Green Stompy | 11.4% | 30.7% | +19.3 |
| Pioneer: Izzet Prowess | 20.7% | 30.5% | +9.8 |
| Starter: Azorius Flyers | 31.2% | 29.9% | -1.3 |
| Held out: Azorius Control (paired, vs Hard) | 54.5% (iteration 0) | 82.7% (522) / ~78% (700-860 evals) | +28.2 at 522 |
| Held out: Mono-Green Landfall (paired, vs Hard) | 47.0% (iteration 0) | 52.0% (522) / ~41% (700-860 evals) | +5.0 at 522 |

The four decks dropped from the pool at 353 (Legacy: Izzet Delver, Modern: Izzet Prowess, Pioneer: Rakdos
Sacrifice, Vintage: Doomsday) have no "now". Izzet Spellementals, done at 376 (71%), is the clearest case of
forgetting: it was in focus once and has only had review games since.

**Next: better play from each simulation and each training game, rather than more of either.**
1. **Train the network on search's answers (expert iteration, as in AlphaZero).** Play training games with
   search on, then train the policy toward search's visit counts and the value toward the game results of those
   games. The network learns what search found, and search then starts from better priors, so each simulation
   is worth more. Search changes only 5-7% of moves, so the target can be just those decisions (or decisions where
   search and the policy disagree), which keeps the extra cost low.
2. **Calibrate the value before trusting it at the leaves.** It is underconfident in close positions (above).
   Cheap first step: temperature/Platt scaling from `scripts/calibrate.py` applied inside search. Better: a value
   target from search-improved games, and a held-out calibration check in the nightly evals.
3. **Search only where it matters.** Spend the time budget on decisions where the policy is unsure (top two
   priors close, high entropy) or the value swings between worlds, and play the network's move elsewhere. Log
   which decisions search changes, by type (attacks, blocks, casting, targets), to learn where to look first.
4. **Prune and reuse.** Only consider the top-k actions by prior at the root (progressive widening below it), and
   keep the subtree of the chosen move for the next decision of the same turn instead of starting over.
5. **Better worlds.** Sample the opponent's hidden cards in line with what they've done (cards not played with
   mana open, mulligans, cards kept), not uniformly from the decklist, so fewer worlds give the same accuracy.
6. **Model the real opponent.** Search assumes the opponent plays like Scry; it actually plays the built-in AI.
   An opponent-policy head trained on the built-in AI's moves (the imitation data has them) would predict its
   replies better.
7. **Keep what already works.** Pick checkpoints by held-out evals (522 is still the best), give done decks a
   bigger review share (Izzet), and confirm search's gain against Hard on the desktop's paired seeds.

## 2026-11-16/17: Scry builds its own attacks and blocks

**Setup.** Back on the desktop (`run_snapshot.py restore` at iteration 875, 14 workers).

**What was wrong.** The decks Scry plays worst are the ones that win by attacking and blocking with creatures
(Starter: Green Stompy, Starter: White Weenie, Starter: Azorius Flyers, Pauper: White Aggro: 30-35% in the table
above). The engine's `legal_actions` is the built-in AI's candidate list (`ai_support/candidates.rs`), and for
combat it only has: attack with no creatures, with any one creature, or with all of them; block with no creatures
or with one blocker on one attacker. The built-in AI isn't limited to that list, because its own combat code
(`phase-ai/combat_ai.rs`) declares any combination. So Scry could never attack with two of its three creatures or
block two attackers, and its opponent could.

**The builder** (`build_declaration` in `mtgrl/play.py`, commit e6ef849). After Scry picks a single attacker or
blocker, it is asked again: "stop", or one more creature from the single-creature actions that are left. The
creatures picked so far are marked in the object features (attacking, blocking, and a new 26th feature: blockers
already picked for that attacker). When it stops, the declaration goes to the engine in one piece
(`Game.apply_json`), which checks that it is legal; if the engine refuses it, the first pick alone is played. Each
step is an ordinary PPO decision. Checkpoints from before load unchanged: the new input column starts at zero
weights, and Adam's moments are padded the same way. `--engine-combat` gives the old behavior.

**Before any training on it**, iteration 875, 200 games per deck against Easy, the same deals with and without the
builder (`scripts/compare_combat.py`, greedy):

| Deck | Engine's list | Built | Difference (95% CI) |
|---|---|---|---|
| Starter: Green Stompy | 22.5% | 24.5% | +2.0 (-0.4 to +4.4) |
| Starter: White Weenie | 53.5% | 54.0% | +0.5 (-3.0 to +4.0) |
| Mono-Green Landfall | 53.0% | 53.0% | 0.0 (-2.0 to +2.0) |

No change, as expected: the policy has never been rewarded for adding a creature, so when it plays its best move
it rarely adds one.

**Teaching it the built-in AI's combat: worse, not used** (`scripts/train_combat.py`, commit 5851804). Scry played
2,094 mirror games across the 27 training decks in which every attack and block was the one the built-in AI
(Hard) would make; each of those became the builder decisions that produce it (25,304 for training, 2,518 held
out). Three epochs of cross-entropy on those, with the other decisions held to iteration 875 (KL to its policy,
squared error to its value). On held-out games Scry's first choice matched the AI's 57.6% of the time before and
75.8% after, and its other decisions kept the same move 94.4% of the time
(`results/combat_2026-11-17/imitation_report.json`). Then 200 paired games per deck against Easy, iteration 875
with the engine's list against the taught checkpoint with the builder:

| Deck | 875, engine's list | Taught, built | Difference (95% CI) |
|---|---|---|---|
| Starter: Green Stompy | 22.5% | 20.5% | -2.0 (-7.7 to +3.7) |
| Starter: White Weenie | 53.5% | 38.5% | -15.0 (-21.5 to -8.5) |
| Mono-Green Landfall | 53.0% | 52.0% | -1.0 (-7.8 to +5.8) |
| Izzet Spellementals | 55.0% | 60.0% | +5.0 (-1.2 to +11.2) |

The taught checkpoint's games were also aborted (decision or turn cap) 16 times on Green Stompy and 10 on White Weenie,
counted as losses here; iteration 875 had none. On White Weenie it scores the same with the engine's list as with
the builder (37.5% and 38.5%), so the loss comes from copying which creature the AI attacks or blocks with first,
not from adding creatures. Scry's own combat choices, learned from 875 iterations of winning and losing, are
better than the built-in AI's. The run continued from the untaught iteration 875.

**The run** (commit 73a536c for the settings). Changes from the lab run:
- The builder is on in training games and evals (`"combat": "built"` in `metrics.jsonl` and `evals.jsonl`).
- 280 games an iteration instead of 224, 60% on the two focus decks: 168 focus games and 56 review games against
  Hard as before, plus 56 review games against Easy (`--review-opponents Hard Easy`). A game against Hard takes
  about six times as long as one against Easy and Scry scores about the same against both. Only the games against
  Hard count in the review win rate; the others are in `practice_win_rate`.
- The creature decks went to the front of the curriculum queue, the weakest first (Green Stompy, White Weenie,
  Pauper: Elves, Pauper: White Aggro, Azorius Flyers, Red Deck Wins, Boros Dragons, Legacy: Eldrazi, Abzan
  Greasefang, Modern: Affinity). Modern: Esper Blink and Vintage: Sphere Shops, in focus at 875, went back to the
  queue at their levels.

It started at 01:03 on 11-17 to run until 06:00, and stopped at 04:41 at iteration 906 when Windows Update
restarted the PC (KB5132061; the PC's active hours are 08:00-02:00, so restarts are allowed for most of the
night). Only the iteration in progress was lost. 31 iterations, 8,671 training games (9 failed), 4.4 minutes per
iteration; each 300-game Hard eval took about 38 minutes on top. Logs: `results/combat_2026-11-17/`.

| Iterations | Green Stompy vs Easy | White Weenie vs Medium | Review vs Hard | Add decisions that added a creature |
|---|---|---|---|---|
| 876-885 | 33.4% | 48.9% | 48.8% | 57% (1,411 of 2,468) |
| 886-895 | 45.4% | 46.7% | 55.2% | 67% (2,152 of 3,213) |
| 896-906 | 49.5% | 50.2% | 52.6% | 61% (2,436 of 3,991) |

Over all 31: review games against Hard 52.2% (1,729 games; 50.0% over 836-875), practice games against Easy 66.3%
(1,734 games), value Brier 0.166 (0.173 over 836-875).

Hard evals (100 games per deck, about ±10 points, built combat):

| Iteration | 880 | 900 | Mean 700-860 |
|---|---|---|---|
| Mono-Green (held out) | 46% | 49% | 41.2% |
| Azorius (held out) | 76% | 73.5% | 79.7% |
| Izzet (trained) | 42% | 44% | 37.3% |

**Before and after**, 200 games per deck against Easy on the same deals (greedy): iteration 875 with the engine's
list against iteration 906 with the builder.

| Deck | 875, engine's list | 906, built | Difference (95% CI) |
|---|---|---|---|
| Starter: Green Stompy (in focus) | 22.5% | 46.5% | +24.0 (+17.7 to +30.3) |
| Starter: White Weenie (in focus) | 53.5% | 57.5% | +4.0 (-3.2 to +11.2) |
| Mono-Green Landfall (held out) | 53.0% | 51.0% | -2.0 (-8.9 to +4.9) |
| Izzet Spellementals | 55.0% | 54.0% | -1.0 (-7.8 to +5.8) |
| Azorius Control (held out) | 73.9% | 77.8% | +3.6 (-4.2 to +11.3) |

And iteration 906 against itself, with and without the builder:

| Deck | 906, engine's list | 906, built | Difference (95% CI) |
|---|---|---|---|
| Starter: Green Stompy | 44.0% | 46.5% | +2.5 (-0.7 to +5.7) |
| Starter: White Weenie | 58.0% | 57.5% | -0.5 (-2.2 to +1.2) |
| Mono-Green Landfall | 49.0% | 51.0% | +2.0 (-0.4 to +4.4) |

- **Green Stompy doubled, 22.5% to 46.5%.** In the lab run it spent 40 iterations in focus and was set aside at
  37% (training games, which sample moves; 49.5% on the same measure now).
- **Most of that gain is from the training, not from building declarations at play time**: iteration 906 limited
  to the engine's list still wins 44.0%. Whether training with the builder is what let Scry learn the deck this
  time, or 31 more focus iterations would have done it anyway, these numbers can't say. The test is the same 31
  iterations from 875 with `--engine-combat`.
- **Nothing else moved.** White Weenie, the eval decks and the review games against Hard are within noise of
  before. 31 iterations is short; the lab run's 193 moved the eval decks by less than their noise too.
- The paired games against Hard on the eval decks, planned for after 06:00, weren't run.

The game files are in `results/combat_2026-11-17/`. In them `latest.pt` is iteration 875 in
`875_engine_vs_built.jsonl` and iteration 906 in the two `906` files.

**Found and not changed:**
- An iteration takes as long as its longest game (90-504 s of a 150-516 s iteration), with most workers idle
  towards the end.
- An attack on a player is written `{"type":"Player","data":0}`, and `features._walk` reads that 0 as object id 0,
  so the action is encoded as pointing at whichever object has that id.
- Search (`mtgrl/search.py`) still chooses from the engine's list only; it doesn't use the builder.
- The desktop's compiled engine is from before `Game.search_world`, so search and its two tests don't run here
  until the bindings are rebuilt (`scripts/build_engine.sh`). The other 37 tests pass.

**Next.**
1. Continue the run through the creature-deck queue, with Windows Update paused or the active hours moved to
   cover the night.
2. The control: iterations 875-906 again with `--engine-combat`, then the same paired games, to separate the
   builder from the extra focus time.
3. The paired comparison against Hard on the eval decks (`scripts/compare_combat.py --opponent Hard`, iteration
   875 with `engine` against the latest with `built`). Iteration 875 is `checkpoints/multi5/latest.pt.gz` at
   commit 4eb215b.
4. Give search the builder, then the expert-iteration plan from 10-28.

## 2026-11-17/18: a second night with the builder, a bigger network, and cheaper search

**The run, 906 -> 979.** Started at 21:22 on 11-17 and ended at its deadline at 06:45: 73 iterations, 20,413
training games (27 failed), 6.2 minutes per iteration. Same settings as the night before. Logs:
`results/search_2026-11-18/rl-multi5.log.txt` and `.err.txt`.

Curriculum: one more deck done, 11 of 27.
- 915: Starter: Green Stompy set aside (57% against Easy) and Starter: White Weenie set aside (49% against
  Medium); Pauper: Elves and Pauper: White Aggro into focus.
- 932: Pauper: Elves done (70% against Hard); Starter: Azorius Flyers into focus.
- 955: Pauper: White Aggro set aside (54% against Hard); Starter: Red Deck Wins into focus at Hard.
- 972: Starter: Azorius Flyers set aside (58% against Medium); Boros Dragons into focus at Hard.
- In focus at 979: Starter: Red Deck Wins and Boros Dragons, both against Hard.

| Iterations | Review vs Hard |
|---|---|
| 907-930 | 52.4% |
| 931-955 | 54.6% |
| 956-979 | 56.7% |

Over all 73: review games against Hard 54.6% (4,073 games; 52.2% over 876-906, 50.0% over 836-875), practice
games against Easy 64.6% (4,082 games), value Brier 0.163. Scry added a creature in 69% of its "one more
creature, or stop" decisions (22,157 of 32,089).

Hard evals (100 games per deck, about ±10 points):

| Iteration | 920 | 940 | 960 | Mean 880-960 | Mean 700-860 |
|---|---|---|---|---|---|
| Mono-Green (held out) | 42% | 57% | 50% | 48.8% | 41.2% |
| Azorius (held out) | 74.2% | 82.8% | 84.8% | 78.3% | 79.7% |
| Izzet (trained) | 40% | 46% | 58% | 46.0% | 37.3% |

**Before and after on ten decks**, 200 games per deck against Easy on the same deals (greedy): iteration 875 with
the engine's list against iteration 979 with the builder (`scripts/compare_combat.py`, games in
`results/search_2026-11-18/875_engine_vs_979_built.jsonl`).

| Deck | 875, engine's list | 979, built | Difference (95% CI) |
|---|---|---|---|
| Starter: Green Stompy | 22.5% | 52.0% | +29.5 (+22.4 to +36.6) |
| Azorius Control (held out) | 73.9% | 88.4% | +13.7 (+6.6 to +20.8) |
| Izzet Spellementals | 55.0% | 66.0% | +11.0 (+3.7 to +18.3) |
| Starter: Azorius Flyers | 42.5% | 51.0% | +8.5 (+1.9 to +15.1) |
| Pauper: Elves | 69.5% | 77.5% | +8.0 (+0.9 to +15.1) |
| Pauper: White Aggro | 76.5% | 83.0% | +6.5 (-0.7 to +13.7) |
| Starter: White Weenie | 53.5% | 56.5% | +3.0 (-4.1 to +10.1) |
| Starter: Red Deck Wins | 68.5% | 69.0% | +0.5 (-5.8 to +6.8) |
| Mono-Green Landfall (held out) | 53.0% | 47.0% | -6.0 (-13.0 to +1.0) |
| Boros Dragons | 76.4% | 62.9% | -13.5 (-21.4 to -5.7) |

- **+6.2 points pooled over the ten decks (95% CI +3.9 to +8.5, 1,989 pairs) in 104 iterations.** Five decks
  are up outside their noise and one is down.
- **Boros Dragons lost 13.5 points.** It wasn't in focus until 972 and several of its games hit the
  `stack.rs:109` engine panic. Not looked into yet.
- The 100-game Hard evals above move by ±10 points from one to the next; this comparison is what shows the gain.
  Pooled over the three eval decks they were 53.9% for 781-875 and 57.6% for 876-979.

**Is the network too small?** (`scripts/train_imitation.py`, new `--d-model --layers --heads --ff --dropout`.)
Three sizes trained from scratch on the same imitation data (the built-in AI's games on the five Standard decks,
`runs/imitation/multi5_easy.pkl`: 298,695 decisions for training, 16,096 held out), 4 epochs each. Move
prediction is from the last epoch; the value is from each network's best epoch, because all three start
memorising the training games' results after the first.

| Network | Parameters (in the transformer) | Predicts the AI's move | Value Brier (lower is better) |
|---|---|---|---|
| Scry now: 128 wide, 3 layers, 4 heads, ff 256 | 1.75M (0.40M) | 73.5% | 0.199 |
| 256 wide, 4 layers, 8 heads, ff 1024 | 5.96M (3.16M) | 74.8% | 0.206 |
| 256 wide, 6 layers, 8 heads, ff 1024 | 7.54M (4.74M) | 74.2% | 0.205 |

Eight to twelve times the transformer buys about one point of move prediction and no better value. The value
overfitting within two epochs at every size says the limit is the amount of data. This is imitation of the
built-in AI on five decks, a proxy for the RL setting and not a test of it. The network stays as it is; a bigger
one would also mean starting RL again or distilling. Results: `results/search_2026-11-18/capacity_*.json` and
`capacity-imitation.log.txt`.

**Search, made cheaper** (`mtgrl/search.py`). The search from 10-28 gained ~9 points at ~10 s a decision and
1.5-2 minutes a turn, and still chose attacks and blocks from the engine's list. Changes:
- **The bindings are rebuilt on the desktop** (`Game.search_world` was missing here), and `search_world` builds
  its world directly instead of copying the game first. All 42 tests run.
- **Attacks and blocks are built**, as the network alone does. Each "stop, or add this creature" step is searched
  as a choice between whole declarations: the creatures picked so far against the same plus one more
  (`build_declaration` passes the action each option stands for; the root's moves are action JSON). Inside
  simulations declarations still come from the engine's list.
- **`gate`**: a decision where the network gives one move at least this probability isn't searched.
- **`opponent`**: a built-in AI level plays the opponent's seat inside simulations (`Game.run_ai`) instead of
  Scry's policy. The opponent is then part of the world, with no tree nodes of its own.
- **`temperature`**: sample the move by visit counts instead of taking the most visited.
- Every step of a search game keeps the encoded decision and, when searched, the visit counts.

Where the time goes (one process, positions from Izzet Spellementals games, `cProfile` on): 48 ms a simulation
with Scry as the opponent, 50 ms with Easy, 68 ms with Hard. The engine is most of it (listing the legal actions
~1.4 ms a call, applying one ~0.9 ms, sampling a world ~1.1 ms; the network ~1 ms a call). With 14 games at once
a simulation takes two to three times as long.

**Pilot: iteration 979 against Easy**, 50 games per deck on the same deals for the three arms
(`scripts/compare_search.py`, games in `results/search_2026-11-18/pilot_easy.jsonl.gz`). Both search arms think
for 10 s + 4 s per turn number, at most 40 s a turn and 15 s a decision, about a quarter of the 10-28 budget,
with no gate.

| Deck | Network | + search, Scry as the opponent | + search, Easy as the opponent |
|---|---|---|---|
| Mono-Green Landfall | 54.0% | 56.0% (+2.0) | 58.0% (+4.0) |
| Izzet Spellementals | 64.0% | 66.0% (+2.0) | 72.0% (+8.0) |
| Azorius Control | 91.8% | 93.9% (+2.1) | 98.0% (+6.2) |
| Pooled difference (95% CI, 148 pairs) | | +2.0 (-4.1 to +8.1) | +6.1 (+0.4 to +11.8) |
| Minutes a game | 0.2 | 3.5 / 3.6 / 9.6 | 4.2 / 5.0 / 11.5 |
| Simulations and seconds per searched decision | | 48-57, 2.9-3.5 s | 27-34, 3.6-4.7 s |
| Searched decisions where the move changed | | 4-10% | 3-10% |

- **Knowing the opponent is worth more than simulations.** With the built-in AI playing the opponent, search
  gained 6 points from about 30 simulations a decision (a median of 4 per option). With Scry's own policy as the
  opponent it gained 2 from about 50, inside the noise.
- **Search only changes moves the network is unsure of.** By the probability the network gave its first choice:
  under 0.4, search changed 20% of the moves; 0.4-0.5, 11%; 0.5-0.6, 5%; 0.6-0.7, 1%; above 0.7, under 1%.
  A gate of 0.6 would have searched 36-38% of the decisions, used 38-48% of the time, and kept 94-95% of the
  changed moves.
- By kind of decision (Easy as the opponent): library searches changed 50% of the time and trigger orders 28%
  (often between equivalent options), mulligans 12%, discards to hand size 12%, blocks built one creature at a
  time 11%, priority (what to cast or activate) 3.4% of 10,317.

**Against Hard, with the gate**, same checkpoint, deals and thinking time, gate 0.6
(`results/search_2026-11-18/gated_hard.jsonl.gz`). The job was stopped at 435 of 450 games when the PC ran low on
memory, so Azorius Control has 44 and 38 search games instead of 50.

| Deck | Network | + search, Scry as the opponent | + search, Hard as the opponent |
|---|---|---|---|
| Mono-Green Landfall | 58.0% | 58.0% (0.0) | 54.0% (-4.0) |
| Izzet Spellementals | 60.0% | 64.0% (+4.0) | 61.2% (+2.0) |
| Azorius Control | 90.0% | 95.5% (+6.8 on its 44 pairs) | 92.1% (0.0 on its 38 pairs) |
| Pooled difference (95% CI) | | +3.5 (-3.6 to +10.5, 144 pairs) | -0.7 (-6.6 to +5.2, 137 pairs) |
| Minutes a game | 2.0 / 0.3 / 2.2 | 4.8 / 2.0 / 7.5 | 7.1 / 3.2 / 9.8 |
| Decisions searched | | 22-45% | 22-44% |
| Simulations and seconds per searched decision | | 77-100, 5.4-6.4 s | 14-30, 7.9-10.6 s |
| Searched decisions where the move changed | | 8-22% | 5-21% |

- **The gate works as predicted**: a quarter to a half of the decisions are searched, each gets about twice the
  simulations in the same turn budget, and search changes 8-22% of the searched moves instead of 4-10%.
- **Hard can't be the opponent inside simulations.** With 14 games at once a simulation took 0.3-0.7 s (14
  simulations in 9.8 s on Mono-Green), so most searches had about two simulations per option, and three workers
  passed the 3 GB memory limit and were killed. No gain.
- **At a quarter of the 10-28 thinking time, search's gain is small.** With Scry as the opponent, the two
  comparisons pool to +2.7 points (95% CI -1.9 to +7.4, 292 pairs). Easy as the opponent, against Easy, is the
  only arm outside its noise (+6.1, CI +0.4 to +11.8), one of four arms tried. The 10-28 result was ~+9 points
  on 1,400 pairs, at about four times the time and with iteration 522, which had more to gain (Azorius Control is
  at 90% now).

**Learning from search games** (`mtgrl/ppo.py`, `scripts/train_rl.py --search-games N`, expert iteration). Each
iteration can play N more games with search on. Their moves weren't sampled from the policy, so they get no
PPO term; each searched decision trains the policy towards the visit counts (cross-entropy, weight
`--search-coef`), and every decision trains the value. They are left out of the win rates and the curriculum,
and have their own timeout (`--search-timeout`). One iteration on a copy of the run (28 ordinary games and 14
search games against Easy, Easy as the opponent, gate 0.6): the search games took 2.3 minutes each, 208 of
their 771 decisions were searched with 68 simulations on average, and search changed 52 of them.
`scripts/nightly_rl.ps1 -Extra scripts/multi5_search.args` runs it as a branch (`runs/multi5/rl_search`, seeded
from the main run's `state.json`, `latest.pt`, `optimizer.pt`, `metrics.jsonl` and `evals.jsonl`), 28 search
games an iteration. **No training with search games has been run yet.**

**Found and not changed:**
- Hard inside simulations: very slow with all workers busy, and memory grows past 3 GB a worker (above).
- The PC's commit charge was 38.4 of 41.2 GB during the comparisons and 31.9 GB with none of this project's
  processes running (Chrome and the Claude app are the largest). Long jobs need some programs closed.
- Engine panics inside sampled worlds (`stack.rs:109`) are caught and the simulation is dropped, but each one
  prints to the log.
- Library searches and trigger orders are "changed" by search half and a quarter of the time, mostly between
  options that are the same card or don't matter, so they would add noise to the targets of search games.
- Boros Dragons at 979 (above).

**Next.**
1. Continue the main run from 979 (Red Deck Wins and Boros Dragons in focus): it is what has a measured gain,
   +6.2 points over the last 104 iterations.
2. If search is to teach the network, it first needs a clearer edge at a cost a training night can pay. The
   candidates: Easy as the opponent with the gate, measured on more games (one arm so far); skip the kinds of
   decision whose changes are noise; reuse the tree within a turn; a cheaper engine step (`legal_actions` and
   `apply` are most of a simulation).
3. Then the branch: `-Extra scripts/multi5_search.args` for a night, against a night of the main run from the
   same iteration, compared on the ten-deck paired games.
4. More decks. The bigger-network test says the limit is data, and the decks in the pool are the data.

## 2026-12-04: playing against Scry in the browser

No training since 11-18; the run is still at iteration 979. This is for a demo: a person plays Scry in phase-rs's
browser interface and sees what it is thinking.

**How.** The browser's engine (WebAssembly) owns the game, and Scry is a PyTorch model, so the client asks a
local server for the AI seat's moves.
- `Game.from_state_json` (bindings): a game restored from the state the client exports for undo and resume,
  through the engine's own restore path (decode, reapply the printed cards, finalize). A restored game lists
  the same legal actions and encodes the same for both seats (tested).
- `mtgrl/live.py`, `LiveAgent.decide`: restores the state, decides as `_play_vs_engine` does (dead-end casts
  hidden, cancelled casts not retried, attacks and blocks built one creature at a time), applies the move to a
  copy to check it, and returns it with what it weighed. Greedy, like the evals; with a thinking time it
  searches (gate 0.6, Scry's own policy as the opponent).
- `scripts/play_server.py`: serves that on port 8765 and logs each decision to `runs/play/`.
- `ui/serve.mjs`: the client's own dev server plus a plugin that rewrites three lines of its AI controller as
  they are served, so the AI seat's proposal comes from `ui/scry-bridge.js` and is submitted as an ordinary
  action for that seat. The submodule is not edited. The bridge draws the panel.
- `scripts/play_scry.sh` starts both.

**Checked.**
- A whole Izzet Spellementals game and a Green Stompy game through exported states in Python (123 and 196
  decisions; restoring a 0.4-0.6 MB state takes 40-70 ms, a decision 40-90 ms in all).
- In the browser, an Azorius Control mirror to turn 8: mulligan, land plays, a card-name choice, an activated
  ability and a cast all went through the browser's engine, none refused; a page reload resumed the game.
  With 3 s of thinking one decision was searched (51 simulations, same move as the network).
- 44 tests.

**Seen.**
- A decision both players owe (mulligans) is answered once the person has answered theirs.
- Scry cast Day of Judgment onto an empty board at a predicted 85% to win. Against a person who never plays a
  card its estimates run high.
- At 1 s of search in Python, search changed a land drop to a pass (9 visits against 7): too few simulations
  to trust. Instant is the default.
- Not tried in the browser: blocks and multi-creature attacks (built declarations go through in Python),
  a best-of-three's sideboarding, decks with cards outside the card-vector table.

## 2026-12-09: before and after RL on ten decks, and a "before training" line in the demo

No training since 11-18; the run is still at iteration 979. This is the final submission's evidence and demo.

**Iteration 0 against iteration 979, the same deals.** The imitation model from before any RL (`iter_0000.pt`,
attacks and blocks from the engine's list, as it played then) on the ten decks and 200 deals per deck that
iteration 979 played on 11-18 (against Easy, greedy, seed 50,000,000 + i, seat i % 2). 12 workers, about 20
minutes. Its games are in `results/final_2026-12-09/0_engine.jsonl`; iteration 979's are the `built` rows of
`results/search_2026-11-18/875_engine_vs_979_built.jsonl`. `scripts/compare_paired.py` pairs the two files
(`results/final_2026-12-09/0_vs_979.json`); run on the 875 and 979 rows it gives the 11-18 differences again.

| Deck | Iteration 0 | Iteration 979 | Difference (95% CI) | Games turned into wins / losses |
|---|---|---|---|---|
| Starter: Red Deck Wins | 13.0% | 69.0% | +56.0 (+48.8 to +63.2) | 114 / 2 |
| Azorius Control (held out) | 43.2% | 88.0% | +44.8 (+36.4 to +53.2) | 96 / 10 |
| Pauper: Elves | 34.0% | 77.5% | +43.5 (+35.8 to +51.2) | 93 / 6 |
| Starter: Green Stompy | 11.5% | 52.0% | +40.5 (+33.1 to +47.9) | 85 / 4 |
| Pauper: White Aggro | 50.5% | 83.0% | +32.5 (+24.5 to +40.5) | 76 / 11 |
| Izzet Spellementals | 38.5% | 66.0% | +27.5 (+19.8 to +35.2) | 66 / 11 |
| Starter: Azorius Flyers | 25.0% | 51.0% | +26.0 (+19.0 to +33.0) | 58 / 6 |
| Starter: White Weenie | 38.5% | 56.5% | +18.0 (+10.3 to +25.7) | 52 / 16 |
| Mono-Green Landfall (held out) | 32.5% | 47.0% | +14.5 (+6.6 to +22.4) | 49 / 20 |
| Boros Dragons | 50.8% | 62.3% | +11.5 (+2.1 to +20.9) | 54 / 32 |
| All ten, pooled (1,983 pairs) | 33.6% | 65.2% | +31.5 (+29.0 to +34.1) | 743 / 118 |

- Every deck is up outside its noise. Iteration 0 only imitated the built-in AI on five Standard decks, so most
  of these decks were new to it; that is part of what the gain measures.
- Seventeen pairs are missing because one of the two games failed in the engine.
- The run's totals, from `metrics.jsonl`: 224,065 training games, 16.08 million decisions, 909 CPU-hours of
  games and 119 hours of wall time over the 979 iterations.

**The demo's "before training" line** (`mtgrl/live.py`, `scripts/play_server.py --before`, `ui/scry-bridge.js`).
At each decision the server also asks an earlier checkpoint (the imitation model by default) and the panel
shows the move it would have made, how sure it was, its own chance to win, a grey line for that estimate in
the chart, and how many of the game's moves training changed. Options that read the same (copies of a card)
are added together, as in the options list.

**Checked.**
- Twelve whole games through exported states in Python with the comparison on (Green Stompy, Izzet
  Spellementals, Azorius Control and Red Deck Wins, three each, 119-339 decisions a game). Training changed
  between 30% and 75% of the moves with more than one option.
- Six decisions posted through the client's proxy (`localhost:5173/scry/act`) to the running server.
- 44 tests.
- In the browser: an Izzet Spellementals mirror played to turn 7 against Scry. 31 decisions, none handed to
  the built-in AI, an attack built and accepted, the "before training" line and the count on the page. About
  0.1 s a decision with the comparison on (median 106 ms, 90% under 165 ms).

**Fixed: card pictures in the demo.** `ui/serve.mjs` proxied every path that starts with `/scry` to the move
server, which took the client's own `/scryfall-data.json` with it, so cards were drawn as text boxes (on 12-04
too). The proxy is now `^/scry/`.

**Seen.**
- In the three Green Stompy games, 8 of 565 states couldn't be restored (`current-turn ZoneChanged record has
  no ledger occurrence`, and `unknown variant Increase`): the engine's restore refuses some of its own
  states. The other nine games had none. In the browser a decision like that goes to the built-in AI and the
  panel says so.

**Slides** for the final video: claude.ai/artifact/VnCczeVGrg2VoGXbWs8HKN (the script in the notes). First 18
slides; cut the same evening to 15 for a talk of about 12 minutes (the combat-fix, evaluation-method and
unseen-deck slides came out, and their main points moved into the demo, the baselines slide and the ten-deck
slide). The first script's time stamps assumed about 230 words a minute; the 15-slide one is 1,353 spoken
words at 155 a minute plus a 3:15 demo. A PDF of the slides and the script are in `presentation/`.

**Five recorded games against Hard** for the replay viewer (`scripts/watch_game.py --seed 7` to `11`, Izzet
Spellementals mirror, Scry in seat 0, best move): Scry won seeds 9 and 11 (turns 18 and 17) and lost 7, 8 and
10 (turns 18, 13, 13). Each replay reproduced its game.

**The repository is public** from this date, so the README's weights link works for anyone. What a fresh clone
has: the code, the engine pin, the card vectors, the result files, and `checkpoints/multi5/` (iteration 979
with its optimizer and curriculum state, plus iterations 0 and 522), which `scripts/run_snapshot.py restore`
unpacks for the demo and for resuming training. What stays only on the training machine (`runs/`, gitignored):
the checkpoints between those iterations (4.6 GB), the imitation games and models (1.9 GB) and the logs. The
imitation data can be generated again with `scripts/gen_imitation.py` and `scripts/train_imitation.py`; the
in-between checkpoints cannot, but every number quoted from them is in `results/`.
