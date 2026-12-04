# MTG RL: A Reinforcement Learning and Search Agent for Magic: The Gathering

Jeremy Freeman, Deep Learning course project (Fall 2026).

The goal is an agent that estimates its win probability after each legal move in Standard MTG, using only
information a real player has (no peeking at the opponent's hand or library). It plays on top of the
[phase-rs](https://github.com/phase-rs/phase) rules engine and is evaluated on win rate against phase-rs's
built-in AI and on how well calibrated its win percentages are.

**Where it stands:**
- **Built:** a Python bridge to the engine; a Monte Carlo search baseline; and **Scry**, a policy/value transformer
  trained by imitating the built-in AI and then by PPO against it.
- **Built since:** search on top of the network (information-set MCTS), and training games played with search
  whose choices the network learns from.
- **In progress:** generalization to decks and cards Scry never trained on; whether learning from search makes
  the network itself better.

Current status is in [PROGRESS.md](PROGRESS.md). Every change, run and result, with dates, is in
[HISTORY.md](HISTORY.md).

## Layout

```
engine/phase/     phase-rs rules engine (git submodule, pinned commit)
bindings/         PyO3 crate exposing the engine to Python as `mtgrl_engine` (incl. the compact state encoder)
mtgrl/            Python package
  engine.py         card database, decks, support checks
  features.py       decision -> model inputs (state from `Game.encode`, legal actions from engine JSON)
  cards.py          card-vector table lookup
  model.py          Scry (policy/value network), batching
  play.py           game loops: network vs built-in AI, AI-vs-AI teacher games, Monte Carlo baseline
  search.py         search on top of the network (information-set MCTS over sampled worlds)
  live.py           Scry deciding for a seat of a game the browser client is running
  ppo.py            PPO update (GAE, value targets), and learning search's choices from games played with search
  workers.py        process pool, per-game timeouts, subset card databases
  metrics.py        Wilson intervals, Brier / ECE calibration
  env.py, agents.py Gymnasium env and simple agents
scripts/          engine build, data generation, training, evaluation, plots
ui/               Scry in the browser client: the thinking panel and the server that injects it
data/             card_vectors.npz (committed)
results/          plots and the result numbers quoted in the docs (committed)
runs/             checkpoints, logs, imitation data (gitignored)
checkpoints/      the multi-deck run's latest state, gzipped, to continue it on another machine (committed)
tests/            pytest: bindings, env, encoder, model, PPO, card vectors
```

## Setup (Windows)

Prerequisites: Git for Windows (Git Bash), [rustup](https://rustup.rs), Visual Studio 2022 Build Tools with the
"Desktop development with C++" workload, `jq`, Python 3.11.

```bash
git clone --recurse-submodules https://github.com/jeremymfreeman/mtg-rl.git
cd mtg-rl
scripts/build_engine.sh          # downloads MTGJSON, generates card data, builds the ai-duel simulator
```

rustup installs the nightly toolchain pinned in `engine/phase/rust-toolchain.toml` automatically.

Cargo output is ~10 GB, so keep the repo on a drive with room and out of synced folders (OneDrive, Dropbox).
If it has to live in one, point the build output elsewhere with a gitignored `scripts/local.env`:

```bash
MTGRL_TARGET_DIR="/c/Users/<you>/mtg-rl-target"
```

### Python bindings

```bash
python -m venv .venv && source .venv/Scripts/activate
pip install -r requirements.txt
cd bindings && maturin develop --profile server-release && cd ..
pytest tests
```

The bindings are built `abi3-py311`, so one build works on any CPython 3.11+. For training, install PyTorch with
CUDA: `pip install torch --index-url https://download.pytorch.org/whl/cu128`.

Game workers only run the network on the CPU. Give them a CPU-only PyTorch so each one doesn't load the CUDA
libraries (~1.5 GB of memory per worker drops to ~0.4 GB); `mtgrl/workers.py` uses `.venv-cpu` when it exists:

```bash
python -m venv .venv-cpu
.venv-cpu/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv-cpu/Scripts/python -m pip install numpy pebble     # same numpy version as .venv
cmd //c "mklink /J .venv-cpu\Lib\site-packages\mtgrl_engine .venv\Lib\site-packages\mtgrl_engine"
```

On Linux the same steps should work with `.venv/bin/` for `.venv/Scripts/`, `lib/python3.X/site-packages` for
`Lib\site-packages` and `ln -s` for `mklink /J` (untested).

### Continuing the multi-deck run on another machine

The run's latest checkpoint, optimizer and curriculum state are committed, gzipped, in `checkpoints/multi5/`
(with `iter_0000.pt`, the imitation start, and `iter_0522.pt`, the best checkpoint on the eval decks), so a clone
can pick up where the run stopped. After the setup above:

```bash
python scripts/run_snapshot.py restore     # unpacks into runs/multi5/rl_vectors/, with the run's metrics
powershell -ExecutionPolicy Bypass -File scripts/nightly_rl.ps1 -Force -MaxHours 168 -StopAt none   # Windows

mkdir -p runs/logs                         # Linux: the same run, by hand
nohup .venv/bin/python scripts/train_rl.py @scripts/multi5.args --resume --hours 168 \
    > runs/logs/rl-multi5.log 2> runs/logs/rl-multi5.err &
```

The run's arguments are in `scripts/multi5.args`, one per line. It uses as many workers as there are CPU threads
minus 2 (`--workers N` to change it): ~0.5 GB of memory each with `.venv-cpu`, ~1.5 GB without. To bring the run
back, stop it (it resumes from its last finished iteration), then `python scripts/run_snapshot.py export`, commit
`checkpoints/` and `results/`, push, and `python scripts/run_snapshot.py restore --force` on the other machine.

## Running games from the command line

```bash
scripts/run_duel.sh --list-matchups                 # registered deck matchups
scripts/run_duel.sh --verbose --seed 42             # one AI-vs-AI game with the full action log
scripts/run_duel.sh --batch 20 --seed 42            # 20 games, summary only
scripts/run_duel.sh --batch 20 --difficulty Hard    # VeryEasy | Easy | Medium | Hard | VeryHard
```

## Browser interface

phase-rs ships a full web UI (card art, battlefield, play against its AI). One-time setup, then launch:

```bash
npm i -g pnpm@9.15.9
scripts/setup_ui.sh     # card art data, client deps, WASM build (~20 min first time)
scripts/run_ui.sh       # serves http://localhost:5173 and opens it
```

To watch Scry play, record a game and load it in the replay viewer (http://localhost:5173/replay):

```bash
python scripts/watch_game.py                                       # latest checkpoint, Izzet mirror vs Hard
python scripts/watch_game.py --deck "Mono-Green Landfall" --seed 2
```

It writes `runs/replays/<name>.json` (the replay) and `<name>.html` (each of Scry's decisions with its P(win) and
the runner-up moves; the "replay step" column is where to scrub to). The script checks that phase-rs's replay
player rebuilds the same game before saving.

### Playing against Scry

```bash
scripts/play_scry.sh                                            # latest multi-deck checkpoint
scripts/play_scry.sh --checkpoint runs/multi5/rl_vectors/iter_0520.pt
```

This opens the same interface at http://localhost:5173 with Scry in the AI seat. Start a match under Play vs AI
(pick Standard and both decks; the difficulty doesn't matter). A panel over the game log shows, for each of
Scry's decisions, its chance to win, the options it weighed with their probabilities, and the earlier
decisions of the game. Its controls:
- **Opponent:** Scry or the built-in AI.
- **Think:** Instant (the network alone, ~50 ms a decision) or 3 s / 8 s of search on decisions the network is
  less than 60% sure of; the panel then also shows how many simulated games went through each option.
- **Options shown / hidden:** hidden shows only the move Scry made, since its options name cards in its hand.

How it works: the browser's engine (WebAssembly) owns the game. At each decision of the AI seat the client
posts the state it keeps for undo to `scripts/play_server.py`, which restores it (`Game.from_state_json`),
decides as in training (`mtgrl/live.py`), checks the move on a copy and returns it; the client submits it as
that seat's action. `ui/serve.mjs` is the client's own dev server plus a plugin that rewrites three lines of
its AI controller as they are served, so the `engine/phase` submodule isn't edited. If the server is off or
the engine refuses Scry's move three times, the built-in AI takes that decision and the panel says so.
Decisions are also printed and appended to `runs/play/<start time>.jsonl`.

## Playing from Python

```python
from mtgrl.engine import new_game, meta_decks
from mtgrl.agents import RandomAgent, EngineAgent, play_game

game = new_game("red-vs-green", seed=1)            # or new_game(deck_a_names, deck_b_names, seed=1)
game.acting_player(), game.waiting_for(), game.legal_actions()   # actions are engine GameAction JSON
game.apply(0); game.copy(); game.observation_json(0)              # observation hides opponent's hand/library
play_game(game, {0: RandomAgent(0), 1: EngineAgent("Medium")})
```

`mtgrl.env.MtgEnv(opponent="random" | "VeryEasy" ... "VeryHard")` is a Gymnasium env with an action mask.

```bash
python scripts/play_games.py --games 20 --p0 random --p1 VeryEasy
python scripts/play_games.py --games 10 --p0 VeryEasy --p1 Medium --deck0 "Mono-Green Landfall" --deck1 "Dimir Midrange"
```

## How Scry works

**What it sees.** `Game.encode(player)` (Rust) gives 17 global numbers (life totals, hand and library sizes, ...),
the phase, and one 25-number row per visible object (tapped, power, toughness, counters, zone, controller, ...).
Visible means the public zones plus the player's own hand: never either library or the opponent's hand, whose
sizes are only counts. `mtgrl/features.py` adds a 26th number per object: how many blockers Scry has already
picked for that attacker while it is building a block (below).

**Attacks and blocks.** The engine's list of legal actions is the built-in AI's candidate list, and for combat
it is short: no creatures, each single creature, or all attackers; for blocks, one blocker on one attacker. The
built-in AI itself isn't limited to that list (its own combat code declares any combination). So Scry builds
its declaration one creature at a time (`build_declaration` in `mtgrl/play.py`): after it picks a single
creature it is asked again, "stop" or one more creature, with the creatures picked so far marked in what it
sees, until it stops. The result goes to the engine as one declaration (`Game.apply_json`), which checks that
it is legal. Each step is an ordinary decision for PPO, which is how Scry learns when to add a creature.
`--engine-combat` (`train_rl.py`) and `build_combat=False` (`play_vs_engine`) give the old behavior.
`scripts/train_combat.py` can instead teach a checkpoint the built-in AI's attacks and blocks by imitation; that
made Scry worse (HISTORY, 2026-11-17) and the run doesn't use it.
`scripts/compare_combat.py` plays the same deals with and without the builder, or with one checkpoint for each.

**Search** (`mtgrl/search.py`). Information-set MCTS with PUCT on top of the network: each simulation samples
a world the agent can't tell from the real one (`Game.search_world`: the opponent's hand and library resampled
from their decklist, the agent's own library reshuffled), the policy gives the priors and the value scores the
leaves; the move with the most visits is played. Settings are `SearchConfig` fields:
- the thinking time (`turn_base` + `turn_step` per turn number, at most `turn_max` a turn and `decision_max` a
  decision) and the simulations per option (`sims_per_action`, `min_sims`);
- `gate`: a decision where the network already gives one move at least this probability is played unsearched
  (search almost never changes those);
- `opponent`: a built-in AI level that plays the opponent inside simulations, instead of Scry's own policy;
- `temperature`: sample the move by visit counts instead of taking the most visited.

Attacks and blocks are built as above, each step searched as a choice between whole declarations.
`scripts/compare_search.py` plays the same deals with the network alone and with any number of search settings,
and keeps every searched decision's statistics; `scripts/evaluate.py --agent search` evaluates one setting.

**Network** (`mtgrl/model.py`, 3-layer pre-norm transformer, d=128, 4 heads):
- **Tokens:** one global token (global numbers + phase + what the engine is waiting for), plus one token per
  visible object (its card's embedding + its projected features).
- **Card embedding:** in the current `vectors` mode, each card is described by `data/card_vectors.npz`:
  - a Qwen3-Embedding-8B embedding of its rules text, PCA to 256 dims;
  - a multi-hot over 1,337 rule tokens parsed by the engine;
  - colors, legendary, token;
  - plus a learned per-card ID embedding that starts at zero and is dropped 50% of the time in training.

  A card never seen in training is still described by what it does. The older `hash` mode learns one embedding
  per hashed card name.
- **Policy:** each legal action is turned into hashed tokens (action type, choices), pointers to the visible
  objects it mentions (their transformer outputs are pooled), cards it offers that aren't visible (e.g. a
  library search), and a few numbers. An MLP scores [global token; action], and a softmax runs over the legal
  actions, so any number of actions works.
- **Value:** an MLP on the global token gives P(win) for the player deciding.
- **Size:** 1.70M parameters in `vectors` mode (0.78M of them per-card IDs); 1.24M in `hash` mode.

**Training pipeline:**
1. **Imitation warm start.** The built-in AI (Easy) plays itself (`gen_imitation.py`; with several decks, each game
   is a random pair of them). Scry learns its move
   (cross-entropy) and who went on to win (value). Validation holds out whole games, and the best epoch is kept,
   because the value head starts memorizing after one epoch.
2. **PPO against the built-in AI** (`train_rl.py`):
   - Each iteration plays 224 games with sampled moves on 14 worker processes, then updates (3 epochs,
     minibatch 512, clip 0.2, lr 1e-4, entropy 0.01).
   - Advantages use GAE (λ 0.95) over the agent's own decisions.
   - The value head is trained on the TD(λ) return (`--value-target lambda`) or on the final result
     (`outcome`, the default).
   - After 3 straight iterations at ≥60%, the opponent moves up a difficulty.
3. **Multi-deck training:**
   - `--decks` sets the training pool. Decks come from all of phase-rs's feeds: Standard decks by name, others
     with their format, e.g. `"Pioneer: Izzet Phoenix"`.
   - With `--pairing mirror`, each game is one training deck against itself.
   - `--eval-decks` adds held-out decks to the periodic evals.
   - `--curriculum` trains two decks at a time (Design decisions, below); the multi-deck run's arguments are in
     `scripts/multi5.args`. `--review-opponents Hard Easy` plays every other review game against Easy, which
     takes about a sixth of the time of a game against Hard; only the games against Hard count in the review
     win rate.
4. **Learning from search** (`--search-games N`, expert iteration as in AlphaZero). Each iteration also plays N
   games with search on (`--search SETTING=VALUE ...`, against `--search-opponent`). Their moves weren't sampled
   from the policy, so they get no PPO term: at each searched decision the policy is trained towards search's
   visit counts (cross-entropy, weight `--search-coef`), and every decision trains the value. These games don't
   count in the win rates or the curriculum; their numbers are under `"search"` in `metrics.jsonl`.
   `scripts/multi5_search.args` holds the settings of the branch that tries this (`runs/multi5/rl_search`).

```bash
DECKS=("Izzet Spellementals" "Dimir Midrange" "Boros Dragons" "Dimir Excruciator" "Mardu Discard")
python scripts/build_card_vectors.py      # data/card_vectors.npz (already committed; needs the 16 GB model)
python scripts/extend_card_vectors.py     # add rows for cards in every supported deck of every feed
python scripts/gen_imitation.py --games 3000 --difficulty Easy --decks "${DECKS[@]}" --out runs/imitation/multi5_easy.pkl
python scripts/train_imitation.py --data runs/imitation/multi5_easy.pkl --out runs/multi5/imitation_vectors.pt
#   other network sizes: --d-model 256 --layers 4 --heads 8 --ff 1024 (HISTORY, 2026-11-18: no better)
python scripts/train_rl.py --init runs/multi5/imitation_vectors.pt --out runs/multi5/rl_vectors --hours 12 \
    --value-target lambda --pairing mirror --decks "${DECKS[@]}" \
    --eval-decks "Mono-Green Landfall" "Azorius Control" "Izzet Spellementals" --eval-opponents Easy \
    --eval-games 150 --eval-every 10
# continue a run: the same command with --resume instead of --init
python scripts/evaluate.py --agent net --checkpoint runs/multi5/rl_vectors/latest.pt --opponents Easy \
    --decks "Mono-Green Landfall" "Azorius Control" --games 160 --out results/heldout_rl.json
python scripts/calibrate.py --raw results/snapshot_eval.npz --out results/calibration_fit.json
python scripts/plot_results.py --run runs/multi5/rl_vectors --calibration none --prefix multi5_ \
    --held-out "Mono-Green Landfall" "Azorius Control"
```

**Overnight runs.** `scripts/schedule_nightly.ps1` registers a Windows Task Scheduler task that runs
`scripts/nightly_rl.ps1` every day at 22:00. That script resumes the multi-deck run until 06:45 and then refreshes
`results/multi5_*`. It skips if a run is already going, and `-DryRun` shows what it would do.
`-Extra scripts/multi5_search.args` runs a branch of the run with the settings in that file added.
`train_rl.py` saves its state after every iteration, before the evals, so a shutdown loses at most the
iteration in progress.

The single-deck Mono-Green pipeline is the same commands with the defaults (no `--decks`): `gen_imitation.py`,
`train_imitation.py --card-features hash`, `train_rl.py --init runs/imitation/model.pt` (writes `runs/rl/`).
Stop a background run with `taskkill /T /F /PID <pid>`; `/T` matters because the venv's `python.exe` is a
launcher with 14 workers under it.

## How we measure improvement

- **Fixed evaluation games.** Every agent plays the same seeds (evals start at seed 50,000,000 or 70,000,000;
  training starts at 0), alternating seats, with greedy moves. Each result is a win rate with a 95% Wilson
  interval: 100 games is about ±10 points, 160 games ±8. A difference inside the intervals is treated as noise.
- **Baselines:**
  - random legal moves;
  - flat Monte Carlo search over determinized worlds (no learning);
  - the imitation model (RL iteration 0);
  - the built-in AI's difficulties played against each other, which shows which opponent is a meaningful target.
- **Held-out decks.** The multi-deck runs are evaluated in the mirror of decks they never trained on:
  - Mono-Green Landfall shares 1 card with the training decks;
  - Azorius Control shares 4.

  These measure whether training on some cards transfers to others.
- **Watched during RL:** the training win rate per iteration (sampled moves, noisier than evals) and the value
  head's Brier score on fresh games. The value head's Brier is an early warning: at about the base rate (0.25),
  PPO has no useful baseline.
- **Calibration.** Brier score, expected calibration error and reliability bins of the predicted P(win) on eval
  games (`scripts/calibrate.py`). Platt scaling is fit on half the games and scored on the other half.
- **Tests.** `pytest tests` (44) covers the bindings, replays, hidden-information guarantees, encoder, model, PPO pieces,
  card vectors, the combat builder, search, learning from search games, that the subset card database plays
  identically to the full one, and that a game restored from an exported state offers the same decision.

## Design decisions

| Decision | Why |
|---|---|
| phase-rs as the engine, with our own PyO3 bindings | Open, actively maintained, 97.6% Standard coverage, built-in AI tiers to benchmark against. It has no Python API (only WASM/WebSocket), so the bindings were written from scratch. |
| Engine calls on a 64 MB-stack worker thread | The engine assumes a 16 MB stack; on Windows the main thread has 1 MB and overflowed. |
| Compact state encoder in Rust (`Game.encode`) | The full JSON observation is ~125 KB per step (~1.3 s per game). Numbers straight from Rust are far cheaper. |
| Hidden information enforced in the bindings | `encode` never includes libraries or the opponent's hand. `offered_names` only names cards a legal action offers. Search uses `determinize` (opponent's unknown cards resampled), not `copy`. |
| A set of card tokens + scoring each legal action | Boards and action lists vary in size; scoring actions by pointing at card encodings handles any number of them. |
| Card vectors (text embedding + parsed rules) rather than card IDs | IDs only mean something for cards seen in training. Vectors let a new card borrow from similar ones, which doubled the held-out Mono-Green win rate (14% -> 31%). The ID embedding starts at zero and is dropped half the time, so the model can't lean on it. |
| Imitation before RL | Random play wins ~7%, too rarely for PPO to start from. Copying the Easy AI starts at ~59% in the Mono-Green mirror. |
| Reward is only the game result (+1 / −1) | The value head stays a P(win), which is what the project reports. Aborted games (loops, turn cap) count as losses so stalling can't pay. Games the engine breaks are dropped, since they're not the agent's fault. |
| Scry builds attacks and blocks one creature at a time | The engine's action list only offers no creatures / one creature / all attackers, and a single blocker, while the built-in AI declares any combination. Until 2026-11-17 Scry could never block two attackers or attack with two of three creatures. Listing every combination doesn't scale (2^n attacks); a sequence of "one more creature, or stop" decisions does, and each step reuses the single-creature actions the network already scores. |
| Built-in AI ladder as the opponent, promotion at ≥60% | A fixed, reproducible opponent that gets harder as the agent improves. Self-play is a later option. |
| Deck curriculum: 2 focus decks at a time until each averages 70% vs Hard over 3 iterations; 25% of games review the rest | Training on 31 decks at once spread the games thin (~7 per deck per iteration). Focus decks get ~84 games each and climb their own Easy → Medium → Hard ladder, so a deck that never wins against Hard still gets wins to learn from; review games keep earlier decks from being forgotten; a deck not done after 40 iterations goes to the back of the queue. |
| Mirror pairing for multi-deck RL | With random pairings the result mostly reflects which deck is favored, which Scry can't see; that run didn't learn. In mirrors only play decides the game. |
| TD(λ) value target | Trained on the final result, the value head memorizes each batch's games. It fell to base-rate accuracy on new games (Brier ~0.24) and GAE stopped crediting early decisions. The λ return varies within a game: Brier fell to ~0.18 within a few iterations. |
| 14 worker processes, each with a subset card database | Simulation is CPU-bound. The full card database is ~1 GB per process and ran Windows out of commit space; the subset is ~50 MB and plays identically (tested). |
| Per-game timeouts and width-bounded batches | ~0.4% of games panic or hang inside the engine; the pool kills and replaces those workers. Some decisions have 300+ actions; splitting batches by width cut a training step from 1,070 ms to 78 ms. |

## Results so far

Full tables are in [HISTORY.md](HISTORY.md).
- **Mono-Green mirror, single deck.** Imitation followed by 15 PPO iterations (~3,400 games) took Scry from 59%
  to 72% vs Easy and from 49% to 67% vs Hard.
  - The value head ranks positions well but is overconfident. Platt scaling cuts the Brier score from 0.209 to
    0.151 (base rate 0.189).
- **Decks never trained on.** Imitation on 5 decks with card vectors wins 31% on Mono-Green, vs 14% with card
  names only and 5% for random play.
  - Multi-deck PPO lifted the training win rate from 39% to 54%, then plateaued. That led to the TD(λ) value
    fix; a 12-hour run with it is in progress.

## Commits

[Conventional Commits](https://www.conventionalcommits.org), e.g. `feat(env): ...`, `fix(bindings): ...`,
`docs: ...`. Enable the checking hook once per clone: `git config core.hooksPath .githooks`.

## Engine pin

`engine/phase` is pinned to phase-rs `61e85507` (release v0.98.0, 2026-09-30). To move the pin:
`cd engine/phase && git fetch && git checkout <commit>`, then commit the submodule change.
