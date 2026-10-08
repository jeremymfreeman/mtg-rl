# MTG RL: A Reinforcement Learning and Search Agent for Magic: The Gathering

Jeremy Freeman, Deep Learning course project (Fall 2026).

The goal is an agent that estimates its win probability after each legal move in Standard MTG, using only
information a real player has (no peeking at the opponent's hand or library). It plays on top of the
[phase-rs](https://github.com/phase-rs/phase) rules engine. The plan: a Monte Carlo search baseline, then
hidden-information sampling (determinization / ISMCTS), then a self-play policy/value network that guides the
search. The agents are evaluated on win rate and on how well calibrated their win percentages are.

## Layout

```
engine/phase/     phase-rs rules engine (git submodule, pinned commit)
bindings/         PyO3 crate exposing the engine to Python as `mtgrl_engine`
mtgrl/            Python package: engine helpers, baseline agents, Gymnasium env
scripts/          build + run helpers (engine build, CLI duels, Python game runner)
tests/            pytest smoke tests for the bindings and env
```

Planned: `experiments/`.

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

The bindings are built `abi3-py311`, so one build works on any CPython 3.11+.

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

## Commits

[Conventional Commits](https://www.conventionalcommits.org), e.g. `feat(env): ...`, `fix(bindings): ...`,
`docs: ...`. Enable the checking hook once per clone: `git config core.hooksPath .githooks`.

## Engine pin

`engine/phase` is pinned to phase-rs `61e85507` (release v0.98.0, 2026-09-30). To move the pin:
`cd engine/phase && git fetch && git checkout <commit>`, then commit the submodule change.
