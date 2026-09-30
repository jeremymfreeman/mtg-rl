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
scripts/          build + run helpers for the engine
```

Planned: `mtgrl/` (Python env + agents), `bindings/` (PyO3 crate exposing the engine), `experiments/`.

## Setup (Windows)

Prerequisites: Git for Windows (Git Bash), [rustup](https://rustup.rs), Visual Studio 2022 Build Tools with the
"Desktop development with C++" workload, `jq`, Python 3.11.

```bash
git clone --recurse-submodules https://github.com/jeremymfreeman/mtg-rl.git
cd mtg-rl
scripts/build_engine.sh          # downloads MTGJSON, generates card data, builds the ai-duel simulator
```

rustup installs the nightly toolchain pinned in `engine/phase/rust-toolchain.toml` automatically.

## Running games from the command line

```bash
scripts/run_duel.sh --list-matchups                 # registered deck matchups
scripts/run_duel.sh --verbose --seed 42             # one AI-vs-AI game with the full action log
scripts/run_duel.sh --batch 20 --seed 42            # 20 games, summary only
scripts/run_duel.sh --batch 20 --difficulty Hard    # VeryEasy | Easy | Medium | Hard | VeryHard
```

## Engine pin

`engine/phase` is pinned to phase-rs `61e85507` (release v0.98.0, 2026-09-30). To move the pin:
`cd engine/phase && git fetch && git checkout <commit>`, then commit the submodule change.
