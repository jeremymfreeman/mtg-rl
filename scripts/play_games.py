"""Play games through the Python bindings: random vs random, random vs the engine AI, etc.

    python scripts/play_games.py --games 20 --p0 random --p1 random
    python scripts/play_games.py --games 20 --p0 random --p1 VeryEasy
    python scripts/play_games.py --games 10 --p0 random --p1 Medium --deck0 "Mono-Green Landfall" --deck1 "Dimir Midrange"

Agents: "random" or an engine AI difficulty (VeryEasy, Easy, Medium, Hard, VeryHard).
Decks: a registered matchup (--matchup, default red-vs-green) or two MTGGoldfish Standard deck names.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mtgrl.agents import EngineAgent, RandomAgent, play_game  # noqa: E402
from mtgrl.engine import DIFFICULTIES, load_db, meta_decks, new_game  # noqa: E402


def make_agent(spec: str, seed: int):
    if spec == "random":
        return RandomAgent(seed)
    if spec in DIFFICULTIES:
        return EngineAgent(spec)
    raise SystemExit(f"unknown agent '{spec}' (use random or one of {', '.join(DIFFICULTIES)})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--p0", default="random")
    ap.add_argument("--p1", default="random")
    ap.add_argument("--matchup", default="red-vs-green")
    ap.add_argument("--deck0")
    ap.add_argument("--deck1")
    ap.add_argument("--max-decisions", type=int, default=5000)
    args = ap.parse_args()

    t0 = time.perf_counter()
    load_db()
    print(f"card db loaded in {time.perf_counter() - t0:.1f}s")

    decks = None
    if args.deck0 or args.deck1:
        all_decks = meta_decks()
        decks = (all_decks[args.deck0], all_decks[args.deck1])

    wins = {0: 0, 1: 0, None: 0}
    turns = 0
    t_games = time.perf_counter()
    for i in range(args.games):
        seed = args.seed + i
        game = new_game(*decks, seed=seed) if decks else new_game(args.matchup, seed=seed)
        agents = {0: make_agent(args.p0, seed * 2), 1: make_agent(args.p1, seed * 2 + 1)}
        start = time.perf_counter()
        winner = play_game(game, agents, args.max_decisions)
        wins[winner] += 1
        turns += game.turn()
        print(f"game {i:3d} seed {seed}: winner {winner}, turn {game.turn()}, {time.perf_counter() - start:.2f}s")
    elapsed = time.perf_counter() - t_games
    n = args.games
    print(f"\nP0 ({args.p0}) {wins[0]}  P1 ({args.p1}) {wins[1]}  draw/aborted {wins[None]}")
    print(f"avg {turns / n:.1f} turns, {elapsed / n:.2f}s per game, {60 * n / elapsed:.1f} games/min")


if __name__ == "__main__":
    main()
