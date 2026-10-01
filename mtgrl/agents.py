"""Baseline agents. An agent picks an index into `game.legal_actions()` for the seat that must act.

The engine's flat legal-action list occasionally includes an action that `apply` then rejects (seen: an
activated ability with a sacrifice cost and nothing eligible to sacrifice, ~0.1% of random actions). A
rejected action leaves the state unchanged, so callers pass the rejected indices back as `banned` and choose
again.
"""

from __future__ import annotations

import random

from mtgrl.engine import Game


class RandomAgent:
    """Uniformly random legal action."""

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def act(self, game: Game, banned: set[int] = frozenset()) -> int:
        choices = [i for i in range(game.num_legal_actions()) if i not in banned]
        if not choices:
            raise RuntimeError("every legal action was rejected by the engine")
        return self.rng.choice(choices)


class EngineAgent:
    """phase-rs's built-in AI at a given difficulty (the benchmark opponents)."""

    def __init__(self, difficulty: str = "Medium"):
        self.difficulty = difficulty

    def act(self, game: Game, banned: set[int] = frozenset()) -> int:
        choice = game.ai_suggest(self.difficulty)
        actions = game.legal_actions()
        if choice in actions:
            return actions.index(choice)
        # The AI can pick an action outside the flat list (e.g. one the list doesn't enumerate); signal that.
        raise LookupError(choice)

    def play(self, game: Game, seat: int) -> None:
        """Let the engine AI drive `seat` until someone else must act. Faster than act() + apply()."""
        game.run_ai([seat], self.difficulty)


def play_game(game: Game, agents: dict[int, object], max_decisions: int = 5000) -> int | None:
    """Play to the end. Returns the winning seat (None = draw / aborted)."""
    banned: set[int] = set()
    for _ in range(max_decisions):
        seat = game.acting_player()
        if seat is None or game.is_terminal():
            return game.winner()
        agent = agents[seat]
        if isinstance(agent, EngineAgent):
            agent.play(game, seat)
            continue
        index = agent.act(game, banned)
        try:
            game.apply(index)
            banned.clear()
        except ValueError:
            banned.add(index)
    return None
