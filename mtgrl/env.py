"""Gymnasium environment: the agent plays seat 0, an opponent policy plays seat 1.

Actions are indices into the engine's legal-action list for the current decision, padded to MAX_ACTIONS
and masked (`obs["action_mask"]`, also in `info`). Observations use only what seat 0 can see. If the engine
rejects a listed action, the step returns the same state with that index masked out and `info["rejected"]`.

The feature vector is a deliberately small placeholder (life, zone sizes, board counts, turn); the
learned agents in later weeks will replace it with a proper card/board encoding.
"""

from __future__ import annotations

import json
import random

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from mtgrl.agents import EngineAgent, RandomAgent
from mtgrl.engine import DIFFICULTIES, new_game

MAX_ACTIONS = 256
AGENT = 0
OPPONENT = 1
N_FEATURES = 20


def _len(x) -> int:
    return len(x) if isinstance(x, (list, dict)) else int(x or 0)


def features(obs: dict, me: int = AGENT) -> np.ndarray:
    """Hand-picked scalar features from a viewer-filtered state (JSON dict), from `me`'s perspective."""
    players = {p["id"]: p for p in obs.get("players", [])}
    you, opp = players.get(me, {}), players.get(1 - me, {})
    objects = obs.get("objects", {})
    battlefield = [objects.get(str(i)) or objects.get(i) for i in obs.get("battlefield", [])]
    battlefield = [o for o in battlefield if o]

    def board(owner: int) -> list[float]:
        mine = [o for o in battlefield if o.get("controller") == owner]
        creatures = [o for o in mine if "Creature" in json.dumps(o.get("card_types", ""))]
        return [len(mine), len(creatures), sum(bool(o.get("tapped")) for o in mine),
                sum(float(o.get("power") or 0) for o in creatures)]

    f = [
        you.get("life", 0) / 20, opp.get("life", 0) / 20,
        _len(you.get("hand", [])) / 7, _len(opp.get("hand", [])) / 7,
        _len(you.get("library", [])) / 60, _len(opp.get("library", [])) / 60,
        _len(you.get("graveyard", [])) / 10, _len(opp.get("graveyard", [])) / 10,
        you.get("poison_counters", 0) / 10, opp.get("poison_counters", 0) / 10,
        *[v / 10 for v in board(me)], *[v / 10 for v in board(1 - me)],
        obs.get("turn_number", 0) / 20, float(obs.get("active_player") == me),
    ]
    return np.asarray(f, dtype=np.float32)


class MtgEnv(gym.Env):
    """Seat 0 is the learner. `opponent` is "random" or an engine AI difficulty (VeryEasy .. VeryHard)."""

    metadata = {"render_modes": []}

    def __init__(self, opponent: str = "random", matchup: str = "red-vs-green",
                 decks: tuple[list[str], list[str]] | None = None, max_decisions: int = 5000):
        if opponent != "random" and opponent not in DIFFICULTIES:
            raise ValueError(f"opponent must be 'random' or one of {DIFFICULTIES}")
        self.opponent_spec = opponent
        self.matchup = matchup
        self.decks = decks
        self.max_decisions = max_decisions
        self.action_space = spaces.Discrete(MAX_ACTIONS)
        self.observation_space = spaces.Dict({
            "features": spaces.Box(-np.inf, np.inf, (N_FEATURES,), np.float32),
            "action_mask": spaces.MultiBinary(MAX_ACTIONS),
        })
        self.game = None
        self.decisions = 0
        self.banned: set[int] = set()  # indices the engine rejected at the current decision

    # -- helpers --
    def _opponent_moves(self) -> None:
        """Let the opponent act until the agent has a decision or the game ends."""
        while not self.game.is_terminal() and self.game.acting_player() == OPPONENT:
            if isinstance(self.opponent, EngineAgent):
                self.opponent.play(self.game, OPPONENT)
            else:
                index = self.opponent.act(self.game, self.banned)
                try:
                    self.game.apply(index)
                    self.banned.clear()
                except ValueError:
                    self.banned.add(index)

    def _mask(self) -> np.ndarray:
        mask = np.zeros(MAX_ACTIONS, dtype=np.int8)
        if not self.game.is_terminal():
            mask[: min(self.game.num_legal_actions(), MAX_ACTIONS)] = 1
            mask[[i for i in self.banned if i < MAX_ACTIONS]] = 0
        return mask

    def _obs(self) -> tuple[dict, dict]:
        view = json.loads(self.game.observation_json(AGENT))
        mask = self._mask()
        info = {"action_mask": mask, "legal_actions": [] if self.game.is_terminal() else self.game.legal_actions(),
                "waiting_for": self.game.waiting_for(), "turn": self.game.turn()}
        return {"features": features(view), "action_mask": mask}, info

    # -- gym API --
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        seed = int(self.np_random.integers(2**31)) if seed is None else seed
        self.game = new_game(*self.decks, seed=seed) if self.decks else new_game(self.matchup, seed=seed)
        self.opponent = (RandomAgent(seed) if self.opponent_spec == "random" else EngineAgent(self.opponent_spec))
        self.decisions = 0
        self.banned = set()
        self._opponent_moves()
        return self._obs()

    def step(self, action: int):
        n = self.game.num_legal_actions()
        if not 0 <= action < min(n, MAX_ACTIONS) or action in self.banned:
            raise ValueError(f"action {action} not legal ({n} legal actions, banned {sorted(self.banned)})")
        self.decisions += 1
        try:
            self.game.apply(int(action))
            self.banned.clear()
        except ValueError:
            # Listed but rejected by the engine; state is unchanged. Mask it out and let the agent choose again.
            self.banned.add(int(action))
            obs, info = self._obs()
            info["rejected"] = True
            return obs, 0.0, False, self.decisions >= self.max_decisions, info
        self._opponent_moves()
        terminated = self.game.is_terminal()
        truncated = not terminated and self.decisions >= self.max_decisions
        winner = self.game.winner()
        reward = 0.0 if not terminated or winner is None else (1.0 if winner == AGENT else -1.0)
        obs, info = self._obs()
        info["winner"] = winner
        return obs, reward, terminated, truncated, info


def random_masked_action(obs: dict, rng: random.Random | None = None) -> int:
    legal = np.flatnonzero(obs["action_mask"])
    return int((rng or random).choice(legal))
