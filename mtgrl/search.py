"""Search on top of Scry: information-set Monte Carlo tree search with the policy as prior and the value as
evaluator (PUCT, as in AlphaZero, over determinized worlds).

Each simulation samples a world the agent can't tell apart from the real one (`Game.search_world`: the
opponent's hand and library resampled from their decklist, the agent's own library order reshuffled, the
engine's random stream reseeded), then walks one shared tree from the root:
  - Tree nodes are decisions, reached by the sequence of actions taken from the root. Children are keyed by
    the action's JSON, so the same move in different worlds shares statistics (single-observer ISMCTS).
    At each node only the actions legal in this world are considered.
  - Both seats' decisions are in the tree. Each player picks the action that's best for itself, so the
    opponent is modeled as Scry playing its own side, with Scry's policy as its prior.
  - Decisions with one legal action are applied without a node.
  - A new node is expanded with a network call for the priors of its actions (from the deciding player's
    view). The simulation's result is the network's P(win) for the agent, always from the agent's own view:
    the value head was trained only from the agent's seat against the built-in AI, so 1 - (its estimate from
    the opponent's seat) is biased. Finished games score 1 / 0 / 0.5.
The move played is the root action with the most visits.

Thinking time: each game turn gets a budget that grows with the turn number (early turns have fewer
options), capped per turn and per decision. Only the agent's own decisions use it; the opponent's thinking
is not counted. A decision stops early once its most-visited move can no longer be overtaken.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass

import numpy as np

from mtgrl.engine import Game
from mtgrl.features import encode_decision
from mtgrl.play import MAX_TURNS, Policy, Step


@dataclass
class SearchConfig:
    c_puct: float = 1.5
    sims_per_action: int = 64  # simulation target per candidate move at the root ...
    min_sims: int = 64  # ... at least this many ...
    max_sims: int = 4000  # ... and at most this many
    max_sim_actions: int = 400  # engine actions per simulation before it is cut off and scored by the network
    # Thinking time per game turn: turn_base + turn_step * turn, at most turn_max; one decision may use at most
    # half of what is left of its turn, and at most decision_max.
    turn_base: float = 20.0
    turn_step: float = 12.0
    turn_max: float = 180.0
    decision_max: float = 60.0

    def turn_budget(self, turn: int) -> float:
        return min(self.turn_max, self.turn_base + self.turn_step * turn)


class Node:
    __slots__ = ("seat", "value", "priors", "edges")

    def __init__(self):
        self.seat: int | None = None  # player deciding here; None until expanded
        self.value = 0.5  # network's P(win) for the agent (the root player) at expansion
        self.priors: dict[str, float] = {}
        self.edges: dict[str, Edge] = {}


class Edge:
    __slots__ = ("n", "w", "child")

    def __init__(self):
        self.n = 0
        self.w = 0.0  # summed results, from the root player's point of view
        self.child = Node()


def _evaluate(model, game: Game, seat: int, actions: list[str]) -> tuple[np.ndarray, float]:
    from mtgrl.model import policy_value

    return policy_value(model, encode_decision(game, seat, actions))


def _value(model, game: Game, seat: int) -> float:
    """P(win) for `seat` from what `seat` sees, at any decision (even the opponent's). The value head reads
    only the state, not the legal actions, so the decision is encoded without actions."""
    from mtgrl.model import policy_value

    return policy_value(model, encode_decision(game, seat, []))[1]


class Searcher:
    def __init__(self, model, cfg: SearchConfig | None = None, rng: random.Random | None = None):
        self.model = model
        self.cfg = cfg or SearchConfig()
        self.rng = rng or random.Random()

    def search(self, game: Game, seat: int, banned: set, seconds: float) -> tuple[int, dict]:
        """Search the agent's pending decision for up to `seconds`. Returns (action index, stats)."""
        cfg = self.cfg
        start = time.perf_counter()
        actions = game.legal_actions()
        candidates = [i for i in range(len(actions)) if i not in banned]
        root = Node()
        root.seat = seat
        probs, root.value = _evaluate(self.model, game, seat, actions)
        if banned:
            probs = probs.copy()
            probs[list(banned)] = 0.0
            probs /= probs.sum() or 1.0
        root.priors = {actions[i]: float(probs[i]) for i in candidates}
        allowed = {actions[i] for i in candidates}

        target = min(cfg.max_sims, max(cfg.min_sims, cfg.sims_per_action * len(candidates)))
        if len(candidates) == 1:  # everything else is banned: nothing to search
            target = 0
        sims = failed = 0
        while sims < target and time.perf_counter() - start < seconds:
            if self._simulate(game, seat, root, allowed) is None:
                failed += 1
                if failed > 2 * target:  # the engine keeps breaking in sampled worlds: stop
                    break
                continue
            sims += 1
            visits = sorted((e.n for e in root.edges.values()), reverse=True) + [0, 0]
            if visits[0] - visits[1] > target - sims:  # the leader can't be caught in what's left
                break

        def visits(i):
            e = root.edges.get(actions[i])
            return (e.n if e else 0, root.priors[actions[i]])

        best = max(candidates, key=visits)
        edge = root.edges.get(actions[best])
        stats = {"sims": sims, "failed": failed, "seconds": round(time.perf_counter() - start, 2),
                 "net_value": root.value, "prior": root.priors[actions[best]],
                 "value": edge.w / edge.n if edge and edge.n else root.value,
                 "net_choice": int(np.argmax(probs)) == best}
        return best, stats

    def _simulate(self, game: Game, seat: int, root: Node, allowed: set) -> float | None:
        """One simulation. Returns its result for `seat` (None if the engine broke and nothing was learned)."""
        cfg = self.cfg
        try:
            world = game.search_world(seat, self.rng.getrandbits(63))
            node, path, steps = root, [], 0
            while True:
                if world.is_terminal():
                    winner = world.winner()
                    v = 0.5 if winner is None else float(winner == seat)
                    break
                actor = world.acting_player()
                if actor is None or world.turn() > MAX_TURNS:
                    v = 0.0 if world.turn() > MAX_TURNS else 0.5  # the turn cap counts as a loss in real games
                    break
                actions = world.legal_actions()
                if steps >= cfg.max_sim_actions:
                    v = _value(self.model, world, seat)
                    break
                if len(actions) == 1 and node is not root:
                    world.apply(0)
                    steps += 1
                    continue
                if node.seat is None:  # leaf: expand with one network call
                    probs, value = _evaluate(self.model, world, actor, actions)
                    v = value if actor == seat else _value(self.model, world, seat)
                    node.seat, node.value = actor, v
                    node.priors = {a: float(p) for a, p in zip(actions, probs)}
                    break
                order = self._ranked(node, actor, seat, actions, allowed if node is root else None)
                for i in order:
                    try:
                        world.apply(i)
                        break
                    except ValueError:  # rejected in this world: try the next best
                        continue
                else:
                    return None
                steps += 1
                edge = node.edges.get(actions[i])
                if edge is None:
                    edge = node.edges[actions[i]] = Edge()
                path.append(edge)
                node = edge.child
        except RuntimeError:  # engine panic in a sampled world
            return None
        for edge in path:
            edge.n += 1
            edge.w += v
        return v

    def _ranked(self, node: Node, actor: int, seat: int, actions: list[str], allowed: set | None) -> list[int]:
        """Indices of this world's legal actions, best PUCT score first, from `actor`'s point of view."""
        c = self.cfg.c_puct
        total = sum(e.n for e in node.edges.values())
        sqrt_total = math.sqrt(total + 1)
        # Unvisited moves start at the node's own value for `actor`, slightly reduced (first-play urgency).
        fpu = (node.value if actor == seat else 1.0 - node.value) - 0.1
        default_prior = 1.0 / max(1, len(actions))  # a move this node's network call didn't list
        scored = []
        for i, a in enumerate(actions):
            if allowed is not None and a not in allowed:
                continue
            e = node.edges.get(a)
            if e and e.n:
                q = e.w / e.n
                q = q if actor == seat else 1.0 - q
            else:
                q = fpu
            u = c * node.priors.get(a, default_prior) * sqrt_total / (1 + (e.n if e else 0))
            scored.append((q + u, i))
        scored.sort(reverse=True)
        return [i for _, i in scored]


def search_policy(model, cfg: SearchConfig | None = None, rng: random.Random | None = None) -> Policy:
    """A policy that searches every decision with more than one option, within the per-turn time budget."""
    searcher = Searcher(model, cfg, rng)
    cfg = searcher.cfg
    clock = {"turn": None, "spent": 0.0}

    def act(game: Game, seat: int, banned: set) -> tuple[int, Step]:
        turn = game.turn()
        if clock["turn"] != turn:
            clock["turn"], clock["spent"] = turn, 0.0
        left = cfg.turn_budget(turn) - clock["spent"]
        seconds = max(0.5, min(cfg.decision_max, left / 2))  # always think a little, even past the budget
        start = time.perf_counter()
        idx, stats = searcher.search(game, seat, banned, seconds)
        clock["spent"] += time.perf_counter() - start
        stats["turn_seconds"] = round(clock["spent"], 2)
        return idx, Step(None, idx, math.log(max(stats["prior"], 1e-12)), stats["value"], turn, stats)

    return act
