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

Three options (SearchConfig), all off by default:
  - `gate`: a decision where the network already gives one move at least this probability is played without
    searching. Search changes few moves, so most of its time goes to decisions it would not change.
  - `opponent`: a built-in AI level that plays the opponent's seat inside simulations, instead of Scry's
    policy. The opponent is then part of the world (no tree nodes of its own), and every network call is one
    of the agent's own decisions. Use it when the real opponent is the built-in AI.
  - `temperature`: sample the move in proportion to visits^(1/temperature) instead of taking the most visited
    (for games played to learn from).

Attacks and blocks are built one creature at a time, as the network alone does (`build_declaration` in
mtgrl/play.py): each "stop or add this creature" step is searched as a choice between whole declarations, the
creatures picked so far against the same plus one more. Inside simulations declarations come from the
engine's list.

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
    gate: float = 1.0  # no search when the network gives its first choice at least this probability
    opponent: str | None = None  # built-in AI level that plays the opponent in simulations (None: Scry's policy)
    temperature: float = 0.0  # 0: play the most visited move; above 0: sample by visits^(1/temperature)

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

    def search(self, game: Game, seat: int, banned: set, seconds: float, options: list[str] | None = None,
               marks=None, moves: list[str] | None = None) -> tuple[int, dict, object]:
        """Search the agent's pending decision for up to `seconds`. `options` and `marks` are what the network
        is shown (default: the engine's legal actions); `moves` is the action each option stands for when it
        is played (default: the option itself). Returns (option index, statistics, the encoded decision).
        The statistics have "sims": 0 when the decision was not searched (one candidate, or the gate)."""
        from mtgrl.model import policy_value

        cfg = self.cfg
        start = time.perf_counter()
        shown = options if options is not None else game.legal_actions()
        moves = moves if moves is not None else shown
        decision = encode_decision(game, seat, options, marks)
        if banned:
            decision.meta["banned"] = sorted(banned)
        probs, value = policy_value(self.model, decision, banned)
        candidates = [i for i in range(len(shown)) if i not in banned]
        net_best = int(np.argmax(probs))
        stats = {"sims": 0, "failed": 0, "seconds": 0.0, "net_value": value, "prior": float(probs[net_best]),
                 "value": value, "net_choice": True, "top_prob": float(probs[net_best]), "options": len(candidates),
                 "kind": game.waiting_for(), "adding": options is not None}
        if len(candidates) <= 1 or probs[net_best] >= cfg.gate:
            return net_best, stats, decision

        root = Node()
        root.seat, root.value = seat, value
        root.priors = {moves[i]: float(probs[i]) for i in candidates}
        root_moves = [moves[i] for i in candidates]
        target = min(cfg.max_sims, max(cfg.min_sims, cfg.sims_per_action * len(candidates)))
        sims = failed = 0
        while sims < target and time.perf_counter() - start < seconds:
            if self._simulate(game, seat, root, root_moves) is None:
                failed += 1
                if failed > 2 * target:  # the engine keeps breaking in sampled worlds: stop
                    break
                continue
            sims += 1
            counts = sorted((e.n for e in root.edges.values()), reverse=True) + [0, 0]
            if counts[0] - counts[1] > target - sims:  # the leader can't be caught in what's left
                break

        visits = [root.edges[moves[i]].n if i not in banned and moves[i] in root.edges else 0
                  for i in range(len(shown))]
        if cfg.temperature > 0 and sum(visits) > 0:
            weights = [v ** (1.0 / cfg.temperature) for v in visits]
            best = self.rng.choices(range(len(shown)), weights=weights)[0]
        else:
            best = max(candidates, key=lambda i: (visits[i], probs[i]))
        edge = root.edges.get(moves[best])
        stats.update(sims=sims, failed=failed, seconds=round(time.perf_counter() - start, 2),
                     prior=float(probs[best]), value=edge.w / edge.n if edge and edge.n else value,
                     net_choice=net_best == best, visits=visits)
        return best, stats, decision

    def _simulate(self, game: Game, seat: int, root: Node, root_moves: list[str]) -> float | None:
        """One simulation. Returns its result for `seat` (None if the engine broke and nothing was learned)."""
        cfg = self.cfg
        try:
            world = game.search_world(seat, self.rng.getrandbits(63))
            # The root's moves are given as action JSON (they may be declarations that aren't in the engine's
            # list); the best one this world accepts is played.
            for i in self._ranked(root, seat, seat, root_moves):
                try:
                    world.apply_json(root_moves[i])
                    break
                except ValueError:  # rejected in this world: try the next best
                    continue
            else:
                return None
            edge = root.edges.get(root_moves[i])
            if edge is None:
                edge = root.edges[root_moves[i]] = Edge()
            node, path, steps = edge.child, [edge], 1
            while True:
                if world.is_terminal():
                    winner = world.winner()
                    v = 0.5 if winner is None else float(winner == seat)
                    break
                actor = world.acting_player()
                if actor is None or world.turn() > MAX_TURNS:
                    v = 0.0 if world.turn() > MAX_TURNS else 0.5  # the turn cap counts as a loss in real games
                    break
                if steps >= cfg.max_sim_actions:
                    v = _value(self.model, world, seat)
                    break
                if actor != seat and cfg.opponent:  # the built-in AI plays the opponent, as in the real game
                    steps += max(1, len(world.run_ai([actor], cfg.opponent, max_actions=cfg.max_sim_actions)))
                    continue
                actions = world.legal_actions()
                if len(actions) == 1:
                    world.apply(0)
                    steps += 1
                    continue
                if node.seat is None:  # leaf: expand with one network call
                    probs, value = _evaluate(self.model, world, actor, actions)
                    v = value if actor == seat else _value(self.model, world, seat)
                    node.seat, node.value = actor, v
                    node.priors = {a: float(p) for a, p in zip(actions, probs)}
                    break
                for i in self._ranked(node, actor, seat, actions):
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
        except RuntimeError:  # engine panic, or the built-in AI stalled, in a sampled world
            return None
        for edge in path:
            edge.n += 1
            edge.w += v
        return v

    def _ranked(self, node: Node, actor: int, seat: int, actions: list[str]) -> list[int]:
        """Indices of `actions`, best PUCT score first, from `actor`'s point of view."""
        c = self.cfg.c_puct
        total = sum(e.n for e in node.edges.values())
        sqrt_total = math.sqrt(total + 1)
        # Unvisited moves start at the node's own value for `actor`, slightly reduced (first-play urgency).
        fpu = (node.value if actor == seat else 1.0 - node.value) - 0.1
        default_prior = 1.0 / max(1, len(actions))  # a move this node's network call didn't list
        scored = []
        for i, a in enumerate(actions):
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
    """A policy that searches every decision with more than one option (and that the gate lets through),
    within the per-turn time budget. It builds attacks and blocks like `net_policy` (mtgrl.play), and its
    steps keep the encoded decision, so its games can be learned from: `step.search["visits"]` is the search's
    answer for that decision. Steps of decisions that weren't searched have `search` None."""
    searcher = Searcher(model, cfg, rng)
    cfg = searcher.cfg
    clock = {"turn": None, "spent": 0.0}

    def act(game: Game, seat: int, banned: set, options: list[str] | None = None, marks=None,
            moves: list[str] | None = None) -> tuple[int, Step]:
        turn = game.turn()
        if clock["turn"] != turn:
            clock["turn"], clock["spent"] = turn, 0.0
        left = cfg.turn_budget(turn) - clock["spent"]
        seconds = max(0.5, min(cfg.decision_max, left / 2))  # always think a little, even past the budget
        start = time.perf_counter()
        idx, stats, decision = searcher.search(game, seat, banned, seconds, options, marks, moves)
        clock["spent"] += time.perf_counter() - start
        stats["turn_seconds"] = round(clock["spent"], 2)
        return idx, Step(decision, idx, math.log(max(stats["prior"], 1e-12)), stats["value"], turn,
                         stats if stats["sims"] else None)

    act.builds_combat = True
    act.wants_moves = True
    return act
