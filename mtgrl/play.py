"""Game loops: a policy playing the built-in AI, engine-vs-engine teacher games, and a Monte Carlo baseline.

The learning agent only ever sees `Game.encode` + the legal actions for its own seat (no hidden information).
The engine rejects a listed action now and then (state unchanged); those indices are banned and the policy
chooses again. Decisions with a single legal action are applied without asking the policy.

Attacks and blocks: the engine's action list only has "no creatures", each single creature, and "all
attackers" (for blocks: one blocker on one attacker), while the built-in AI declares any combination through
its own combat code. So a policy that can (the network) builds its declaration one creature at a time, see
`build_declaration`.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from mtgrl.engine import Game, meta_decks, new_game
from mtgrl.features import ATTACKING, BLOCKING, PICKED_BLOCKERS, Decision, encode_decision

MIRROR_DECK = "Mono-Green Landfall"
MAX_AGENT_DECISIONS = 1500  # normal games need a few hundred; more means the agent is looping
MAX_TURNS = 60


def deck_game(seed: int, deck0: str = MIRROR_DECK, deck1: str | None = None) -> Game:
    """A game between two MTGGoldfish Standard decks (by name); deck1 defaults to a mirror."""
    decks = meta_decks()
    return new_game(decks[deck0], decks[deck1 or deck0], seed=seed)


def mirror_game(seed: int, deck: str = MIRROR_DECK) -> Game:
    return deck_game(seed, deck, deck)


def deck_pair(seed: int, decks: list[str], mirror: bool = False) -> list[str]:
    """Seeded random pairing from a deck pool: any two decks (mirrors included), or a mirror of one deck.
    Mirrors make the result depend on play rather than on which deck is favored, a cleaner RL signal."""
    rng = random.Random(seed)
    first = rng.choice(decks)
    return [first, first if mirror else rng.choice(decks)]


@dataclass
class Step:
    decision: Decision
    action: int
    logp: float
    value: float  # P(win) predicted at this decision
    turn: int
    search: dict | None = None  # search statistics, for agents that search (mtgrl/search.py)


@dataclass
class GameResult:
    seed: int
    agent_seat: int
    opponent: str
    winner: int | None
    turns: int
    aborted: bool = False
    engine_error: bool = False  # the engine panicked; not the agent's fault, so callers drop these games
    steps: list[Step] = field(default_factory=list)
    decks: list[str] | None = None  # [seat 0 deck, seat 1 deck]
    seconds: float = 0.0  # wall-clock time of the game, set by the worker that played it
    agent: str = "net"  # "search": the moves came from mtgrl.search, not from sampling the policy

    @property
    def outcome(self) -> float:
        """1 = agent won, 0 = lost, 0.5 = draw. An aborted game (decision cap, turn cap, stalled engine) counts
        as a loss, so the agent can't learn to stall (e.g. loop casting and cancelling) instead of losing."""
        if self.aborted:
            return 0.0
        if self.winner is None:
            return 0.5
        return float(self.winner == self.agent_seat)


# A policy maps (game, seat, banned indices) -> (action index, Step or None). One with `builds_combat` set also
# takes (options, marks) to choose among options other than the engine's list (see `build_declaration`), and one
# with `wants_moves` set takes a sixth argument: the action each option stands for (mtgrl.search).
Policy = Callable[[Game, int, set], tuple[int, Step | None]]


def net_policy(model, sample: bool = True, rng: random.Random | None = None) -> Policy:
    from mtgrl.model import policy_value

    rng = rng or random.Random()

    def act(game: Game, seat: int, banned: set, options: list[str] | None = None, marks=None) -> tuple[int, Step]:
        decision = encode_decision(game, seat, options, marks)
        if banned:  # kept with the decision so PPO recomputes log-probs under the same mask
            decision.meta["banned"] = sorted(banned)
        probs, value = policy_value(model, decision, banned)
        if sample:
            idx = rng.choices(range(len(probs)), weights=probs)[0]
        else:
            idx = int(np.argmax(probs))
        return idx, Step(decision, idx, math.log(max(probs[idx], 1e-12)), value, game.turn())

    act.builds_combat = True
    return act


def random_policy(rng: random.Random | None = None) -> Policy:
    rng = rng or random.Random()

    def act(game: Game, seat: int, banned: set) -> tuple[int, None]:
        return rng.choice([i for i in range(game.num_legal_actions()) if i not in banned]), None

    return act


def play_vs_engine(game: Game, policy: Policy, agent_seat: int, opponent: str, seed: int = 0,
                   build_combat: bool = True) -> GameResult:
    """The policy plays `agent_seat`; the built-in AI at difficulty `opponent` plays the other seat.
    `build_combat=False` limits attacks and blocks to the engine's action list, as before 2026-11-17."""
    result = GameResult(seed, agent_seat, opponent, None, 0)
    try:
        _play_vs_engine(game, policy, agent_seat, opponent, result,
                        build_combat and getattr(policy, "builds_combat", False))
    except RuntimeError:  # engine panic (a rules-engine bug in some deck/board combinations)
        result.aborted = result.engine_error = True
    result.winner = game.winner()
    result.turns = game.turn()
    return result


CANCEL = '{"type":"CancelCast"}'


def dead_end_casts(game: Game, seat: int, actions: list[str]) -> set[int]:
    """Casts and activations the engine lists but that can only be cancelled, e.g. a modal spell with no legal
    target for any mode (Get Out with no creature or enchantment spell on the stack and none of ours in play).
    Each is tried on a copy of the game, so the engine's own targeting rules decide. The copy has the
    opponent's hidden cards resampled (as in search), so the probe can't depend on anything a player can't see."""
    dead = set()
    world = None
    for i, a in enumerate(actions):
        if '"type":"CastSpell"' not in a and '"type":"ActivateAbility"' not in a:
            continue
        world = world or game.determinize(seat, 0)
        probe = world.copy()
        try:
            probe.apply(i)
        except ValueError:  # rejected outright
            dead.add(i)
            continue
        except RuntimeError:  # engine panic: leave it to the real game
            continue
        if probe.acting_player() == seat and probe.legal_actions() == [CANCEL]:
            dead.add(i)
    return dead


# Declarations the policy builds itself: the list in the action's data, and the "nothing (more)" action.
DECLARATIONS = {"DeclareAttackers": ("attacks", '{"type":"DeclareAttackers","data":{"attacks":[],"bands":[]}}'),
                "DeclareBlockers": ("assignments", '{"type":"DeclareBlockers","data":{"assignments":[]}}')}


def _addable(singles: dict, chosen: list[int]) -> list[int]:
    """Single-creature actions whose creature isn't in the declaration yet."""
    used = {singles[i][0] for i in chosen}
    return [i for i in singles if singles[i][0] not in used]


def _picked_marks(kind: str, singles: dict, chosen: list[int]) -> list[tuple[int, int, float]]:
    """Object-feature marks (mtgrl.features.encode_decision) for the creatures picked so far."""
    if kind == "DeclareAttackers":
        return [(singles[i][0], ATTACKING, 1.0) for i in chosen]
    return [m for i in chosen for m in ((singles[i][0], BLOCKING, 1.0), (singles[i][1], PICKED_BLOCKERS, 0.5))]


def _single_entries(actions: list[str], key: str) -> dict:
    """action index -> its one [creature, attack target | blocked attacker] entry, for single-creature actions."""
    singles = {}
    for i, a in enumerate(actions):
        data = json.loads(a).get("data")
        entries = data.get(key) if isinstance(data, dict) else None
        if entries is not None and len(entries) == 1:
            singles[i] = entries[0]
    return singles


def build_declaration(game: Game, policy: Policy, seat: int, actions: list[str],
                      first: int) -> tuple[str | None, list[Step]]:
    """Extend the attack or block the policy just chose (`first`, an index into the engine's `actions`) one
    creature at a time. If `first` declares a single creature, the policy is asked again: stop, or add one of
    the other single-creature actions (attackers: another attacker; blockers: another blocker, on any attacker,
    so two can block the same one). Creatures picked so far are marked in what the policy sees: attackers as
    attacking, blockers as blocking, and each attacker carries how many blockers were picked for it. This goes
    on until the policy stops or no creature is left. Returns the combined declaration as action JSON (None if
    nothing was added, so `first` stands) and the extra decisions made."""
    kind = game.waiting_for()
    if kind not in DECLARATIONS:
        return None, []
    key, stop = DECLARATIONS[kind]
    singles = _single_entries(actions, key)
    if first not in singles:  # no creatures, all attackers, a forced or gang declaration: nothing to add to
        return None, []
    def declare(picked: list[int]) -> str:
        if len(picked) == 1:
            return actions[picked[0]]
        data = {key: [singles[i] for i in picked]} | ({"bands": []} if kind == "DeclareAttackers" else {})
        return json.dumps({"type": kind, "data": data}, separators=(",", ":"))

    chosen, steps = [first], []
    while True:
        rest = _addable(singles, chosen)
        if not rest:
            break
        marks = _picked_marks(kind, singles, chosen)
        extra = ()
        if getattr(policy, "wants_moves", False):  # what each option would declare: stop here, or add that one
            extra = ([declare(chosen)] + [declare(chosen + [i]) for i in rest],)
        pick, step = policy(game, seat, set(), [stop] + [actions[i] for i in rest], marks, *extra)
        if step is not None and step.decision is not None:
            step.decision.meta["adding"] = kind  # an "add a creature or stop" decision, for the run's statistics
        steps.append(step)
        if pick == 0:
            break
        chosen.append(rest[pick - 1])
    return (None if len(chosen) == 1 else declare(chosen)), steps


def _canonical(action: str, key: str) -> list[str] | None:
    data = json.loads(action).get("data")
    entries = data.get(key) if isinstance(data, dict) else None
    return None if entries is None else sorted(json.dumps(e, separators=(",", ":")) for e in entries)


def declaration_lessons(game: Game, seat: int, actions: list[str], declared: str,
                        rng: random.Random) -> list[tuple[Decision, int]]:
    """The decisions that build `declared` (an attack or block, as action JSON) the way `build_declaration`
    asks for them, as (decision, option to pick): the first creature (or the engine's action, if `declared` is
    in its list), each further creature in a random order, then "stop". [] if it can't be built that way."""
    kind = game.waiting_for()
    key, stop = DECLARATIONS[kind]
    want = _canonical(declared, key)
    listed = [_canonical(a, key) for a in actions]
    if want is None:
        return []
    if len(want) != 1 and want in listed:  # no creatures, all attackers, a gang block: one decision
        return [(encode_decision(game, seat, actions), listed.index(want))]
    singles = _single_entries(actions, key)
    by_entry = {listed[i][0]: i for i in singles}
    if not want or any(e not in by_entry for e in want):
        return []
    order = [by_entry[e] for e in want]
    rng.shuffle(order)
    out = [(encode_decision(game, seat, actions), order[0])]
    chosen = [order[0]]
    for nxt in order[1:] + [None]:
        rest = _addable(singles, chosen)
        if not rest:
            break
        if nxt is not None and nxt not in rest:  # e.g. one creature blocking two attackers
            return []
        decision = encode_decision(game, seat, [stop] + [actions[i] for i in rest], _picked_marks(kind, singles, chosen))
        out.append((decision, 0 if nxt is None else 1 + rest.index(nxt)))
        if nxt is not None:
            chosen.append(nxt)
    return out


def combat_lesson_game(game: Game, policy: Policy, seat: int, opponent: str, teacher: str, rng: random.Random,
                       keep: float = 0.25) -> tuple[list[tuple[Decision, int]], list[Decision]]:
    """A game for teaching the policy to build attacks and blocks: the policy plays `seat` and the built-in AI
    (`opponent`) the other seat, but every attack and block, on both seats, is the one the built-in AI at
    difficulty `teacher` would declare. Returns those declarations as lessons (`declaration_lessons`) and a
    sample (`keep`) of the policy's other decisions, for checking that it still plays them as before. A game
    the engine fails in gives nothing."""
    lessons: list = []
    others: list = []

    def ai_moves(actor: int) -> bool:
        return bool(game.run_ai([actor], opponent, max_actions=1))

    try:
        for _ in range(4 * MAX_AGENT_DECISIONS):
            if game.is_terminal() or game.turn() > MAX_TURNS:
                break
            actor = game.acting_player()
            if actor is None:
                break
            actions = game.legal_actions()
            if len(actions) > 1 and game.waiting_for() in DECLARATIONS:
                declared = game.ai_suggest(teacher)
                if declared:
                    found = declaration_lessons(game, actor, actions, declared, rng)
                    try:
                        game.apply_json(declared)
                        lessons += found
                        continue
                    except ValueError:
                        pass
                if not ai_moves(actor):
                    break
            elif actor == seat and len(actions) > 1:
                idx, step = policy(game, actor, set())
                try:
                    game.apply(idx)
                    if rng.random() < keep:
                        others.append(step.decision)
                except ValueError:
                    if not ai_moves(actor):
                        break
            elif not ai_moves(actor):
                break
    except RuntimeError:
        return [], []
    return lessons, others


def _play_vs_engine(game: Game, policy: Policy, agent_seat: int, opponent: str, result: GameResult,
                    build_combat: bool = False) -> None:
    banned: set[int] = set()
    decisions = 0
    # A cast that ends in CancelCast puts the game back where it was, so a greedy policy can repeat it until
    # the decision cap. At each priority state, casts that can only be cancelled are hidden, and casts the agent
    # cancelled itself (e.g. at an X choice) are banned until that state changes.
    state_at = None  # (turn, legal actions) of the last priority state
    dead: set[int] = set()
    cancelled: set[str] = set()
    casting = None  # the agent's last action at priority
    while not game.is_terminal():
        seat = game.acting_player()
        if seat is None or game.turn() > MAX_TURNS:
            result.aborted = True
            break
        if seat != agent_seat:
            # The built-in AI stalling or panicking is an engine problem, not the agent's: flag it so callers
            # drop the game instead of scoring it as a loss.
            try:
                stalled = not game.run_ai([seat], opponent, max_actions=2000)
            except RuntimeError:
                stalled = True
            if stalled:
                result.aborted = result.engine_error = True
                break
            banned.clear()
            continue
        decisions += 1
        actions = game.legal_actions()
        n = len(actions)
        at_priority = game.waiting_for() == "Priority"
        if at_priority:
            here = (game.turn(), tuple(actions))
            if here != state_at:
                state_at, dead, cancelled = here, dead_end_casts(game, seat, actions), set()
            banned |= dead | {i for i, a in enumerate(actions) if a in cancelled}
        if decisions > MAX_AGENT_DECISIONS or len(banned) >= n:
            result.aborted = True
            break
        if n == 1:
            idx, step = 0, None
        else:
            idx, step = policy(game, seat, banned)
        declaration, more = (build_declaration(game, policy, seat, actions, idx) if build_combat and n > 1
                             else (None, []))
        try:
            if declaration is not None:
                try:
                    game.apply_json(declaration)
                except ValueError:  # the engine rejects the combination: the first creature alone stands
                    game.apply(idx)
            else:
                game.apply(idx)
        except ValueError:
            banned.add(idx)
            continue
        banned.clear()
        if at_priority:
            casting = actions[idx]
        elif actions[idx] == CANCEL and casting is not None:
            cancelled.add(casting)
        if step is not None:
            result.steps.append(step)
        result.steps.extend(more)


def teacher_game(game: Game, difficulty: str) -> tuple[list[tuple[int, Decision, int]], int | None]:
    """Built-in AI vs itself. Returns (seat, decision, AI's chosen index) for every multi-choice decision,
    and the winner. Used as imitation data. If the engine panics, the game is dropped (no samples)."""
    samples: list = []
    try:
        _teacher_game(game, difficulty, samples)
    except RuntimeError:
        return [], None
    if not game.is_terminal():  # stalled or hit the turn cap: no trustworthy outcome labels
        return [], None
    return samples, game.winner()


def _teacher_game(game: Game, difficulty: str, samples: list) -> None:
    while not game.is_terminal() and game.turn() <= MAX_TURNS:
        seat = game.acting_player()
        if seat is None:
            break
        actions = game.legal_actions()
        if len(actions) > 1:
            choice = game.ai_suggest(difficulty)
            if choice in actions:
                idx = actions.index(choice)
                samples.append((seat, encode_decision(game, seat, actions), idx))
                try:
                    game.apply(idx)
                    continue
                except ValueError:
                    samples.pop()
        try:  # single action, or the AI's pick isn't in the list / was rejected: let the AI act directly
            if not game.run_ai([seat], difficulty, max_actions=1):
                break  # the AI made no progress either; give up on this game
        except RuntimeError:
            break


# ---------------------------------------------------------------------------------------------------------
# Monte Carlo baseline (no learning): try each legal action on sampled worlds, finish with short random
# playouts, score unfinished playouts with a simple board heuristic.


def heuristic_win_prob(game: Game, seat: int) -> float:
    """Crude P(win) from life, board power and cards in hand. Only for scoring truncated playouts."""
    if game.is_terminal():
        w = game.winner()
        return 0.5 if w is None else float(w == seat)
    glob, _, _, _, feats = game.encode(seat)
    life = (glob[0] - glob[1]) * 20
    hand = (glob[2] - glob[3]) * 7
    power = sum((f[7] * 5) * (1 if f[5] else -1) for f in feats if f[1] and f[13])
    lands = sum((1 if f[5] else -1) for f in feats if f[1] and f[14])
    return 1 / (1 + math.exp(-(life / 6 + power / 4 + hand / 4 + lands / 4)))


def flat_mc_policy(worlds: int = 4, playout_actions: int = 150, rng: random.Random | None = None) -> Policy:
    rng = rng or random.Random()

    def act(game: Game, seat: int, banned: set) -> tuple[int, None]:
        candidates = [i for i in range(game.num_legal_actions()) if i not in banned]
        best, best_score = candidates[0], -1.0
        for i in candidates:
            score = 0.0
            for _ in range(worlds):
                world = game.determinize(seat, rng.getrandbits(63))
                try:
                    world.apply(i)
                except ValueError:
                    score = -1.0
                    break
                world.random_playout(rng.getrandbits(63), playout_actions)
                score += heuristic_win_prob(world, seat) / worlds
            if score > best_score:
                best, best_score = i, score
        return best, None

    return act
