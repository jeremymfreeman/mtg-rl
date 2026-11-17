"""Deck curriculum: train on a few decks at a time until each one beats the top opponent, then move on.

Each iteration most games go to the focus decks (each against its own opponent level, climbing the ladder like
the run did at the start), and the rest are review games: every other deck against the top opponent, so what
Scry learned on earlier decks isn't forgotten. A focus deck is done when its win rate against the top opponent
averages the target over a few iterations; one that hasn't got there after `max_iters` is set aside to the back
of the queue and the next deck comes in.

The state is a plain dict, saved in the run's state.json:
    {"focus": [{"deck", "level", "recent", "iterations", "attempts"}], "queue": [deck, ...],
     "done": [{"deck", "iteration", "win_rate"}]}
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class CurriculumConfig:
    focus: int = 2           # decks trained on at once
    share: float = 0.75      # of each iteration's games that go to the focus decks
    target: float = 0.70     # win rate against the top opponent that finishes a deck
    window: int = 3          # iterations in a row the target must hold
    promote_at: float = 0.6  # win rate that moves a focus deck up one opponent level
    promote_window: int = 2
    max_iters: int = 40      # iterations a deck gets before it is set aside
    # Opponents of the review games, in turn (empty: all against the top opponent). Games against the lower
    # levels are several times quicker, so e.g. ("Hard", "Easy") nearly halves the time the review games take.
    review_opponents: tuple = ()


def start_level(recent_top_rate: float | None, ladder: list[str]) -> int:
    """Opponent level a deck starts at, from its recent win rate against the top opponent (None: never played):
    decks that already win often go straight to the top; decks that rarely win start lower, where wins happen."""
    top = len(ladder) - 1
    if recent_top_rate is None or recent_top_rate < 0.15:
        return ladder.index("Easy") if "Easy" in ladder else 0
    return top if recent_top_rate >= 0.45 else top - 1


def new_curriculum(decks: list[str], recent: dict[str, float], ladder: list[str], cfg: CurriculumConfig) -> dict:
    """Queue `decks` in order and bring in the first focus decks. `recent`: each deck's recent win rate against
    the top opponent, where known."""
    cur = {"focus": [], "queue": list(decks), "done": []}
    fill_focus(cur, recent, ladder, cfg)
    return cur


def fill_focus(cur: dict, recent: dict[str, float], ladder: list[str], cfg: CurriculumConfig) -> list[str]:
    """Bring decks from the queue into focus until there are `cfg.focus`. Returns the decks brought in."""
    added = []
    while len(cur["focus"]) < cfg.focus and cur["queue"]:
        deck = cur["queue"].pop(0)
        prev = next((f for f in cur.get("set_aside", []) if f["deck"] == deck), None)
        level = prev["level"] if prev else start_level(recent.get(deck), ladder)
        attempts = prev["attempts"] + 1 if prev else 1
        cur["set_aside"] = [f for f in cur.get("set_aside", []) if f["deck"] != deck]
        cur["focus"].append({"deck": deck, "level": level, "recent": [], "iterations": 0, "attempts": attempts})
        added.append(deck)
    return added


def sync(cur: dict, decks: list[str], recent: dict[str, float], ladder: list[str], cfg: CurriculumConfig) -> None:
    """Match the curriculum to the current deck list: decks added to it join the back of the queue, decks dropped
    from it leave focus and the queue (finished decks stay in the record). Then refill the focus."""
    known = ({f["deck"] for f in cur["focus"]} | set(cur["queue"]) | {d["deck"] for d in cur["done"]}
             | {f["deck"] for f in cur.get("set_aside", [])})
    cur["queue"] += [d for d in decks if d not in known]
    cur["focus"] = [f for f in cur["focus"] if f["deck"] in decks]
    cur["queue"] = [d for d in cur["queue"] if d in decks]
    fill_focus(cur, recent, ladder, cfg)


def plan_games(cur: dict, decks: list[str], n: int, seed: int, ladder: list[str], cfg: CurriculumConfig):
    """(deck, opponent) for each of this iteration's `n` games: the focus decks share `cfg.share` of them equally,
    the rest are review games of the other decks against the top opponent (or `cfg.review_opponents` in turn)."""
    rng = random.Random(seed)
    top = ladder[-1]
    focus = cur["focus"]
    review = [d for d in decks if d not in {f["deck"] for f in focus}]
    n_focus = n if not review else round(n * cfg.share) if focus else 0
    games = [(focus[i % len(focus)]["deck"], ladder[focus[i % len(focus)]["level"]]) for i in range(n_focus)]
    opponents = list(cfg.review_opponents) or [top]
    games += [(rng.choice(review), opponents[j % len(opponents)]) for j in range(n - n_focus)]
    return games


def update(cur: dict, results: dict[str, tuple[float, int]], iteration: int, recent: dict[str, float],
           ladder: list[str], cfg: CurriculumConfig) -> list[str]:
    """Advance the focus decks after an iteration. `results`: each focus deck's (wins, games) in its focus games.
    Returns what happened, as readable events."""
    top = len(ladder) - 1
    events, keep = [], []
    for f in cur["focus"]:
        wins, games = results.get(f["deck"], (0.0, 0))
        f["iterations"] += 1
        if games:
            f["recent"] = (f["recent"] + [wins / games])[-max(cfg.window, cfg.promote_window):]
        at_top = f["level"] == top
        need = cfg.window if at_top else cfg.promote_window
        bar = cfg.target if at_top else cfg.promote_at
        last = f["recent"][-need:]
        if len(last) == need and sum(last) / need >= bar:  # the average, so one noisy iteration doesn't decide it
            if at_top:
                cur["done"].append({"deck": f["deck"], "iteration": iteration, "win_rate": round(sum(last) / need, 3)})
                events.append(f"{f['deck']} done: {sum(last) / need:.0%} vs {ladder[top]}")
                continue
            f["level"] += 1
            f["recent"] = []
            events.append(f"{f['deck']} moves up to {ladder[f['level']]}")
        elif f["iterations"] >= cfg.max_iters:
            cur.setdefault("set_aside", []).append(f)
            cur["queue"].append(f["deck"])
            events.append(f"{f['deck']} set aside after {f['iterations']} iterations "
                          f"({f['recent'][-1] if f['recent'] else 0:.0%} vs {ladder[f['level']]})")
            continue
        keep.append(f)
    cur["focus"] = keep
    for deck in fill_focus(cur, recent, ladder, cfg):
        f = next(x for x in cur["focus"] if x["deck"] == deck)
        events.append(f"{deck} comes into focus at {ladder[f['level']]}")
    return events
