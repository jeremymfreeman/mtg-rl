"""Compare the network alone with the network + search, and search settings with each other, on the same deals.

Every arm plays the same games (seed + i, seat i % 2) against the built-in AI. An arm is a name followed by
SearchConfig settings (mtgrl/search.py); the arm `net` is the network alone, playing greedily.

    python scripts/compare_search.py --checkpoint runs/multi5/rl_vectors/latest.pt --opponent Easy --games 60 \
        --decks "Mono-Green Landfall" "Azorius Control" --out runs/search/pilot.jsonl \
        --arm net --arm full turn_max=40 --arm gated turn_max=40 gate=0.9 --arm ai turn_max=40 opponent=Easy

One line per game goes to --out, with every searched decision's statistics (how sure the network was, whether
search changed the move, simulations, seconds, kind of decision), so settings such as the gate can be chosen
from the games of an arm that searches everything. Lines already in --out are not played again.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from mtgrl.workers import DEFAULT_WORKERS, iter_tasks, make_pool, subset_card_db, vs_engine  # noqa: E402

KEPT = ("top_prob", "net_choice", "sims", "seconds", "options", "kind", "adding", "prior", "value", "net_value")


def parse_arm(words: list[str]) -> tuple[str, dict]:
    settings = {}
    for word in words[1:]:
        key, _, value = word.partition("=")
        try:
            settings[key] = json.loads(value)
        except json.JSONDecodeError:
            settings[key] = value
    return words[0], settings


def summarize(rows: list[dict], arms: list[str], decks: list[str]) -> None:
    for deck in decks:
        base = {r["seed"]: r["outcome"] for r in rows if r["deck"] == deck and r["arm"] == arms[0] and r["outcome"] is not None}
        for arm in arms:
            mine = [r for r in rows if r["deck"] == deck and r["arm"] == arm and r["outcome"] is not None]
            if not mine:
                continue
            line = f"{deck} | {arm}: {np.mean([r['outcome'] for r in mine]):.1%} (n={len(mine)})"
            both = [(r["outcome"], base[r["seed"]]) for r in mine if r["seed"] in base]
            if arm != arms[0] and len(both) > 1:
                d = np.array([a - b for a, b in both])
                se = d.std(ddof=1) / np.sqrt(len(d))
                line += f", vs {arms[0]} {d.mean():+.1%} (95% CI {d.mean() - 1.96 * se:+.1%} to {d.mean() + 1.96 * se:+.1%}, n={len(d)})"
            searched = [s for r in mine for s in r["searched"]]
            if searched:
                line += (f" | {np.mean([r['seconds'] for r in mine]) / 60:.1f} min a game, "
                         f"{len(searched) / max(1, sum(r['decisions'] for r in mine)):.0%} of decisions searched, "
                         f"{np.mean([s['sims'] for s in searched]):.0f} sims and {np.mean([s['seconds'] for s in searched]):.1f} s each, "
                         f"changed {np.mean([not s['net_choice'] for s in searched]):.0%} of them")
            print(line, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--arm", nargs="+", action="append", required=True, metavar=("NAME", "SETTING=VALUE"),
                    help="an arm: its name, then SearchConfig settings; `net` is the network alone. The first arm is "
                         "the one the others are compared with")
    ap.add_argument("--decks", nargs="+", required=True)
    ap.add_argument("--opponent", default="Easy")
    ap.add_argument("--games", type=int, default=60)
    ap.add_argument("--seed", type=int, default=50_000_000)
    ap.add_argument("--timeout", type=float, default=5400, help="seconds before a game counts as hung")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    arms = dict(parse_arm(words) for words in args.arm)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in open(out)] if out.exists() else []
    done = {(r["deck"], r["arm"], r["seed"]) for r in rows}

    tasks = [{"agent": "net" if arm == "net" else "search", "checkpoint": args.checkpoint, "seed": args.seed + i,
              "seat": i % 2, "opponent": args.opponent, "sample": False, "decks": [deck, deck], "search": settings,
              "arm": arm}
             for deck in args.decks for i in range(args.games) for arm, settings in arms.items()
             if (deck, arm, args.seed + i) not in done]
    # Longest games first would starve the quick arms' results; play the quick arm first so progress shows.
    tasks.sort(key=lambda t: t["agent"] != "net")
    start = time.time()
    with make_pool(args.workers, subset_card_db(args.decks)) as pool, open(out, "a") as log:
        for n, (i, r) in enumerate(iter_tasks(pool, vs_engine, tasks, args.timeout), 1):
            t = tasks[i]
            ok = r is not None and not r.engine_error
            row = {"deck": t["decks"][0], "opponent": args.opponent, "arm": t["arm"], "settings": t["search"],
                   "seed": t["seed"], "seat": t["seat"], "outcome": r.outcome if ok else None,
                   "turns": r.turns if ok else None, "aborted": bool(r.aborted) if ok else None,
                   "seconds": round(r.seconds, 1) if ok else None, "decisions": len(r.steps) if ok else None,
                   "searched": [{k: s.search.get(k) for k in KEPT} | {"turn": s.turn}
                                for s in r.steps if s.search] if ok else []}
            rows.append(row)
            log.write(json.dumps(row) + "\n")
            log.flush()
            if n % 50 == 0 or n == len(tasks):
                print(f"-- {n} of {len(tasks)} games, {(time.time() - start) / 60:.0f} min", flush=True)
                summarize(rows, list(arms), args.decks)
    if not tasks:
        summarize(rows, list(arms), args.decks)


if __name__ == "__main__":
    main()
