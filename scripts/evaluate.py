"""Evaluate an agent against the built-in AI in the Mono-Green mirror.

Same seeds for every agent; the agent alternates seats. Reports win rate with a 95% Wilson interval and, for
the network, how well calibrated its P(win) predictions are.

    python scripts/evaluate.py --agent net --checkpoint runs/rl/latest.pt --opponents VeryEasy Easy Medium --games 200
    python scripts/evaluate.py --agent random --opponents VeryEasy --games 100
    python scripts/evaluate.py --agent mc --worlds 4 --opponents VeryEasy --games 56
    python scripts/evaluate.py --ladder --games 100      # built-in AI difficulties against each other
    python scripts/evaluate.py --agent search --checkpoint runs/multi5/rl_vectors/latest.pt --opponents Easy \
        --games 100 --turn-max 180                       # Scry + tree search (mtgrl/search.py)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from mtgrl.metrics import calibration, wilson  # noqa: E402
from mtgrl.play import MIRROR_DECK  # noqa: E402
from mtgrl.workers import (DEFAULT_WORKERS, engine_vs_engine, game_timeout, make_pool, run_tasks,  # noqa: E402
                           subset_card_db, vs_engine)

EVAL_SEED = 70_000_000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=["net", "search", "random", "mc"], default="net")
    ap.add_argument("--checkpoint")
    ap.add_argument("--opponents", nargs="+", default=["VeryEasy", "Easy", "Medium"])
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--sample", action="store_true", help="sample actions instead of playing greedily")
    ap.add_argument("--worlds", type=int, default=4, help="mc: sampled worlds per action")
    ap.add_argument("--playout-actions", type=int, default=150, help="mc: random playout length")
    ap.add_argument("--sims-per-action", type=int, default=64, help="search: simulations per root move")
    ap.add_argument("--max-sims", type=int, default=4000, help="search: most simulations per decision")
    ap.add_argument("--turn-base", type=float, default=20.0, help="search: thinking seconds for turn 0 ...")
    ap.add_argument("--turn-step", type=float, default=12.0, help="search: ... plus this many per turn ...")
    ap.add_argument("--turn-max", type=float, default=180.0, help="search: ... at most this many per turn")
    ap.add_argument("--decision-max", type=float, default=60.0, help="search: most seconds per decision")
    ap.add_argument("--timeout", type=float, help="seconds before a game counts as hung (default by opponent)")
    ap.add_argument("--ladder", action="store_true", help="built-in AI vs built-in AI instead")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    ap.add_argument("--decks", nargs="+", default=[MIRROR_DECK], help="evaluate in the mirror of each deck")
    ap.add_argument("--seed", type=int, default=EVAL_SEED, help="first game seed (use another range for held-out sets)")
    ap.add_argument("--out", help="write the report as JSON here (raw predictions go next to it as .npz)")
    args = ap.parse_args()

    report = {"agent": "ladder" if args.ladder else args.agent, "checkpoint": args.checkpoint, "seed": args.seed,
              "results": []}
    raw = {}
    with make_pool(args.workers, subset_card_db(args.decks)) as pool:
        if args.ladder:
            for i, a in enumerate(args.opponents):
                for b in args.opponents[i + 1:]:
                    tasks = [{"seed": args.seed + k, "p0": a if k % 2 == 0 else b, "p1": b if k % 2 == 0 else a,
                              "decks": [args.decks[k % len(args.decks)]] * 2} for k in range(args.games)]
                    played = run_tasks(pool, engine_vs_engine, tasks, game_timeout(b))
                    res = [(k, r) for k, r in enumerate(played) if r is not None]
                    wins_a = sum((w == 0) if k % 2 == 0 else (w == 1) for k, (w, _) in res)
                    draws = sum(w is None for _, (w, _) in res)
                    rate, lo, hi = wilson(wins_a + 0.5 * draws, len(res))
                    row = {"a": a, "b": b, "games": len(res), "a_win_rate": rate, "ci_low": lo, "ci_high": hi}
                    report["results"].append(row)
                    print(json.dumps(row), flush=True)
        else:
            for opp, deck in [(o, d) for d in args.decks for o in args.opponents]:
                start = time.time()
                tasks = [{"agent": args.agent, "checkpoint": args.checkpoint, "seed": args.seed + k,
                          "seat": k % 2, "opponent": opp, "sample": args.sample, "worlds": args.worlds,
                          "playout_actions": args.playout_actions, "decks": [deck, deck],
                          "search": {"sims_per_action": args.sims_per_action, "max_sims": args.max_sims,
                                     "turn_base": args.turn_base, "turn_step": args.turn_step,
                                     "turn_max": args.turn_max, "decision_max": args.decision_max}}
                         for k in range(args.games)]
                played = run_tasks(pool, vs_engine, tasks, args.timeout or game_timeout(opp))
                res = [r for r in played if r is not None and not r.engine_error]
                rate, lo, hi = wilson(sum(r.outcome for r in res), len(res))
                row = {"opponent": opp, "deck": deck, "games": len(res), "failed": len(played) - len(res), "win_rate": rate, "ci_low": lo, "ci_high": hi,
                       "aborted": sum(r.aborted for r in res), "avg_turns": float(np.mean([r.turns for r in res])),
                       "seconds": round(time.time() - start)}
                searched = [s.search for r in res for s in r.steps if s.search]
                if searched:  # thinking time per game turn, and how often search overrode the network
                    turns = {}
                    for r_i, r in enumerate(res):
                        for s in r.steps:
                            if s.search:
                                turns[(r_i, s.turn)] = s.search["turn_seconds"]
                    row["search"] = {"decisions": len(searched),
                                     "sims_mean": float(np.mean([s["sims"] for s in searched])),
                                     "decision_seconds_mean": float(np.mean([s["seconds"] for s in searched])),
                                     "turn_seconds_mean": float(np.mean(list(turns.values()))),
                                     "turn_seconds_max": float(max(turns.values())),
                                     "changed_net_choice": float(np.mean([not s["net_choice"] for s in searched]))}
                preds = [s.value for r in res for s in r.steps]
                if preds:
                    outs = [r.outcome for r in res for s in r.steps]
                    row["calibration"] = calibration(np.array(preds), np.array(outs))
                    # Every decision over-weights long games; also score the first decision of each turn.
                    firsts = [(s.value, r.outcome) for r in res
                              for i, s in enumerate(r.steps) if i == 0 or r.steps[i - 1].turn != s.turn]
                    row["calibration_per_turn"] = calibration(*map(np.array, zip(*firsts)))
                    raw[f"{deck}|{opp}"] = np.array([(g, s.turn, s.value, r.outcome) for g, r in enumerate(res) for s in r.steps])
                report["results"].append(row)
                print(json.dumps({k: v for k, v in row.items() if k != "calibration"}), flush=True)
                if "calibration" in row:
                    c = row["calibration"]
                    t = row["calibration_per_turn"]
                    print(f"  calibration (every decision): brier {c['brier']:.3f} (base rate "
                          f"{c['base_rate_brier']:.3f}), ece {c['ece']:.3f}, n {c['n']}; (first decision per turn): "
                          f"brier {t['brier']:.3f}, ece {t['ece']:.3f}, n {t['n']}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2))
        if raw:  # columns: game index, turn, predicted P(win), outcome
            np.savez(Path(args.out).with_suffix(".npz"), **raw)


if __name__ == "__main__":
    main()
