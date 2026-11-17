"""Compare Scry with attacks and blocks limited to the engine's list (`engine`) against Scry building its own
(`built`, mtgrl.play.build_declaration), on the same deals.

Every mode plays the same games (seed + i, seat i % 2, greedy), so game i of one pairs with game i of the other.
With one checkpoint, the modes are compared on it; with one checkpoint per mode, each mode plays its own (for
example the checkpoint from before a run with `engine` against the one after it with `built`).

    python scripts/compare_combat.py --checkpoint runs/multi5/rl_vectors/latest.pt --games 200 --opponent Easy         --decks "Starter: Green Stompy" "Mono-Green Landfall" --out runs/multi5/compare/combat.jsonl
    python scripts/compare_combat.py --checkpoint before.pt after.pt --modes engine built ...
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from mtgrl.workers import DEFAULT_WORKERS, game_timeout, make_pool, run_tasks, subset_card_db, vs_engine  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", nargs="+", required=True, help="one checkpoint, or one per mode")
    ap.add_argument("--modes", nargs="+", default=["engine", "built"], choices=["engine", "built"])
    ap.add_argument("--decks", nargs="+", required=True)
    ap.add_argument("--opponent", default="Hard")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--seed", type=int, default=50_000_000)
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    checkpoints = args.checkpoint if len(args.checkpoint) > 1 else args.checkpoint * len(args.modes)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with make_pool(args.workers, subset_card_db(args.decks)) as pool, open(out, "a") as log:
        for deck in args.decks:
            start = time.time()
            tasks = [{"agent": "net", "checkpoint": ckpt, "seed": args.seed + i, "seat": i % 2,
                      "opponent": args.opponent, "sample": False, "decks": [deck, deck],
                      "build_combat": mode == "built", "mode": mode}
                     for mode, ckpt in zip(args.modes, checkpoints) for i in range(args.games)]
            played = run_tasks(pool, vs_engine, tasks, game_timeout(args.opponent))
            wins = {m: {} for m in args.modes}
            for t, r in zip(tasks, played):
                ok = r is not None and not r.engine_error
                if ok:
                    wins[t["mode"]][t["seed"]] = r.outcome
                log.write(json.dumps({"deck": deck, "opponent": args.opponent, "mode": t["mode"],
                                      "checkpoint": t["checkpoint"], "seed": t["seed"], "seat": t["seat"],
                                      "outcome": r.outcome if ok else None, "turns": r.turns if ok else None,
                                      "decisions": len(r.steps) if ok else None, "aborted": bool(r.aborted) if ok else None}) + "\n")
            log.flush()
            line = [f"{deck} vs {args.opponent}:"]
            for m in args.modes:
                v = list(wins[m].values())
                line.append(f"{m} {np.mean(v):.1%} (n={len(v)})")
            if len(args.modes) == 2:
                a, b = (wins[m] for m in args.modes)
                both = sorted(set(a) & set(b))
                d = np.array([b[s] - a[s] for s in both])
                se = d.std(ddof=1) / np.sqrt(len(d))
                line.append(f"difference {d.mean():+.1%} (95% CI {d.mean() - 1.96 * se:+.1%} to {d.mean() + 1.96 * se:+.1%}, "
                            f"{int((d > 0).sum())} games turned into wins, {int((d < 0).sum())} into losses, n={len(d)})")
            line.append(f"[{time.time() - start:.0f} s]")
            print(" ".join(line), flush=True)


if __name__ == "__main__":
    main()
