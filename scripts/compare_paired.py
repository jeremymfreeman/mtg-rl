"""Pair games that different checkpoints played on the same deals, from files written by compare_combat.py.

    python scripts/compare_paired.py --before results/final_2026-12-09/0_engine.jsonl \
        --after results/search_2026-11-18/875_engine_vs_979_built.jsonl --after-checkpoint iter_0979 latest \
        --out results/final_2026-12-09/0_vs_979.json

Game i of one checkpoint pairs with game i of the other (same deck, opponent, seed and seat). Prints one row
per deck and the pooled difference, each with a 95% interval on the paired differences.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def games(path: str, checkpoint: list[str] | None, mode: str | None) -> dict:
    out = {}
    for line in open(path):
        g = json.loads(line)
        if g["outcome"] is None:
            continue
        if checkpoint and not any(c in g["checkpoint"] for c in checkpoint):
            continue
        if mode and g["mode"] != mode:
            continue
        out[(g["deck"], g["opponent"], g["seed"], g["seat"])] = g["outcome"]
    return out


def row(d: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict:
    se = d.std(ddof=1) / np.sqrt(len(d))
    return {"pairs": len(d), "before": float(a.mean()), "after": float(b.mean()), "difference": float(d.mean()),
            "ci_low": float(d.mean() - 1.96 * se), "ci_high": float(d.mean() + 1.96 * se),
            "to_wins": int((d > 0).sum()), "to_losses": int((d < 0).sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--before-checkpoint", nargs="*", help="keep games whose checkpoint path has one of these")
    ap.add_argument("--after-checkpoint", nargs="*")
    ap.add_argument("--before-mode")
    ap.add_argument("--after-mode")
    ap.add_argument("--out")
    args = ap.parse_args()
    a = games(args.before, args.before_checkpoint, args.before_mode)
    b = games(args.after, args.after_checkpoint, args.after_mode)
    decks = sorted({k[0] for k in a} & {k[0] for k in b})
    rows, all_keys = {}, []
    for deck in decks:
        keys = sorted(k for k in a if k[0] == deck and k in b)
        all_keys += keys
        x, y = np.array([a[k] for k in keys]), np.array([b[k] for k in keys])
        rows[deck] = row(y - x, x, y)
    x, y = np.array([a[k] for k in all_keys]), np.array([b[k] for k in all_keys])
    rows["All decks, pooled"] = row(y - x, x, y)
    for deck, r in sorted(rows.items(), key=lambda kv: -kv[1]["difference"]):
        print(f"{deck:<28} {r['before']:6.1%} -> {r['after']:6.1%}  {100 * r['difference']:+5.1f} "
              f"({100 * r['ci_low']:+.1f} to {100 * r['ci_high']:+.1f})  n={r['pairs']}  "
              f"{r['to_wins']} to wins, {r['to_losses']} to losses")
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
