"""Pool the search-vs-network comparison batches (runs/search_eval/b*/) into one table.

Each batch directory holds `net_<deck>.json` and `search_<deck>.json` from scripts/evaluate.py, on the same seeds.
Only decks where both agents finished a batch are counted, so the two columns always cover the same games.

    python scripts/search_summary.py                     # prints the table and writes runs/search_eval/summary.md
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mtgrl.metrics import wilson  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent / "runs" / "search_eval"


def main() -> None:
    pooled = defaultdict(lambda: {"net": [0.0, 0], "search": [0.0, 0], "batches": 0, "turn_s": [], "turn_max": 0.0,
                                  "changed": []})
    for batch in sorted(ROOT.glob("b*")):
        for search_file in batch.glob("search_*.json"):
            net_file = batch / search_file.name.replace("search_", "net_", 1)
            if not net_file.exists():
                continue
            s_row = json.loads(search_file.read_text())["results"][0]
            n_row = json.loads(net_file.read_text())["results"][0]
            p = pooled[s_row["deck"]]
            p["batches"] += 1
            for agent, row in (("net", n_row), ("search", s_row)):
                p[agent][0] += row["win_rate"] * row["games"]
                p[agent][1] += row["games"]
            if "search" in s_row:
                p["turn_s"].append(s_row["search"]["turn_seconds_mean"])
                p["turn_max"] = max(p["turn_max"], s_row["search"]["turn_seconds_max"])
                p["changed"].append(s_row["search"]["changed_net_choice"])

    lines = ["| Deck | Batches | Network | Network + search | Difference | Thinking per turn (mean / max) "
             "| Search changed the move |", "|---|---|---|---|---|---|---|"]
    for deck, p in sorted(pooled.items()):
        cells = []
        for agent in ("net", "search"):
            wins, games = p[agent]
            rate, lo, hi = wilson(wins, games)
            cells.append(f"{rate:.1%} ({lo:.0%}–{hi:.0%}, n={games})")
        diff = p["search"][0] / max(1, p["search"][1]) - p["net"][0] / max(1, p["net"][1])
        think = (f"{sum(p['turn_s']) / len(p['turn_s']):.0f} s / {p['turn_max']:.0f} s" if p["turn_s"] else "–")
        changed = f"{sum(p['changed']) / len(p['changed']):.0%}" if p["changed"] else "–"
        lines.append(f"| {deck} | {p['batches']} | {cells[0]} | {cells[1]} | {diff:+.1%} | {think} | {changed} |")
    text = "\n".join(lines)
    print(text)
    (ROOT / "summary.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
