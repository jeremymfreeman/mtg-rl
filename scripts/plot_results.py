"""Plot RL progress and calibration into results/.

    python scripts/plot_results.py --run runs/rl --calibration results/calibration_fit.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Reference palette (dataviz skill): categorical slots 1-3 validate for all pairs; text/surface tokens.
SERIES = {"VeryEasy": "#2a78d6", "Easy": "#eb6834", "Medium": "#1baf7a", "Hard": "#4a3aa7"}
SURFACE, TEXT, TEXT_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def style(ax, title: str, xlabel: str, ylabel: str, integer_x: bool = True) -> None:
    ax.set_facecolor(SURFACE)
    if integer_x:
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_title(title, loc="left", color=TEXT, fontsize=12, pad=12)
    ax.set_xlabel(xlabel, color=TEXT_2)
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


CATEGORICAL = list(SERIES.values())  # fixed slot order


def setting_changes(run: Path) -> list[tuple[int, str]]:
    """Iterations after which the run's training settings changed (rows before the field existed used "outcome")."""
    changes, prev, guard, decks, focus, built = [], "outcome", False, 0, False, False
    rows = read_jsonl(run / "metrics.jsonl")
    for i, r in enumerate(rows):
        if r.get("curriculum") and not focus:
            changes.append((r["iteration"] - 1, "2 decks at a time"))
            focus = True
        target = r.get("value_target", "outcome")
        if target != prev:
            changes.append((r["iteration"] - 1, "value target -> TD(λ)" if target == "lambda" else f"value target -> {target}"))
        if r.get("cancel_guard") and not guard:
            changes.append((r["iteration"] - 1, "cast-cancel loop guard"))
        if r.get("combat") == "built" and not built:
            changes.append((r["iteration"] - 1, "builds its own attacks and blocks"))
            built = True
        # Rows record the training pool size ("pool") from 2026-10-16; before that, count the decks played (an
        # iteration may miss a few decks of a large pool, so take the most over the next few iterations).
        n = r.get("pool") or len(r.get("by_deck") or {})
        if decks and abs(n - decks) > 3:
            size = r.get("pool") or max(x.get("pool") or len(x.get("by_deck") or {}) for x in rows[i:i + 5])
            changes.append((r["iteration"] - 1, f"{size} decks"))
        prev, guard, decks = target, guard or r.get("cancel_guard", False), n if not decks or abs(n - decks) > 3 else decks
    return changes


def mark(ax, x: float, text: str) -> None:
    ax.axvline(x, color=GRID, linewidth=1)
    ax.annotate(text, (x, 0.02), xytext=(3, 0), textcoords="offset points", rotation=90, va="bottom", color=TEXT_2,
                fontsize=8)


def learning_curve(run: Path, out: Path, filename: str = "learning_curve.png", held_out: tuple = (),
                   opponent: str | None = None) -> None:
    """One line per opponent, or per deck when the run evaluates on several decks (held-out decks marked). With
    several decks only one opponent is plotted: `opponent`, or the one the latest eval played."""
    evals = read_jsonl(run / "evals.jsonl")
    if not evals:
        return
    state = json.loads((run / "state.json").read_text()) if (run / "state.json").exists() else {}
    decks = list(dict.fromkeys(e.get("deck") for e in evals if e.get("deck")))
    if len(decks) > 1:
        opponent = opponent or evals[-1]["opponent"]
        evals = [e for e in evals if e["opponent"] == opponent]
        series = [(d, f"{d} (held out)" if d in held_out else f"{d} (trained)", "deck") for d in decks
                  if any(e.get("deck") == d for e in evals)]
        title = f"Win rate vs the {opponent} AI by deck during RL (greedy, fixed seeds, 95% CI)"
    else:
        series = [(o, o, "opponent") for o in SERIES if any(e["opponent"] == o for e in evals)]
        title = "Win rate vs the built-in AI during RL (greedy play, fixed seeds, 95% CI)"
    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=SURFACE)
    end_labels = []
    for (key, label, field), color in zip(series, CATEGORICAL):
        rows = sorted((e for e in evals if e.get(field) == key), key=lambda e: e["iteration"])
        x = [e["iteration"] for e in rows]
        ax.fill_between(x, [e["ci_low"] for e in rows], [e["ci_high"] for e in rows], color=color, alpha=0.12,
                        linewidth=0)
        ax.plot(x, [e["win_rate"] for e in rows], color=color, linewidth=2, marker="o", markersize=5, label=label)
        end_labels.append([rows[-1]["win_rate"], x[-1], f"{key.split(' (')[0]} {rows[-1]['win_rate']:.0%}"])
    # Direct labels at line ends, nudged apart so they don't overlap.
    end_labels.sort()
    for i in range(1, len(end_labels)):
        end_labels[i][0] = max(end_labels[i][0], end_labels[i - 1][0] + 0.045)
    for y, x_end, text in end_labels:
        ax.annotate(text, (x_end, y), xytext=(8, 0), textcoords="offset points", va="center", color=TEXT_2,
                    fontsize=9)
    ax.axhline(0.5, color=TEXT_2, linewidth=1, linestyle=(0, (4, 4)))
    ax.set_xlim(-0.5, max(1, max(e["iteration"] for e in evals)) + 0.5)
    for p in state.get("promotions", []):
        mark(ax, p["iteration"], f"opponent -> {p['to']}")
    for it, text in setting_changes(run):
        mark(ax, it, text)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    style(ax, title, "PPO iteration", "win rate")
    ax.legend(frameon=False, labelcolor=TEXT_2, loc="upper left", fontsize=8 if len(series) > 2 else 10)
    fig.tight_layout()
    fig.savefig(out / filename, dpi=150)
    plt.close(fig)


def training_curve(run: Path, out: Path, filename: str = "training_win_rate.png") -> None:
    rows = read_jsonl(run / "metrics.jsonl")
    if not rows:
        return
    # During the deck curriculum the focus games mix opponents: plot the review games, all against Hard.
    rows = [{**r, "opponent": "Hard", "win_rate": r["curriculum"]["review_win_rate"]}
            if r.get("curriculum") and r["curriculum"].get("review_win_rate") is not None else r
            for r in rows if r.get("opponent") != "curriculum" or r.get("curriculum")]
    fig, ax = plt.subplots(figsize=(8, 4), facecolor=SURFACE)
    for opp, color in SERIES.items():
        pts = [r for r in rows if r["opponent"] == opp]
        if pts:
            ax.scatter([r["iteration"] for r in pts], [r["win_rate"] for r in pts], s=14, color=color,
                       label=f"vs {opp}", zorder=3)
    x = np.array([r["iteration"] for r in rows])
    y = np.array([r["win_rate"] for r in rows])
    k = 10
    if len(y) > k:
        smooth = np.convolve(y, np.ones(k) / k, mode="valid")
        ax.plot(x[k - 1:], smooth, color=TEXT_2, linewidth=2, label=f"{k}-iteration mean")
    for it, text in setting_changes(run):
        mark(ax, it, text)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    style(ax, "Training games: win rate per PPO iteration (sampled actions)", "PPO iteration", "win rate")
    ax.legend(frameon=False, labelcolor=TEXT_2, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / filename, dpi=150)
    plt.close(fig)


def curriculum_plot(run: Path, out: Path, filename: str = "curriculum.png", target: float = 0.7) -> None:
    """Each deck's win rate in its focus games, per iteration, with the opponent it played; a deck is done when
    its 3-iteration average against Hard reaches the target."""
    rows = [r for r in read_jsonl(run / "metrics.jsonl") if r.get("curriculum")]
    if not rows:
        return
    decks = list(dict.fromkeys(f["deck"] for r in rows for f in r["curriculum"]["focus"]))
    colors = list(SERIES.values()) + ["#c2185b", "#6d6d6d", "#8a6d1d", "#00838f"]
    fig, ax = plt.subplots(figsize=(8, 4), facecolor=SURFACE)
    for i, deck in enumerate(decks):
        pts = [(r["iteration"], f["win_rate"], f["opponent"]) for r in rows for f in r["curriculum"]["focus"]
               if f["deck"] == deck and f["win_rate"] is not None]
        color = colors[i % len(colors)]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, linewidth=2, label=deck)
        hard = [p for p in pts if p[2] == "Hard"]
        ax.scatter([p[0] for p in hard], [p[1] for p in hard], s=14, color=color, zorder=3)
    ax.axhline(target, color=TEXT_2, linewidth=1, linestyle="--")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    style(ax, "Deck curriculum: win rate of the focus decks (dots: against Hard)", "PPO iteration", "win rate")
    ax.legend(frameon=False, labelcolor=TEXT_2, loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / filename, dpi=150)
    plt.close(fig)


def calibration_plot(fit_path: Path, out: Path) -> None:
    """Reliability on held-out games, before and after Platt scaling (from scripts/calibrate.py)."""
    if not fit_path or not fit_path.exists():
        return
    fit = json.loads(fit_path.read_text())["first_decision_per_turn"]
    fig, ax = plt.subplots(figsize=(5.5, 5.5), facecolor=SURFACE)
    ax.plot([0, 1], [0, 1], color=TEXT_2, linewidth=1, linestyle=(0, (4, 4)), label="perfect calibration")
    for key, label, color in (("raw", "value head", SERIES["VeryEasy"]),
                              ("scaled", "after Platt scaling", SERIES["Easy"])):
        cal = fit[key]
        table = [t for t in cal["reliability"] if t["n"] >= 20]
        ax.plot([t["predicted"] for t in table], [t["actual"] for t in table], color=color, linewidth=2,
                marker="o", markersize=6, label=f"{label} (Brier {cal['brier']:.3f}, ECE {cal['ece']:.3f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    style(ax, "Predicted vs actual win rate (held-out games)", "predicted P(win), first decision of each turn",
          "actual win rate", integer_x=False)
    ax.legend(frameon=False, labelcolor=TEXT_2, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "calibration.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/rl")
    ap.add_argument("--calibration", default="results/calibration_fit.json")
    ap.add_argument("--out", default="results")
    ap.add_argument("--prefix", default="", help="prefix for output file names (e.g. multi5_)")
    ap.add_argument("--held-out", nargs="*", default=[], help="eval decks the run never trained on")
    ap.add_argument("--opponent", help="multi-deck runs: plot evals against this AI (default: the latest eval's)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    learning_curve(Path(args.run), out, f"{args.prefix}learning_curve.png", tuple(args.held_out), args.opponent)
    training_curve(Path(args.run), out, f"{args.prefix}training_win_rate.png")
    curriculum_plot(Path(args.run), out, f"{args.prefix}curriculum.png")
    calibration_plot(Path(args.calibration), out)
    print("wrote plots to", out, file=sys.stderr)


if __name__ == "__main__":
    main()
