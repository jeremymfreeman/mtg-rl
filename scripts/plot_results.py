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


def learning_curve(run: Path, out: Path) -> None:
    evals = read_jsonl(run / "evals.jsonl")
    if not evals:
        return
    state = json.loads((run / "state.json").read_text()) if (run / "state.json").exists() else {}
    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=SURFACE)
    end_labels = []
    for opp, color in SERIES.items():
        rows = sorted((e for e in evals if e["opponent"] == opp), key=lambda e: e["iteration"])
        if not rows:
            continue
        x = [e["iteration"] for e in rows]
        ax.fill_between(x, [e["ci_low"] for e in rows], [e["ci_high"] for e in rows], color=color, alpha=0.12,
                        linewidth=0)
        ax.plot(x, [e["win_rate"] for e in rows], color=color, linewidth=2, marker="o", markersize=5, label=opp)
        end_labels.append([rows[-1]["win_rate"], x[-1], f"{opp} {rows[-1]['win_rate']:.0%}"])
    # Direct labels at line ends, nudged apart so they don't overlap.
    end_labels.sort()
    for i in range(1, len(end_labels)):
        end_labels[i][0] = max(end_labels[i][0], end_labels[i - 1][0] + 0.045)
    for y, x_end, text in end_labels:
        ax.annotate(text, (x_end, y), xytext=(8, 0), textcoords="offset points", va="center", color=TEXT_2,
                    fontsize=9)
    ax.axhline(0.5, color=TEXT_2, linewidth=1, linestyle=(0, (4, 4)))
    for p in state.get("promotions", []):
        ax.axvline(p["iteration"], color=GRID, linewidth=1)
        ax.annotate(f"opponent -> {p['to']}", (p["iteration"], 0.02), xytext=(3, 0), textcoords="offset points",
                    rotation=90, va="bottom", color=TEXT_2, fontsize=8)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    style(ax, "Win rate vs the built-in AI during RL (greedy play, fixed seeds, 95% CI)",
          "PPO iteration", "win rate")
    ax.legend(frameon=False, labelcolor=TEXT_2, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "learning_curve.png", dpi=150)
    plt.close(fig)


def training_curve(run: Path, out: Path) -> None:
    rows = read_jsonl(run / "metrics.jsonl")
    if not rows:
        return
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
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    style(ax, "Training games: win rate per PPO iteration (sampled actions)", "PPO iteration", "win rate")
    ax.legend(frameon=False, labelcolor=TEXT_2, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "training_win_rate.png", dpi=150)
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
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    learning_curve(Path(args.run), out)
    training_curve(Path(args.run), out)
    calibration_plot(Path(args.calibration), out)
    print("wrote plots to", out, file=sys.stderr)


if __name__ == "__main__":
    main()
