"""Fit Platt scaling to the value head's P(win) and check it on held-out games.

Reads the raw predictions that `scripts/evaluate.py --out X.json` saves as X.npz. Games are split in half
(even/odd), the scale is fit on one half and scored on the other, so the "after" numbers are honest.

    python scripts/calibrate.py --raw results/snapshot_eval.npz --out results/calibration_fit.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from mtgrl.metrics import calibration  # noqa: E402


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit_platt(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """a, b such that sigmoid(a * logit(p) + b) is calibrated (logistic regression on one feature)."""
    x = torch.tensor(logit(p), dtype=torch.float64)
    t = torch.tensor(y, dtype=torch.float64)
    a = torch.ones((), dtype=torch.float64, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([a, b], max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(a * x + b, t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(a.detach()), float(b.detach())


def first_per_turn(rows: np.ndarray) -> np.ndarray:
    keep = np.ones(len(rows), bool)
    keep[1:] = (rows[1:, 0] != rows[:-1, 0]) | (rows[1:, 1] != rows[:-1, 1])
    return rows[keep]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/snapshot_eval.npz")
    ap.add_argument("--out", default="results/calibration_fit.json")
    args = ap.parse_args()

    data = np.load(args.raw)
    rows = np.concatenate([np.column_stack([data[k][:, 0] + 10_000 * i, data[k][:, 1:]])
                           for i, k in enumerate(data.files)])  # game ids made unique across opponents
    fit, test = rows[rows[:, 0] % 2 == 0], rows[rows[:, 0] % 2 == 1]
    a, b = fit_platt(fit[:, 2], fit[:, 3])
    scaled = lambda p: 1 / (1 + np.exp(-(a * logit(p) + b)))  # noqa: E731

    report = {"opponents": data.files, "platt_a": a, "platt_b": b, "fit_decisions": int(len(fit)),
              "test_decisions": int(len(test))}
    for name, subset in (("every_decision", test), ("first_decision_per_turn", first_per_turn(test))):
        report[name] = {"raw": calibration(subset[:, 2], subset[:, 3]),
                        "scaled": calibration(scaled(subset[:, 2]), subset[:, 3])}
        r, s = report[name]["raw"], report[name]["scaled"]
        print(f"{name}: brier {r['brier']:.3f} -> {s['brier']:.3f}, ece {r['ece']:.3f} -> {s['ece']:.3f} "
              f"(base rate brier {r['base_rate_brier']:.3f}, n {r['n']})")
    print(f"platt scaling: a={a:.3f}, b={b:.3f}")
    Path(args.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
