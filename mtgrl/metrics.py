"""Win-rate confidence intervals and win-probability calibration."""

from __future__ import annotations

import math

import numpy as np


def wilson(wins: float, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """(rate, low, high) 95% Wilson interval. Draws count as half a win."""
    if n == 0:
        return 0.0, 0.0, 1.0
    p = wins / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def calibration(pred: np.ndarray, outcome: np.ndarray, bins: int = 10) -> dict:
    """Brier score, log-loss, expected calibration error and a reliability table for P(win) predictions."""
    pred = np.clip(np.asarray(pred, float), 1e-6, 1 - 1e-6)
    outcome = np.asarray(outcome, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(pred, edges) - 1, 0, bins - 1)
    table, ece = [], 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            mean_p, mean_y = float(pred[m].mean()), float(outcome[m].mean())
            ece += m.mean() * abs(mean_p - mean_y)
            table.append({"bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}", "n": int(m.sum()),
                          "predicted": round(mean_p, 3), "actual": round(mean_y, 3)})
    return {
        "n": int(len(pred)),
        "brier": float(np.mean((pred - outcome) ** 2)),
        "log_loss": float(-np.mean(outcome * np.log(pred) + (1 - outcome) * np.log(1 - pred))),
        "ece": float(ece),
        "base_rate_brier": float(np.mean((outcome.mean() - outcome) ** 2)),
        "reliability": table,
    }
