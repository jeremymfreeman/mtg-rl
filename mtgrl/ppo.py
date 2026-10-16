"""PPO update for Scry on games played against the built-in AI.

Reward is only the game result (+1 win, -1 loss, 0 draw), so the value head stays an honest P(win).
Advantages use GAE over the agent's own decisions (opponent moves happen in between and are part of the
environment). The value head is trained on the final outcome (Monte Carlo target) or on the TD(lambda) return,
which blends the outcome with the value predicted at later decisions. The outcome target lets the value head
memorize each game in the batch; the lambda return varies within a game and is less noisy.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from mtgrl.model import budget_batches, collate
from mtgrl.play import GameResult


@dataclass
class PPOConfig:
    lr: float = 1e-4
    epochs: int = 3
    minibatch: int = 512
    clip: float = 0.2
    gae_lambda: float = 0.95
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 1.0
    value_target: str = "outcome"  # "outcome" (Monte Carlo) or "lambda" (TD(lambda) return)


def advantages(result: GameResult, lam: float) -> list[float]:
    """GAE over one game's recorded decisions, with values mapped from P(win) to [-1, 1]."""
    values = [2 * s.value - 1 for s in result.steps]
    final = 2 * result.outcome - 1
    adv, running = [0.0] * len(values), 0.0
    for t in reversed(range(len(values))):
        next_value = values[t + 1] if t + 1 < len(values) else 0.0
        reward = final if t == len(values) - 1 else 0.0
        running = reward + next_value - values[t] + lam * running
        adv[t] = running
    return adv


def value_targets(result: GameResult, adv: list[float], mode: str) -> list[float]:
    """P(win) targets for the value head. The lambda return is advantage + value on the [-1, 1] scale, which is
    value + advantage / 2 as a probability."""
    if mode == "outcome":
        return [float(result.outcome)] * len(adv)
    return [min(1.0, max(0.0, s.value + a / 2)) for s, a in zip(result.steps, adv)]


def update(model, opt, results: list[GameResult], cfg: PPOConfig, device) -> dict:
    items = []
    for r in results:
        adv = advantages(r, cfg.gae_lambda)
        for step, a, target in zip(r.steps, adv, value_targets(r, adv, cfg.value_target)):
            items.append((step.decision, step.action, step.logp, a, target))
    if not items:
        return {}
    adv = np.array([it[3] for it in items], np.float32)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    items = [(d, a, lp, float(x), o) for (d, a, lp, _, o), x in zip(items, adv)]

    model.train()
    stats = {"policy_loss": [], "value_loss": [], "entropy": [], "clip_frac": [], "approx_kl": []}
    for _ in range(cfg.epochs):
        random.shuffle(items)
        for i in range(0, len(items), cfg.minibatch):
            chunk = items[i:i + cfg.minibatch]
            opt.zero_grad(set_to_none=True)
            sums = dict.fromkeys(stats, 0.0)
            for sub in budget_batches(chunk):  # gradient accumulation over width-bounded sub-batches
                b = collate([c[0] for c in sub], device)
                action = torch.tensor([c[1] for c in sub], device=device)
                old_logp = torch.tensor([c[2] for c in sub], device=device)
                advantage = torch.tensor([c[3] for c in sub], device=device)
                outcome = torch.tensor([c[4] for c in sub], device=device, dtype=torch.float32)

                logits, v = model(b)
                logp_all = F.log_softmax(logits, -1)
                logp = logp_all.gather(1, action[:, None]).squeeze(1)
                ratio = torch.exp(logp - old_logp)
                pg = -torch.min(ratio * advantage, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * advantage).sum()
                # Padding actions have log-prob -inf; zero them first (a torch.where after the product would
                # still backpropagate NaN through the unselected branch).
                probs = logp_all.exp()
                entropy = -(probs * logp_all.masked_fill(~b["act_mask"], 0.0)).sum(-1).sum()
                value_loss = F.binary_cross_entropy_with_logits(v, outcome, reduction="sum")
                loss = (pg + cfg.value_coef * value_loss - cfg.entropy_coef * entropy) / len(chunk)
                loss.backward()

                sums["policy_loss"] += pg.item()
                sums["value_loss"] += value_loss.item()
                sums["entropy"] += entropy.item()
                sums["clip_frac"] += ((ratio - 1).abs() > cfg.clip).float().sum().item()
                sums["approx_kl"] += (old_logp - logp).sum().item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            opt.step()
            for k, total in sums.items():
                stats[k].append(total / len(chunk))
    model.eval()
    if torch.cuda.is_available():
        # Hand cached blocks back to the driver: on Windows, GPU memory a process holds also counts against
        # system commit, and the cache otherwise stays at the update's peak through the next iteration's games.
        torch.cuda.empty_cache()
    return {k: float(np.mean(v)) for k, v in stats.items()} | {"decisions": len(items)}
