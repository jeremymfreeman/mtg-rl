"""Supervised warm start: learn the built-in AI's choices (policy) and who went on to win (value).

    python scripts/train_imitation.py --data runs/imitation/easy.pkl --out runs/imitation/model.pt
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from mtgrl.metrics import calibration  # noqa: E402
from mtgrl.model import ModelConfig, Scry, budget_batches, collate, save  # noqa: E402


def batches(items, size, shuffle, rng):
    order = list(range(len(items)))
    if shuffle:
        rng.shuffle(order)
    for i in range(0, len(order), size):
        yield [items[j] for j in order[i:i + size]]


@torch.no_grad()
def evaluate(model, items, device, size=1024):
    model.eval()
    correct, preds, outcomes, loss = 0, [], [], 0.0
    for chunk in budget_batches(items):
        b = collate([d for d, _, _ in chunk], device)
        target = torch.tensor([a for _, a, _ in chunk], device=device)
        logits, v = model(b)
        loss += F.cross_entropy(logits, target, reduction="sum").item()
        correct += (logits.argmax(-1) == target).sum().item()
        preds.extend(torch.sigmoid(v).cpu().tolist())
        outcomes.extend(o for _, _, o in chunk)
    model.train()
    cal = calibration(np.array(preds), np.array(outcomes))
    return {"policy_loss": loss / len(items), "top1": correct / len(items), "value_brier": cal["brier"],
            "value_log_loss": cal["log_loss"], "value_ece": cal["ece"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["runs/imitation/easy.pkl"])
    ap.add_argument("--out", default="runs/imitation/model.pt")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--card-features", choices=["vectors", "hash"], default="vectors",
                    help="vectors: cards described by data/card_vectors.npz; hash: one learned embedding per name")
    ap.add_argument("--id-dropout", type=float, default=0.5)
    ap.add_argument("--d-model", type=int, default=128, help="network width")
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff", type=int, default=256, help="feed-forward width inside each layer")
    ap.add_argument("--dropout", type=float, default=0.0)
    args = ap.parse_args()

    rng = random.Random(0)
    train, val = [], []
    for path in args.data:
        with open(path, "rb") as f:
            data = pickle.load(f)
        if "game_ids" in data:  # hold out whole games, so the value head can't memorize a game's outcome
            games = sorted(set(data["game_ids"]))
            held_out = set(rng.sample(games, max(1, len(games) // 20)))
            for item, g in zip(data["samples"], data["game_ids"]):
                (val if g in held_out else train).append(item)
        else:  # older data without game ids: split by decision (value metrics will be optimistic)
            items = data["samples"]
            rng.shuffle(items)
            n_val = max(1000, len(items) // 20)
            val.extend(items[:n_val])
            train.extend(items[n_val:])
    rng.shuffle(train)
    print(f"{len(train)} train / {len(val)} val decisions", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Scry(ModelConfig(d_model=args.d_model, layers=args.layers, heads=args.heads, ff=args.ff,
                             dropout=args.dropout, card_features=args.card_features,
                             id_dropout=args.id_dropout)).to(device)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters "
          f"({sum(p.numel() for p in model.encoder.parameters()):,} in the transformer)", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(train) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)

    def score(row):  # validation loss of the training objective, on held-out games
        return row["policy_loss"] + args.value_weight * row["value_log_loss"]

    history = [{"epoch": 0, **evaluate(model, val, device)}]
    print(history[-1], flush=True)
    best_epoch, best_state = 0, None
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        for chunk in batches(train, args.batch, True, rng):
            opt.zero_grad(set_to_none=True)
            for sub in budget_batches(chunk):  # gradient accumulation over width-bounded sub-batches
                b = collate([d for d, _, _ in sub], device)
                target = torch.tensor([a for _, a, _ in sub], device=device)
                outcome = torch.tensor([o for _, _, o in sub], device=device, dtype=torch.float32)
                logits, v = model(b)
                loss = (F.cross_entropy(logits, target, reduction="sum") + args.value_weight
                        * F.binary_cross_entropy_with_logits(v, outcome, reduction="sum")) / len(chunk)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        history.append({"epoch": epoch, "seconds": round(time.time() - start), **evaluate(model, val, device)})
        print(history[-1], flush=True)
        # Keep the best epoch, not the last: the value head starts memorizing training games' outcomes.
        if best_state is None or score(history[-1]) < score(history[best_epoch]):
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"best epoch {best_epoch}: {history[best_epoch]}", flush=True)
    save(model.cpu(), out, stage="imitation", history=history, best_epoch=best_epoch)
    out.with_suffix(".json").write_text(json.dumps(history, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
