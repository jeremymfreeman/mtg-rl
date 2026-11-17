"""Teach a checkpoint to build attacks and blocks (mtgrl.play.build_declaration) from the built-in AI's.

The engine's action list only offers Scry "no creatures / one creature / all attackers" and one blocker, so
before 2026-11-17 it never declared anything else. Here Scry plays games in which every attack and block is the
built-in AI's (--teacher); each of those declarations becomes the decisions that build it one creature at a time.
The policy is trained to make those decisions, while its other decisions are held to what the starting
checkpoint does (KL to its policy on a sample of them, and its value everywhere), so only combat changes.

    python scripts/train_combat.py --init runs/multi5/rl_vectors/latest.pt --out runs/multi5/combat/model.pt \
        --games 1500 @scripts/multi5.decks

Games are held out whole for validation; the report (next to --out, .json) has how often the policy picks the
teacher's option on them before and after, and how far its other decisions moved.
"""

from __future__ import annotations

import argparse
import copy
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

from mtgrl.model import budget_batches, collate, load, save  # noqa: E402
from mtgrl.workers import DEFAULT_WORKERS, combat_lessons, make_pool, run_tasks, subset_card_db  # noqa: E402


def generate(args) -> list[tuple[list, list]]:
    tasks = [{"checkpoint": args.init, "seed": args.seed + i, "seat": i % 2, "opponent": args.opponent,
              "teacher": args.teacher, "keep": args.keep, "decks": [args.decks[i % len(args.decks)]] * 2}
             for i in range(args.games)]
    with make_pool(args.workers, subset_card_db(args.decks)) as pool:
        played = run_tasks(pool, combat_lessons, tasks, args.game_timeout)
    return [g for g in played if g is not None and (g[0] or g[1])]


def run_batches(model, ref, items, device, opt=None, kl_coef=1.0, value_coef=1.0, minibatch=512) -> dict:
    """One pass over `items` [(decision, target or -1)]. Lessons (target >= 0): cross-entropy to the target.
    Other decisions: KL from the reference policy. Everywhere: squared error to the reference P(win)."""
    totals = {"lessons": 0, "others": 0, "ce": 0.0, "top1": 0.0, "ref_top1": 0.0, "kl": 0.0, "same_move": 0.0,
              "value_mse": 0.0}
    order = list(items)
    if opt is not None:
        random.shuffle(order)
    for start in range(0, len(order), minibatch):
        chunk = order[start:start + minibatch]
        n_lessons = max(1, sum(t >= 0 for _, t in chunk))
        n_others = max(1, sum(t < 0 for _, t in chunk))
        if opt is not None:
            opt.zero_grad(set_to_none=True)
        for sub in budget_batches(chunk):
            b = collate([d for d, _ in sub], device)
            target = torch.tensor([t for _, t in sub], device=device)
            is_lesson = target >= 0
            with torch.no_grad():
                ref_logits, ref_v = ref(b)
            with torch.set_grad_enabled(opt is not None):
                logits, v = model(b)
                logp = F.log_softmax(logits, -1)
                ce = -logp.gather(1, target.clamp(min=0)[:, None]).squeeze(1)[is_lesson].sum()
                ref_logp = F.log_softmax(ref_logits, -1)
                # Padding has log-prob -inf in both; zero those terms before multiplying.
                diff = (ref_logp - logp).masked_fill(~b["act_mask"], 0.0)
                kl = (ref_logp.exp() * diff).sum(-1)[~is_lesson].sum()
                mse = ((torch.sigmoid(v) - torch.sigmoid(ref_v)) ** 2).sum()
                loss = ce / n_lessons + kl_coef * kl / n_others + value_coef * mse / len(chunk)
            if opt is not None:
                loss.backward()
            totals["lessons"] += int(is_lesson.sum())
            totals["others"] += int((~is_lesson).sum())
            totals["ce"] += ce.item()
            totals["kl"] += kl.item()
            totals["value_mse"] += mse.item()
            totals["top1"] += (logits.argmax(-1) == target)[is_lesson].sum().item()
            totals["ref_top1"] += (ref_logits.argmax(-1) == target)[is_lesson].sum().item()
            totals["same_move"] += (logits.argmax(-1) == ref_logits.argmax(-1))[~is_lesson].sum().item()
        if opt is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    n, m = max(1, totals["lessons"]), max(1, totals["others"])
    return {"lessons": totals["lessons"], "others": totals["others"], "ce": totals["ce"] / n,
            "top1": totals["top1"] / n, "ref_top1": totals["ref_top1"] / n, "kl": totals["kl"] / m,
            "same_move": totals["same_move"] / m, "value_mse": totals["value_mse"] / (n + m)}


def main() -> None:
    ap = argparse.ArgumentParser(fromfile_prefix_chars="@")
    ap.add_argument("--init", required=True, help="checkpoint to teach")
    ap.add_argument("--out", required=True, help="where the taught checkpoint goes")
    ap.add_argument("--decks", nargs="+", required=True, help="decks to play (mirrors), in turn")
    ap.add_argument("--games", type=int, default=1500)
    ap.add_argument("--opponent", default="Easy", help="built-in AI level that plays the other seat")
    ap.add_argument("--teacher", default="Hard", help="built-in AI level whose attacks and blocks are taught")
    ap.add_argument("--keep", type=float, default=0.25, help="share of the policy's other decisions to keep")
    ap.add_argument("--seed", type=int, default=90_000_000)
    ap.add_argument("--game-timeout", type=float, default=180)
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    ap.add_argument("--data", help="lessons file: read if it exists, else generated and written (default: next to --out)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--kl-coef", type=float, default=2.0)
    ap.add_argument("--value-coef", type=float, default=2.0)
    ap.add_argument("--val-share", type=float, default=0.1)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = Path(args.data) if args.data else out.with_suffix(".lessons.pkl")
    if data.exists():
        games = pickle.loads(data.read_bytes())
    else:
        t0 = time.time()
        games = generate(args)
        data.write_bytes(pickle.dumps(games))
        print(f"{len(games)} of {args.games} games gave lessons in {time.time() - t0:.0f} s", flush=True)
    random.Random(0).shuffle(games)
    n_val = max(1, round(len(games) * args.val_share))
    flat = lambda gs: [(d, t) for ls, os_ in gs for d, t in ls] + [(d, -1) for ls, os_ in gs for d in os_]  # noqa: E731
    val, train = flat(games[:n_val]), flat(games[n_val:])
    print(f"train: {sum(t >= 0 for _, t in train)} lesson decisions, {sum(t < 0 for _, t in train)} others; "
          f"validation: {sum(t >= 0 for _, t in val)}, {sum(t < 0 for _, t in val)}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load(args.init, device)
    ref = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    report = {"init": args.init, "games": len(games), "teacher": args.teacher, "opponent": args.opponent,
              "decks": args.decks, "epochs": []}
    model.eval()
    before = run_batches(model, ref, val, device)
    report["before"] = before
    print("before:", json.dumps(before), flush=True)
    for epoch in range(args.epochs):
        model.train()
        tr = run_batches(model, ref, train, device, opt, args.kl_coef, args.value_coef)
        model.eval()
        va = run_batches(model, ref, val, device)
        report["epochs"].append({"train": tr, "val": va})
        print(f"epoch {epoch + 1}: train {json.dumps(tr)}\n         val {json.dumps(va)}", flush=True)
    extra = {k: v for k, v in ckpt.items() if k not in ("config", "state_dict")}
    save(model, out, **extra, combat_lessons=str(data))
    out.with_suffix(".json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
