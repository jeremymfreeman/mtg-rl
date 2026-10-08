"""Run games in parallel: one process per core, each with its own card database and model copy.

Workers reload the model only when the checkpoint file changes, so the learner just overwrites `latest.pt`
and the next batch of games picks it up.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

DEFAULT_WORKERS = max(1, (os.cpu_count() or 2) - 2)

_models: dict[str, tuple[float, object]] = {}


def _init(card_db: str | None = None) -> None:
    if card_db:
        os.environ["MTGRL_CARD_DB"] = card_db
    from mtgrl.engine import load_db

    load_db()


def _model(path: str):
    import torch

    from mtgrl.model import load

    torch.set_num_threads(1)
    mtime = Path(path).stat().st_mtime
    cached = _models.get(path)
    if cached is None or cached[0] != mtime:
        model, _ = load(path)
        model.eval()
        _models[path] = (mtime, model)
    return _models[path][1]


def mirror_card_db() -> str:
    """Path to a card-data.json with only the mirror deck's cards (built on first use)."""
    from mtgrl.engine import REPO_ROOT, meta_decks, write_subset_db
    from mtgrl.play import MIRROR_DECK

    path = REPO_ROOT / "runs" / "cards" / "card-data.json"
    if not path.exists():
        write_subset_db(set(meta_decks()[MIRROR_DECK]), path)
    return str(path)


def make_pool(workers: int = DEFAULT_WORKERS, card_db: str | None = None) -> ProcessPoolExecutor:
    """Worker pool. Pass `card_db=mirror_card_db()` to keep each worker small (~50 MB instead of ~1 GB)."""
    return ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=_init,
                               initargs=(card_db,))


def vs_engine(task: dict):
    """task: agent ("net" | "random" | "mc"), checkpoint, seed, seat, opponent, sample, keep_steps, mc options."""
    from mtgrl.play import flat_mc_policy, mirror_game, net_policy, play_vs_engine, random_policy

    rng = random.Random(task["seed"] * 7919 + 1)
    kind = task.get("agent", "net")
    if kind == "net":
        policy = net_policy(_model(task["checkpoint"]), sample=task.get("sample", True), rng=rng)
    elif kind == "mc":
        policy = flat_mc_policy(task.get("worlds", 4), task.get("playout_actions", 150), rng)
    else:
        policy = random_policy(rng)
    result = play_vs_engine(mirror_game(task["seed"]), policy, task["seat"], task["opponent"], task["seed"])
    if not task.get("keep_steps", False):
        for s in result.steps:  # keep predicted values (for calibration), drop the model inputs
            s.decision = None
    return result


def engine_vs_engine(task: dict):
    """Built-in AI vs built-in AI (difficulties p0, p1). Returns (winner, turns)."""
    from mtgrl.play import mirror_game

    game = mirror_game(task["seed"])
    for _ in range(200):
        if game.is_terminal() or game.turn() > 60:
            break
        seat = game.acting_player()
        if seat is None:
            break
        try:
            game.run_ai([seat], task["p0"] if seat == 0 else task["p1"], max_actions=1000)
        except RuntimeError:
            break
    return game.winner(), game.turn()


def teacher(task: dict):
    """Imitation data from one engine-vs-engine game: [(decision, chosen index, outcome for that seat)]."""
    from mtgrl.play import mirror_game, teacher_game

    samples, winner = teacher_game(mirror_game(task["seed"]), task["difficulty"])
    out = []
    for seat, decision, idx in samples:
        outcome = 0.5 if winner is None else float(winner == seat)
        out.append((decision, idx, outcome))
    return out, winner
