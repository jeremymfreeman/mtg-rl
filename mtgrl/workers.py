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


def subset_card_db(decks) -> str:
    """Path to a card-data.json with only these decks' cards (built on first use, cached under runs/cards/)."""
    import hashlib

    from mtgrl.engine import REPO_ROOT, meta_decks, write_subset_db

    names = sorted(set(decks))
    key = hashlib.sha1("|".join(names).encode()).hexdigest()[:10]
    path = REPO_ROOT / "runs" / "cards" / key / "card-data.json"
    if not path.exists():
        all_decks = meta_decks()
        write_subset_db({c for d in names for c in all_decks[d]}, path)
        (path.parent / "decks.txt").write_text("\n".join(names))
    return str(path)


def mirror_card_db() -> str:
    """Card database for the Mono-Green mirror."""
    from mtgrl.play import MIRROR_DECK

    return subset_card_db([MIRROR_DECK])


def _game(task: dict):
    from mtgrl.play import MIRROR_DECK, deck_game

    return deck_game(task["seed"], *task.get("decks", [MIRROR_DECK, MIRROR_DECK]))


def make_pool(workers: int = DEFAULT_WORKERS, card_db: str | None = None) -> ProcessPoolExecutor:
    """Worker pool. Pass `card_db=mirror_card_db()` to keep each worker small (~50 MB instead of ~1 GB)."""
    return ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=_init,
                               initargs=(card_db,))


def vs_engine(task: dict):
    """task: agent ("net" | "random" | "mc"), checkpoint, seed, seat, opponent, sample, keep_steps, mc options."""
    from mtgrl.play import flat_mc_policy, net_policy, play_vs_engine, random_policy

    rng = random.Random(task["seed"] * 7919 + 1)
    kind = task.get("agent", "net")
    if kind == "net":
        policy = net_policy(_model(task["checkpoint"]), sample=task.get("sample", True), rng=rng)
    elif kind == "mc":
        policy = flat_mc_policy(task.get("worlds", 4), task.get("playout_actions", 150), rng)
    else:
        policy = random_policy(rng)
    result = play_vs_engine(_game(task), policy, task["seat"], task["opponent"], task["seed"])
    result.decks = task.get("decks")
    if not task.get("keep_steps", False):
        for s in result.steps:  # keep predicted values (for calibration), drop the model inputs
            s.decision = None
    return result


def engine_vs_engine(task: dict):
    """Built-in AI vs built-in AI (difficulties p0, p1). Returns (winner, turns)."""
    game = _game(task)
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
    from mtgrl.play import teacher_game

    samples, winner = teacher_game(_game(task), task["difficulty"])
    out = []
    for seat, decision, idx in samples:
        outcome = 0.5 if winner is None else float(winner == seat)
        out.append((decision, idx, outcome))
    return out, winner
