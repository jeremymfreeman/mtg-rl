"""Run games in parallel: one process per core, each with its own card database and model copy.

Workers reload the model only when the checkpoint file changes, so the learner just overwrites `latest.pt`
and the next batch of games picks it up.

Every game has a wall-clock timeout. Some deck combinations hit engine bugs that loop forever inside a single
engine call; the pool (pebble) kills that worker, starts a fresh one, and the game is reported as failed.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import random
import sys
import threading
import time
from concurrent.futures import as_completed
from pathlib import Path

from pebble import ProcessPool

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


CPU_ENV = Path(__file__).resolve().parent.parent / ".venv-cpu"


def _workers_import_from(env: Path) -> None:
    """Make spawned workers import packages from the virtualenv `env` instead of ours. A spawned process takes
    the parent's sys.path (multiprocessing sends it along before the child imports anything), so swap our
    site-packages for env's in what is sent."""
    import multiprocessing.spawn as spawn
    import sysconfig

    ours = os.path.normcase(sysconfig.get_paths()["purelib"])
    theirs = sysconfig.get_paths(vars={"base": str(env), "platbase": str(env)})["purelib"]  # Lib/ or lib/pythonX.Y/
    original = getattr(spawn.get_preparation_data, "__wrapped__", spawn.get_preparation_data)

    def get_preparation_data(name):
        data = original(name)
        data["sys_path"] = [theirs if os.path.normcase(p) == ours else p for p in data["sys_path"]]
        return data

    get_preparation_data.__wrapped__ = original
    spawn.get_preparation_data = get_preparation_data


def make_pool(workers: int = DEFAULT_WORKERS, card_db: str | None = None) -> ProcessPool:
    """Worker pool. Pass a `subset_card_db(...)` path to keep each worker's card database small.

    Workers only run the model on the CPU, so when `.venv-cpu` exists (CPU-only torch, see README) they import
    from it: the CUDA build of torch commits ~850 MB per process for libraries a worker never uses. Set
    MTGRL_WORKER_ENV to another virtualenv, or to an empty string to use our own. Workers also get a
    single-threaded OpenBLAS, which otherwise commits ~500 MB per process (a buffer per core).
    Together: ~1.5 GB -> ~0.4 GB per worker."""
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # read by each worker at numpy import (inherited env)
    env = os.environ.get("MTGRL_WORKER_ENV", str(CPU_ENV) if CPU_ENV.exists() else "")
    if env:
        _workers_import_from(Path(env))
    _start_memory_guard(float(os.environ.get("MTGRL_WORKER_MEMORY_GB", 3)))
    return ProcessPool(max_workers=workers, initializer=_init, initargs=(card_db,), context=mp.get_context("spawn"))


_guard: threading.Thread | None = None


def _start_memory_guard(limit_gb: float) -> None:
    """Kill any worker whose memory passes `limit_gb` (the pool reports its game as failed and starts a new
    worker). Some games loop inside the engine, e.g. a sacrifice loop in the AI's search, and grew a worker to
    8.5 GB in 6 minutes, well inside the game timeout. Runs in the parent: a worker stuck in engine code can't
    watch itself. Normal workers use 0.4-0.7 GB."""
    global _guard
    if _guard is not None:
        return
    import psutil

    limit = limit_gb * 2**30

    def watch():
        me = psutil.Process()
        while True:
            time.sleep(2)
            for child in me.children(recursive=True):
                try:
                    info = child.memory_info()
                    used = getattr(info, "private", info.rss)  # private: Windows commit; rss elsewhere
                    if used > limit:
                        child.kill()
                        print(f"killed worker {child.pid} at {used / 2**30:.1f} GB (limit {limit_gb} GB)",
                              file=sys.stderr, flush=True)
                except psutil.Error:
                    pass

    _guard = threading.Thread(target=watch, name="worker-memory-guard", daemon=True)
    _guard.start()


def iter_tasks(pool: ProcessPool, fn, tasks: list[dict], timeout: float = 900):
    """Yield (task index, result) as games finish. The result is None if the game ran past `timeout` seconds
    (its worker is killed and replaced) or the worker died. A task's own "timeout" replaces `timeout` for it."""
    futures = {pool.schedule(fn, args=[task], timeout=task.get("timeout", timeout)): i for i, task in enumerate(tasks)}
    for future in as_completed(futures):
        i = futures[future]
        try:
            yield i, future.result()
        except Exception as e:  # noqa: BLE001  (timeout, crashed worker, engine panic that escaped a loop)
            task = {k: v for k, v in tasks[i].items() if k not in ("checkpoint",)}
            print(f"game failed ({type(e).__name__}: {str(e)[:120]}): {task}", file=sys.stderr, flush=True)
            yield i, None


def game_timeout(opponent: str | None) -> float:
    """Seconds before a game counts as hung: the Hard/VeryHard AI search is ~10x slower than Easy."""
    return 1800 if opponent in ("Hard", "VeryHard") else 600


def run_tasks(pool: ProcessPool, fn, tasks: list[dict], timeout: float = 900) -> list:
    """Like pool.map: results in task order, None for games that hung or crashed."""
    out = [None] * len(tasks)
    for i, result in iter_tasks(pool, fn, tasks, timeout):
        out[i] = result
    return out


def vs_engine(task: dict):
    """task: agent ("net" | "search" | "random" | "mc"), checkpoint, seed, seat, opponent, sample, keep_steps,
    build_combat (False: attacks and blocks only from the engine's list), mc options, search options
    (SearchConfig fields)."""
    from mtgrl.play import flat_mc_policy, net_policy, play_vs_engine, random_policy

    start = time.time()
    rng = random.Random(task["seed"] * 7919 + 1)
    kind = task.get("agent", "net")
    if kind == "net":
        policy = net_policy(_model(task["checkpoint"]), sample=task.get("sample", True), rng=rng)
    elif kind == "search":
        from mtgrl.search import SearchConfig, search_policy

        policy = search_policy(_model(task["checkpoint"]), SearchConfig(**task.get("search", {})), rng)
    elif kind == "mc":
        policy = flat_mc_policy(task.get("worlds", 4), task.get("playout_actions", 150), rng)
    else:
        policy = random_policy(rng)
    result = play_vs_engine(_game(task), policy, task["seat"], task["opponent"], task["seed"],
                            task.get("build_combat", True))
    result.decks = task.get("decks")
    result.seconds = time.time() - start
    result.agent = kind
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


def combat_lessons(task: dict):
    """task: checkpoint, seed, seat, opponent, teacher, decks. Lessons in building attacks and blocks from one
    game (mtgrl.play.combat_lesson_game): ([(decision, option to pick)], [other decisions])."""
    from mtgrl.play import combat_lesson_game, net_policy

    rng = random.Random(task["seed"] * 7919 + 1)
    policy = net_policy(_model(task["checkpoint"]), sample=True, rng=rng)
    return combat_lesson_game(_game(task), policy, task["seat"], task["opponent"], task["teacher"], rng,
                              task.get("keep", 0.25))
