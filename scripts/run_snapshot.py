"""Move the multi-deck run between machines through git. `export` packs its checkpoint, optimizer and curriculum
state into checkpoints/multi5/ (gzipped, ~13 MB); `restore` unpacks them into runs/multi5/rl_vectors/ so
`train_rl.py @scripts/multi5.args --resume` continues where the run stopped.

    python scripts/run_snapshot.py export                  # after a run; then commit checkpoints/ and results/
    python scripts/run_snapshot.py export --extra runs/multi5/compare/oct24/iter_0522.pt   # also a reference checkpoint
    python scripts/run_snapshot.py restore                 # on a fresh clone, before resuming

The run's metrics.jsonl and evals.jsonl travel as results/multi5_rl_vectors_*.jsonl (nightly_rl.ps1 also refreshes
them): export copies them there, restore copies them back so the run's history continues.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUN = REPO / "runs" / "multi5" / "rl_vectors"
SNAP = REPO / "checkpoints" / "multi5"
LOGS = {"metrics.jsonl": REPO / "results" / "multi5_rl_vectors_metrics.jsonl",
        "evals.jsonl": REPO / "results" / "multi5_rl_vectors_evals.jsonl"}
PACKED = ["latest.pt", "optimizer.pt", "iter_0000.pt"]


def iteration(state: Path) -> int:
    return json.loads(state.read_text())["iteration"] if state.exists() else -1


def export(extra: list[str], force: bool) -> None:
    have, ours = iteration(SNAP / "state.json"), iteration(RUN / "state.json")
    if ours < 0:
        sys.exit(f"no run at {RUN}")
    if have > ours and not force:
        sys.exit(f"checkpoints/multi5 is at iteration {have}, newer than the run ({ours}); --force to replace it")
    SNAP.mkdir(parents=True, exist_ok=True)
    for src in [RUN / f for f in PACKED] + [Path(f) for f in extra]:
        with open(src, "rb") as f, gzip.GzipFile(SNAP / f"{src.name}.gz", "wb", mtime=0) as g:
            shutil.copyfileobj(f, g)
    shutil.copy(RUN / "state.json", SNAP / "state.json")
    for name, dst in LOGS.items():
        shutil.copy(RUN / name, dst)
    print(f"exported iteration {ours} to {SNAP.relative_to(REPO)}: " + ", ".join(sorted(p.name for p in SNAP.iterdir())))


def restore(force: bool) -> None:
    have, ours = iteration(SNAP / "state.json"), iteration(RUN / "state.json")
    if have < 0:
        sys.exit(f"no snapshot at {SNAP}")
    if ours >= have and not force:
        sys.exit(f"{RUN} is already at iteration {ours} (snapshot: {have}); --force to replace it")
    RUN.mkdir(parents=True, exist_ok=True)
    for src in SNAP.glob("*.pt.gz"):
        with gzip.open(src, "rb") as g, open(RUN / src.name[:-3], "wb") as f:
            shutil.copyfileobj(g, f)
    shutil.copy(SNAP / "state.json", RUN / "state.json")
    for name, src in LOGS.items():
        shutil.copy(src, RUN / name)
    print(f"restored iteration {have} to {RUN.relative_to(REPO)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("action", choices=["export", "restore"])
    ap.add_argument("--extra", nargs="*", default=[], help="export: more checkpoints to pack (e.g. a best iteration)")
    ap.add_argument("--force", action="store_true", help="replace a snapshot or run that is at a later iteration")
    args = ap.parse_args()
    export(args.extra, args.force) if args.action == "export" else restore(args.force)


if __name__ == "__main__":
    main()
