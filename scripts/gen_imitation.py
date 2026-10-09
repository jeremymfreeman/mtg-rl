"""Generate imitation data: the built-in AI plays the Mono-Green mirror against itself; every decision with more
than one legal action is saved with the AI's choice and whether that player went on to win.

    python scripts/gen_imitation.py --games 4000 --difficulty Easy --out runs/imitation/easy.pkl
    python scripts/gen_imitation.py --decks "Izzet Spellementals" "Dimir Midrange" --out runs/imitation/multi.pkl
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mtgrl.play import MIRROR_DECK, deck_pair  # noqa: E402
from mtgrl.workers import DEFAULT_WORKERS, iter_tasks, make_pool, subset_card_db, teacher  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=4000)
    ap.add_argument("--difficulty", default="Easy")
    ap.add_argument("--seed", type=int, default=1_000_000)
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    ap.add_argument("--decks", nargs="+", default=[MIRROR_DECK],
                    help="deck pool; each game pairs two decks from it at random (mirrors included)")
    ap.add_argument("--out", default="runs/imitation/easy.pkl")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tasks = [{"seed": args.seed + i, "difficulty": args.difficulty, "decks": deck_pair(args.seed + i, args.decks)}
             for i in range(args.games)]
    samples, game_ids, winners, failed, start = [], [], [], 0, time.time()
    with make_pool(args.workers, subset_card_db(args.decks)) as pool:
        for i, (game, result) in enumerate(iter_tasks(pool, teacher, tasks, timeout=300)):
            if result is None or not result[0]:  # hung, engine panic, or no finished game
                failed += 1
                continue
            game_samples, winner = result
            samples.extend(game_samples)
            game_ids.extend([game] * len(game_samples))
            winners.append(winner)
            if (i + 1) % 200 == 0:
                rate = (i + 1) / (time.time() - start)
                print(f"{i + 1}/{args.games} games, {len(samples)} samples, {failed} failed, "
                      f"{rate * 60:.0f} games/min", flush=True)
    with open(out, "wb") as f:
        pickle.dump({"difficulty": args.difficulty, "games": args.games, "samples": samples,
                     "game_ids": game_ids, "decks": args.decks}, f, protocol=5)
    print(f"wrote {len(samples)} samples from {args.games} games to {out} "
          f"(P0 wins {winners.count(0)}, P1 wins {winners.count(1)}, "
          f"other {len(winners) - winners.count(0) - winners.count(1)}, failed {failed})")


if __name__ == "__main__":
    main()
