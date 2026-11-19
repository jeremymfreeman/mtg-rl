"""Reinforcement learning against the built-in AI (Mono-Green mirror).

Each iteration the current model plays a batch of games against the phase-rs AI, then PPO updates it from the
results. Every few iterations it is evaluated (greedy play, fixed seeds) against each AI difficulty. When its
recent win rate against the current opponent reaches --promote-at, the opponent moves up a difficulty.

With --curriculum, the decks are trained a few at a time instead (mtgrl/curriculum.py): most games go to the
focus decks, each climbing its own opponent ladder until it wins --focus-target against Hard, and the rest
review the other decks against Hard. --decks gives the order.

    python scripts/train_rl.py --init runs/imitation/model.pt --out runs/rl --hours 6
    python scripts/train_rl.py --out runs/rl --resume --hours 6
    python scripts/train_rl.py @scripts/multi5.args --resume --hours 24   # the multi-deck run; @file: one arg per line

With --search-games N, each iteration also plays N games with search on top of the network (mtgrl/search.py,
settings in --search), and the policy is trained towards search's choice at every decision that was searched
(mtgrl/ppo.py). Those games follow the same deck plan but don't count in the win rates or the curriculum.

Writes runs/rl/latest.pt, checkpoints, metrics.jsonl (one line per iteration) and evals.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from mtgrl import curriculum  # noqa: E402
from mtgrl.metrics import calibration, wilson  # noqa: E402
from mtgrl.model import load, save  # noqa: E402
from mtgrl.ppo import PPOConfig, update  # noqa: E402
from mtgrl.play import MIRROR_DECK, deck_pair  # noqa: E402
from mtgrl.workers import DEFAULT_WORKERS, game_timeout, make_pool, run_tasks, subset_card_db, vs_engine  # noqa: E402

LADDER = ["VeryEasy", "Easy", "Medium", "Hard"]
EVAL_SEED = 50_000_000


def evaluate(pool, checkpoint: str, opponent: str, games: int, deck: str = MIRROR_DECK,
             build_combat: bool = True) -> dict:
    tasks = [{"agent": "net", "checkpoint": checkpoint, "seed": EVAL_SEED + i, "seat": i % 2, "opponent": opponent,
              "sample": False, "decks": [deck, deck], "build_combat": build_combat} for i in range(games)]
    played = run_tasks(pool, vs_engine, tasks, game_timeout(opponent))
    results = [r for r in played if r is not None and not r.engine_error]
    wins = sum(r.outcome for r in results)
    rate, lo, hi = wilson(wins, len(results))
    preds = [s.value for r in results for s in r.steps]
    outs = [r.outcome for r in results for s in r.steps]
    cal = calibration(np.array(preds), np.array(outs)) if preds else {}
    return {"opponent": opponent, "deck": deck, "games": len(results), "failed": len(played) - len(results), "win_rate": rate, "ci_low": lo, "ci_high": hi,
            "combat": "built" if build_combat else "engine",
            "aborted": sum(r.aborted for r in results), "avg_turns": float(np.mean([r.turns for r in results])),
            "brier": cal.get("brier"), "ece": cal.get("ece")}


def grow_optimizer_state(opt) -> None:
    """After the model grew on load (mtgrl.model.load: new rows in the card table, new object features), pad
    the Adam moments of the parameters that grew with zeros, as if the new entries had never had a gradient."""
    for p, st in opt.state.items():
        for key in ("exp_avg", "exp_avg_sq"):
            m = st.get(key)
            if m is not None and m.shape != p.shape and m.dim() == p.dim() and all(a <= b for a, b in zip(m.shape, p.shape)):
                grown = m.new_zeros(p.shape)
                grown[tuple(slice(n) for n in m.shape)] = m
                st[key] = grown


def write_state(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(fromfile_prefix_chars="@")
    ap.add_argument("--init", default="runs/imitation/model.pt", help="starting checkpoint")
    ap.add_argument("--out", default="runs/rl")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--games-per-iter", type=int, default=224)
    ap.add_argument("--game-timeout", type=float, default=600,
                    help="seconds before a training game counts as hung (an iteration waits for its slowest game; "
                         "evals keep the longer per-opponent timeout)")
    ap.add_argument("--start-opponent", default="Easy", choices=LADDER)
    ap.add_argument("--promote-at", type=float, default=0.6)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--slow-eval-every", type=int, default=15,
                    help="iterations between evals against Medium/Hard (their games are ~5x slower)")
    ap.add_argument("--eval-games", type=int, default=140)
    ap.add_argument("--eval-opponents", nargs="+", default=["VeryEasy", "Easy", "Medium"])
    ap.add_argument("--decks", nargs="+", default=[MIRROR_DECK],
                    help="training deck pool; each game pairs two decks from it at random")
    ap.add_argument("--pairing", choices=["random", "mirror"], default="random",
                    help="random: any two training decks; mirror: a training deck against itself")
    ap.add_argument("--eval-decks", nargs="+", default=None,
                    help="evaluate in the mirror of each of these decks (default: the training decks)")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--value-target", choices=["outcome", "lambda"], default="outcome",
                    help="value head target: the game result, or the TD(lambda) return")
    ap.add_argument("--engine-combat", action="store_true",
                    help="limit attacks and blocks to the engine's action list (none / one creature / all "
                         "attackers), as before 2026-11-17, instead of building them (mtgrl/play.py)")
    ap.add_argument("--curriculum", action="store_true", help="train the decks a few at a time (see above)")
    ap.add_argument("--focus-decks", type=int, default=2, help="curriculum: decks in focus at once")
    ap.add_argument("--focus-share", type=float, default=0.75, help="curriculum: share of games for the focus decks")
    ap.add_argument("--focus-target", type=float, default=0.70,
                    help="curriculum: win rate vs Hard, averaged over 3 iterations, that finishes a focus deck")
    ap.add_argument("--review-opponents", nargs="+", default=[], choices=LADDER,
                    help="curriculum: opponents of the review games, in turn (default: all against the top one); "
                         "only the games against the top opponent count in the review win rate")
    ap.add_argument("--search-games", type=int, default=0,
                    help="games per iteration played with search, on top of --games-per-iter, to learn its choices from")
    ap.add_argument("--search", nargs="*", default=[], metavar="SETTING=VALUE",
                    help="settings of those games' search (mtgrl.search.SearchConfig), e.g. gate=0.9 turn_max=40")
    ap.add_argument("--search-opponent", default="Easy", choices=LADDER,
                    help="built-in AI those games are played against (the quicker levels leave more time to search)")
    ap.add_argument("--search-timeout", type=float, default=2400, help="seconds before a search game counts as hung")
    ap.add_argument("--search-coef", type=float, default=1.0,
                    help="weight of a searched decision's loss (cross-entropy to search's visit counts) next to a "
                         "sampled decision's PPO loss")
    ap.add_argument("--focus-max-iters", type=int, default=40,
                    help="curriculum: iterations before an unfinished focus deck is set aside for later")
    args = ap.parse_args()
    cur_cfg = curriculum.CurriculumConfig(focus=args.focus_decks, share=args.focus_share, target=args.focus_target,
                                          promote_at=args.promote_at, max_iters=args.focus_max_iters,
                                          review_opponents=tuple(args.review_opponents))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state_path, latest = out / "state.json", out / "latest.pt"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.resume and state_path.exists():
        state = json.loads(state_path.read_text())
        model, _ = load(latest, device)
    else:
        state = {"iteration": 0, "level": LADDER.index(args.start_opponent), "seed": 0, "recent": [],
                 "promotions": []}
        model, _ = load(args.init, device)
        save(model, latest, stage="rl", iteration=0)
        shutil.copy(latest, out / "iter_0000.pt")
        write_state(state_path, state)
    model.eval()
    cfg = PPOConfig(lr=args.lr, value_target=args.value_target, search_coef=args.search_coef)
    search_settings = {}
    for word in args.search:
        key, _, value = word.partition("=")
        try:
            search_settings[key] = json.loads(value)
        except json.JSONDecodeError:
            search_settings[key] = value
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.0)
    if args.resume and (out / "optimizer.pt").exists():
        opt.load_state_dict(torch.load(out / "optimizer.pt", map_location=device))
        grow_optimizer_state(opt)

    eval_decks = args.eval_decks or args.decks
    build = not args.engine_combat
    deadline = time.time() + args.hours * 3600
    recent: dict[str, float] = {}
    if args.curriculum:
        top = LADDER[-1]
        # Each deck's recent win rate against the top opponent, from the last 10 iterations that played it there:
        # it sets the level a deck starts at when it comes into focus. Review games keep it current.
        recent = state.setdefault("deck_top_rate", {})
        if not recent and (out / "metrics.jsonl").exists():
            rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()[-10:]]
            for d in args.decks:
                vals = [r["by_deck"][d] for r in rows if r.get("opponent") == top and d in r.get("by_deck", {})]
                if vals:
                    recent[d] = round(float(np.mean(vals)), 3)
        if "curriculum" not in state:
            state["curriculum"] = curriculum.new_curriculum(args.decks, recent, LADDER, cur_cfg)
        curriculum.sync(state["curriculum"], args.decks, recent, LADDER, cur_cfg)
        write_state(state_path, state)
        print("curriculum focus:", [(f["deck"], LADDER[f["level"]]) for f in state["curriculum"]["focus"]], flush=True)
    with make_pool(args.workers, subset_card_db(args.decks + eval_decks)) as pool, \
            open(out / "metrics.jsonl", "a") as metrics, open(out / "evals.jsonl", "a") as evals:
        if state["iteration"] == 0 and not state.get("initial_eval_done"):
            for opp, deck in [(o, d) for d in eval_decks for o in args.eval_opponents]:
                e = evaluate(pool, str(latest), opp, args.eval_games, deck, build) | {"iteration": 0}
                evals.write(json.dumps(e) + "\n")
                evals.flush()
                print("eval", e, flush=True)
            state["initial_eval_done"] = True
            write_state(state_path, state)

        while time.time() < deadline:
            t0 = time.time()
            if args.curriculum:
                opponent = "curriculum"
                plan = curriculum.plan_games(state["curriculum"], args.decks, args.games_per_iter, state["seed"],
                                             LADDER, cur_cfg)
                tasks = [{"agent": "net", "checkpoint": str(latest), "seed": state["seed"] + i, "seat": i % 2,
                          "opponent": opp, "sample": True, "keep_steps": True, "decks": [deck, deck],
                          "build_combat": build}
                         for i, (deck, opp) in enumerate(plan)]
            else:
                opponent = LADDER[state["level"]]
                tasks = [{"agent": "net", "checkpoint": str(latest), "seed": state["seed"] + i, "seat": i % 2,
                          "opponent": opponent, "sample": True, "keep_steps": True, "build_combat": build,
                          "decks": deck_pair(state["seed"] + i, args.decks, args.pairing == "mirror")}
                         for i in range(args.games_per_iter)]
            state["seed"] += args.games_per_iter
            if args.search_games:
                # Search games: the same mix of decks (the curriculum's plan, or the pairing), greedy by visits.
                if args.curriculum:
                    decks = [[d, d] for d, _ in curriculum.plan_games(state["curriculum"], args.decks, args.search_games,
                                                                      state["seed"], LADDER, cur_cfg)]
                else:
                    decks = [deck_pair(state["seed"] + i, args.decks, args.pairing == "mirror")
                             for i in range(args.search_games)]
                tasks += [{"agent": "search", "checkpoint": str(latest), "seed": state["seed"] + i, "seat": i % 2,
                           "opponent": args.search_opponent, "keep_steps": True, "decks": pair, "build_combat": build,
                           "search": search_settings, "timeout": args.search_timeout}
                          for i, pair in enumerate(decks)]
                state["seed"] += args.search_games
            # Longest first: an iteration waits for its slowest game, so start the decks with long games (by
            # their running average; decks not timed yet count as long) before the quick ones.
            pace = state.setdefault("deck_seconds", {})
            tasks.sort(key=lambda t: (t["agent"] != "search", -pace.get(t["decks"][0], float("inf"))))  # search games first
            timeout = min(args.game_timeout, max(game_timeout(t["opponent"]) for t in tasks))
            played = run_tasks(pool, vs_engine, tasks, timeout)
            finished = [r for r in played if r is not None and not r.engine_error]
            # Games played with search are only learned from: the win rates, the curriculum and the timings below
            # are about the network's own games.
            searched = [r for r in finished if r.agent == "search"]
            results = [r for r in finished if r.agent != "search"]
            hung = [t["decks"][0] for t, r in zip(tasks, played) if r is None]
            errors = [r.decks[0] for r in played if r is not None and r.engine_error]
            t_play = time.time() - t0
            for d in {r.decks[0] for r in results}:
                mean = float(np.mean([r.seconds for r in results if r.decks[0] == d]))
                pace[d] = round(mean if d not in pace else 0.7 * pace[d] + 0.3 * mean, 1)

            wins = sum(r.outcome for r in results)
            # Built attacks and blocks: how often Scry was asked "one more creature, or stop", and how often it
            # added one (action 0 is "stop").
            asked = [s.action > 0 for r in results for s in r.steps if s.decision.meta.get("adding")]
            preds = [s.value for r in results for s in r.steps]
            outs = [r.outcome for r in results for s in r.steps]
            stats = update(model, opt, finished, cfg, device)
            if args.search_games:
                looked = [s.search for r in searched for s in r.steps if s.search]
                stats["search"] = {"games": len(searched), "settings": search_settings, "opponent": args.search_opponent,
                                   "coef": args.search_coef,
                                   "win_rate": round(float(np.mean([r.outcome for r in searched])), 4) if searched else None,
                                   "decisions": sum(len(r.steps) for r in searched), "searched": len(looked),
                                   "changed": int(sum(not s["net_choice"] for s in looked)),
                                   "sims_mean": round(float(np.mean([s["sims"] for s in looked])), 1) if looked else None,
                                   "game_s_mean": round(float(np.mean([r.seconds for r in searched])), 1) if searched else None}
            state["iteration"] += 1
            it = state["iteration"]

            tmp = out / "latest.tmp"
            save(model, tmp, stage="rl", iteration=it, opponent=opponent)
            os.replace(tmp, latest)
            torch.save(opt.state_dict(), out / "optimizer.tmp")
            os.replace(out / "optimizer.tmp", out / "optimizer.pt")
            if it % 10 == 0:
                shutil.copy(latest, out / f"iter_{it:04d}.pt")

            win_rate = wins / max(1, len(results))
            cur_row, events = None, []
            if args.curriculum:
                cur = state["curriculum"]
                focus = {f["deck"]: LADDER[f["level"]] for f in cur["focus"]}
                # Review games against the top opponent are the ones that count (the review win rate, each
                # deck's recent rate); those against quicker opponents (--review-opponents) are extra practice.
                practice = [r for r in results if r.decks[0] not in focus and r.opponent != LADDER[-1]]
                review = [r for r in results if r.decks[0] not in focus and r.opponent == LADDER[-1]]
                for d in {r.decks[0] for r in review}:
                    rate = float(np.mean([r.outcome for r in review if r.decks[0] == d]))
                    recent[d] = round(rate if d not in recent else 0.7 * recent[d] + 0.3 * rate, 3)
                per_focus = {d: (sum(r.outcome for r in results if r.decks[0] == d),
                                 sum(1 for r in results if r.decks[0] == d)) for d in focus}
                cur_row = {"focus": [{"deck": d, "opponent": focus[d], "games": g,
                                      "win_rate": round(w / g, 3) if g else None}
                                     for d, (w, g) in per_focus.items()],
                           "review_games": len(review),
                           "review_win_rate": round(sum(r.outcome for r in review) / len(review), 4) if review else None,
                           "practice_games": len(practice),
                           "practice_win_rate": round(sum(r.outcome for r in practice) / len(practice), 4) if practice else None}
                events = curriculum.update(cur, per_focus, it, recent, LADDER, cur_cfg)
                cur_row |= {"done": len(cur["done"]), "queue": len(cur["queue"]), "events": events}
            state["recent"] = (state["recent"] + [win_rate])[-3:]
            promoted = (not args.curriculum and len(state["recent"]) == 3 and min(state["recent"]) >= args.promote_at
                        and state["level"] + 1 < len(LADDER))
            if promoted:
                state["level"] += 1
                state["recent"] = []
                state["promotions"].append({"iteration": it, "to": LADDER[state["level"]]})
            # Saved with the checkpoint, before the evals: a run stopped during evals (e.g. a shutdown) must not
            # resume as the previous iteration and repeat this one.
            write_state(state_path, state)

            row = {"iteration": it, "opponent": opponent, "games": len(results),
                   "failed": len(played) - len(finished), "win_rate": win_rate, "pool": len(args.decks),
                   "by_deck": {d: round(float(np.mean([r.outcome for r in results if r.decks[r.agent_seat] == d])), 3)
                               for d in sorted({r.decks[r.agent_seat] for r in results if r.decks})},
                   "aborted": sum(r.aborted for r in results),
                   "timeouts": {d: hung.count(d) for d in sorted(set(hung))},
                   "engine_errors": {d: errors.count(d) for d in sorted(set(errors))},
                   "avg_turns": float(np.mean([r.turns for r in results])),
                   "value_brier": float(np.mean((np.array(preds) - np.array(outs)) ** 2)) if preds else None,
                   "play_s": round(t_play), "game_s": round(sum(r.seconds for r in results)),
                   "longest_game_s": round(max((r.seconds for r in results), default=0)),
                   "total_s": round(time.time() - t0), "value_target": args.value_target,
                   "cancel_guard": True,  # games played with the CancelCast loop guard (mtgrl/play.py)
                   "combat": "built" if build else "engine",  # attacks and blocks built by the policy, or the engine's list
                   "add_decisions": len(asked), "added": int(sum(asked)),
                   **({"curriculum": cur_row} if cur_row else {}),
                   **stats}
            metrics.write(json.dumps(row) + "\n")
            metrics.flush()
            print(json.dumps(row), flush=True)

            if promoted:
                print(f"promoted to {LADDER[state['level']]} at iteration {it}", flush=True)
            for e in events:
                print(f"curriculum: {e}", flush=True)

            if it % args.eval_every == 0:
                for opp, deck in [(o, d) for d in eval_decks for o in args.eval_opponents]:
                    if opp in ("Medium", "Hard") and it % args.slow_eval_every:
                        continue
                    e = evaluate(pool, str(latest), opp, args.eval_games, deck, build) | {"iteration": it}
                    evals.write(json.dumps(e) + "\n")
                    evals.flush()
                    print("eval", e, flush=True)


if __name__ == "__main__":
    main()
