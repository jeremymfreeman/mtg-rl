"""Play one game of Scry against the built-in AI and save it as a phase-rs replay, to watch in the browser UI.

    python scripts/watch_game.py                                  # latest multi-deck checkpoint, Izzet mirror vs Hard
    python scripts/watch_game.py --deck "Mono-Green Landfall" --opponent Easy --seed 3

Writes runs/replays/<name>.json (load it at http://localhost:5173/replay, started by scripts/run_ui.sh) and
<name>.html, a list of Scry's decisions: what it chose, the runner-up moves and its predicted P(win). The
"replay step" column is the position to scrub to in the viewer. Scry plays seat 0 unless --seat says otherwise.
Plays greedily like the evals unless --sample.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import random
import sys
import time
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from mtgrl.engine import load_db  # noqa: E402
from mtgrl.features import encode_decision  # noqa: E402
from mtgrl.model import load, policy_value  # noqa: E402
from mtgrl.play import Step, deck_game, play_vs_engine  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ID_KEYS = ("Object", "attackers", "blockers", "cards", "objects")


def describe(action: str, objects: dict, seat: int) -> str:
    """An action's JSON with object ids replaced by card names and players by "Scry" / "opponent"."""
    a = json.loads(action)

    def walk(x, key=""):
        if isinstance(x, dict):
            if set(x) == {"Player"}:
                return "Scry" if x["Player"] == seat else "opponent"
            return {k: walk(v, k) for k, v in x.items()
                    if k != "card_id" and v != [] and v != {"type": "Auto"}}  # card_id repeats object_id
        if isinstance(x, list):
            return [walk(v, key) for v in x]
        named = key in ID_KEYS or "id" in key.lower() or "target" in key.lower()
        if named and isinstance(x, int) and str(x) in objects:
            return objects[str(x)]["name"]
        return x

    data = a.get("data")
    return a["type"] + ("" if data is None else " " + json.dumps(walk(data), separators=(", ", ": ")))


def watching_policy(model, sample: bool, rng: random.Random, log: list):
    """Scry's policy (as in net_policy), noting each decision for the trace."""

    def act(game, seat, banned):
        decision = encode_decision(game, seat)
        if banned:
            decision.meta["banned"] = sorted(banned)
        probs, value = policy_value(model, decision, banned)
        idx = rng.choices(range(len(probs)), weights=probs)[0] if sample else int(np.argmax(probs))
        objects = json.loads(game.state_json())["objects"]
        actions = game.legal_actions()
        top = sorted(range(len(probs)), key=lambda i: -probs[i])[:4]
        log.append({
            "step": game.replay_len(), "turn": game.turn(), "waiting": game.waiting_for(), "value": value,
            "chosen": describe(actions[idx], objects, seat), "p": float(probs[idx]), "options": len(actions),
            "hidden": len(banned),
            "others": [(describe(actions[i], objects, seat), float(probs[i])) for i in top if i != idx][:3],
        })
        return idx, Step(decision, idx, math.log(max(probs[idx], 1e-12)), value, game.turn())

    return act


def write_trace(path: Path, title: str, summary: str, log: list) -> None:
    rows = []
    for d in log:
        others = "<br>".join(f"{html.escape(a)} <span class=p>{p:.0%}</span>" for a, p in d["others"])
        hidden = f" ({d['hidden']} hidden)" if d["hidden"] else ""
        rows.append(
            f"<tr><td>{d['step']}</td><td>{d['turn']}</td><td>{html.escape(d['waiting'])}</td>"
            f"<td class=num>{d['value']:.0%}</td><td><b>{html.escape(d['chosen'])}</b> <span class=p>{d['p']:.0%}</span>"
            f"</td><td>{d['options']}{hidden}</td><td class=alt>{others}</td></tr>")
    path.write_text(f"""<!doctype html><html><head><meta charset=utf-8><title>{html.escape(title)}</title><style>
:root {{ --bg:#fff; --fg:#1b1f24; --muted:#5d6670; --line:#d9dee3; --head:#f3f5f7; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#16191d; --fg:#e6e9ec; --muted:#9aa4ae; --line:#2e343b; --head:#1f2328; }} }}
body {{ background:var(--bg); color:var(--fg); font:14px/1.45 system-ui, sans-serif; margin:16px; }}
table {{ border-collapse:collapse; width:100%; }} th, td {{ border-bottom:1px solid var(--line); padding:4px 8px;
text-align:left; vertical-align:top; }} th {{ background:var(--head); position:sticky; top:0; }}
.num {{ text-align:right; font-variant-numeric:tabular-nums; }} .p, .alt {{ color:var(--muted); }}
td {{ word-break:break-word; }}
</style></head><body><h1>{html.escape(title)}</h1><p>{html.escape(summary)}</p>
<table><tr><th>Replay step</th><th>Turn</th><th>Decision</th><th>P(win)</th><th>Scry chose</th><th>Options</th>
<th>Runners-up</th></tr>{''.join(rows)}</table></body></html>""", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="runs/multi5/rl_vectors/latest.pt")
    ap.add_argument("--deck", default="Izzet Spellementals")
    ap.add_argument("--opponent-deck", help="defaults to a mirror")
    ap.add_argument("--opponent", default="Hard")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seat", type=int, default=0, choices=[0, 1])
    ap.add_argument("--sample", action="store_true", help="sample moves like training instead of playing greedily")
    ap.add_argument("--out", default="runs/replays")
    ap.add_argument("--no-open", action="store_true", help="don't open the decision list in the browser")
    args = ap.parse_args()

    model, ckpt = load(ROOT / args.checkpoint)
    model.eval()
    opp_deck = args.opponent_deck or args.deck
    decks = [args.deck, opp_deck] if args.seat == 0 else [opp_deck, args.deck]
    game = deck_game(args.seed, *decks)
    game.record_replay()

    log: list = []
    t0 = time.time()
    print(f"Scry (iteration {ckpt.get('iteration', '?')}, seat {args.seat}, {args.deck}) vs {args.opponent} "
          f"({opp_deck}), seed {args.seed}...")
    policy = watching_policy(model, args.sample, random.Random(args.seed), log)
    result = play_vs_engine(game, policy, args.seat, args.opponent, args.seed)

    if result.engine_error:
        outcome = "engine error (game dropped in training/evals)"
    elif result.aborted:
        outcome = "aborted (decision or turn cap)"
    elif result.winner is None:
        outcome = "draw"
    else:
        outcome = "Scry won" if result.winner == args.seat else f"{args.opponent} AI won"
    summary = (f"{outcome} on turn {result.turns}. Scry made {len(log)} decisions with more than one option "
               f"in {time.time() - t0:.0f} s. Scry is player {args.seat + 1} (seat {args.seat}).")
    print(summary)

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    name = f"{args.deck.split()[0].lower()}-vs-{args.opponent.lower()}-seed{args.seed}"
    replay_path = out / f"{name}.json"
    replay_path.write_text(game.replay_json(), encoding="utf-8")

    # The browser rebuilds the game from the recording; check that it ends where this game did.
    rebuilt = json.loads(game.replayed_state_json(load_db()))
    final = json.loads(game.state_json())
    same = all(rebuilt[k] == final[k] for k in ("turn_number", "waiting_for", "battlefield", "players"))
    print(f"replay: {replay_path} ({game.replay_len()} actions), reproduces the game: {same}")
    if not same:
        print("  differs in:", [k for k in ("turn_number", "waiting_for", "battlefield", "players")
                                if rebuilt[k] != final[k]])

    trace_path = out / f"{name}.html"
    title = f"Scry vs {args.opponent}: {args.deck}" + ("" if opp_deck == args.deck else f" vs {opp_deck}")
    write_trace(trace_path, title, summary, log)
    print(f"decisions: {trace_path}")
    if not args.no_open:
        webbrowser.open(trace_path.as_uri())


if __name__ == "__main__":
    main()
