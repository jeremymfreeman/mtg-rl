"""Scry deciding for one seat of a game that phase-rs's browser client is running.

The browser owns the game (its engine runs in WebAssembly). At each decision of Scry's seat it sends the state
it keeps for undo and resume; `LiveAgent.decide` restores that into a `Game` (`Game.from_state_json`), decides
the way `mtgrl.play._play_vs_engine` does (dead-end casts hidden, cancelled casts not retried, attacks and
blocks built one creature at a time), checks the move on a copy, and returns it as action JSON with what Scry
was thinking: its P(win), the options it weighed and their probabilities, and search statistics when it
searched. The browser submits the move; nothing here changes the browser's game.
"""

from __future__ import annotations

import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np

from mtgrl.engine import Game, load_db
from mtgrl.features import encode_decision
from mtgrl.model import load, policy_value
from mtgrl.play import CANCEL, Step, build_declaration, dead_end_casts
from mtgrl.search import SearchConfig, Searcher

SHOWN_OPTIONS = 6  # options listed per decision, best first (the chosen one is always among them)


def _words(camel: str) -> str:
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", camel).lower()


class Labels:
    """Short descriptions of actions, with object ids replaced by card names. Names come from what Scry's
    seat sees plus the cards its options offer (`Game.offered_names`), so a label never names a hidden card."""

    def __init__(self, game: Game, seat: int):
        self.game, self.seat = game, seat
        _, _, ids, names, _ = game.encode(seat)
        self.names = dict(zip(ids, names))

    def name(self, oid) -> str:
        if not isinstance(oid, int):
            return self.ref(oid)
        if oid not in self.names:
            self.names[oid] = self.game.offered_names([oid])[0] or f"card {oid}"
        return self.names[oid]

    def ref(self, x) -> str:
        """A target or other reference: an object id, {"Object": id}, {"Player": seat}, or a tagged value."""
        if x is None:
            return "nothing"
        if isinstance(x, int):
            return self.name(x)
        if isinstance(x, dict):
            if "Object" in x:
                return self.name(x["Object"])
            if "Player" in x:
                return "itself" if x["Player"] == self.seat else "you"
            if "data" in x:
                return self.ref(x["data"]) if x.get("type") != "Player" else self.ref({"Player": x["data"]})
            if "type" in x:
                return _words(str(x["type"]))
        return str(x)

    def many(self, xs) -> str:
        return ", ".join(self.ref(x) for x in xs) if xs else "nothing"

    def action(self, action_json: str) -> str:
        a = json.loads(action_json)
        kind, d = a.get("type", "?"), a.get("data") or {}
        try:
            return self._action(kind, d)
        except (KeyError, TypeError, IndexError, AttributeError):
            return _words(kind)

    def _action(self, kind: str, d: dict) -> str:
        if kind == "PassPriority":
            return "Pass"
        if kind == "CancelCast":
            return "Cancel"
        if kind == "PlayLand":
            return f"Play {self.name(d['object_id'])}"
        if kind.startswith("CastSpell"):
            oid = d.get("object_id", d.get("hand_object"))
            targets = d.get("targets") or []
            return f"Cast {self.name(oid)}" + (f" on {self.many(targets)}" if targets else "")
        if kind == "ActivateAbility":
            n = d.get("ability_index") or 0
            return f"Activate {self.name(d['source_id'])}" + (f" (ability {n + 1})" if n else "")
        if kind == "DeclareAttackers":
            attackers = [pair[0] for pair in d.get("attacks", [])]
            return f"Attack with {self.many(attackers)}" if attackers else "No attack"
        if kind == "DeclareBlockers":
            pairs = d.get("assignments", [])
            if not pairs:
                return "No blocks"
            return "Block " + "; ".join(f"{self.name(att)} with {self.name(blk)}" for blk, att in pairs)
        if kind == "MulliganDecision":
            choice = d.get("choice")
            return _words(choice["type"] if isinstance(choice, dict) else str(choice)).capitalize()
        if kind == "SelectCards":
            return f"Choose {self.many(d.get('cards'))}"
        if kind == "SelectTargets":
            return f"Target {self.many(d.get('targets'))}"
        if kind == "ChooseTarget":
            return f"Target {self.ref(d.get('target'))}"
        if kind == "ChooseOption":
            return f"Choose {d.get('choice')}"
        if kind == "SelectModes":
            return "Mode " + ", ".join(str(i + 1) for i in d.get("indices", []))
        if kind == "ChoosePlayDraw":
            return "Play first" if d.get("play_first") else "Draw first"
        if kind in ("DecideOptionalEffect", "DecideOptionalCost", "PayUnlessCost", "PayCombatTax", "ChooseExert"):
            yes = next(iter(d.values()), False)
            return f"{_words(kind).capitalize()}: {'yes' if yes else 'no'}"
        if kind == "Equip":
            return f"Equip {self.name(d['equipment_id'])} to {self.name(d['target_id'])}"
        if kind == "CrewVehicle":
            return f"Crew {self.name(d['vehicle_id'])} with {self.many(d.get('creature_ids'))}"
        if kind == "OrderTriggers":
            return "Order triggers " + ", ".join(str(i + 1) for i in d.get("order", []))
        parts = []
        for key, value in d.items():
            if key == "card_id":
                continue
            if isinstance(value, bool) or isinstance(value, str):
                parts.append(f"{key.replace('_', ' ')} {str(value).lower()}")
            elif isinstance(value, list):
                parts.append(self.many(value))
            else:
                parts.append(self.ref(value) if "id" in key or isinstance(value, dict) else f"{key} {value}")
        return _words(kind).capitalize() + (": " + ", ".join(parts) if parts else "")

    def option(self, action_json: str, adding: bool, stop: str) -> str:
        """An option of a "one more creature, or stop" step: "Stop", or the creature it adds."""
        if not adding:
            return self.action(action_json)
        if action_json == stop:
            return "Stop"
        d = json.loads(action_json).get("data") or {}
        if d.get("attacks"):
            return f"+ {self.name(d['attacks'][0][0])}"
        if d.get("assignments"):
            blocker, attacker = d["assignments"][0]
            return f"+ {self.name(blocker)} blocks {self.name(attacker)}"
        return self.action(action_json)


class LiveAgent:
    """Scry, for a game run elsewhere. One instance follows one game at a time: like the training loop it
    remembers, within a priority window, which casts turned out to be dead ends."""

    def __init__(self, checkpoint: str | Path | None = None, model=None, gate: float = 0.6, seed: int = 0,
                 before: str | Path | None = None):
        if model is None:
            model, ckpt = load(checkpoint)
            self.iteration = ckpt.get("iteration")
        else:
            self.iteration = None
        self.model = model.eval()
        # An earlier checkpoint that is asked the same decisions, for the panel's "before training" line.
        self.before, self.before_iteration = None, None
        if before is not None:
            earlier, ckpt = load(before)
            self.before, self.before_iteration = earlier.eval(), ckpt.get("iteration")
        # Thinking time is given per request; the per-turn budget of SearchConfig isn't used here.
        self.searcher = Searcher(self.model, SearchConfig(gate=gate), random.Random(seed))
        self.state_at = None  # (turn, legal actions) of the last priority window
        self.dead: set[int] = set()
        self.cancelled: set[str] = set()
        self.casting: str | None = None

    def _policy(self, trace: list, think: float, deadline: float):
        """Scry's policy (greedy, or search for up to `think` seconds a decision until `deadline`), keeping what
        it weighed at each call in `trace`."""

        def act(game, seat, banned, options=None, marks=None, moves=None):
            shown = options if options is not None else game.legal_actions()
            stats = None
            if think > 0:
                seconds = max(0.3, min(think, deadline - time.perf_counter()))
                idx, stats, decision = self.searcher.search(game, seat, banned, seconds, options, marks, moves)
                probs, value = policy_value(self.model, decision, banned)
            else:
                decision = encode_decision(game, seat, options, marks)
                if banned:
                    decision.meta["banned"] = sorted(banned)
                probs, value = policy_value(self.model, decision, banned)
                idx = int(np.argmax(probs))
            trace.append({"shown": shown, "probs": probs, "value": value, "idx": idx, "stats": stats,
                          "adding": options is not None, "decision": decision, "banned": set(banned)})
            return idx, Step(decision, idx, math.log(max(float(probs[idx]), 1e-12)), value, game.turn())

        act.builds_combat = True
        act.wants_moves = True
        return act

    def decide(self, state_json: str, seat: int, rejected: list[str] | tuple = (), think: float = 0.0) -> dict:
        """Scry's move for `seat` in the browser's game. `rejected`: moves (action JSON) the browser's engine
        refused for this same decision. `think`: seconds of search per decision (0: the network alone).
        Returns {"status": "ok", "action", "actor", "thinking"}, or a status the caller handles: "wait" (it
        isn't this seat's decision yet), "over", or "fallback" (nothing Scry can play: let the built-in AI)."""
        start = time.perf_counter()
        game = Game.from_state_json(load_db(), state_json)
        if game.is_terminal():
            return {"status": "over"}
        actor = game.acting_player()
        if actor != seat:
            return {"status": "wait", "actor": actor}
        actions = game.legal_actions()
        n = len(actions)
        if n == 0:
            return {"status": "fallback", "reason": "no legal actions listed"}
        kind = game.waiting_for()
        refused = [json.loads(a) for a in rejected]
        banned = {i for i, a in enumerate(actions) if json.loads(a) in refused}
        # A refused move that isn't in the engine's list was a declaration Scry built: don't build again.
        build = len(banned) == len(refused)
        if kind == "Priority":
            here = (game.turn(), tuple(actions))
            if here != self.state_at:
                self.state_at, self.dead, self.cancelled = here, dead_end_casts(game, seat, actions), set()
            banned |= self.dead | {i for i, a in enumerate(actions) if a in self.cancelled}
        if len(banned) >= n:
            return {"status": "fallback", "reason": "every listed action was refused or is a dead end"}

        labels = Labels(game, seat)
        trace: list = []
        if n == 1:
            final = actions[0]
            value = policy_value(self.model, encode_decision(game, seat, []))[1]
        else:
            policy = self._policy(trace, think, start + 2 * think)
            while True:
                del trace[:]
                idx, _ = policy(game, seat, banned)
                declaration, _ = build_declaration(game, policy, seat, actions, idx) if build else (None, [])
                final = self._accepted(game, actions, idx, declaration)
                if final is not None:
                    break
                banned.add(idx)
                if len(banned) >= n:
                    return {"status": "fallback", "reason": "the engine refused every move Scry chose"}
            value = trace[0]["value"]

        if kind == "Priority":
            self.casting = final
        elif final == CANCEL and self.casting is not None:
            self.cancelled.add(self.casting)

        _, phase, _, _, _ = game.encode(seat)
        thinking = {"turn": game.turn(), "kind": kind, "phase": phase, "value": round(float(value), 4),
                    "count": n, "final": labels.action(final), "forced": n == 1,
                    "ms": round(1000 * (time.perf_counter() - start))}
        if trace:
            stop = trace[1]["shown"][0] if len(trace) > 1 else ""
            thinking["options"] = self._options(trace[0], labels, stop)
            thinking["steps"] = [{"chosen": labels.option(t["shown"][t["idx"]], True, stop),
                                  "p": round(float(t["probs"][t["idx"]]), 4),
                                  "options": self._options(t, labels, stop)} for t in trace[1:]]
            searched = [t["stats"] for t in trace if t["stats"] and t["stats"]["sims"]]
            if searched:
                thinking["search"] = {"sims": sum(s["sims"] for s in searched),
                                      "seconds": round(sum(s["seconds"] for s in searched), 2),
                                      "changed": any(not s["net_choice"] for s in searched),
                                      "value": round(float(searched[0]["value"]), 4)}
            if self.before is not None:
                thinking["before"] = self._before(trace[0], labels, stop)
        return {"status": "ok", "action": json.loads(final), "actor": actor, "thinking": thinking}

    def _before(self, t: dict, labels: Labels, stop: str) -> dict:
        """What the earlier checkpoint would do at the same decision: its first choice, how sure it is, its
        P(win), and how likely it found the move Scry made."""
        probs, value = policy_value(self.before, t["decision"], t["banned"])
        by_label: dict[str, float] = {}  # copies of a card give options that read the same, as in `_options`
        for i, p in enumerate(probs):
            label = labels.option(t["shown"][i], t["adding"], stop)
            by_label[label] = by_label.get(label, 0.0) + float(p)
        label = max(by_label, key=by_label.get)
        chosen = labels.option(t["shown"][t["idx"]], t["adding"], stop)
        return {"iteration": self.before_iteration, "label": label, "p": round(by_label[label], 4),
                "value": round(float(value), 4), "same": label == chosen, "p_chosen": round(by_label[chosen], 4)}

    @staticmethod
    def _accepted(game: Game, actions: list[str], idx: int, declaration: str | None) -> str | None:
        """The move to send, checked on a copy of the game: the built declaration if the engine takes it,
        else the listed action, else None."""
        if declaration is not None:
            try:
                game.copy().apply_json(declaration)
                return declaration
            except ValueError:
                pass
        try:
            game.copy().apply(idx)
            return actions[idx]
        except ValueError:
            return None

    @staticmethod
    def _options(t: dict, labels: Labels, stop: str) -> list[dict]:
        """One decision's options for the panel, most probable first, with search visits when it searched."""
        probs, visits = t["probs"], (t["stats"] or {}).get("visits")
        rows: dict[str, dict] = {}  # by label: copies of a card give options that read the same
        for i in sorted(range(len(probs)), key=lambda i: -probs[i]):
            label = labels.option(t["shown"][i], t["adding"], stop)
            row = rows.setdefault(label, {"label": label, "p": 0.0, "chosen": False})
            row["p"] += float(probs[i])
            row["chosen"] |= i == t["idx"]
            if visits:
                row["visits"] = row.get("visits", 0) + int(visits[i])
        out = sorted(rows.values(), key=lambda r: -r["p"])
        keep = out[:SHOWN_OPTIONS]
        if not any(r["chosen"] for r in keep):
            keep[-1] = next(r for r in out if r["chosen"])
        for row in keep:
            row["p"] = round(row["p"], 4)
        return keep
