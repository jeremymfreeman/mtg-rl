"""Loading the engine bindings, the card database and decks."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import mtgrl_engine
from mtgrl_engine import CardDb, Game, matchups  # noqa: F401  (re-exported)

REPO_ROOT = Path(__file__).resolve().parent.parent
CARDS_ROOT = Path(os.environ.get("PHASE_CARDS_PATH", REPO_ROOT / "engine" / "phase" / "client" / "public"))
STANDARD_FEED = CARDS_ROOT / "feeds" / "mtggoldfish-standard.json"

DIFFICULTIES = ("VeryEasy", "Easy", "Medium", "Hard", "VeryHard")


@lru_cache(maxsize=1)
def load_db() -> CardDb:
    """The card database, loaded once per process. `MTGRL_CARD_DB` can point at a smaller card-data.json
    (see `write_subset_db`), which cuts each process's memory from ~1 GB to ~50 MB."""
    return CardDb(os.environ.get("MTGRL_CARD_DB", str(CARDS_ROOT)))


def write_subset_db(card_names, path: Path) -> Path:
    """Write a card-data.json holding only `card_names` plus what the engine derives from the whole database:
    every face of those cards (shared oracle id) and one card per creature type (the engine builds its
    "choose a creature type" list from the database). Verified to play out identically to the full database
    for the mirror deck (tests/test_engine.py)."""
    data = json.loads((CARDS_ROOT / "card-data.json").read_text(encoding="utf-8"))
    want = {c.lower() for c in card_names}
    oracle_ids = {v.get("scryfall_oracle_id") for k, v in data.items() if k in want or k.split(" // ")[0] in want}
    oracle_ids.discard(None)
    subset = {k: v for k, v in data.items()
              if k in want or k.split(" // ")[0] in want or v.get("scryfall_oracle_id") in oracle_ids}

    # The engine seeds its creature-type vocabulary from the whole database: subtypes of Creature/Kindred
    # entries minus any subtype that also appears on a non-creature entry (card_db.rs,
    # collect_creature_type_vocabulary). Add entries until the subset yields exactly the same vocabulary.
    def split(entry):
        t = entry.get("card_type") or {}
        creature = bool({"Creature", "Tribal", "Kindred"} & set(t.get("core_types", [])))
        return creature, set(t.get("subtypes", []))

    def vocabulary(entries):
        cand, non = set(), set()
        for v in entries:
            creature, subs = split(v)
            (cand if creature else non).update(subs)
        return cand, non

    cand_all, non_all = vocabulary(data.values())
    target = cand_all - non_all
    cand, non = vocabulary(subset.values())
    for k, v in data.items():  # cover every creature type
        creature, subs = split(v)
        if creature and (subs & target) - cand:
            subset[k] = v
            cand |= subs
    for extra in sorted(cand - target - non):  # subtract the non-creature subtypes those entries brought in
        k = next(k for k, v in data.items() if not split(v)[0] and extra in split(v)[1])
        subset[k] = data[k]
        non |= split(data[k])[1]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(subset), encoding="utf-8")
    return path


# phase-rs deck feeds and the prefix their deck names get. Standard keeps plain names (the original deck pool).
# Commander decks are left out: 100-card singleton decks built around the command zone.
FEEDS = {"mtggoldfish-standard": "", "mtggoldfish-pioneer": "Pioneer: ", "mtggoldfish-modern": "Modern: ",
         "mtggoldfish-pauper": "Pauper: ", "mtggoldfish-legacy": "Legacy: ", "mtggoldfish-vintage": "Vintage: ",
         "starter-decks": "Starter: "}


@lru_cache(maxsize=None)
def _read_feed(feed: Path) -> dict[str, list[str]]:
    data = json.loads(Path(feed).read_text(encoding="utf-8"))
    return {d["name"]: [c["name"] for c in d["main"] for _ in range(c["count"])] for d in data["decks"]}


def meta_decks(feed: Path | None = None) -> dict[str, list[str]]:
    """Main decks from phase-rs's deck feeds, as name -> list of card names. Standard decks keep their names;
    the others are prefixed with their format, e.g. "Pioneer: Izzet Phoenix". `feed` reads one feed, unprefixed."""
    if feed is not None:
        return dict(_read_feed(Path(feed)))
    decks = {}
    for stem, prefix in FEEDS.items():
        path = CARDS_ROOT / "feeds" / f"{stem}.json"
        if path.exists():
            decks.update({prefix + name: deck for name, deck in _read_feed(path).items()})
    return decks


@lru_cache(maxsize=1)
def supported_cards() -> frozenset[str]:
    """Cards the engine fully implements (from coverage-data.json). Includes each face of multi-face cards,
    since deck lists often name only the front face. Cards absent from the coverage report count as unsupported."""
    data = json.loads((CARDS_ROOT / "coverage-data.json").read_text(encoding="utf-8"))
    names = set()
    for card in data["cards"]:
        if card["supported"]:
            names.add(card["card_name"])
            names.update(face.strip() for face in card["card_name"].split("//"))
    return frozenset(names)


def deck_gaps(deck: list[str]) -> list[str]:
    """Cards in `deck` that the engine doesn't fully support."""
    supported = supported_cards()
    return sorted({c for c in deck if c not in supported})


def supported_meta_decks() -> dict[str, list[str]]:
    """Meta decks whose every main-deck card the engine supports."""
    return {name: deck for name, deck in meta_decks().items() if not deck_gaps(deck)}


def new_game(deck0: str | list[str] = "red-vs-green", deck1: list[str] | None = None, seed: int = 0) -> Game:
    """A new game: either a registered matchup id, or two decks given as card-name lists."""
    if isinstance(deck0, str):
        return Game.from_matchup(load_db(), deck0, seed)
    if deck1 is None:
        raise ValueError("deck1 is required when deck0 is a card list")
    return Game.from_decklists(load_db(), deck0, deck1, seed)


__all__ = ["CardDb", "Game", "matchups", "load_db", "meta_decks", "supported_meta_decks", "write_subset_db", "supported_cards", "deck_gaps", "new_game",
           "DIFFICULTIES", "mtgrl_engine"]
