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
    """The card database, loaded once per process (a few seconds)."""
    return CardDb(str(CARDS_ROOT))


def meta_decks(feed: Path = STANDARD_FEED) -> dict[str, list[str]]:
    """Main decks from a phase-rs deck feed (default: MTGGoldfish Standard), as name -> list of card names."""
    data = json.loads(Path(feed).read_text(encoding="utf-8"))
    return {d["name"]: [c["name"] for c in d["main"] for _ in range(c["count"])] for d in data["decks"]}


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


__all__ = ["CardDb", "Game", "matchups", "load_db", "meta_decks", "supported_meta_decks", "supported_cards", "deck_gaps", "new_game",
           "DIFFICULTIES", "mtgrl_engine"]
