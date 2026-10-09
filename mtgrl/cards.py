"""Card vectors for Scry: what each Standard-legal card does, so unseen cards still mean something.

Built by `scripts/build_card_vectors.py` into data/card_vectors.npz. Row 0 is "unknown" (all zeros); cards are
keyed by lowercased face name, tokens by "token:<name>".
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from mtgrl.engine import REPO_ROOT

DEFAULT_PATH = REPO_ROOT / "data" / "card_vectors.npz"


class CardTable:
    def __init__(self, path: Path = DEFAULT_PATH):
        z = np.load(path)
        self.keys: list[str] = [str(k) for k in z["keys"]]
        self.text = z["text"].astype(np.float32)  # [rows, text dims]
        self.rules = z["rules"].astype(np.float32)  # [rows, rule tokens] multi-hot
        self.extra = z["extra"].astype(np.float32)  # [rows, 7]: colors, legendary, token
        self.rule_vocab = [str(v) for v in z["rule_vocab"]]
        self._index = {k: i for i, k in enumerate(self.keys)}
        # Some Standard printings are keyed "<name> [<scryfall id>]" (e.g. the Standard-legal Ancestral Recall);
        # in game they're called by the plain name.
        for k, i in list(self._index.items()):
            base = re.sub(r" \[[0-9a-f-]+\]$", "", k)
            self._index.setdefault(base, i)

    def __len__(self) -> int:
        return len(self.keys)

    def row(self, name: str) -> int:
        """Row for an in-game object name (card face or token); 0 if unknown."""
        n = name.lower()
        return (self._index.get(n) or self._index.get(f"token:{n}")
                or self._index.get(n.split(" // ")[0]) or 0)


@lru_cache(maxsize=1)
def card_table() -> CardTable | None:
    return CardTable() if DEFAULT_PATH.exists() else None


def card_row(name: str) -> int:
    table = card_table()
    return table.row(name) if table else 0
