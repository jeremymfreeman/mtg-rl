"""Turn a decision point into model inputs.

State comes from `Game.encode(player)` (Rust): 17 global numbers, the phase, and one row per visible object
(public zones + own hand; never libraries or the opponent's hand). Card names and categorical strings are
hashed into fixed vocabularies, so no vocabulary file is needed and new cards still get an embedding.

Each legal action (engine `GameAction` JSON) becomes:
  - tokens: hashed strings found in the JSON (action type, choice names like "Keep", key=value pairs),
  - refs: positions of the visible objects it mentions (the model pools their encodings),
  - cards: names of mentioned objects that aren't visible (e.g. library cards offered by a search),
  - feats: a few numbers (how many objects it mentions, ability index, list sizes).
"""

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass, field

import numpy as np

from mtgrl.cards import card_row

GLOBAL_FEATURES = 17
ENGINE_OBJECT_FEATURES = 25  # keep in sync with OBJECT_FEATURES in bindings/src/lib.rs
# The engine's features plus ones added here: [25] blockers already picked for this attacker while Scry builds
# a block declaration (mtgrl/play.py), / 2. Decisions and checkpoints from before a column existed have fewer;
# `collate` and `load` pad them with zeros.
OBJECT_FEATURES = 26
ATTACKING, BLOCKING, PICKED_BLOCKERS = 21, 22, 25  # object feature columns
ACTION_FEATURES = 4
CARD_VOCAB = 4096  # hashed card names; 0 = padding
TOKEN_VOCAB = 2048  # hashed action / context strings; 0 = padding
MAX_ACTION_TOKENS = 12
MAX_ACTION_REFS = 8
MAX_ACTION_CARDS = 4

# Integer fields that are counts or indices, never object ids.
_NUMERIC_KEYS = {"ability_index", "order", "trample_damage", "controller_damage", "amount", "count", "index",
                 "x", "x_value", "number", "mode", "mode_index", "choice_index", "position"}


def _hash(s: str, vocab: int) -> int:
    return 1 + zlib.crc32(s.encode()) % (vocab - 1)


def card_id(name: str) -> int:
    return _hash(name, CARD_VOCAB)


def token_id(s: str) -> int:
    return _hash(s, TOKEN_VOCAB)


@dataclass
class Decision:
    """Model input for one decision. Arrays are small; a batch is built by `mtgrl.model.collate`."""
    glob: np.ndarray  # [GLOBAL_FEATURES] float32
    ctx: np.ndarray  # [2] int16: phase token, waiting-for token
    obj_cards: np.ndarray  # [N] int16
    obj_feats: np.ndarray  # [N, OBJECT_FEATURES] float16
    act_tokens: np.ndarray  # [A, MAX_ACTION_TOKENS] int16
    act_refs: np.ndarray  # [A, MAX_ACTION_REFS] int16, -1 = none
    act_cards: np.ndarray  # [A, MAX_ACTION_CARDS] int16
    act_feats: np.ndarray  # [A, ACTION_FEATURES] float16
    meta: dict = field(default_factory=dict)
    # Rows in the card-vector table (mtgrl/cards.py), used by Scry's "vectors" card features.
    # None on decisions pickled before the table existed.
    obj_rows: np.ndarray | None = None  # [N] int16
    act_rows: np.ndarray | None = None  # [A, MAX_ACTION_CARDS] int16

    @property
    def num_actions(self) -> int:
        return len(self.act_tokens)


def _walk(value, key: str, player: int, tokens: list, ints: list, sizes: list) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            if k == "type" and isinstance(v, str):
                tokens.append(f"{key}:{v}")
            elif k == "Player" and isinstance(v, int):
                tokens.append(f"{key}:player:{'me' if v == player else 'opp'}")
            else:
                _walk(v, k, player, tokens, ints, sizes)
    elif isinstance(value, list):
        sizes.append(len(value))
        for v in value:
            _walk(v, key, player, tokens, ints, sizes)
    elif isinstance(value, bool):
        tokens.append(f"{key}={value}")
    elif isinstance(value, int):
        if key in _NUMERIC_KEYS:
            tokens.append(f"{key}#{min(value, 9)}")
        else:
            ints.append(value)
    elif isinstance(value, str):
        tokens.append(f"{key}={value}")


def encode_action(action_json: str, player: int, positions: dict[int, int]) -> tuple[list, list, list, list, list]:
    """(tokens, refs, unresolved ids, feats-before-cards) for one action."""
    action = json.loads(action_json)
    tokens, ints, sizes = [], [], []
    tokens.append(f"type:{action.get('type')}")
    _walk(action.get("data", {}), action.get("type", ""), player, tokens, ints, sizes)
    refs = [positions[i] for i in ints if i in positions]
    unresolved = [i for i in ints if i not in positions]
    ability = action.get("data", {}).get("ability_index", 0) if isinstance(action.get("data"), dict) else 0
    feats = [len(refs) / 5, (ability or 0) / 3, (max(sizes) if sizes else 0) / 5, len(unresolved) / 5]
    return tokens, refs, unresolved, feats


def encode_decision(game, player: int, actions: list[str] | None = None,
                    marks: list[tuple[int, int, float]] | None = None) -> Decision:
    """Encode the pending decision for `player` (who must be the acting player). `actions`: the options to
    offer instead of the engine's list. `marks`: (object id, feature column, amount) added to the objects'
    features, for choices the player has made that the engine's state doesn't show yet."""
    glob, phase, ids, names, feats = game.encode(player)
    actions = game.legal_actions() if actions is None else actions
    positions = {oid: i for i, oid in enumerate(ids)}
    obj_feats = np.zeros((len(ids), OBJECT_FEATURES), np.float16)
    obj_feats[:, :ENGINE_OBJECT_FEATURES] = np.asarray(feats, np.float16).reshape(len(ids), ENGINE_OBJECT_FEATURES)
    for oid, column, amount in marks or ():
        if oid in positions:
            obj_feats[positions[oid], column] += amount

    parsed = [encode_action(a, player, positions) for a in actions]
    unresolved = sorted({i for p in parsed for i in p[2]})
    offered = dict(zip(unresolved, game.offered_names(unresolved))) if unresolved else {}

    # Compact dtypes: hundreds of thousands of these are kept in memory for training; `collate` widens them.
    a = len(actions)
    act_tokens = np.zeros((a, MAX_ACTION_TOKENS), np.int16)
    act_refs = np.full((a, MAX_ACTION_REFS), -1, np.int16)
    act_cards = np.zeros((a, MAX_ACTION_CARDS), np.int16)
    act_rows = np.zeros((a, MAX_ACTION_CARDS), np.int16)
    act_feats = np.zeros((a, ACTION_FEATURES), np.float16)
    for j, (tokens, refs, unres, f) in enumerate(parsed):
        toks = [token_id(t) for t in dict.fromkeys(tokens)][:MAX_ACTION_TOKENS]
        act_tokens[j, : len(toks)] = toks
        act_refs[j, : min(len(refs), MAX_ACTION_REFS)] = refs[:MAX_ACTION_REFS]
        names_offered = [offered[i] for i in unres if offered.get(i)][:MAX_ACTION_CARDS]
        act_cards[j, : len(names_offered)] = [card_id(n) for n in names_offered]
        act_rows[j, : len(names_offered)] = [card_row(n) for n in names_offered]
        act_feats[j] = f

    return Decision(
        glob=np.asarray(glob, np.float32),
        ctx=np.asarray([token_id(f"phase:{phase}"), token_id(f"wf:{game.waiting_for()}")], np.int16),
        obj_cards=np.asarray([card_id(n) for n in names], np.int16),
        obj_feats=obj_feats,
        act_tokens=act_tokens, act_refs=act_refs, act_cards=act_cards, act_feats=act_feats,
        obj_rows=np.asarray([card_row(n) for n in names], np.int16), act_rows=act_rows,
    )
