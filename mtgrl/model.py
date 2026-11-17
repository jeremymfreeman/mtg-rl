"""Scry: the policy/value network.

A small transformer reads the visible game state as a set of tokens (one global token + one per visible card).
The policy scores every legal action against that encoding, so it handles any number of actions. The value
head outputs P(win) for the player making the decision.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mtgrl.features import (ACTION_FEATURES, CARD_VOCAB, GLOBAL_FEATURES, OBJECT_FEATURES, TOKEN_VOCAB,
                            Decision)


@dataclass
class ModelConfig:
    d_model: int = 128
    layers: int = 3
    heads: int = 4
    ff: int = 256
    dropout: float = 0.0
    # "vectors": cards are described by data/card_vectors.npz (text embedding + parsed rules), so unseen cards
    # still mean something. "hash": one learned embedding per hashed card name (the first Scry checkpoints).
    card_features: str = "vectors"
    id_dropout: float = 0.5  # vectors mode: chance of hiding a card's own learned ID embedding in training
    card_rows: int = 0  # vectors mode: card-table shape, filled in when the model is created
    card_text_dims: int = 0
    card_rule_dims: int = 0
    card_extra_dims: int = 0


class CardEncoder(nn.Module):
    """Card representation from its table row: projected text embedding + parsed rules + extras, plus a
    learned per-card ID embedding. The ID embedding starts at zero (cards never seen in training add
    nothing) and is randomly dropped in training, so the model has to rely on what the card does."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        if cfg.card_rows == 0:  # new model: size from the card table on disk
            from mtgrl.cards import card_table

            table = card_table()
            if table is None:
                raise FileNotFoundError("data/card_vectors.npz missing; run scripts/build_card_vectors.py")
            cfg.card_rows, cfg.card_text_dims = table.text.shape
            cfg.card_rule_dims, cfg.card_extra_dims = table.rules.shape[1], table.extra.shape[1]
            init = (table.text, table.rules, table.extra)
        else:  # loading a checkpoint: buffers are filled by load_state_dict
            init = (np.zeros((cfg.card_rows, cfg.card_text_dims), np.float32),
                    np.zeros((cfg.card_rows, cfg.card_rule_dims), np.float32),
                    np.zeros((cfg.card_rows, cfg.card_extra_dims), np.float32))
        self.register_buffer("text", torch.from_numpy(init[0]))
        self.register_buffer("rules", torch.from_numpy(init[1]))
        self.register_buffer("extra", torch.from_numpy(init[2]))
        self.text_in = nn.Linear(cfg.card_text_dims, d)
        self.rules_in = nn.Linear(cfg.card_rule_dims, d, bias=False)
        self.extra_in = nn.Linear(cfg.card_extra_dims, d, bias=False)
        self.ids = nn.Embedding(cfg.card_rows, d)
        nn.init.zeros_(self.ids.weight)
        self.id_dropout = cfg.id_dropout

    def extend(self, table) -> int:
        """Grow to a card table with rows appended (scripts/extend_card_vectors.py): existing rows must be
        unchanged; new cards get their vectors and a zero ID embedding (so they start as "seen nothing").
        Returns the number of rows added."""
        old, new = self.text.shape[0], table.text.shape[0]
        if new <= old:
            return 0
        device = self.text.device
        same = (np.allclose(table.text[:old], self.text.cpu().numpy(), atol=1e-3)
                and np.array_equal(table.rules[:old], self.rules.cpu().numpy())
                and np.allclose(table.extra[:old], self.extra.cpu().numpy()))
        if not same:
            raise ValueError("data/card_vectors.npz changed existing rows; this checkpoint can't use it")
        self.text = torch.from_numpy(table.text).to(device)
        self.rules = torch.from_numpy(table.rules).to(device)
        self.extra = torch.from_numpy(table.extra).to(device)
        ids = nn.Embedding(new, self.ids.embedding_dim).to(device)
        with torch.no_grad():
            ids.weight.zero_()
            ids.weight[:old] = self.ids.weight
        self.ids = ids
        return new - old

    def projected_table(self) -> torch.Tensor:
        """Every card's projected vector [rows, d]. Projecting the whole table (~6k rows) and then looking rows up
        gives the same result as projecting each gathered row, without materializing a [batch, cards, 1337]
        rules tensor (that overflowed an 8 GB GPU). It costs ~1 GFLOP, ~40 ms on one CPU thread, so inference
        (no gradients) reuses it until the weights or the table change; training recomputes it every step."""
        if torch.is_grad_enabled():
            return self.text_in(self.text) + self.rules_in(self.rules) + self.extra_in(self.extra)
        key = (id(self.text), id(self.rules), id(self.extra), self.text.device,
               *(p._version for p in (self.text_in.weight, self.text_in.bias, self.rules_in.weight, self.extra_in.weight)),
               *(id(p) for p in (self.text_in.weight, self.text_in.bias, self.rules_in.weight, self.extra_in.weight)))
        cached = getattr(self, "_table_cache", None)
        if cached is None or cached[0] != key:
            cached = (key, self.text_in(self.text) + self.rules_in(self.rules) + self.extra_in(self.extra))
            self._table_cache = cached
        return cached[1]

    def forward(self, rows: torch.Tensor) -> torch.Tensor:
        out = self.projected_table()[rows]
        ids = self.ids(rows)
        if self.training and self.id_dropout > 0:
            ids = ids * (torch.rand(rows.shape, device=rows.device) >= self.id_dropout)[..., None]
        return out + ids


class Scry(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or ModelConfig()
        d = cfg.d_model
        if cfg.card_features == "vectors":
            self.cards = CardEncoder(cfg)
        else:
            self.card_emb = nn.Embedding(CARD_VOCAB, d, padding_idx=0)
        self.tok_emb = nn.Embedding(TOKEN_VOCAB, d, padding_idx=0)
        self.obj_in = nn.Linear(OBJECT_FEATURES, d)
        self.glob_in = nn.Linear(GLOBAL_FEATURES, d)
        layer = nn.TransformerEncoderLayer(d, cfg.heads, cfg.ff, cfg.dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.act_in = nn.Linear(ACTION_FEATURES, d)
        self.policy = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.value = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, b: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (action logits [B, A] with -inf on padding, value logits [B])."""
        glob = self.glob_in(b["glob"]) + self.tok_emb(b["ctx"]).sum(1)  # [B, d]
        if self.cfg.card_features == "vectors":
            obj_cards = self.cards(b["obj_rows"])
            # Offered (non-visible) cards; row 0 = empty slot, masked out.
            act_cards = (self.cards(b["act_rows"]) * (b["act_rows"] > 0)[..., None]).sum(2)
        else:
            obj_cards = self.card_emb(b["obj_cards"])
            act_cards = self.card_emb(b["act_cards"]).sum(2)
        objs = obj_cards + self.obj_in(b["obj_feats"])  # [B, N, d]
        x = torch.cat([glob[:, None], objs], 1)
        pad = torch.cat([torch.zeros_like(b["obj_mask"][:, :1]), ~b["obj_mask"]], 1)
        h = self.norm(self.encoder(x, src_key_padding_mask=pad))
        h_glob, h_obj = h[:, 0], h[:, 1:]

        # Action embedding: its tokens + offered card names + numeric features + pooled referenced objects.
        bsz, n_obj, d = h_obj.shape
        h_obj_pad = torch.cat([h_obj, h_obj.new_zeros(bsz, 1, d)], 1)  # index n_obj = "no ref"
        refs = b["act_refs"].clamp(min=-1)
        refs = torch.where(refs < 0, torch.full_like(refs, n_obj), refs)  # [B, A, R]
        # Index directly (not gather over an [B, A, N, d] expanded view, whose backward allocates that
        # whole tensor: >1 GB for a 64-action decision on a 75-card board).
        gathered = h_obj_pad[torch.arange(bsz, device=refs.device)[:, None, None], refs]  # [B, A, R, d]
        n_refs = (b["act_refs"] >= 0).sum(-1, keepdim=True).clamp(min=1)
        act = (self.tok_emb(b["act_tokens"]).sum(2) + act_cards
               + self.act_in(b["act_feats"]) + gathered.sum(2) / n_refs)
        logits = self.policy(torch.cat([h_glob[:, None].expand_as(act), act], -1)).squeeze(-1)
        logits = logits.masked_fill(~b["act_mask"], float("-inf"))
        return logits, self.value(h_glob).squeeze(-1)


ACTION_SLOT_BUDGET = 16384  # batch size x widest decision; keeps rare 300+-action decisions from padding a batch
# batch size x (most visible cards)^2: attention memory per layer. Boards from token, graveyard and artifact
# decks reach 70+ cards (~5k per decision), against ~30 (~900) in the first five decks.
ATTENTION_BUDGET = 1 << 20


def budget_batches(items: list, decision_of=lambda item: item[0], budget: int = ACTION_SLOT_BUDGET,
                   attention_budget: int = ATTENTION_BUDGET):
    """Split a minibatch into sub-batches whose (size x widest decision) stays under `budget` and whose
    (size x most cards^2) stays under `attention_budget`. Items are sorted by width so padding is small. Use
    with gradient accumulation; the result equals one big batch."""
    order = sorted(items, key=lambda it: decision_of(it).num_actions)
    batch, widest, most = [], 0, 0
    for it in order:
        width, cards = max(1, decision_of(it).num_actions), max(1, len(decision_of(it).obj_cards))
        size = len(batch) + 1
        if batch and (max(widest, width) * size > budget or max(most, cards) ** 2 * size > attention_budget):
            yield batch
            batch, widest, most = [], 0, 0
        batch.append(it)
        widest, most = max(widest, width), max(most, cards)
    if batch:
        yield batch


def collate(decisions: list[Decision], device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
    """Pad a list of decisions into batch tensors."""
    bsz = len(decisions)
    n = max(1, max(len(d.obj_cards) for d in decisions))
    a = max(d.num_actions for d in decisions)
    out = {
        "glob": np.stack([d.glob for d in decisions]).astype(np.float32),
        "ctx": np.stack([d.ctx for d in decisions]).astype(np.int64),
        "obj_cards": np.zeros((bsz, n), np.int64),
        "obj_rows": np.zeros((bsz, n), np.int64),
        "obj_feats": np.zeros((bsz, n, OBJECT_FEATURES), np.float32),
        "obj_mask": np.zeros((bsz, n), bool),
        "act_tokens": np.zeros((bsz, a, decisions[0].act_tokens.shape[1]), np.int64),
        "act_refs": np.full((bsz, a, decisions[0].act_refs.shape[1]), -1, np.int64),
        "act_cards": np.zeros((bsz, a, decisions[0].act_cards.shape[1]), np.int64),
        "act_rows": np.zeros((bsz, a, decisions[0].act_cards.shape[1]), np.int64),
        "act_feats": np.zeros((bsz, a, ACTION_FEATURES), np.float32),
        "act_mask": np.zeros((bsz, a), bool),
    }
    for i, d in enumerate(decisions):
        k, m = len(d.obj_cards), d.num_actions
        out["obj_cards"][i, :k] = d.obj_cards
        if d.obj_rows is not None:
            out["obj_rows"][i, :k] = d.obj_rows
            out["act_rows"][i, :m] = d.act_rows
        out["obj_feats"][i, :k, :d.obj_feats.shape[1]] = d.obj_feats  # older decisions have fewer columns
        out["obj_mask"][i, :k] = True
        out["act_tokens"][i, :m] = d.act_tokens
        out["act_refs"][i, :m] = d.act_refs
        out["act_cards"][i, :m] = d.act_cards
        out["act_feats"][i, :m] = d.act_feats
        out["act_mask"][i, :m] = True
        out["act_mask"][i, d.meta.get("banned", [])] = False
    return {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in out.items()}


def save(model: Scry, path, **extra) -> None:
    torch.save({"config": asdict(model.cfg), "state_dict": model.state_dict(), **extra}, path)


def load(path, device: str | torch.device = "cpu") -> tuple[Scry, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    # Checkpoints from before card vectors have no card_features key: they used hashed card names.
    model = Scry(ModelConfig(**{"card_features": "hash", **ckpt["config"]})).to(device)
    state = ckpt["state_dict"]
    w = state["obj_in.weight"]
    if w.shape[1] < OBJECT_FEATURES:  # saved before an object feature was added: the new inputs start at zero
        state["obj_in.weight"] = torch.cat([w, w.new_zeros(w.shape[0], OBJECT_FEATURES - w.shape[1])], 1)
    model.load_state_dict(state)
    if model.cfg.card_features == "vectors":  # the card table on disk may have grown since this was saved
        from mtgrl.cards import card_table

        table = card_table()
        if table is not None and model.cards.extend(table):
            model.cfg.card_rows = len(table)
    return model, ckpt


@torch.no_grad()
def policy_value(model: Scry, decision: Decision, banned=()) -> tuple[np.ndarray, float]:
    """Action probabilities and P(win) for one decision (CPU, no grad)."""
    logits, v = model(collate([decision]))
    logits = logits[0]
    if banned:
        logits[list(banned)] = float("-inf")
    return F.softmax(logits, -1).numpy(), float(torch.sigmoid(v[0]))
