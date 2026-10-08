"""Policy/value network.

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


class PolicyValueNet(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or ModelConfig()
        d = cfg.d_model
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
        objs = self.card_emb(b["obj_cards"]) + self.obj_in(b["obj_feats"])  # [B, N, d]
        x = torch.cat([glob[:, None], objs], 1)
        pad = torch.cat([torch.zeros_like(b["obj_mask"][:, :1]), ~b["obj_mask"]], 1)
        h = self.norm(self.encoder(x, src_key_padding_mask=pad))
        h_glob, h_obj = h[:, 0], h[:, 1:]

        # Action embedding: its tokens + offered card names + numeric features + pooled referenced objects.
        bsz, n_obj, d = h_obj.shape
        h_obj_pad = torch.cat([h_obj, h_obj.new_zeros(bsz, 1, d)], 1)  # index n_obj = "no ref"
        refs = b["act_refs"].clamp(min=-1)
        refs = torch.where(refs < 0, torch.full_like(refs, n_obj), refs)  # [B, A, R]
        gathered = torch.gather(h_obj_pad[:, None].expand(-1, refs.shape[1], -1, -1), 2,
                                refs[..., None].expand(-1, -1, -1, d))  # [B, A, R, d]
        n_refs = (b["act_refs"] >= 0).sum(-1, keepdim=True).clamp(min=1)
        act = (self.tok_emb(b["act_tokens"]).sum(2) + self.card_emb(b["act_cards"]).sum(2)
               + self.act_in(b["act_feats"]) + gathered.sum(2) / n_refs)
        logits = self.policy(torch.cat([h_glob[:, None].expand_as(act), act], -1)).squeeze(-1)
        logits = logits.masked_fill(~b["act_mask"], float("-inf"))
        return logits, self.value(h_glob).squeeze(-1)


def collate(decisions: list[Decision], device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
    """Pad a list of decisions into batch tensors."""
    bsz = len(decisions)
    n = max(1, max(len(d.obj_cards) for d in decisions))
    a = max(d.num_actions for d in decisions)
    out = {
        "glob": np.stack([d.glob for d in decisions]).astype(np.float32),
        "ctx": np.stack([d.ctx for d in decisions]).astype(np.int64),
        "obj_cards": np.zeros((bsz, n), np.int64),
        "obj_feats": np.zeros((bsz, n, OBJECT_FEATURES), np.float32),
        "obj_mask": np.zeros((bsz, n), bool),
        "act_tokens": np.zeros((bsz, a, decisions[0].act_tokens.shape[1]), np.int64),
        "act_refs": np.full((bsz, a, decisions[0].act_refs.shape[1]), -1, np.int64),
        "act_cards": np.zeros((bsz, a, decisions[0].act_cards.shape[1]), np.int64),
        "act_feats": np.zeros((bsz, a, ACTION_FEATURES), np.float32),
        "act_mask": np.zeros((bsz, a), bool),
    }
    for i, d in enumerate(decisions):
        k, m = len(d.obj_cards), d.num_actions
        out["obj_cards"][i, :k] = d.obj_cards
        out["obj_feats"][i, :k] = d.obj_feats
        out["obj_mask"][i, :k] = True
        out["act_tokens"][i, :m] = d.act_tokens
        out["act_refs"][i, :m] = d.act_refs
        out["act_cards"][i, :m] = d.act_cards
        out["act_feats"][i, :m] = d.act_feats
        out["act_mask"][i, :m] = True
    return {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in out.items()}


def save(model: PolicyValueNet, path, **extra) -> None:
    torch.save({"config": asdict(model.cfg), "state_dict": model.state_dict(), **extra}, path)


def load(path, device: str | torch.device = "cpu") -> tuple[PolicyValueNet, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = PolicyValueNet(ModelConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model, ckpt


@torch.no_grad()
def policy_value(model: PolicyValueNet, decision: Decision, banned=()) -> tuple[np.ndarray, float]:
    """Action probabilities and P(win) for one decision (CPU, no grad)."""
    logits, v = model(collate([decision]))
    logits = logits[0]
    if banned:
        logits[list(banned)] = float("-inf")
    return F.softmax(logits, -1).numpy(), float(torch.sigmoid(v[0]))
