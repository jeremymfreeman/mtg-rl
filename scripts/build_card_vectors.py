"""Build card vectors for every Standard-legal card (and the tokens Standard sets make).

Each card gets three parts, saved to data/card_vectors.npz:
  - text:   a Qwen3-Embedding-8B embedding of the card's gameplay description (type line, cost, P/T, rules
            text with its own name replaced by "this card"), PCA-reduced to 256 dims over the Standard pool.
  - rules:  multi-hot over the engine's parsed rules (keywords, trigger modes, effect / cost / static types),
            read from card-data.json, so exact mechanics are visible even where wording differs.
  - extra:  colors, legendary, token.

Scry looks cards up by name (row 0 = unknown), so a card it never trained on still has a meaningful vector.

    python scripts/build_card_vectors.py                      # Qwen3-Embedding-8B (best; ~16 GB download)
    python scripts/build_card_vectors.py --model Qwen/Qwen3-Embedding-0.6B --out runs/cards/vectors_small.npz
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from mtgrl.engine import CARDS_ROOT, REPO_ROOT  # noqa: E402

SETS_DIR = REPO_ROOT / "engine" / "phase" / "data" / "mtgjson" / "sets"
INSTRUCTION = ("Represent this Magic: The Gathering card by its gameplay role and effects, so that cards that "
               "play similarly are close together")
COLORS = ["White", "Blue", "Black", "Red", "Green"]
PCA_DIMS = 256
MIN_RULE_COUNT = 3  # rule tokens seen on fewer cards than this are dropped as noise


def type_line(card_type: dict) -> str:
    left = " ".join(card_type.get("supertypes", []) + card_type.get("core_types", []))
    subs = " ".join(card_type.get("subtypes", []))
    return f"{left} — {subs}" if subs else left


def mana_text(cost) -> tuple[str, int]:
    if not isinstance(cost, dict) or cost.get("type") != "Cost":
        return "no mana cost", 0
    generic, shards = cost.get("generic", 0) or 0, cost.get("shards", [])
    parts = ([f"{generic} generic"] if generic else []) + shards
    value = generic + sum(0 if s == "X" else 1 for s in shards)
    return ", ".join(parts) or "zero", value


def stat(v) -> str | None:
    if isinstance(v, dict):
        return str(v.get("value")) if v.get("type") == "Fixed" else "*"
    return None if v is None else str(v)


def describe_card(entry: dict) -> str:
    name = entry["name"]
    text = entry.get("oracle_text") or ""
    for alias in {name, name.split(",")[0]}:  # legends often refer to themselves by their short name
        if len(alias) > 3:
            text = re.sub(re.escape(alias), "this card", text)
    cost, value = mana_text(entry.get("mana_cost"))
    lines = [f"{type_line(entry.get('card_type') or {})}.", f"Mana cost: {cost} (mana value {value})."]
    colors = [c for c in COLORS if c in (entry.get("color_identity") or [])]
    lines.append(f"Colors: {', '.join(colors) or 'colorless'}.")
    p, t = stat(entry.get("power")), stat(entry.get("toughness"))
    if p is not None and t is not None:
        lines.append(f"Power/toughness: {p}/{t}.")
    if stat(entry.get("loyalty")):
        lines.append(f"Starting loyalty: {stat(entry.get('loyalty'))}.")
    if text:
        lines.append(f"Rules text: {text}")
    return " ".join(lines)


def describe_token(tok: dict) -> str:
    lines = [f"Token. {tok.get('type', 'Token')}."]
    colors = [c for c in COLORS if c[0] in (tok.get("colors") or []) or c in (tok.get("colors") or [])]
    lines.append(f"Colors: {', '.join(colors) or 'colorless'}.")
    if tok.get("power") is not None:
        lines.append(f"Power/toughness: {tok.get('power')}/{tok.get('toughness')}.")
    if tok.get("text"):
        lines.append(f"Rules text: {tok['text']}")
    return " ".join(lines)


def rule_tokens(entry: dict) -> set[str]:
    """Exact mechanics from the engine's parsed rules: keyword names plus every enum-like value inside
    abilities, triggers, statics and replacements, tagged with the field that holds it
    (e.g. "effect.type:PutCounter", "count.type:Fixed", "effect.counter_type:P1P1", "produced:Green")."""
    out = set()
    for kw in entry.get("keywords") or []:
        out.add(f"kw:{kw if isinstance(kw, str) else next(iter(kw))}")

    def enum_like(x) -> bool:
        return isinstance(x, str) and 0 < len(x) <= 30 and " " not in x

    def walk(v, parent):
        if isinstance(v, dict):
            for k, x in v.items():
                if k in ("description", "target_prompt", "name"):
                    continue
                if enum_like(x):
                    out.add(f"{parent}.{k}:{x}")
                elif x is True:
                    out.add(f"{parent}.{k}")
                else:
                    walk(x, k)
        elif isinstance(v, list):
            for x in v:
                if enum_like(x):
                    out.add(f"{parent}:{x}")
                else:
                    walk(x, parent)

    for field in ("abilities", "triggers", "static_abilities", "replacements"):
        walk(entry.get(field) or [], field)
    return out


def standard_tokens(cards: dict) -> dict[str, list[dict]]:
    """Tokens defined in the sets that Standard-legal cards are printed in, grouped by name."""
    sets = {code for e in cards.values() for code in (e.get("printings") or [])}
    tokens: dict[str, list[dict]] = collections.defaultdict(list)
    for code in sorted(sets):
        path = SETS_DIR / f"{code}.json"
        if not path.exists():
            continue
        for tok in json.loads(path.read_text(encoding="utf-8"))["data"].get("tokens") or []:
            if tok.get("name"):
                tokens[tok["name"].lower()].append(tok)
    return tokens


def embed(texts: list[str], model_name: str, batch: int, gpu_gib: float, cpu_gib: float = 48,
          offload_dir: str | None = None) -> np.ndarray:
    """Qwen3-Embedding usage per its model card: instruction prompt, left padding, last-token pooling, L2 norm.
    Full bf16 weights; layers that don't fit in `gpu_gib` of VRAM are offloaded to RAM (up to `cpu_gib`), then
    to disk (`offload_dir`). Exact either way, just slower."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    model = AutoModel.from_pretrained(model_name, dtype=torch.bfloat16, device_map="auto",
                                      max_memory={0: f"{gpu_gib}GiB", "cpu": f"{cpu_gib}GiB"},
                                      offload_folder=offload_dir).eval()
    device = next(model.parameters()).device
    prompt = f"Instruct: {INSTRUCTION}\nQuery: "
    order = np.argsort([len(t) for t in texts])  # similar lengths per batch = less padding
    out = None
    start = time.time()
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            idx = order[i:i + batch]
            enc = tokenizer([prompt + texts[j] for j in idx], padding=True, truncation=True, max_length=1024,
                            return_tensors="pt").to(device)
            hidden = model(**enc).last_hidden_state[:, -1]  # left padding: last position is the last token
            vecs = F.normalize(hidden.float(), dim=-1).cpu().numpy()
            if out is None:
                out = np.zeros((len(texts), vecs.shape[1]), np.float32)
            out[idx] = vecs
            if (i // batch) % 25 == 0:
                print(f"  embedded {i + len(idx)}/{len(texts)} ({time.time() - start:.0f}s)", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-Embedding-8B")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--gpu-gib", type=float, default=6.5, help="VRAM for model layers; the rest goes to RAM")
    ap.add_argument("--out", default="data/card_vectors.npz")
    ap.add_argument("--full-out", default="runs/cards/card_vectors_full.npy", help="unreduced embeddings")
    args = ap.parse_args()

    data = json.loads((CARDS_ROOT / "card-data.json").read_text(encoding="utf-8"))
    cards = {k: v for k, v in data.items() if (v.get("legalities") or {}).get("standard") == "legal"}
    tokens = {k: v for k, v in standard_tokens(cards).items() if k not in cards}
    print(f"{len(cards)} Standard-legal card faces, {len(tokens)} token names")

    keys = ["<unknown>"] + sorted(cards) + [f"token:{k}" for k in sorted(tokens)]
    texts = ([""] + [describe_card(cards[k]) for k in sorted(cards)]
             + [describe_token(tokens[k][0]) for k in sorted(tokens)])

    rules = [set()] + [rule_tokens(cards[k]) for k in sorted(cards)] + [
        {f"kw:{kw}" for t in tokens[k] for kw in (t.get("keywords") or [])} for k in sorted(tokens)]
    counts = collections.Counter(t for r in rules for t in r)
    vocab = sorted(t for t, c in counts.items() if c >= MIN_RULE_COUNT)
    col = {t: i for i, t in enumerate(vocab)}
    rule_mat = np.zeros((len(keys), len(vocab)), np.uint8)
    for i, r in enumerate(rules):
        for t in r:
            if t in col:
                rule_mat[i, col[t]] = 1

    extra = np.zeros((len(keys), 7), np.float32)  # 5 colors, legendary, token
    for i, k in enumerate(keys[1:], start=1):
        if k.startswith("token:"):
            tok = tokens[k[6:]][0]
            extra[i, :5] = [float(c[0] in (tok.get("colors") or [])) for c in COLORS]
            extra[i, 6] = 1.0
        else:
            e = cards[k]
            extra[i, :5] = [float(c in (e.get("color_identity") or [])) for c in COLORS]
            extra[i, 5] = float("Legendary" in (e.get("card_type") or {}).get("supertypes", []))

    print(f"embedding {len(texts) - 1} descriptions with {args.model}", flush=True)
    full_emb = embed(texts[1:], args.model, args.batch, args.gpu_gib)
    full = np.vstack([np.zeros((1, full_emb.shape[1]), np.float32), full_emb])

    # PCA over real cards (row 0 stays zero = unknown).
    centered = full[1:] - full[1:].mean(0)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    dims = min(PCA_DIMS, vt.shape[0])
    text = np.zeros((len(keys), dims), np.float32)
    text[1:] = centered @ vt[:dims].T
    text[1:] /= text[1:].std()  # unit-scale for the network
    explained = float((s[:dims] ** 2).sum() / (s ** 2).sum())

    Path(args.full_out).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.full_out, full.astype(np.float16))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, keys=np.array(keys), text=text.astype(np.float16), rules=rule_mat,
                        rule_vocab=np.array(vocab), extra=extra, descriptions=np.array(texts),
                        model=np.array(args.model), instruction=np.array(INSTRUCTION))
    print(f"wrote {args.out}: {len(keys)} rows, text {dims} dims (PCA keeps {explained:.1%} of variance), "
          f"{len(vocab)} rule tokens")


if __name__ == "__main__":
    main()
