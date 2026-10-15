"""Add rows to data/card_vectors.npz for the cards (and their tokens) in every fully supported deck, keeping the
existing rows exactly as they are, so trained checkpoints keep working (mtgrl.model.load grows their card
table to match).

New cards are described and embedded the same way as by build_card_vectors.py (same model and instruction). Their
text vectors use the existing PCA: the linear map from the saved full embeddings (runs/cards/card_vectors_full.npy)
to the stored 256-dim vectors is fit by least squares and applied to the new embeddings. Rule tokens use the
existing vocabulary (tokens it doesn't have are dropped).

    python scripts/extend_card_vectors.py                # all fully supported decks in phase-rs's feeds
    python scripts/extend_card_vectors.py --dry-run      # list what would be added
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from build_card_vectors import (COLORS, describe_card, describe_token, embed, rule_tokens,  # noqa: E402
                                standard_tokens)
from mtgrl.cards import card_table  # noqa: E402
from mtgrl.engine import CARDS_ROOT, REPO_ROOT, supported_meta_decks  # noqa: E402

VECTORS = REPO_ROOT / "data" / "card_vectors.npz"
FULL = REPO_ROOT / "runs" / "cards" / "card_vectors_full.npy"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--gpu-gib", type=float, default=6.5)
    ap.add_argument("--cpu-gib", type=float, default=48, help="RAM for layers beyond the GPU; the rest goes to disk")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    z = np.load(VECTORS)
    keys = [str(k) for k in z["keys"]]
    known = set(keys)
    data = json.loads((CARDS_ROOT / "card-data.json").read_text(encoding="utf-8"))

    # Every face of every card in the supported decks (faces share an oracle id), as card-data.json keys.
    names = {c.lower() for deck in supported_meta_decks().values() for c in deck}
    want = {k for k in data if k in names or k.split(" // ")[0] in names}
    oracle = {data[k].get("scryfall_oracle_id") for k in want} - {None}
    cards = {k: v for k, v in data.items() if k in want or v.get("scryfall_oracle_id") in oracle}
    table = card_table()  # names the table already resolves (e.g. via a "<name> [<id>]" key) keep their row
    new_cards = {k: v for k, v in cards.items() if k not in known and table.row(k) == 0}
    tokens = {k: v for k, v in standard_tokens(cards).items() if f"token:{k}" not in known and k not in data}
    print(f"{len(cards)} card faces in {len(supported_meta_decks())} supported decks: {len(new_cards)} new, "
          f"plus {len(tokens)} new token names")
    if args.dry_run:
        print(sorted(new_cards)[:40], sorted(tokens)[:20])
        return

    new_keys = sorted(new_cards) + [f"token:{k}" for k in sorted(tokens)]
    texts = [describe_card(new_cards[k]) for k in sorted(new_cards)] + [describe_token(tokens[k][0])
                                                                         for k in sorted(tokens)]
    vocab = [str(v) for v in z["rule_vocab"]]
    col = {t: i for i, t in enumerate(vocab)}
    rules_sets = [rule_tokens(new_cards[k]) for k in sorted(new_cards)] + [
        {f"kw:{kw}" for t in tokens[k] for kw in (t.get("keywords") or [])} for k in sorted(tokens)]
    rules = np.zeros((len(new_keys), len(vocab)), np.uint8)
    for i, r in enumerate(rules_sets):
        for t in r:
            if t in col:
                rules[i, col[t]] = 1
    extra = np.zeros((len(new_keys), 7), np.float32)
    for i, k in enumerate(new_keys):
        if k.startswith("token:"):
            tok = tokens[k[6:]][0]
            extra[i, :5] = [float(c[0] in (tok.get("colors") or [])) for c in COLORS]
            extra[i, 6] = 1.0
        else:
            e = new_cards[k]
            extra[i, :5] = [float(c in (e.get("color_identity") or [])) for c in COLORS]
            extra[i, 5] = float("Legendary" in (e.get("card_type") or {}).get("supertypes", []))

    # The existing PCA as a linear map: stored text vectors ~ (full - mean) @ W.
    full = np.load(FULL).astype(np.float32)
    mean = full[1:].mean(0)
    old_text = z["text"].astype(np.float32)
    w, *_ = np.linalg.lstsq(full[1:] - mean, old_text[1:], rcond=None)
    fit = (full[1:] - mean) @ w
    err = np.abs(fit - old_text[1:]).max()
    print(f"PCA map reproduces the stored vectors to within {err:.4f} (text std {old_text[1:].std():.2f})")
    if err > 0.05:
        raise SystemExit("the saved full embeddings don't match data/card_vectors.npz; not extending")

    model = str(z["model"])
    print(f"embedding {len(texts)} descriptions with {model}", flush=True)
    emb = embed(texts, model, args.batch, args.gpu_gib, args.cpu_gib, str(REPO_ROOT / "runs" / "cards" / "offload"))
    text = (emb - mean) @ w

    shutil.copy(VECTORS, VECTORS.with_suffix(".npz.bak"))
    np.save(FULL, np.vstack([full, emb]).astype(np.float16))
    np.savez_compressed(VECTORS, keys=np.array(keys + new_keys), text=np.vstack([old_text, text]).astype(np.float16),
                        rules=np.vstack([z["rules"], rules]), rule_vocab=z["rule_vocab"],
                        extra=np.vstack([z["extra"], extra]),
                        descriptions=np.array([str(d) for d in z["descriptions"]] + texts),
                        model=z["model"], instruction=z["instruction"])
    print(f"wrote {VECTORS}: {len(keys)} -> {len(keys) + len(new_keys)} rows (backup: {VECTORS.name}.bak)")


if __name__ == "__main__":
    main()
