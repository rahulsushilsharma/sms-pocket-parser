#!/usr/bin/env python3
"""Privacy-preserving local evaluator for PocketExtractor checkpoints on a local hand-verified gold JSONL.

Prints aggregate accuracy counts ONLY (exact, 95% CI, per-field %, DROP FP) — never prints, copies,
or writes any SMS body text. Uses the exact gold_rows() split hash and norm/snap logic from tools/ft_eval.py.

Usage:
    python3 research/scripts/eval_private_gold.py \
        --checkpoint out/colab_artifacts/checkpoints/full_ext5m_bpe1024 \
        --gold-path /path/to/gold.jsonl --split test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from ft_eval import TRAINED, norm, snap  # noqa: E402
from research.arch.models import load_model  # noqa: E402
from research.arch.tokenizer import load_tokenizer  # noqa: E402
from research.eval.benchmark import bootstrap_ci  # noqa: E402


def load_gold(gold_path: Path, split: str) -> list[tuple[str, dict]]:
    split_of = lambda t: "dev" if int(hashlib.md5(t.encode()).hexdigest(), 16) % 2 == 0 else "test"
    rows = [json.loads(l) for l in open(gold_path, encoding="utf-8") if l.strip()]
    return [
        (g["body"], g)
        for g in rows
        if g.get("verified") and (split == "all" or split_of(g["template"]) == split)
    ]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--gold-path", type=Path, default=Path("out/gold.jsonl"))
    ap.add_argument("--split", choices=["dev", "test", "all"], default="test")
    args = ap.parse_args()

    if not args.gold_path.exists():
        raise SystemExit(f"Gold file not found: {args.gold_path}")

    rows = load_gold(args.gold_path, args.split)
    model, _ = load_model(args.checkpoint, map_location="cpu")
    model.eval()
    tok = load_tokenizer(args.checkpoint / "tokenizer.json")

    hits = []
    ok = {f: 0 for f in TRAINED}
    drops = fp = 0
    for body, want in rows:
        got = model.predict(body, tok)
        if isinstance(got.get("merchant"), str) and got["merchant"]:
            got["merchant"] = snap(got["merchant"], body)
        w, g = norm(want), norm(got)
        bad = [f for f in TRAINED if w[f] != g[f]]
        for f in TRAINED:
            ok[f] += f not in bad
        hits.append(int(not bad))
        drops += int(w["kind"] == "DROP")
        fp += int(w["kind"] == "DROP" and g["kind"] != "DROP")

    n = len(rows)
    exact = sum(hits) / max(1, n)
    ci_lo, ci_hi = bootstrap_ci(hits)
    summary = {
        "checkpoint": args.checkpoint.name,
        "split": f"gold_{args.split}",
        "n": n,
        "exact": round(exact, 4),
        "exact_ci95": [ci_lo, ci_hi],
        "drop_fp": fp,
        "drop_total": drops,
        "fields": {f: round(ok[f] / max(1, n), 4) for f in TRAINED},
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
