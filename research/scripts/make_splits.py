#!/usr/bin/env python3
"""Build leak-free research train/val/OOD splits for SMS Pocket Parser architecture experiments.

Why this exists:
    bench/public_bench.jsonl shares ~97% template skeletons with ft_public/train.jsonl (it only excludes
    exact bodies). Evaluating scratch-trained 2M-15M models solely on public_bench.jsonl rewards template
    memorization and hides OOD collapse on unseen bank formats or unseen banks.

This script builds 5 strictly controlled splits from any source JSONL(s) (or --synth-only via tools/synth.py):
    1. train_research.jsonl     — training rows (disjoint from bench, holdout banks, and unseen-tpl splits)
    2. val_id.jsonl             — in-distribution dev split (same template pool as train, disjoint bodies)
    3. val_unseen_tpl.jsonl     — template-disjoint dev split (0% skeleton overlap with train; for model selection!)
    4. test_unseen_tpl.jsonl    — template-disjoint blind test split (0% skeleton overlap with train/val)
    5. test_holdout_bank.jsonl  — bank-disjoint blind test split (0% bank overlap with train, e.g. KOTAK,RBL)

Usage:
    # From built train.jsonl (e.g. out/ft/train.jsonl):
    python3 research/scripts/make_splits.py --in out/ft/train.jsonl --out out/research_splits

    # Standalone public-repo reproducible run (no external files needed):
    python3 research/scripts/make_splits.py --synth-only --synth-n 6000 --out out/research_splits
"""
import argparse
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from templates import skeleton  # noqa: E402
import synth  # noqa: E402


def _stable_bucket(key: str) -> int:
    return int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16) % 100


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def _write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def generate_synth_rows(n: int = 6000, seed: int = 42) -> list[dict]:
    rnd = random.Random(seed)
    rows = []
    per_tpl = max(1, n // len(synth.TEMPLATES))
    for t in synth.TEMPLATES:
        for _ in range(per_tpl):
            body, lab = synth.make(rnd, t)
            rows.append({"body": body, "label": lab})
    rnd.shuffle(rows)
    return rows


def build_splits(
    rows: list[dict],
    bench_bodies: set[str],
    holdout_banks: set[str],
    val_id_frac: float = 0.05,
    unseen_val_pct: int = 10,
    unseen_test_pct: int = 10,
    seed: int = 7,
) -> dict[str, list[dict]]:
    rnd = random.Random(seed)
    seen_bodies: set[str] = set()
    clean_rows = []
    for r in rows:
        body = r["body"]
        if body in bench_bodies or body in seen_bodies:
            continue
        seen_bodies.add(body)
        clean_rows.append({"body": body, "label": r["label"]})

    holdout_bank_rows = []
    remaining = []
    for r in clean_rows:
        bank = (r["label"].get("bank") or "").upper().replace("BANK", "").strip()
        bank_code = bank.split()[0] if bank else ""
        if bank_code and bank_code in holdout_banks:
            holdout_bank_rows.append(r)
        else:
            remaining.append(r)

    # Group remaining rows by template skeleton for strict template-disjoint val & test
    by_skel: dict[str, list[dict]] = collections.defaultdict(list)
    for r in remaining:
        by_skel[skeleton(r["body"])].append(r)

    train_pool, val_unseen, test_unseen = [], [], []
    for skel, grp in sorted(by_skel.items()):
        b = _stable_bucket(skel)
        if b < unseen_test_pct:
            test_unseen.extend(grp)
        elif b < unseen_test_pct + unseen_val_pct:
            val_unseen.extend(grp)
        else:
            train_pool.extend(grp)

    rnd.shuffle(train_pool)
    n_val_id = max(1, int(len(train_pool) * val_id_frac)) if len(train_pool) > 20 else 0
    val_id = train_pool[:n_val_id]
    train_rows = train_pool[n_val_id:]

    # Hard anti-leakage assertions
    train_bodies = {r["body"] for r in train_rows}
    train_skels = {skeleton(r["body"]) for r in train_rows}
    assert not (train_bodies & bench_bodies), "bench body leaked into train"
    assert not (train_bodies & {r["body"] for r in val_id}), "val_id leaked into train"
    assert not (train_skels & {skeleton(r["body"]) for r in val_unseen}), "val_unseen_tpl template leaked into train"
    assert not (train_skels & {skeleton(r["body"]) for r in test_unseen}), "test_unseen_tpl template leaked into train"
    for r in train_rows:
        bk = (r["label"].get("bank") or "").upper().replace("BANK", "").strip()
        bk = bk.split()[0] if bk else ""
        assert bk not in holdout_banks, f"holdout bank {bk} leaked into train"

    rnd.shuffle(val_unseen)
    rnd.shuffle(test_unseen)
    rnd.shuffle(holdout_bank_rows)

    return {
        "train_research": train_rows,
        "val_id": val_id,
        "val_unseen_tpl": val_unseen,
        "test_unseen_tpl": test_unseen,
        "test_holdout_bank": holdout_bank_rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inputs", nargs="*", type=Path, default=[], help="Source JSONL files")
    ap.add_argument("--synth-only", action="store_true", help="Generate standalone synthetic data via tools/synth.py")
    ap.add_argument("--synth-n", type=int, default=6000)
    ap.add_argument("--bench", type=Path, default=ROOT / "bench/public_bench.jsonl")
    ap.add_argument("--holdout-banks", default="KOTAK,RBL")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rows = []
    if args.synth_only:
        rows.extend(generate_synth_rows(n=args.synth_n, seed=args.seed))
    for p in args.inputs:
        rows.extend(_load_jsonl(p))
    if not rows:
        sys.exit("Pass at least one --in JSONL file or --synth-only")

    bench_bodies = {r["body"] for r in _load_jsonl(args.bench)} if args.bench.exists() else set()
    holdout_banks = {b.strip().upper() for b in args.holdout_banks.split(",") if b.strip()}

    splits = build_splits(rows, bench_bodies=bench_bodies, holdout_banks=holdout_banks, seed=args.seed)
    for name, srows in splits.items():
        _write_jsonl(args.out / f"{name}.jsonl", srows)
        skels = len({skeleton(r["body"]) for r in srows})
        kinds = " ".join(f"{k}={v}" for k, v in collections.Counter(r["label"]["kind"] for r in srows).most_common())
        print(f"{name:18s} rows={len(srows):6d}  skels={skels:4d}  {kinds}")


if __name__ == "__main__":
    main()
