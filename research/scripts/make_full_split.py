#!/usr/bin/env python3
"""Build the all-banks `train_full_allbanks.jsonl` used by the shipped `full_*` bundles.

It is the union of the three non-OOD splits produced by `make_splits.py`:
`train_research` (13,513) + `val_id` (711) + `test_holdout_bank` (1,710) = 15,934 rows,
which keeps every bank while preserving the template-disjoint `val_unseen_tpl` and
`test_unseen_tpl` evaluation sets.

Usage:
    python3 research/scripts/make_full_split.py --splits out/research_splits
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PARTS = ("train_research", "val_id", "test_holdout_bank")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=Path, default=Path("out/research_splits"))
    args = ap.parse_args()

    rows = []
    for name in PARTS:
        path = args.splits / f"{name}.jsonl"
        part = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        print(f"{name}: {len(part)} rows")
        rows.extend(part)

    out = args.splits / "train_full_allbanks.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {out}: {len(rows)} rows")


if __name__ == "__main__":
    main()
