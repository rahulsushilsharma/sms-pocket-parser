#!/usr/bin/env python3
"""Ranjit0034/finee-dataset (Apache-2.0, synthetic Indian bank SMS) -> build_sets.py --extra rows.

    python3 -I tools/finee.py --bodies-out DIR/in.jsonl  DIR/{train,valid,test}.jsonl   # engine input
    sh gradlew -q :engine:run --args="--in DIR/in.jsonl --show json" | grep '^{' > DIR/labels.jsonl
    python3 -I tools/finee.py --labels DIR/labels.jsonl --out out/finee.jsonl
    python3 tools/build_sets.py --extra out/finee.jsonl

Labels come from our regex engine, not finee's own JSON, so all training rows share one labeller.
Engine DROPs are skipped: on a synthetic set of transactions they are mostly engine misses, i.e. wrong labels.
"""
import argparse
import json
import os

FIELDS = ["kind", "amount", "direction", "bank", "last4", "accountType", "cardType", "merchant", "balance", "ref"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--bodies-out")
    ap.add_argument("--labels")
    ap.add_argument("--gold", default="out/gold.jsonl")
    ap.add_argument("--out", default="out/finee.jsonl")
    a = ap.parse_args()

    if a.bodies_out:
        seen = {}
        for path in a.files:
            for l in open(path, encoding="utf-8"):
                seen.setdefault(json.loads(l)["messages"][1]["content"].split("\n\n", 1)[-1], None)
        with open(a.bodies_out, "w", encoding="utf-8") as f:
            for i, b in enumerate(seen):
                f.write(json.dumps({"id": i, "sender": "VM-BANKAL", "body": b, "timestamp": 0}, ensure_ascii=False) + "\n")
        print("bodies", len(seen))
        return

    norm_ws = lambda s: " ".join(s.split())
    gold = {norm_ws(json.loads(l)["body"]) for l in open(a.gold, encoding="utf-8") if l.startswith("{")} if os.path.exists(a.gold) else set()
    n = kept = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for l in open(a.labels, encoding="utf-8"):
            j = json.loads(l); n += 1
            if j["kind"] == "DROP" or norm_ws(j["body"]) in gold:
                continue
            f.write(json.dumps({"body": j["body"], "label": {k: j.get(k) for k in FIELDS}}, ensure_ascii=False) + "\n")
            kept += 1
    print(f"labelled {n}, kept {kept} -> {a.out}")


if __name__ == "__main__":
    main()
