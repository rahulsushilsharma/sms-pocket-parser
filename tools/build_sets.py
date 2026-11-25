#!/usr/bin/env python3
"""Build fallback-model train/eval sets from masked real SMS (+ optional synthetic/public rows).

    sh gradlew :engine:run --args="--in $PWD/out/masked.jsonl --show json" | grep '^{' > out/masked_labels.jsonl
    python tools/build_sets.py [--extra out/synth.jsonl ...] [--holdout-banks KOTAK,RBL] [--out out/ft]

Real rows: labels = engine output on the masked text, kept only where masking did not change `kind`.
Splits are by template (gold.py's dev/test hash), so eval_test holds formats never seen in training.
--extra rows are {"body", "label": {...}} (label in LABEL_FIELDS); rows whose label.bank is in
--holdout-banks go to eval_bank only, to measure brand-new banks.
Outputs train/eval_dev/eval_test/eval_bank.jsonl as {"body", "label"}: all masked or synthetic, shareable.
"""
import argparse
import collections
import hashlib
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
from templates import skeleton  # noqa: E402
from mask import span_regex  # noqa: E402

LABEL_FIELDS = ["kind", "amount", "direction", "bank", "last4", "accountType", "cardType", "merchant", "balance", "ref"]
CAP = {"DROP": 2}  # rows kept per template; transactions get DEFAULT_CAP
DEFAULT_CAP = 25
AMOUNT_DROP_CAP = 8
AMOUNT = re.compile(r"(?i)(?:rs\.?|inr|₹)\s*\d")


def split_of(template):  # must match the eval harness so gold dev/test stay comparable
    return "dev" if int(hashlib.md5(template.encode()).hexdigest(), 16) % 2 == 0 else "test"


def label(j):
    return {f: (j.get(f) if j["kind"] != "DROP" else None) for f in LABEL_FIELDS} | {"kind": j["kind"]}


def verbatim(row, stats):
    """Merchant target = the span as written in the SMS, so the model copies instead of re-spelling."""
    m = row["label"].get("merchant")
    rx = span_regex(m) if m else None
    hit = rx.search(row["body"]) if rx else None
    stats["merchant verbatim" if hit else "merchant kept normalised" if m else "no merchant"] += 1
    if hit:
        row["label"]["merchant"] = hit.group(0)
    return row


def jl(path):
    if not os.path.exists(path): return []  # real-SMS inputs are optional: public builds use --no-real --extra only
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.startswith("{")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--messages", default="messages.jsonl")
    ap.add_argument("--labels", default="out/labels.jsonl", help="engine json on real SMS")
    ap.add_argument("--masked", default="out/masked.jsonl")
    ap.add_argument("--masked-labels", default="out/masked_labels.jsonl", help="engine json on masked SMS")
    ap.add_argument("--gold", default="out/gold.jsonl")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--holdout-banks", default="")
    ap.add_argument("--out", default="out/ft")
    ap.add_argument("--no-real", action="store_true", help="train on --extra rows only; masked real rows feed evals only (public model)")
    a = ap.parse_args()

    orig = {r["id"]: r["body"] for r in jl(a.messages)}
    olab = {j["body"]: j for j in jl(a.labels)}
    mlab = {j["body"]: j for j in jl(a.masked_labels)}
    gold = {g["body"]: g for g in jl(a.gold) if g.get("verified")}
    test_tpl = {skeleton(g["body"]) for g in gold.values() if split_of(g["template"]) == "test"}
    norm_ws = lambda s: " ".join(s.split())  # gold bodies came through the TSV, which flattens whitespace
    gold_ws = {norm_ws(b): g for b, g in gold.items()}

    rnd, spans = random.Random(7), collections.Counter()
    by_tpl, evals, skipped = collections.defaultdict(list), collections.defaultdict(list), collections.Counter()
    for r in jl(a.masked):
        ob, mb = orig[r["id"]], r["body"]
        if ob not in olab or mb not in mlab:
            skipped["no engine label"] += 1; continue
        if olab[ob]["kind"] != mlab[mb]["kind"]:
            skipped["kind changed by masking"] += 1; continue
        row = verbatim({"body": mb, "label": label(mlab[mb])}, spans)
        g = gold_ws.get(norm_ws(ob))
        if g:
            evals["eval_" + split_of(g["template"])].append(row)
        if skeleton(ob) in test_tpl:
            skipped["test template"] += 1; continue
        if a.no_real:
            skipped["real row (--no-real)"] += 1; continue
        by_tpl[skeleton(ob)].append(row)

    hold = {b.strip().upper() for b in a.holdout_banks.split(",") if b.strip()}
    for path in a.extra:
        for r in jl(path):
            lab = {f: r["label"].get(f) for f in LABEL_FIELDS}
            row = verbatim({"body": r["body"], "label": lab}, spans)
            if (lab.get("bank") or "").upper() in hold:
                evals["eval_bank"].append(row); continue
            if skeleton(r["body"]) in test_tpl:  # same rule as real rows: keeps gold test blind
                skipped["extra test template"] += 1; continue
            by_tpl["x:" + skeleton(r["body"])].append(row)

    train = []
    for key, rows in by_tpl.items():
        cap = DEFAULT_CAP if key.startswith("x:") else CAP.get(rows[0]["label"]["kind"], DEFAULT_CAP)
        if rows[0]["label"]["kind"] == "DROP" and AMOUNT.search(rows[0]["body"]) and not (a.no_real and key.startswith("x:")):
            cap = AMOUNT_DROP_CAP  # promos/OTPs/reminders with an amount: the costly false positives
        train += rnd.sample(rows, min(cap, len(rows)))
    rnd.shuffle(train)
    os.makedirs(a.out, exist_ok=True)
    sets = {"train": train} | {k: list({e["body"]: e for e in v}.values()) for k, v in evals.items()}
    for name, rows in sets.items():
        with open(f"{a.out}/{name}.jsonl", "w", encoding="utf-8") as f:
            for x in rows:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        print(f"{name:10} {len(rows):6}  " + " ".join(f"{k}={v}" for k, v in collections.Counter(x["label"]["kind"] for x in rows).most_common()))
    print("skipped", dict(skipped))
    print("spans", dict(spans))
    # self-checks: held-out formats and banks never reach train
    tb = {x["body"] for x in train}
    assert not tb & {e["body"] for e in sets.get("eval_test", [])}, "test-split row leaked into train"
    assert not any(skeleton(x["body"]) in test_tpl for x in train), "gold-test template in train"
    assert not tb & {e["body"] for e in sets.get("eval_bank", [])}, "held-out bank leaked into train"
    assert not any((x["label"].get("bank") or "").upper() in hold for x in train), "held-out bank in train"


if __name__ == "__main__":
    main()
