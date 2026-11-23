#!/usr/bin/env python3
"""Group parser output by message template and show where the parser is weak.

    sh gradlew :engine:run --args="--in $PWD/messages.jsonl --show all" > out/parse_all.tsv
    python tools/templates.py [--in out/parse_all.tsv] [--only drop|weak] [--top 60]

A template is the body with VPAs and digit-bearing tokens masked, cut to the first 9 words.
Flags:
  DROP?  looks financial (amount + money verb) but the parser dropped it
  WEAK   parsed, but merchant or last4 is null in over half the rows
Output stays on screen; nothing is written. Real SMS text: do not paste it anywhere shared.
"""
import argparse
import re
from collections import defaultdict

COLS = ["kind", "amount", "direction", "bank", "last4", "merchant", "conf"]
MONEY = re.compile(r"(?i)(rs\.?|inr|₹)\s*\d|(debited|credited) by\s+\d")
VERB = re.compile(r"(?i)debit|credit|spent|sent|paid|received|refund|reversed|withdrawn")


def skeleton(body):
    b = re.sub(r"\S+@\S+", "VPA", body)
    # Any token holding a digit is a value ("05Oct24", "X3366", "Rs.500"): mask it whole.
    return " ".join("#" if re.search(r"\d", t) else t for t in b.split()[:9])


def load(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        f = line.rstrip("\n").split("\t")
        if f[0] == "DROP" and len(f) == 3:
            rows.append(dict(kind="DROP", sender=f[1], body=f[2]))
        elif len(f) == 8:
            rows.append(dict(zip(COLS, f[:7]), body=f[7]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="out/parse_all.tsv")
    ap.add_argument("--only", choices=["drop", "weak"])
    ap.add_argument("--top", type=int, default=60)
    a = ap.parse_args()

    groups = defaultdict(list)
    for r in load(a.inp):
        groups[(r["kind"], skeleton(r["body"]))].append(r)

    out = []
    for (kind, sk), rs in groups.items():
        if kind == "DROP":
            flag = "DROP?" if MONEY.search(rs[0]["body"]) and VERB.search(rs[0]["body"]) else ""
            nulls = ""
        else:
            nm = sum(r["merchant"] == "null" for r in rs) / len(rs)
            nl = sum(r["last4"] == "null" for r in rs) / len(rs)
            flag = "WEAK" if kind in ("SPEND", "INCOME") and (nm > .5 or nl > .5) else ""
            nulls = f"m0={nm:.0%} l0={nl:.0%}"
        if a.only == "drop" and flag != "DROP?" or a.only == "weak" and flag != "WEAK":
            continue
        out.append((len(rs), kind, flag, nulls, sk))

    total = sum(len(v) for v in groups.values())
    print(f"rows={total} templates={len(groups)} shown={min(len(out), a.top)}/{len(out)}")
    for n, kind, flag, nulls, sk in sorted(out, key=lambda t: -t[0])[: a.top]:
        print(f"{n:5} {kind:12} {flag:5} {nulls:14} {sk}")


if __name__ == "__main__":
    main()
