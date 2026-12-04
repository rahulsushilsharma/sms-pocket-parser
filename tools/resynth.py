#!/usr/bin/env python3
"""Re-synthesise the real inbox formats: keep each masked SMS's wording, regenerate every value.

    python3 tools/resynth.py                      # -> out/resynth_in.jsonl (engine input)
    sh gradlew -q :engine:run --args="--in $PWD/out/resynth_in.jsonl --show json" | grep '^{' > out/resynth_engine.jsonl
    python3 tools/resynth.py --labels out/resynth_engine.jsonl    # -> out/resynth.jsonl ({"body", "label"})
    python3 tools/build_sets.py --no-real --extra out/resynth.jsonl out/finee.jsonl out/synth.jsonl --out out/ft_public

Per fill: merchant span and masked names -> random invented payee; VPAs, URLs -> fresh fakes; dates/times -> random
valid ones; every other digit run -> random digits of the same shape (same source string -> same fake within one SMS).
Labels come from the engine on the new body; rows whose kind differs from the source row's are dropped.
Gold-test templates are skipped entirely, so `ft_eval.py --gold test` stays a blind gate.
"""
import argparse
import collections
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
from build_sets import LABEL_FIELDS, jl, split_of  # noqa: E402
from mask import FIRST, LAST, SHOPS, span_regex  # noqa: E402
from synth import MERCHANTS, PAYEES  # noqa: E402
from templates import skeleton  # noqa: E402

K = {"DROP": 3}  # fills per template; transactions get K_DEFAULT
K_DEFAULT = 25
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DATE = re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}|\d{1,2}[- ]?[A-Za-z]{3}[- ]?\d{2,4})\b")
TIME = re.compile(r"\b\d{2}:\d{2}(?::\d{2})?\b")
VPA = re.compile(r"[\w.\-]+@[A-Za-z]+")
URL = re.compile(r"https?://[^\s]+|\b[\w-]+\.(?:in|com|ly)/[^\s]+")
DIGITS = re.compile(r"\d+")


def fake_date(rnd, s):
    d, m, y = rnd.randint(1, 28), rnd.randint(1, 12), rnd.choice([2025, 2026])
    if re.match(r"\d{4}-", s): return f"{y}-{m:02d}-{d:02d}"
    if re.search(r"[A-Za-z]", s):
        sep = "-" if "-" in s else " " if " " in s else ""
        yy = str(y) if len(re.findall(r"\d+", s)[-1]) == 4 else str(y)[2:]
        return f"{d:02d}{sep}{MONTHS[m - 1]}{sep}{yy}"
    sep = re.search(r"[-/.]", s).group(0)
    return f"{d:02d}{sep}{m:02d}{sep}{y if len(s.split(sep)[-1]) == 4 else str(y)[2:]}"


def fake_digits(rnd, s):
    first = str(rnd.randint(1, 9)) if s[0] != "0" else "0"
    return first + "".join(str(rnd.randint(0, 9)) for _ in s[1:])


def payee(rnd, like):
    p = rnd.choice(SHOPS + PAYEES + MERCHANTS + [f"{rnd.choice(FIRST)} {rnd.choice(LAST)}"] * 6)
    return p.upper() if like.isupper() else p


def fill(rnd, body, merchant, names):
    """One synthetic copy of a masked body. Placeholders first so later regexes never touch inserted text."""
    slots, out = [], body
    base = max((ord(c) for c in body if 0xE000 <= ord(c) <= 0xF8FF), default=0xDFFF) + 1

    def put(val):
        slots.append(val); return chr(base + len(slots) - 1)  # one private-use char: no later regex can match inside it

    # a UPI-handle merchant stays a handle: VPA.sub below refills it; a name swap here taught "VPA <shop>"
    if merchant and "@" not in merchant and (rx := span_regex(merchant)):
        out = rx.sub(lambda m: put(payee(rnd, m.group(0))), out)
    for n in names:
        out = n.sub(lambda m: put(payee(rnd, m.group(0))), out)
    out = URL.sub(lambda m: put(f"https://bit.ly/{fake_digits(rnd, '9' * 6)}"), out)
    out = VPA.sub(lambda m: put(f"{rnd.choice(FIRST).lower()}{rnd.randint(1, 999)}@{m.group(0).split('@')[1]}"), out)
    out = DATE.sub(lambda m: put(fake_date(rnd, m.group(0))), out)
    out = TIME.sub(lambda m: put(":".join(f"{rnd.randint(0, 23 if i == 0 else 59):02d}" for i in range(m.group(0).count(":") + 1))), out)
    same = {}
    out = DIGITS.sub(lambda m: put(same.setdefault(m.group(0), fake_digits(rnd, m.group(0)))), out)
    if not slots:
        return out
    return re.sub(f"[{chr(base)}-{chr(base + len(slots) - 1)}]", lambda m: slots[ord(m.group(0)) - base], out)


def block_regex(path):
    terms = [t.strip() for t in open(path, encoding="utf-8") if t.strip()] if os.path.exists(path) else []
    return re.compile("|".join(r"\b" + re.escape(t) for t in terms), re.I) if terms else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--messages", default="messages.jsonl")
    ap.add_argument("--masked", default="out/masked.jsonl")
    ap.add_argument("--masked-labels", default="out/masked_labels.jsonl")
    ap.add_argument("--gold", default="out/gold.jsonl")
    ap.add_argument("--mask-map", default="out/mask_map.json")
    ap.add_argument("--labels", help="engine json on out/resynth_in.jsonl: writes out/resynth.jsonl")
    ap.add_argument("--out", default="out/resynth.jsonl")
    ap.add_argument("--block", default="out/resynth_block.txt", help="private terms (login IDs, employer): skip sources holding one")
    a = ap.parse_args()
    src_path = a.out.replace(".jsonl", "_src.jsonl")

    if a.labels:  # pass 2: attach engine labels, keep kind-consistent rows
        src = {r["body"]: r["kind"] for r in jl(src_path)}
        kept, bad = [], collections.Counter()
        for j in jl(a.labels):
            if j["body"] not in src: continue
            if j["kind"] != src[j["body"]]:
                bad[f"{src[j['body']]}->{j['kind']}"] += 1; continue
            lab = {f: (j.get(f) if j["kind"] != "DROP" else None) for f in LABEL_FIELDS} | {"kind": j["kind"]}
            kept.append({"body": j["body"], "label": lab})
        with open(a.out, "w", encoding="utf-8") as f:
            for r in kept: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(len(kept), dict(collections.Counter(r["label"]["kind"] for r in kept)), "kind changed:", dict(bad.most_common(8)))
        return

    orig = {r["id"]: r["body"] for r in jl(a.messages)}
    mlab = {j["body"]: j for j in jl(a.masked_labels)}
    gold = [g for g in jl(a.gold) if g.get("verified")]
    test_tpl = {skeleton(g["body"]) for g in gold if split_of(g["template"]) == "test"}
    fake_names = {v.lower() for v in json.load(open(a.mask_map, encoding="utf-8"))["names"].values()}
    # real merchants (5+ chars: shorter ones are English words like "grab") also appear in OTPs/mandates/promos
    real_m = {j.get("merchant", "").lower() for j in mlab.values() if j.get("merchant") and "@" not in j["merchant"]}
    names = [span_regex(n) for n in sorted(fake_names | {m for m in real_m if len(m) >= 5}, key=len, reverse=True) if span_regex(n)]

    block = block_regex(a.block)
    by_tpl, skipped = collections.defaultdict(list), collections.Counter()
    for r in jl(a.masked):
        ob, mb = orig[r["id"]], r["body"]
        if mb not in mlab: skipped["no engine label"] += 1; continue
        # free text no fill rewrites: login usernames, employer-targeted offers
        if block and block.search(mb): skipped["blocked term"] += 1; continue
        if skeleton(ob) in test_tpl: skipped["gold-test template"] += 1; continue
        by_tpl[skeleton(ob)].append(mlab[mb])

    rnd, rows, sources = random.Random(23), {}, set()
    for tpl, srcs in by_tpl.items():
        k = K.get(srcs[0]["kind"], K_DEFAULT)
        added = 0
        for i in range(k * 3):  # extra tries: duplicates collapse
            if added >= k: break
            s = srcs[i % len(srcs)]
            sources.add(s["body"])
            b = fill(rnd, s["body"], s.get("merchant") if s["kind"] != "DROP" else None, names)
            if b not in rows:
                rows[b] = {"body": b, "kind": s["kind"], "tpl": tpl, "sender": s.get("sender", "VM-BANKAL")}
                added += 1
    # self-checks: no gold-test format, no masked source copied through unchanged when it held a value
    assert not any(r["tpl"] in test_tpl for r in rows.values())
    copied = sum(b in sources and re.search(r"\d{3}", b) is not None for b in rows)  # 3+: what mask.py treats as private
    print(f"templates {len(by_tpl)}  rows {len(rows)}  " + str(dict(collections.Counter(r["kind"] for r in rows.values()))))
    print("skipped", dict(skipped), " digit-bearing sources copied unchanged:", copied)
    assert copied == 0
    assert not any(re.search("[\x00\ue000-\uf8ff]", b) for b in rows), "unresolved placeholder"
    assert not block or not any(block.search(b) for b in rows)
    with open(src_path, "w", encoding="utf-8") as f, open(a.out.replace(".jsonl", "_in.jsonl"), "w", encoding="utf-8") as g:
        for n, r in enumerate(rows.values()):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            g.write(json.dumps({"id": n, "sender": r["sender"], "body": r["body"], "timestamp": 0}) + "\n")


if __name__ == "__main__":
    main()
