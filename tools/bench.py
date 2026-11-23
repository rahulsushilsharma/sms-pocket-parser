#!/usr/bin/env python3
"""On-device benchmark for the fallback model: build input sets, score what the phone answered.

    python3 tools/bench.py make            # out/bench/public_bench.jsonl (publishable) + gold_test.jsonl (private)
    # push + run + pull: see docs/open-source-model.md "On-device benchmark"
    python3 tools/bench.py score out/bench/public_bench.jsonl      # reads .out.jsonl + .meta.json next to it
    python3 tools/bench.py score out/bench/gold_test.jsonl --gold test

public_bench: finee + synth rows NOT in the public train set, fixed seed, stratified by kind. Fabricated data only,
so its numbers and rows can go in the model card. gold_test: real verified SMS bodies, delete from phone after use.
"""
import argparse
import collections
import json
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(__file__))
from ft_eval import gold_rows, parse, score  # noqa: E402

PER_KIND = {"DROP": 100}  # others 40 each; DROP false positives are the costly error
PER_KIND_DEFAULT = 40
TRAINED = ["kind", "amount", "direction", "bank", "last4", "merchant"]  # the fields the model is trained to output


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def make(a):
    os.makedirs("out/bench", exist_ok=True)
    train = {r["body"] for r in jl(a.train)}
    pool = collections.defaultdict(list)
    for p in a.public:
        for r in jl(p):
            if r["body"] not in train:
                pool[r["label"]["kind"]].append({"body": r["body"], "label": r["label"]})
    rnd, rows = random.Random(5), []
    for k, rs in sorted(pool.items()):
        rows += rnd.sample(rs, min(PER_KIND.get(k, PER_KIND_DEFAULT), len(rs)))
    rnd.shuffle(rows)
    assert not {r["body"] for r in rows} & train, "bench row is in train"
    with open("out/bench/public_bench.jsonl", "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    gold = gold_rows("test")
    with open("out/bench/gold_test.jsonl", "w", encoding="utf-8") as f:
        for body, _ in gold: f.write(json.dumps({"body": body}, ensure_ascii=False) + "\n")
    print("public_bench", len(rows), dict(collections.Counter(r["label"]["kind"] for r in rows)), "| gold_test", len(gold))


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def score_cmd(a):
    out = jl(a.set + ".out.jsonl")
    meta = json.load(open(a.set + ".meta.json", encoding="utf-8"))
    if a.gold:
        want = dict(gold_rows(a.gold))
    else:
        want = {r["body"]: r["label"] for r in jl(a.set)}
    # score the app's own parse (Kotlin FallbackJson, incl. snap) when the phone recorded it; else the raw answer
    app = all("app" in o for o in out)
    pairs = [(o["body"], want[o["body"]], (o["app"] or {"kind": "DROP"}) if app else parse(o["answer"], o["body"])) for o in out]
    print("scoring:", "app parse (FallbackJson on device)" if app else "raw answer + python snap")
    assert len(pairs) == len(jl(a.set)), f"phone answered {len(pairs)} of {len(jl(a.set))}"
    exact = score(pairs, TRAINED, a.show)
    ms = [o["ms"] for o in out]
    lat = {"mean": round(statistics.mean(ms)), "p50": pct(ms, .5), "p90": pct(ms, .9), "p99": pct(ms, .99), "max": max(ms)}
    print(f"latency ms {lat}  load {meta['load_ms']} ms  peak RSS {meta['peak_rss_mb']} MB  | {meta['device']} ({meta['soc']}, Android {meta['android']})")
    print("gate < 1000 ms/SMS (p50):", "PASS" if lat["p50"] < 1000 else "FAIL")
    if not a.gold:  # publishable summary for the model card
        res = {"set": os.path.basename(a.set), "n": len(pairs), "exact": round(exact, 4), "latency_ms": lat} | meta
        json.dump(res, open(a.set + ".result.json", "w", encoding="utf-8"), indent=2)
        print("wrote", a.set + ".result.json")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--train", default="out/ft_public/train_v2vol.jsonl")
    m.add_argument("--public", nargs="*", default=["out/finee.jsonl", "out/synth.jsonl"])
    s = sub.add_parser("score")
    s.add_argument("set")
    s.add_argument("--gold", choices=["dev", "test", "all"])
    s.add_argument("--show", type=int, default=10)
    a = ap.parse_args()
    make(a) if a.cmd == "make" else score_cmd(a)


if __name__ == "__main__":
    main()
