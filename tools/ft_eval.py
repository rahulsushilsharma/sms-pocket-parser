#!/usr/bin/env python3
"""Score the fine-tuned fallback model. Shared by the laptop (MNN) and the Colab notebook (HF).

    ~/.venvs/mnn/bin/python tools/ft_eval.py --model DIR [--gold test|dev|all] [--set out/ft/eval_test.jsonl]
                                             [--limit N] [--show 20]

--gold scores REAL hand-verified rows (out/gold.jsonl, local only) on the fields gold has.
--set scores a built set ({"body", "label"}) on every label field.
Colab: `from ft_eval import INSTR, user_msg, parse, norm, score` so train and eval share one definition.
"""
import argparse
import difflib
import hashlib
import json
import re
import sys
import time

INSTR = "Extract this bank SMS as JSON with kind, amount, direction, bank, last4, merchant."
TRAINED = ["kind", "amount", "direction", "bank", "last4", "merchant"]
FIELDS = ["kind", "amount", "direction", "bank", "last4", "accountType", "cardType", "merchant", "balance", "ref"]


def user_msg(body):
    return f"{INSTR}\nSMS: {body[:600]}"  # 600: training truncation, keeps long ads from blowing up memory


def snap(merchant, body):
    """The model re-spells merchants ('airteel'); replace with the closest word span actually in the SMS."""
    if "@" in merchant and merchant.lower() in body.lower():  # verbatim VPA: snapping would widen it to 'UPI-x@bank'
        return merchant
    toks = re.findall(r"[\w@.\-*]+", body)
    best, score = merchant, 0.0
    for i in range(len(toks)):
        for j in range(i + 1, min(i + 7, len(toks)) + 1):
            s = difflib.SequenceMatcher(None, merchant.lower(), " ".join(toks[i:j]).lower()).ratio()
            if s > score:
                best, score = " ".join(toks[i:j]), s
    return best if score >= 0.6 else merchant


def parse(out, body=None):
    m = re.search(r"\{[^{}]*\}", out or "", re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}
    if body and isinstance(d.get("merchant"), str) and d["merchant"]:
        d["merchant"] = snap(d["merchant"], body)
    return d


def _merchant(s):
    if not s:
        return None
    s = re.sub(r"[^a-z0-9@.\- ]", " ", str(s).lower().replace("*", " "))
    return " ".join(t for t in s.split() if not re.search(r"\d{4,}", t)).strip(" .-") or None


def _money(a):
    if a in (None, "", "null"):
        return None
    try:
        return round(float(str(a).replace(",", "")), 2)
    except ValueError:
        return "BAD"


def _upper(v):
    return str(v).upper().strip() or None if v not in (None, "") else None


def norm(p):
    kind = _upper(p.get("kind")) or "DROP"
    if kind in ("NONE", "NULL", "IGNORED"):
        kind = "DROP"
    if kind == "DROP":
        return {f: None for f in FIELDS} | {"kind": "DROP"}
    bank = _upper(p.get("bank"))
    bank = bank.replace("BANK", "").split()[0] if bank and bank.replace("BANK", "").strip() else None
    return {"kind": kind, "amount": _money(p.get("amount")), "direction": _upper(p.get("direction")), "bank": bank,
            "last4": re.sub(r"\D", "", str(p.get("last4") or ""))[-4:] or None,
            "accountType": _upper(p.get("accountType")), "cardType": _upper(p.get("cardType")),
            "merchant": _merchant(p.get("merchant")), "balance": _money(p.get("balance")),
            "ref": str(p["ref"]).strip() if p.get("ref") else None}


def score(pairs, fields, show=0):
    """pairs: [(body, want_dict, got_dict)]. Prints per-field accuracy and the DROP false-positive rate."""
    n = len(pairs)
    ok = {f: 0 for f in fields}
    exact, misses = 0, []
    drops = fp = 0
    for body, want, got in pairs:
        w, g = norm(want), norm(got)
        bad = [f for f in fields if w[f] != g[f]]
        for f in fields:
            ok[f] += f not in bad
        exact += not bad
        drops += w["kind"] == "DROP"
        fp += w["kind"] == "DROP" and g["kind"] != "DROP"  # ad/OTP turned into a txn: the costly error
        misses += [(f, w[f], g[f], " ".join(body.split())[:80]) for f in bad]
    print(f"\nn={n} exact={exact / n:.1%} drop_fp={fp}/{drops} " + " ".join(f"{f}={ok[f] / n:.0%}" for f in fields))
    for m in misses[:show]:
        print("  MISS %-11s want=%r got=%r | %s" % m)
    return exact / n


def gold_rows(split):
    split_of = lambda t: "dev" if int(hashlib.md5(t.encode()).hexdigest(), 16) % 2 == 0 else "test"
    rows = [json.loads(l) for l in open("out/gold.jsonl", encoding="utf-8") if l.strip()]
    return [(g["body"], g) for g in rows if g.get("verified") and (split == "all" or split_of(g["template"]) == split)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="MNN model dir (has config.json)")
    ap.add_argument("--gold", choices=["dev", "test", "all"])
    ap.add_argument("--set")
    ap.add_argument("--all-fields", action="store_true", help="with --set, score all 10 fields instead of the 6 trained fields")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--show", type=int, default=20)
    a = ap.parse_args()
    if bool(a.gold) == bool(a.set):
        sys.exit("give exactly one of --gold or --set")
    if a.gold:
        rows, fields = gold_rows(a.gold), TRAINED
    else:
        rows = [(r["body"], r["label"]) for r in map(json.loads, open(a.set, encoding="utf-8"))]
        fields = FIELDS if a.all_fields else TRAINED
    rows = rows[:a.limit] if a.limit else rows

    import MNN.llm as mllm  # only the laptop path needs MNN
    llm = mllm.create(f"{a.model}/config.json")
    llm.load()
    llm.set_config({"sampler_type": "greedy", "max_new_tokens": 96})
    pairs, t0 = [], time.time()
    for body, want in rows:
        llm.reset()
        pairs.append((body, want, parse(llm.response(user_msg(body), False), body)))
    print(f"{(time.time() - t0) / len(rows) * 1000:.0f} ms/SMS", file=sys.stderr)
    score(pairs, fields, a.show)


if __name__ == "__main__":
    main()
