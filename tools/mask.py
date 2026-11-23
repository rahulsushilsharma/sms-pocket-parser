#!/usr/bin/env python3
"""Mask real SMS into shareable copies: structure kept, private values replaced with consistent fakes.

    sh gradlew :engine:run --args="--in $PWD/messages.jsonl --show json" | grep '^{' > out/labels.jsonl
    python tools/mask.py [--in messages.jsonl] [--labels out/labels.jsonl] [--names out/mask_names.txt]
                         [--out out/masked.jsonl]

Replaced: digit runs of 3+ (except years 20xx), VPAs, every merchant the engine extracts (except the
KEEP brands below and in --keep), names listed in --names (one per line: your own name, family, anyone in free text),
URL paths. Phone-number senders (personal chat) are dropped. Ends with a leak self-check.
out/ is gitignored: masked.jsonl is shareable for training, mask_map.json (real -> fake) never is.
"""
import argparse
import hashlib
import json
import os
import random
import re

FIRST = ["Arjun", "Meera", "Kabir", "Isha", "Rohan", "Tara", "Vivek", "Nisha", "Aman", "Pooja", "Dev", "Sana",
         "Karan", "Riya", "Neel", "Anika", "Varun", "Divya", "Yash", "Kavya", "Manoj", "Leela", "Suresh", "Gita"]
LAST = ["Mehta", "Iyer", "Kapoor", "Nair", "Joshi", "Rao", "Verma", "Das", "Pillai", "Bose", "Malhotra", "Reddy"]
SHOPS = ["Lotus Mart", "Green Basket", "City Medicos", "Sai Traders", "Urban Cafe", "Bright Electronics",
         "Star Kirana", "Metro Fuels", "Quick Bites", "Royal Sweets", "Nova Stores", "Om Enterprises"]
VPA_HOSTS = ["okaxis", "oksbi", "okicici", "okhdfcbank", "ybl", "paytm"]
# Generic words and big brands: not private, and masking them would garble ads and OTPs.
# Add your own brand merchants (one per line) to --keep; that file stays in gitignored out/.
KEEP = {"upi", "na"}
KEEP_PREFIX = ("airtel", "amazon", "flipkart", "google", "jio", "netflix", "paypal", "swiggy", "zomato")


class Faker:
    def __init__(self, seed=42):
        self.rnd, self.used = random.Random(seed), set()
        self.digits, self.names, self.vpas = {}, {}, {}

    def _fresh(self, gen):
        for _ in range(1000):
            v = gen()
            if v not in self.used:
                self.used.add(v)
                return v
        raise RuntimeError("fake pool exhausted")

    def name(self):
        r = self.rnd
        return self._fresh(lambda: r.choice([f"{r.choice(FIRST)} {r.choice(LAST)}"] * 2 + [f"{r.choice(SHOPS)} {r.randint(1, 99)}"]))

    def vpa(self, real):
        r = self.rnd
        if real not in self.vpas:
            self.vpas[real] = self._fresh(lambda: f"{r.choice(FIRST).lower()}{r.randint(10, 9999)}@{r.choice(VPA_HOSTS)}")
        return self.vpas[real]

    def number(self, run):
        if len(run) <= 2 or (len(run) == 4 and run.startswith("20")):  # days/months/paise/years: not private
            return run
        r = self.rnd
        if run not in self.digits:
            self.digits[run] = self._fresh(lambda: str(r.randint(1, 9)) + "".join(str(r.randint(0, 9)) for _ in run[1:]))
        return self.digits[run]


def span_regex(text):
    """'fp food panda' -> regex matching 'fp*Food Panda' in a body."""
    toks = [re.escape(t) for t in re.split(r"[^a-z0-9@.]+", text.lower()) if t]
    return re.compile(r"(?i)(?<![A-Za-z0-9])" + r"[^A-Za-z0-9@]{1,3}".join(toks) + r"(?![A-Za-z0-9])") if toks else None


def mask_all(msgs, merchants, extra_names, fk, keep=frozenset()):
    keep = KEEP | set(keep)
    merchants = {m for m in merchants if m and "@" not in m and m not in keep and not m.startswith(KEEP_PREFIX)}
    names = {n.strip().lower() for n in extra_names if n.strip()}
    pats = []
    for m in sorted(merchants | names, key=len, reverse=True):  # longest first so full names win over parts
        rx = span_regex(m)
        if rx:
            fk.names[m] = fk.name()
            pats.append((rx, fk.names[m]))
    # names glued together in usernames/ids ("FirstnameLastname123")
    glued = [re.compile("(?i)" + re.escape(n.replace(" ", ""))) for n in names if " " in n]
    for r in msgs:  # a fake must never equal some other real number
        fk.used.update(re.findall(r"\d{4,}", r["body"]))  # 3-digit space too small; 3-digit runs are amounts
    out = []
    for r in msgs:
        if re.match(r"[+\d]", r["sender"]):  # phone-number senders = personal chat, not banks
            continue
        b = r["body"]
        for rx in glued:
            b = rx.sub(lambda _: fk.name().replace(" ", ""), b)
        b = re.sub(r"[\w.\-]+@[A-Za-z]+", lambda m: fk.vpa(m.group(0)), b)
        for rx, fake in pats:
            b = rx.sub(lambda m, f=fake: f.upper() if m.group(0).isupper() else f, b)
        b = re.sub(r"\d+", lambda m: fk.number(m.group(0)), b)
        b = re.sub(r"(https?://\S+?/)\S+", lambda m: m.group(1) + "".join(chr(97 + int(c, 16)) for c in hashlib.md5(m.group(0).encode()).hexdigest()[:8]), b)  # letters only: no fake digit runs
        out.append(r | {"body": b})
    return out, merchants | names


def leaks(out, fk, private):
    text = "\n".join(r["body"] for r in out).lower()
    found = [v for v in fk.vpas if v.lower() in text]
    found += [m for m in private if len(m) > 3 and re.search(r"(?<![a-z])" + re.escape(m) + r"(?![a-z])", text)]
    found += [d for d in fk.digits if len(d) >= 5 and re.search(r"(?<!\d)" + d + r"(?!\d)", text)]
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="messages.jsonl")
    ap.add_argument("--labels", default="out/labels.jsonl", help="engine --show json output for --in")
    ap.add_argument("--names", default="out/mask_names.txt")
    ap.add_argument("--keep", default="out/mask_keep.txt")
    ap.add_argument("--out", default="out/masked.jsonl")
    a = ap.parse_args()
    msgs = [json.loads(l) for l in open(a.inp, encoding="utf-8") if l.strip()]
    labels = [json.loads(l) for l in open(a.labels, encoding="utf-8") if l.startswith("{")]
    names = open(a.names, encoding="utf-8").read().splitlines() if os.path.exists(a.names) else []
    if not names:
        print(f"warning: {a.names} missing or empty: your own name will not be masked")
    keep = {k.strip().lower() for k in open(a.keep, encoding="utf-8")} - {""} if os.path.exists(a.keep) else set()
    fk = Faker()
    out, private = mask_all(msgs, {l.get("merchant") for l in labels if l["kind"] != "DROP"}, names, fk, keep)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump({"digits": fk.digits, "names": fk.names, "vpas": fk.vpas},
              open(os.path.join(os.path.dirname(a.out) or ".", "mask_map.json"), "w"))
    bad = leaks(out, fk, private)
    print(f"masked {len(out)}/{len(msgs)} msgs, {len(fk.names)} names, {len(fk.vpas)} vpas, "
          f"{len(fk.digits)} numbers; leaks={len(bad)}")
    for l in bad[:30]:
        print("  LEAK", l)
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
