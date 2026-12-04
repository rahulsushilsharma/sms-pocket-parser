"""Gate for the public model: train must hold public/resynth rows only, and no real SMS values.

    python tools/leak_check.py out/ft_public/train.jsonl out/finee.jsonl out/synth.jsonl [--resynth out/resynth.jsonl]
Fails (exit 1) if:
- a train body is in none of the given source files;
- a finee/synth row holds a 60-char window of a real SMS (masked.jsonl, gold.jsonl);
- a resynth row holds a real value: mask_map digits (6+) / VPAs / names, or a real engine merchant that is not a
  public brand. Resynth rows keep real wording by design, so the 60-char test does not apply to them.
Writes out/resynth_review.txt: rare words found in only one resynth format and nowhere in finee/synth,
for a human to skim for unlisted names. Prints counts only, never real text.
"""
import argparse
import collections
import json
import re
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from mask import KEEP_PREFIX, SHOPS  # noqa: E402
from synth import MERCHANTS, PAYEES  # noqa: E402
from resynth import block_regex  # noqa: E402

CHUNK = 60  # 40 still hits shared bank boilerplate; 60 means a copied SMS


def bodies(path):
    return [json.loads(l)["body"] for l in open(path, encoding="utf-8") if l.startswith("{")]


def norm(s):
    return " ".join(s.lower().split())


def word_in(word, text):
    return re.search(r"(?<![a-z0-9])" + re.escape(word) + r"(?![a-z0-9])", text) is not None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("public", nargs="*")
    ap.add_argument("--resynth")
    a = ap.parse_args()

    train = bodies(a.train)
    pub = {b for p in a.public for b in bodies(p)}
    rs = set(bodies(a.resynth)) if a.resynth else set()
    not_public = sum(b not in pub and b not in rs for b in train)

    text = "\n".join(norm(b) for b in train if b not in rs)
    real = [norm(b) for p in ("out/masked.jsonl", "out/gold.jsonl") for b in bodies(p)]
    real_hits = sum(any(b[i:i + CHUNK] in text for i in range(0, max(1, len(b) - CHUNK + 1), CHUNK // 2)) for b in real)

    hits = collections.Counter()
    rtrain = [norm(b) for b in train if b in rs]
    if rtrain:
        rtext = "\n".join(rtrain)
        m = json.load(open("out/mask_map.json", encoding="utf-8"))
        src = "\n".join(norm(b) for b in bodies("out/masked.jsonl"))
        # 8+ digits never collide randomly; 6-7 digits require presence in masked.jsonl to avoid random-collision FPs
        hits["digits"] = sum((k in rtext and (len(k) >= 8 or k in src)) for k in m["digits"] if len(k) >= 6)
        hits["vpas"] = sum(k.lower() in rtext for k in m["vpas"])
        hits["names"] = sum(word_in(k.lower(), rtext) for k in m["names"])
        block = block_regex("out/resynth_block.txt")
        hits["blocked"] = sum(bool(block.search(b)) for b in rtrain) if block else 0
        merchants = {json.loads(l).get("merchant") for p in ("out/labels.jsonl", "out/masked_labels.jsonl")
                     for l in open(p, encoding="utf-8") if l.startswith("{")}
        merchants = {x.lower() for x in merchants if x and len(x) >= 5 and "@" not in x and not x.lower().startswith(KEEP_PREFIX)}
        fake = {v.lower() for v in m["names"].values()} | {x.lower() for x in SHOPS + PAYEES + MERCHANTS}
        merchants -= fake  # mask.py's own fake names, also written into masked_labels
        pubtext = "\n".join(norm(b) for b in pub)
        hits["merchants"] = sum(word_in(x, rtext) and not word_in(x, pubtext) for x in merchants)
        # review list: rare words unique to a single resynth format
        seen = collections.defaultdict(set)
        for b in rtrain:
            for w in set(re.findall(r"[a-z]{3,}", b)):
                seen[w].add(re.sub(r"\d", "#", b[:40]))
        dic = {w.strip().lower() for w in open("/usr/share/dict/words", encoding="utf-8")} if os.path.exists("/usr/share/dict/words") else set()
        rare = sorted(w for w, fmts in seen.items() if len(fmts) == 1 and not word_in(w, pubtext)
                      and w not in dic and w.rstrip("s") not in dic)
        os.makedirs("out", exist_ok=True)
        open("out/resynth_review.txt", "w", encoding="utf-8").write("\n".join(rare) + "\n")
        print(f"review list: {len(rare)} words -> out/resynth_review.txt")

    print(f"train {len(train)}  not_public {not_public}  real_sms_hits {real_hits}  resynth_value_hits {dict(hits)}")
    sys.exit(1 if not_public or real_hits or any(hits.values()) else 0)


if __name__ == "__main__":
    main()
