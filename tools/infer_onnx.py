#!/usr/bin/env python3
"""Standalone Python inference + decoder for the 2M/5M INT8 ONNX PocketExtractor bundles.

This is a 1:1 port of `android/PocketExtractorOnnx.kt` (answer / bestSpan / sliceSpan /
cleanExtractedBank) so the release bundles can be run without PyTorch or Android. It matches
`research/arch/models.py:PocketExtractor._decode_one` and the published scores.

Usage:
    python3 tools/infer_onnx.py --model-dir out/release_v2 --prefix v2_ext5m_bpe1024_bankaug \
        "SBI Card XX5808: Rs.35937 spent at Flipkart on 26-08-2025."

    # one SMS per line on stdin
    python3 tools/infer_onnx.py --model-dir out/release_v2 --prefix full_ext2m_bpe1024 --stdin

    # aggregate evaluation on a {"body","label"} JSONL (no SMS text is printed)
    python3 tools/infer_onnx.py --model-dir out/release_v2 --prefix full_ext5m_bpe1024 \
        --set bench/public_bench.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Import the module directly: the research.arch package needs torch, this script must not.
sys.path.append(str(ROOT / "research" / "arch"))

from tokenizer import load_tokenizer  # noqa: E402

# Must stay in sync with android/PocketExtractorOnnx.kt and research/arch/config.py.
KINDS = ["DROP", "SPEND", "INCOME", "REFUND", "CARD_PAYMENT", "TRANSFER"]
DIRECTIONS = ["NONE", "DEBIT", "CREDIT"]
DEFAULT_BANKS = [
    "NONE", "AXIS", "BOB", "BOI", "CANARA", "CITI", "FEDERAL", "HDFC", "HSBC",
    "ICICI", "IDBI", "IDFC", "INDUSIND", "KOTAK", "PNB", "RBL", "SBI", "SC",
    "UNION", "YES", "OTHER",
]
BANK_STOPWORDS = {"THE", "OF", "A", "C", "AC", "FROM", "BY", "VIA", "YOUR", "DEAR"}
CANON_PHRASE_MAP = [
    ("state bank", "SBI"),
    ("punjab national", "PNB"),
    ("bank of baroda", "BOB"),
    ("bank of india", "BOI"),
    ("standard chartered", "SC"),
    ("citibank", "CITI"),
]

AMOUNT_RE = re.compile(r"\d[\d,]*(?:\.\d{1,2})?")
NON_ALNUM_SPACE_RE = re.compile(r"[^A-Z0-9 ]")
BANK_WORD_RE = re.compile(r"BANK\b")
TRIM_CHARS = " \t\r\n.,:;/-|()[]{}\"'"
MAX_BODY_CHARS = 600


def argmax(values) -> int:
    """First index of the maximum (strict >, matching Kotlin argmax)."""
    best_i = 0
    best_v = values[0]
    for i in range(1, len(values)):
        if values[i] > best_v:
            best_v = values[i]
            best_i = i
    return best_i


def best_span(span_logits, seq_len: int, si: int, ei: int, max_w: int) -> tuple[int, int]:
    """Highest-scoring start/end span inside the body tokens; (0, 0) means null.

    Mirrors Kotlin bestSpan: BOS (0) and SEP (seq_len - 1) are not valid content tokens,
    start and end are scored independently, and ties keep the earliest (s, e).
    """
    seq_len = int(seq_len)
    content_end = seq_len - 1 if seq_len > 1 else 1
    starts = np.asarray(span_logits[:, si], dtype=np.float64)
    ends = np.asarray(span_logits[:, ei], dtype=np.float64)
    best_score = float(starts[0] + ends[0])
    bs = be = 0
    for s in range(1, content_end):
        e_hi = min(content_end, s + max_w)
        if e_hi <= s:
            continue
        scores = starts[s] + ends[s:e_hi]
        rel = int(scores.argmax())
        score = float(scores[rel])
        if score > best_score:
            best_score = score
            bs = s
            be = s + rel
    return bs, be


def slice_span(body_bytes: bytes, offsets: list[tuple[int, int]], span: tuple[int, int]) -> str | None:
    """Slice the original UTF-8 SMS bytes for a span over body tokens (input position = token + 1)."""
    s, e = span
    if s <= 0 or s - 1 >= len(offsets) or e - 1 >= len(offsets) or e < s:
        return None
    b0 = min(max(offsets[s - 1][0], 0), len(body_bytes))
    b1 = min(max(offsets[e - 1][1], b0), len(body_bytes))
    if b1 <= b0:
        return None
    text = body_bytes[b0:b1].decode("utf-8", errors="replace").strip()
    return text or None


def clean_extracted_bank(raw: str | None) -> str | None:
    """Generic canonical bank cleaner, matching Kotlin cleanExtractedBank and models.py."""
    if not raw:
        return None
    s = raw.strip(TRIM_CHARS)
    if not s:
        return None
    low = s.lower()
    for phrase, canon in CANON_PHRASE_MAP:
        if phrase in low:
            return canon
    cleaned = NON_ALNUM_SPACE_RE.sub(" ", s.upper())
    cleaned = BANK_WORD_RE.sub("", cleaned)
    cleaned = cleaned.replace("BANK", " ")
    for tok in cleaned.split(" "):
        if tok and tok not in BANK_STOPWORDS:
            return tok
    return None


def build_input_ids(tok, sms_body: str, max_seq_len: int = 1024):
    """Clip to 600 chars, tokenize with byte offsets, build [BOS] + tokens[:max_seq_len-2] + [SEP]."""
    clipped = sms_body[:MAX_BODY_CHARS]
    ids, offsets = tok.encode_with_offsets(clipped)
    max_body = max(1, max_seq_len - 2)
    n = min(len(ids), max_body)
    seq = [tok.bos_id] + ids[:n] + [tok.sep_id]
    return clipped, seq, offsets[:n]


def decode_outputs(
    kind_logits,
    dir_logits,
    bank_logits,
    span_logits,
    seq_len: int,
    body: str,
    offsets: list[tuple[int, int]],
    bank_vocab: list[str],
) -> dict:
    """Decode the four ONNX outputs into the compact transaction dict (dict order = JSON field order)."""
    kind = KINDS[argmax(kind_logits)]
    if kind == "DROP":
        return {"kind": "DROP"}

    direction = DIRECTIONS[argmax(dir_logits)]
    bank_label = bank_vocab[argmax(bank_logits)]
    body_bytes = body.encode("utf-8", errors="replace")

    def extract(si: int, ei: int, max_w: int) -> str | None:
        span = best_span(span_logits, seq_len, si, ei, max_w)
        return slice_span(body_bytes, offsets, span)

    amount = None
    amt_raw = extract(0, 1, 24)
    if amt_raw:
        m = AMOUNT_RE.search(amt_raw)
        if m:
            try:
                amount = f"{float(m.group(0).replace(',', '')):.2f}"
            except ValueError:
                amount = None

    last4 = None
    l4_raw = extract(2, 3, 10)
    if l4_raw:
        digits = re.sub(r"\D", "", l4_raw)[-4:]
        if len(digits) == 4:
            last4 = digits

    merchant = extract(4, 5, 64)

    if bank_label == "NONE":
        bank = None
    elif bank_label == "OTHER":
        bank = clean_extracted_bank(extract(6, 7, 24))
    else:
        bank = bank_label

    res = {"kind": kind}
    if amount is not None:
        res["amount"] = amount
    if direction != "NONE":
        res["direction"] = direction
    if bank is not None:
        res["bank"] = bank
    if last4 is not None:
        res["last4"] = last4
    if merchant is not None:
        res["merchant"] = merchant
    return res


class OnnxExtractor:
    """Loaded bundle: ONNX session + tokenizer + config, with Kotlin-equivalent answer()."""

    def __init__(self, onnx_path: Path, tok, config: dict, session):
        self.onnx_path = Path(onnx_path)
        self.tok = tok
        self.config = config
        self.session = session
        self.max_seq_len = int(config.get("max_seq_len", 1024))
        self.bank_vocab = list(config.get("bank_vocab") or DEFAULT_BANKS)

    @classmethod
    def open(cls, model_dir: str | Path, prefix: str | None = None, threads: int = 4) -> "OnnxExtractor":
        import onnxruntime as ort

        model_dir = Path(model_dir)
        if prefix:
            candidates = [model_dir / f"{prefix}.int8.onnx", model_dir / f"{prefix}.onnx"]
            onnx_path = next((p for p in candidates if p.is_file()), None)
        else:
            onnx_path = None
        if onnx_path is None:
            found = sorted(p for p in model_dir.glob("*.onnx") if p.is_file())
            onnx_path = found[0] if found else None
        if onnx_path is None:
            raise FileNotFoundError(f"no ONNX model in {model_dir}")

        name = onnx_path.name
        stem = name[:-len(".int8.onnx")] if name.endswith(".int8.onnx") else name[:-len(".onnx")]
        tok_path = model_dir / f"{stem}.tokenizer.json"
        if not tok_path.is_file():
            tok_path = model_dir / "tokenizer.json"
        cfg_path = model_dir / f"{stem}.config.json"
        if not cfg_path.is_file():
            cfg_path = model_dir / "config.json"
        if not tok_path.is_file() or not cfg_path.is_file():
            raise FileNotFoundError(f"missing tokenizer/config next to {onnx_path}")

        tok = load_tokenizer(tok_path)
        config = json.loads(cfg_path.read_text(encoding="utf-8"))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(threads)
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        return cls(onnx_path, tok, config, session)

    def logits(self, sms_body: str):
        clipped, ids, offsets = build_input_ids(self.tok, sms_body, self.max_seq_len)
        outputs = self.session.run(None, {"input_ids": np.asarray([ids], dtype=np.int64)})
        return outputs, clipped, ids, offsets

    def predict(self, sms_body: str) -> dict:
        outputs, clipped, ids, offsets = self.logits(sms_body)
        kind_logits, dir_logits, bank_logits, span_logits = outputs
        return decode_outputs(
            kind_logits[0], dir_logits[0], bank_logits[0], span_logits[0],
            len(ids), clipped, offsets, self.bank_vocab,
        )

    def answer(self, sms_body: str) -> str:
        """Compact JSON string, identical to Kotlin PocketExtractorOnnx.answer()."""
        return json.dumps(self.predict(sms_body), separators=(",", ":"))


def _evaluate(extractor: OnnxExtractor, set_path: Path, snap: bool) -> dict:
    """Aggregate-only scoring on a {"body","label"} JSONL (no SMS text is printed)."""
    if str(ROOT / "tools") not in sys.path:
        sys.path.insert(0, str(ROOT / "tools"))
    from ft_eval import TRAINED, norm, snap as snap_fn

    rows = [json.loads(line) for line in open(set_path, encoding="utf-8") if line.strip()]
    exact = drops = fp = 0
    ok = {f: 0 for f in TRAINED}
    for r in rows:
        got = extractor.predict(r["body"])
        if snap and isinstance(got.get("merchant"), str) and got["merchant"]:
            got["merchant"] = snap_fn(got["merchant"], r["body"])
        w, g = norm(r["label"]), norm(got)
        bad = [f for f in TRAINED if w[f] != g[f]]
        for f in TRAINED:
            ok[f] += f not in bad
        exact += int(not bad)
        drops += int(w["kind"] == "DROP")
        fp += int(w["kind"] == "DROP" and g["kind"] != "DROP")
    n = len(rows)
    return {
        "n": n,
        "exact": round(exact / max(1, n), 4),
        "drop_fp": fp,
        "drop_total": drops,
        "fields": {f: round(ok[f] / max(1, n), 4) for f in TRAINED},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, required=True, help="Directory with <prefix>.int8.onnx + tokenizer + config")
    ap.add_argument("--prefix", default=None, help="Bundle prefix, e.g. v2_ext5m_bpe1024_bankaug")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--stdin", action="store_true", help="Read one SMS per line from stdin")
    ap.add_argument("--set", type=Path, default=None, help='Aggregate evaluation on a {"body","label"} JSONL')
    ap.add_argument("--no-snap", action="store_true", help="Disable merchant snapping when scoring --set")
    ap.add_argument("--snap-merchant", action="store_true", help="Apply merchant snapping to single-SMS answers")
    ap.add_argument("sms", nargs="*", help="SMS text(s) to parse")
    args = ap.parse_args()

    ext = OnnxExtractor.open(args.model_dir, args.prefix, threads=args.threads)

    if args.set is not None:
        print(json.dumps(_evaluate(ext, args.set, snap=not args.no_snap), indent=2))
        return

    if args.stdin:
        texts = [line.rstrip("\n") for line in sys.stdin if line.strip()]
    else:
        texts = args.sms
    if not texts:
        ap.error("provide SMS text, --stdin, or --set")

    snap_fn = None
    if args.snap_merchant:
        if str(ROOT / "tools") not in sys.path:
            sys.path.insert(0, str(ROOT / "tools"))
        from ft_eval import snap as snap_fn  # noqa: F811

    for body in texts:
        out = ext.predict(body)
        if snap_fn is not None and isinstance(out.get("merchant"), str) and out["merchant"]:
            out["merchant"] = snap_fn(out["merchant"], body)
        print(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
