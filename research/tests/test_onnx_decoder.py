"""Parity tests for the standalone ONNX decoder (tools/infer_onnx.py).

Checks that the Python decoder mirrors the Kotlin reference constants/decoder logic, matches
the PyTorch checkpoint on public_bench (up to rare INT8 quantization flips), and reproduces
the published INT8 public_bench scores for all four release bundles.

Run: ~/.venvs/pocketdec/bin/python research/tests/test_onnx_decoder.py  (needs onnxruntime + torch)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from infer_onnx import (  # noqa: E402
    CANON_PHRASE_MAP,
    DEFAULT_BANKS,
    DIRECTIONS,
    KINDS,
    OnnxExtractor,
    _evaluate,
    best_span,
    build_input_ids,
    clean_extracted_bank,
    decode_outputs,
)
from research.arch.config import DEFAULT_BANKS as CFG_BANKS  # noqa: E402
from research.arch.config import DIRECTIONS as CFG_DIRECTIONS  # noqa: E402
from research.arch.config import KINDS as CFG_KINDS  # noqa: E402

KOTLIN = (ROOT / "android" / "PocketExtractorOnnx.kt").read_text(encoding="utf-8")
RELEASE_DIR = ROOT / "out" / "release_v2"
PUBLIC_BENCH = ROOT / "bench" / "public_bench.jsonl"
PUBLISHED_PUBLIC_BENCH_INT8 = {
    "full_ext5m_bpe1024": 0.96,
    "full_ext2m_bpe1024": 0.9567,
    "v2_ext5m_bpe1024_bankaug": 0.95,
    "v2_ext2m_bpe1024_bankaug": 0.96,
}


def _kotlin_string_list(name: str) -> list[str]:
    m = re.search(rf"{name}\s*=\s*listOf\((.*?)\)", KOTLIN, re.S)
    assert m, f"missing {name} in PocketExtractorOnnx.kt"
    return re.findall(r'"([^"]*)"', m.group(1))


def test_kotlin_and_python_constants_match():
    assert KINDS == CFG_KINDS == _kotlin_string_list("KINDS")
    assert DIRECTIONS == CFG_DIRECTIONS == _kotlin_string_list("DIRECTIONS")
    assert DEFAULT_BANKS == CFG_BANKS == _kotlin_string_list("DEFAULT_BANKS")
    pairs = re.findall(r'"([^"]+)"\s+to\s+"([^"]+)"', KOTLIN)
    assert CANON_PHRASE_MAP == [tuple(p) for p in pairs]


def test_clean_extracted_bank():
    assert clean_extracted_bank("State Bank of India") == "SBI"
    assert clean_extracted_bank("BANK OF BARODA") == "BOB"
    assert clean_extracted_bank("Punjab National Bank") == "PNB"
    assert clean_extracted_bank("Kotak Mahindra Bank") == "KOTAK"
    assert clean_extracted_bank("KOTAKBANK") == "KOTAK"
    assert clean_extracted_bank("RBL Bank.") == "RBL"
    assert clean_extracted_bank("Zorva") == "ZORVA"
    assert clean_extracted_bank("  Bank  ") is None
    assert clean_extracted_bank("") is None
    assert clean_extracted_bank(None) is None


def test_best_span_ties_and_width():
    T = 20
    zeros = np.zeros((T, 8), dtype=np.float32)
    assert best_span(zeros, T, 0, 1, 24) == (0, 0)  # strict > keeps null on ties

    # Width clamp: a token at distance max_w is not a valid end for start s.
    logits = np.full((T, 8), -10.0, dtype=np.float32)
    logits[2, 0] = 5.0
    logits[2 + 4, 1] = 5.0  # distance 4 -> width 5 with inclusive end
    assert best_span(logits, T, 0, 1, 4) == (2, 2)  # end 6 excluded (e_hi = 2 + 4 = 6)
    assert best_span(logits, T, 0, 1, 5) == (2, 6)


def test_decoder_span_slicing_fields_and_drop():
    tok_path = RELEASE_DIR / "full_ext5m_bpe1024.tokenizer.json"
    if not tok_path.is_file():
        return
    from research.arch.tokenizer import load_tokenizer

    tok = load_tokenizer(tok_path)
    sms = "SBI Card XX5808: Rs.35,937.5 spent at Flipkart on 26-08-2025."
    clipped, ids, offsets = build_input_ids(tok, sms, 1024)
    T = len(ids)
    raw = clipped.encode("utf-8")

    def span_for(sub: str) -> tuple[int, int]:
        b0 = raw.index(sub.encode("utf-8"))
        b1 = b0 + len(sub.encode("utf-8"))
        s = next(i for i, (a, _) in enumerate(offsets) if a == b0) + 1
        e = next(i for i, (_, b) in enumerate(offsets) if b == b1) + 1
        return s, e

    span_logits = np.full((T, 8), -5.0, dtype=np.float32)
    spans = {
        (0, 1): span_for("Rs.35,937.5"),
        (2, 3): span_for("5808"),
        (4, 5): span_for("Flipkart"),
        (6, 7): span_for("Flipkart"),
    }
    for (si, ei), (s, e) in spans.items():
        span_logits[s, si] = 6.0
        span_logits[e, ei] = 6.0

    kind = np.full(6, -5.0, dtype=np.float32)
    kind[KINDS.index("SPEND")] = 5.0
    direction = np.full(3, -5.0, dtype=np.float32)
    direction[DIRECTIONS.index("DEBIT")] = 5.0
    bank = np.full(21, -5.0, dtype=np.float32)
    bank[DEFAULT_BANKS.index("SBI")] = 5.0

    got = decode_outputs(kind, direction, bank, span_logits, T, clipped, offsets, DEFAULT_BANKS)
    assert got == {
        "kind": "SPEND",
        "amount": "35937.50",
        "direction": "DEBIT",
        "bank": "SBI",
        "last4": "5808",
        "merchant": "Flipkart",
    }
    # Insertion order must match Kotlin's buildJsonObject order.
    assert list(got.keys()) == ["kind", "amount", "direction", "bank", "last4", "merchant"]

    # OTHER bank label slices and cleans the bank pointer span.
    bank[:] = -5.0
    bank[DEFAULT_BANKS.index("OTHER")] = 5.0
    got_other = decode_outputs(kind, direction, bank, span_logits, T, clipped, offsets, DEFAULT_BANKS)
    assert got_other["bank"] == "FLIPKART"  # span was "Flipkart" in this fixture

    # DROP returns immediately regardless of other heads.
    kind[:] = -5.0
    kind[KINDS.index("DROP")] = 5.0
    assert decode_outputs(kind, direction, bank, span_logits, T, clipped, offsets, DEFAULT_BANKS) == {"kind": "DROP"}


def test_released_bundles_reproduce_published_public_bench():
    if not PUBLIC_BENCH.is_file():
        return
    for name, expected in PUBLISHED_PUBLIC_BENCH_INT8.items():
        if not (RELEASE_DIR / f"{name}.int8.onnx").is_file():
            return
        ext = OnnxExtractor.open(RELEASE_DIR, prefix=name, threads=4)
        res = _evaluate(ext, PUBLIC_BENCH, snap=True)
        assert res["n"] == 300
        assert res["exact"] == expected, (name, res["exact"], expected)
        assert res["drop_fp"] == 0 and res["drop_total"] == 100, (name, res)
        # Byte-for-byte Kotlin-equivalent JSON answer for one fixed example.
        out = json.loads(ext.answer("SBI Card XX5808: Rs.35937 spent at Flipkart on 26-08-2025."))
        assert out["kind"] == "SPEND" and out["amount"] == "35937.00" and out["last4"] == "5808"


def test_onnx_matches_pytorch_reference():
    try:
        import torch  # noqa: F401
        from research.arch.models import load_model
        from research.arch.tokenizer import load_tokenizer
    except ImportError:
        return
    pairs = [
        ("full_ext5m_bpe1024", ROOT / "out" / "colab_artifacts" / "checkpoints" / "full_ext5m_bpe1024"),
        ("full_ext2m_bpe1024", ROOT / "out" / "colab_artifacts" / "checkpoints" / "full_ext2m_bpe1024"),
        ("v2_ext5m_bpe1024_bankaug", ROOT / "out" / "colab_artifacts_v2" / "checkpoints_v2" / "v2_ext5m_bpe1024_bankaug"),
    ]
    if not PUBLIC_BENCH.is_file():
        return
    rows = [json.loads(line) for line in open(PUBLIC_BENCH, encoding="utf-8") if line.strip()][:50]
    for name, ckpt in pairs:
        if not (RELEASE_DIR / f"{name}.int8.onnx").is_file() or not (ckpt / "model.pt").is_file():
            continue
        ext = OnnxExtractor.open(RELEASE_DIR, prefix=name, threads=4)
        model, _ = load_model(ckpt, map_location="cpu")
        model.eval()
        tok = load_tokenizer(ckpt / "tokenizer.json")
        ref = model.predict_batch([r["body"] for r in rows], tok)
        got = [ext.predict(r["body"]) for r in rows]
        agree = sum(a == b for a, b in zip(got, ref))
        # INT8 can flip a rare row's argmax (e.g. v2_ext5m bank span); decoded dicts should agree >= 96%.
        assert agree >= 48, (name, agree, len(rows))


if __name__ == "__main__":
    import inspect
    import tempfile

    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_") and callable(f)]
    with tempfile.TemporaryDirectory() as td:
        for name, fn in tests:
            if "tmp_path" in inspect.signature(fn).parameters:
                p = Path(td) / name
                p.mkdir(parents=True, exist_ok=True)
                fn(p)
            else:
                fn()
            print(f"PASS: {name}")
    print(f"All {len(tests)}/{len(tests)} tests passed.")
