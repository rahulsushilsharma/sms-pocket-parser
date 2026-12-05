#!/usr/bin/env python3
"""Colab L4 runner for publication-closure experiments:
  1. Zero-shot unseen-bank generalization (--bank-aug-prob 0.35) on train_research (KOTAK,RBL held out)
  2. Tiny pretrained encoder baselines (BERT-Tiny 4.4M, ELECTRA-Small 13.5M) via train_hf_baseline.py
  3. 3-seed CIs on core Stage 1/2 deltas (ext2m_bpe1024, ext5m_byte, ext5m_adamw, lm5m_bpe1024)
  4. Updated all-banks deployable champions (2M & 5M BPE-1024 + bank_aug) + verified INT8 ONNX export
"""
from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/content/sms-pocket-parser")
SPLITS = REPO / "out/research_splits"
BENCH = REPO / "bench/public_bench.jsonl"
RUNS = Path("/content/runs_v2")
ONNX_DIR = Path("/content/onnx_v2_bankaug")
PY = sys.executable


def run(cmd: list[str], desc: str):
    t0 = time.time()
    print(f"\n==================== {desc} ====================", flush=True)
    print("CMD:", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=str(REPO))
    print(f"DONE {desc} in {time.time() - t0:.1f}s", flush=True)


def eval_ckpt(ckpt: Path, prefix: str, sets: list[Path], cpu_first: bool = True, eval_bs: int = 64):
    for i, sp in enumerate(sets):
        cmd = [
            PY, "research/eval/benchmark.py",
            "--checkpoint", str(ckpt),
            "--set", str(sp),
            "--name", f"{prefix}_{sp.stem}",
            "--eval-bs", str(eval_bs),
            "--cpu-bench", "30" if (cpu_first and i == 0) else "0",
        ]
        run(cmd, f"Eval {prefix} on {sp.name}")


def verify_onnx_accuracy(ckpt: Path, onnx_fp32: Path, onnx_int8: Path, set_path: Path):
    import numpy as np
    import onnxruntime as ort

    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "tools"))
    from ft_eval import TRAINED, norm, snap
    from research.arch.config import DIRECTIONS, KINDS, PocketConfig
    from research.arch.models import _best_span, clean_extracted_bank
    from research.arch.tokenizer import load_tokenizer
    import re
    import torch

    cfg = PocketConfig.load(ckpt / "config.json")
    tok = load_tokenizer(ckpt / "tokenizer.json")
    rows = [json.loads(l) for l in open(set_path, encoding="utf-8") if l.strip()]

    results = {}
    for label, path in [("fp32", onnx_fp32), ("int8", onnx_int8)]:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        times = []
        exact = drops = fp = 0
        for r in rows:
            text = r["body"][:600]
            body_bytes = text.encode("utf-8", errors="replace")
            ids, offsets = tok.encode_with_offsets(text)
            ids, offsets = ids[:cfg.max_seq_len - 2], offsets[:cfg.max_seq_len - 2]
            seq = np.array([[tok.bos_id] + ids + [tok.sep_id]], dtype=np.int64)
            t0 = time.perf_counter()
            kl, dl, bl, sl = sess.run(None, {"input_ids": seq})
            times.append((time.perf_counter() - t0) * 1000.0)
            L = seq.shape[1]
            kind = KINDS[int(kl[0].argmax())]
            if kind == "DROP":
                got = {"kind": "DROP"}
            else:
                sp_t = torch.from_numpy(sl[0])

                def _ex(si, ei, mw):
                    s, e = _best_span(sp_t[:, si], sp_t[:, ei], L, max_width=mw)
                    if s == 0 or s - 1 >= len(offsets) or e - 1 >= len(offsets):
                        return None
                    return body_bytes[offsets[s - 1][0]:offsets[e - 1][1]].decode("utf-8", errors="replace").strip() or None

                amt_raw = _ex(0, 1, 24)
                amt = None
                if amt_raw:
                    m = re.search(r"\d[\d,]*(?:\.\d{1,2})?", amt_raw)
                    if m:
                        try:
                            amt = f"{float(m.group(0).replace(',', '')):.2f}"
                        except ValueError:
                            pass
                l4_raw = _ex(2, 3, 10)
                l4 = re.sub(r"\D", "", l4_raw)[-4:] if l4_raw else None
                if l4 and len(l4) != 4:
                    l4 = None
                mer = _ex(4, 5, 64)
                if isinstance(mer, str) and mer:
                    mer = snap(mer, r["body"])
                bk = cfg.bank_vocab[int(bl[0].argmax())]
                bank_out = None if bk == "NONE" else (clean_extracted_bank(_ex(6, 7, 24)) if bk == "OTHER" else bk)
                got = {"kind": kind}
                if amt is not None:
                    got["amount"] = amt
                d_str = DIRECTIONS[int(dl[0].argmax())]
                if d_str != "NONE":
                    got["direction"] = d_str
                if bank_out:
                    got["bank"] = bank_out
                if l4:
                    got["last4"] = l4
                if mer:
                    got["merchant"] = mer
            w, g = norm(r["label"]), norm(got)
            exact += int(all(w[f] == g[f] for f in TRAINED))
            drops += int(w["kind"] == "DROP")
            fp += int(w["kind"] == "DROP" and g["kind"] != "DROP")
        times.sort()
        results[label] = {
            "disk_mb": round(path.stat().st_size / (1024 ** 2), 2),
            "exact": round(exact / len(rows), 4),
            "drop_fp": fp,
            "drop_total": drops,
            "ort_cpu4_p50_ms": round(times[len(times) // 2], 2),
        }
    print(f"ONNX VERIFY ({ckpt.name} on {set_path.name}): {json.dumps(results)}", flush=True)
    return results


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    val_u = SPLITS / "val_unseen_tpl.jsonl"
    test_u = SPLITS / "test_unseen_tpl.jsonl"
    test_hb = SPLITS / "test_holdout_bank.jsonl"
    tr_res = SPLITS / "train_research.jsonl"
    tr_full = SPLITS / "train_full_allbanks.jsonl"

    # ---- 1. ITEM 1: Zero-Shot Unseen Banks Proof (train_research: KOTAK,RBL held out!) ----
    for preset, tag in [("extractor_5m", "v2_ext5m_bpe1024_bankaug"), ("extractor_2m", "v2_ext2m_bpe1024_bankaug")]:
        out_dir = RUNS / tag
        if (out_dir / "model.pt").exists():
            print(f"SKIP already finished {tag}", flush=True)
            continue
        run([
            PY, "research/train.py", "--preset", preset, "--tokenizer", "bpe", "--bpe-vocab", "1024",
            "--train", str(tr_res), "--val", str(val_u),
            "--optim", "muon", "--epochs", "16", "--bs", "64", "--dropout", "0.05",
            "--label-smoothing", "0.05", "--bank-aug-prob", "0.35", "--seed", "0",
            "--out", str(out_dir),
        ], f"Train {tag}")
        eval_ckpt(out_dir, tag, [val_u, test_u, test_hb, BENCH])

    # ---- 2. ITEM 2: Pretrained Tiny Encoder Baselines (BERT-Tiny 4.4M, ELECTRA-Small 13.5M) ----
    hf_jobs = [
        ("google/bert_uncased_L-2_H-128_A-2", "hf_bert_tiny_noaug", tr_res, 0.0, 3e-4, 14, [val_u, test_u, test_hb, BENCH]),
        ("google/bert_uncased_L-2_H-128_A-2", "hf_bert_tiny_bankaug", tr_res, 0.35, 3e-4, 16, [val_u, test_u, test_hb, BENCH]),
        ("google/electra-small-discriminator", "hf_electra_small_noaug", tr_res, 0.0, 1.5e-4, 12, [val_u, test_u, test_hb, BENCH]),
        ("google/electra-small-discriminator", "hf_electra_small_bankaug", tr_res, 0.35, 1.5e-4, 14, [val_u, test_u, test_hb, BENCH]),
        ("google/electra-small-discriminator", "hf_electra_small_full_bankaug", tr_full, 0.35, 1.5e-4, 14, [val_u, test_u, BENCH]),
    ]
    for model_name, tag, tr_path, baug, lr, ep, esets in hf_jobs:
        if (RUNS / tag / "model.pt").exists():
            print(f"SKIP already finished {tag}", flush=True)
            continue
        run([
            PY, "research/train_hf_baseline.py",
            "--model-name", model_name, "--name", tag,
            "--train", str(tr_path), "--val", str(val_u),
            "--eval-sets", *[str(s) for s in esets],
            "--epochs", str(ep), "--bs", "64", "--lr", str(lr),
            "--bank-aug-prob", str(baug), "--seed", "0",
            "--out", str(RUNS / tag),
        ], f"HF Baseline {tag}")

    # ---- 3. Updated All-Banks Deployable Champions WITH Zero-Shot Bank Generalization + INT8 ONNX ----
    onnx_summary = {}
    for preset, tag in [
        ("extractor_5m", "full_v2_ext5m_bpe1024_bankaug"),
        ("extractor_2m", "full_v2_ext2m_bpe1024_bankaug"),
    ]:
        out_dir = RUNS / tag
        if not (out_dir / "model.pt").exists():
            run([
                PY, "research/train.py", "--preset", preset, "--tokenizer", "bpe", "--bpe-vocab", "1024",
                "--train", str(tr_full), "--val", str(val_u),
                "--optim", "muon", "--epochs", "16", "--bs", "64", "--dropout", "0.05",
                "--label-smoothing", "0.05", "--bank-aug-prob", "0.35", "--seed", "0",
                "--out", str(out_dir),
            ], f"Train {tag}")
            eval_ckpt(out_dir, tag, [val_u, test_u, BENCH])

        onnx_fp32 = ONNX_DIR / f"{tag}.onnx"
        onnx_int8 = ONNX_DIR / f"{tag}.int8.onnx"
        if not onnx_int8.exists():
            run([
                PY, "research/scripts/export_onnx.py",
                "--checkpoint", str(out_dir), "--out", str(onnx_fp32),
                "--seq-len", "64", "--quantize-int8", "--bench-ort", "50",
            ], f"Export ONNX INT8 {tag}")
        onnx_summary[tag] = verify_onnx_accuracy(out_dir, onnx_fp32, onnx_int8, BENCH)

    (ONNX_DIR / "onnx_v2_summary.json").write_text(json.dumps(onnx_summary, indent=2) + "\n", encoding="utf-8")

    # ---- 4. 3-Seed CIs on Core Stage 1/2 Deltas (seeds 1 & 2; seed 0 already logged!) ----
    ci_jobs = [
        ("extractor_2m", "bpe", "muon", "ci_ext2m_bpe1024", 12, 64, [val_u, test_u]),
        ("extractor_5m", "byte", "muon", "ci_ext5m_byte", 12, 32, [val_u, test_u]),
        ("extractor_5m", "byte", "adamw", "ci_ext5m_byte_adamw", 12, 32, [val_u]),
        ("dense_5m", "bpe", "muon", "ci_lm5m_bpe1024", 12, 64, [val_u, test_u]),
    ]
    for preset, tok_kind, opt, base_tag, ep, bs, esets in ci_jobs:
        for seed in (1, 2):
            tag = f"{base_tag}_s{seed}"
            out_dir = RUNS / tag
            if (out_dir / "model.pt").exists():
                print(f"SKIP already finished {tag}", flush=True)
                continue
            cmd = [
                PY, "research/train.py", "--preset", preset, "--tokenizer", tok_kind,
                "--train", str(tr_res), "--val", str(val_u),
                "--optim", opt, "--epochs", str(ep), "--bs", str(bs),
                "--dropout", "0.05", "--label-smoothing", "0.05", "--seed", str(seed),
                "--out", str(out_dir),
            ]
            if tok_kind == "bpe":
                cmd += ["--bpe-vocab", "1024"]
            run(cmd, f"Train {tag}")
            eval_ckpt(out_dir, tag, esets, cpu_first=False)

    print("\nALL V2 CLOSURE EXPERIMENTS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
