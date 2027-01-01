
#!/usr/bin/env python3
"""Exact Colab L4 runner that produced the shipped `full_*` bundles.

Archived verbatim from the Colab session (`/content/sms-pocket-parser`; original output log in
`research/results/full_bench_allbanks.log`, training metadata in `research/results/shipped_train_meta.json`).
The 15,934-row `splits_full/train_all_banks.jsonl` is built by `research/scripts/make_full_split.py`
from the public archive splits; see README "Train, evaluate, export".
"""
import json, os, statistics, subprocess, sys, time
import numpy as np
import onnxruntime as ort

REPO = "/content/sms-pocket-parser"
SPLITS = f"{REPO}/research_splits"
BENCH = f"{REPO}/bench/public_bench.jsonl"
OUT_ROOT = "/content/runs_full"

for name, preset, ep, lr in [
    ("full_ext5m_bpe1024", "extractor_5m", 12, "8e-4"),
    ("full_ext2m_bpe1024", "extractor_2m", 14, "1e-3"),
    ("full_ext5m_bitnet_bpe1024", "extractor_5m", 16, "1e-3"),
]:
    out_dir = f"{OUT_ROOT}/{name}"
    extra = ["--preset", preset, "--tokenizer", "bpe", "--bpe-vocab", "1024",
             "--epochs", str(ep), "--bs", "64", "--lr", lr, "--dropout", "0.05", "--label-smoothing", "0.05"]
    if "bitnet" in name:
        extra += ["--bitnet", "--optim", "adamw"]
    else:
        extra += ["--optim", "muon"]
    t0 = time.time()
    print(f"\n================ TRAIN {name} ================", flush=True)
    subprocess.run([
        "python3", "-u", f"{REPO}/research/train.py",
        "--train", "/content/splits_full/train_all_banks.jsonl",
        "--val", f"{SPLITS}/val_unseen_tpl.jsonl",
        "--out", out_dir, *extra,
    ], check=True)
    print(f"Trained {name} in {time.time()-t0:.1f}s", flush=True)

    for btag, bpath in [("public_bench", BENCH), ("test_unseen_tpl", f"{SPLITS}/test_unseen_tpl.jsonl")]:
        print(f"--- EVAL {name} on {btag} ---", flush=True)
        subprocess.run([
            "python3", "-u", f"{REPO}/research/eval/benchmark.py",
            "--checkpoint", out_dir, "--set", bpath,
            "--name", f"FULL_{name}_{btag}",
            "--eval-bs", "64", "--cpu-bench", "30" if btag == "public_bench" else "0", "--show", "5",
        ], check=True)

# 3. Real ONNX FP32 + INT8 export + 4-thread ORT CPU latency + ACTUAL INT8 accuracy on public_bench.jsonl!
sys.path.insert(0, REPO)
sys.path.insert(0, f"{REPO}/tools")
from research.arch.models import load_model, _best_span
from research.arch.tokenizer import load_tokenizer
from ft_eval import TRAINED, norm, snap
import torch

bench_rows = [json.loads(l) for l in open(BENCH)]
os.makedirs("/content/onnx_v2", exist_ok=True)
for name in ["full_ext5m_bpe1024", "full_ext2m_bpe1024"]:
    ckpt = f"{OUT_ROOT}/{name}"
    onnx_p = f"/content/onnx_v2/{name}.onnx"
    print(f"\n================ ONNX EXPORT & INT8 ACCURACY/LATENCY: {name} ================", flush=True)
    subprocess.run([
        "python3", "-u", f"{REPO}/research/scripts/export_onnx.py",
        "--checkpoint", ckpt, "--out", onnx_p, "--seq-len", "65", "--quantize-int8", "--bench-ort", "100",
    ], check=True)

    # Verify ACTUAL INT8 ONNX model accuracy & per-SMS latency on all 300 public_bench.jsonl rows!
    int8_p = f"/content/onnx_v2/{name}.int8.onnx"
    model, cfg = load_model(ckpt, map_location="cpu")
    tok = load_tokenizer(f"{ckpt}/tokenizer.json")
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(int8_p, sess_options=so, providers=["CPUExecutionProvider"])
    exact = kind_ok = drops = fp = 0
    lats = []
    for r in bench_rows:
        txt = r["body"][:600]
        body_bytes = txt.encode("utf-8", errors="replace")
        ids, offs = tok.encode_with_offsets(txt)
        inp = [tok.bos_id] + ids[:cfg.max_seq_len - 2] + [tok.sep_id]
        arr = np.array([inp], dtype=np.int64)
        t0 = time.perf_counter()
        kl, dl, bl, sl = sess.run(None, {"input_ids": arr})
        lats.append((time.perf_counter() - t0) * 1000.0)
        got = model._decode_one(torch.from_numpy(kl[0]), torch.from_numpy(dl[0]), torch.from_numpy(bl[0]),
                                torch.from_numpy(sl[0]), len(inp), body_bytes, offs)
        if isinstance(got.get("merchant"), str) and got["merchant"]:
            got["merchant"] = snap(got["merchant"], r["body"])
        w, g = norm(r["label"]), norm(got)
        exact += int(all(w[f] == g[f] for f in TRAINED))
        kind_ok += int(w["kind"] == g["kind"])
        drops += int(w["kind"] == "DROP")
        fp += int(w["kind"] == "DROP" and g["kind"] != "DROP")
    lats.sort()
    mb = os.path.getsize(int8_p) / (1024 ** 2)
    print(
        f"INT8 ORT VERIFIED [{name}]: size={mb:.2f} MB | public_bench exact={exact/len(bench_rows)*100:.2f}% "
        f"| kind={kind_ok/len(bench_rows)*100:.1f}% | drop_fp={fp}/{drops} "
        f"| 4-thread CPU mean={statistics.mean(lats):.2f}ms p50={lats[len(lats)//2]:.2f}ms p90={lats[int(0.9*len(lats))]:.2f}ms",
        flush=True,
    )

print("\n=== ALL-BANKS & ONNX INT8 COMPLETE ===", flush=True)
