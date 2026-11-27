#!/usr/bin/env python3
"""End-to-end real Pixel 8 (ARM64) ONNX Runtime benchmark & accuracy verification over ADB.

Downloads official onnxruntime-android AAR into /tmp (zero repo bloat), cross-compiles
pixel_ort_bench.cpp with Android NDK, pushes libonnxruntime.so + INT8 ONNX model + tokenized
benchmark inputs to /data/local/tmp/sms_ort, measures real ARM64 latency & Peak RSS (VmHWM),
and verifies exact accuracy via tools/ft_eval.py directly from the Pixel 8's predictions.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from ft_eval import TRAINED, norm, score, snap  # noqa: E402
from research.arch.config import DIRECTIONS, KINDS, PocketConfig  # noqa: E402
from research.arch.models import clean_extracted_bank  # noqa: E402
from research.arch.tokenizer import load_tokenizer  # noqa: E402

ORT_VERSION = "1.20.0"
ORT_AAR_URL = (
    f"https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/"
    f"{ORT_VERSION}/onnxruntime-android-{ORT_VERSION}.aar"
)


def find_ndk_clang() -> Path:
    ndk_root = Path.home() / "Android/Sdk/ndk"
    cands = sorted(ndk_root.glob("*/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android*-clang++"))
    if not cands:
        raise SystemExit(f"Android NDK aarch64 clang++ not found under {ndk_root}")
    # Prefer API 29-34 for broad Android compatibility
    for api in ("29", "30", "31", "33", "34", "35"):
        for c in cands:
            if f"android{api}-clang++" in c.name:
                return c
    return cands[-1]


def ensure_ort_android(work_dir: Path) -> tuple[Path, Path]:
    work_dir.mkdir(parents=True, exist_ok=True)
    so_path = work_dir / "jni/arm64-v8a/libonnxruntime.so"
    hdr_dir = work_dir / "headers"
    if not (so_path.exists() and (hdr_dir / "onnxruntime_c_api.h").exists()):
        aar = work_dir / f"onnxruntime-android-{ORT_VERSION}.aar"
        if not aar.exists():
            print(f"Downloading {ORT_AAR_URL} ...")
            urllib.request.urlretrieve(ORT_AAR_URL, aar)
        with zipfile.ZipFile(aar, "r") as zf:
            for m in zf.namelist():
                if m.startswith("jni/arm64-v8a/") or m.startswith("headers/"):
                    zf.extract(m, work_dir)
    return so_path, hdr_dir


def build_binary(hdr_dir: Path, so_path: Path, out_bin: Path):
    clang = find_ndk_clang()
    cpp = ROOT / "research/scripts/pixel_ort_bench.cpp"
    cmd = [
        str(clang), "-O3", "-std=c++17", "-static-libstdc++",
        f"-I{hdr_dir}",
        str(cpp),
        f"-L{so_path.parent}", "-lonnxruntime",
        "-Wl,-rpath,$ORIGIN",
        "-o", str(out_bin),
    ]
    print("Compiling ARM64 benchmark binary:", " ".join(cmd))
    subprocess.check_call(cmd)


def decode_tsv_preds(tsv_path: Path, rows: list[dict], offsets_list: list[list[tuple[int, int]]], cfg: PocketConfig) -> list[dict]:
    preds = []
    lines = [l.strip() for l in tsv_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == len(rows), f"Expected {len(rows)} preds, got {len(lines)}"
    for line, r, offsets in zip(lines, rows, offsets_list):
        parts = line.split("\t")
        k_id, d_id, b_id = int(parts[0]), int(parts[1]), int(parts[2])
        kind = KINDS[k_id]
        if kind == "DROP":
            preds.append({"kind": "DROP"})
            continue
        text = r["body"][:600]
        body_bytes = text.encode("utf-8", errors="replace")

        def _slice(tok_pair: str) -> str | None:
            s, e = (int(x) for x in tok_pair.split(","))
            if s == 0 or s - 1 >= len(offsets) or e - 1 >= len(offsets):
                return None
            b0, b1 = offsets[s - 1][0], offsets[e - 1][1]
            val = body_bytes[b0:b1].decode("utf-8", errors="replace").strip()
            return val or None

        amt_raw = _slice(parts[3])
        amt = None
        if amt_raw:
            m = re.search(r"\d[\d,]*(?:\.\d{1,2})?", amt_raw)
            if m:
                try:
                    amt = f"{float(m.group(0).replace(',', '')):.2f}"
                except ValueError:
                    amt = None

        l4_raw = _slice(parts[4])
        last4 = re.sub(r"\D", "", l4_raw)[-4:] if l4_raw else None
        if last4 and len(last4) != 4:
            last4 = None

        merchant = _slice(parts[5])
        if isinstance(merchant, str) and merchant:
            merchant = snap(merchant, r["body"])

        bank = cfg.bank_vocab[b_id]
        if bank == "NONE":
            bank_out = None
        elif bank == "OTHER":
            bank_out = clean_extracted_bank(_slice(parts[6]))
        else:
            bank_out = bank

        res = {"kind": kind}
        if amt is not None:
            res["amount"] = amt
        direction = DIRECTIONS[d_id]
        if direction != "NONE":
            res["direction"] = direction
        if bank_out:
            res["bank"] = bank_out
        if last4:
            res["last4"] = last4
        if merchant:
            res["merchant"] = merchant
        preds.append(res)
    return preds


def run_benchmark(onnx_path: Path, tok_path: Path, cfg_path: Path, set_path: Path, threads: int, warmup: int):
    work_dir = Path("/tmp/ort_android")
    so_path, hdr_dir = ensure_ort_android(work_dir)
    bin_path = work_dir / "ort_bench"
    build_binary(hdr_dir, so_path, bin_path)

    tok = load_tokenizer(tok_path)
    cfg = PocketConfig.load(cfg_path)
    rows = [json.loads(l) for l in open(set_path, encoding="utf-8") if l.strip()]

    inputs_txt = work_dir / "inputs.txt"
    offsets_list = []
    max_body = cfg.max_seq_len - 2
    with open(inputs_txt, "w", encoding="utf-8") as f:
        for r in rows:
            ids, offsets = tok.encode_with_offsets(r["body"][:600])
            ids, offsets = ids[:max_body], offsets[:max_body]
            seq = [tok.bos_id] + ids + [tok.sep_id]
            offsets_list.append(offsets)
            f.write(" ".join(str(x) for x in seq) + "\n")

    remote_dir = "/data/local/tmp/sms_ort"
    subprocess.check_call(["adb", "shell", f"mkdir -p {remote_dir}"])
    for local_f in (bin_path, so_path, onnx_path, inputs_txt):
        subprocess.check_call(["adb", "push", str(local_f), f"{remote_dir}/{local_f.name}"], stdout=subprocess.DEVNULL)
    subprocess.check_call(["adb", "shell", f"chmod +x {remote_dir}/ort_bench"])

    device_model = subprocess.check_output(["adb", "shell", "getprop ro.product.model"], text=True).strip()
    cmd = (
        f"LD_LIBRARY_PATH={remote_dir} {remote_dir}/ort_bench "
        f"{remote_dir}/{onnx_path.name} {remote_dir}/inputs.txt {threads} {warmup} {remote_dir}/preds.tsv"
    )
    out = subprocess.check_output(["adb", "shell", cmd], text=True).strip()
    metrics = json.loads(out.splitlines()[-1])

    preds_local = work_dir / "preds.tsv"
    subprocess.check_call(["adb", "pull", f"{remote_dir}/preds.tsv", str(preds_local)], stdout=subprocess.DEVNULL)
    preds = decode_tsv_preds(preds_local, rows, offsets_list, cfg)
    pairs = [(r["body"], r["label"], got) for r, got in zip(rows, preds)]
    exact = score(pairs, TRAINED, show=0)
    drops = sum(norm(r["label"])["kind"] == "DROP" for r in rows)
    fp = sum(norm(r["label"])["kind"] == "DROP" and norm(g)["kind"] != "DROP" for r, g in zip(rows, preds))

    metrics["device"] = device_model
    metrics["model"] = onnx_path.name
    metrics["disk_mb"] = round(onnx_path.stat().st_size / (1024 ** 2), 2)
    metrics["set"] = set_path.name
    metrics["exact"] = round(exact, 4)
    metrics["drop_fp"] = fp
    metrics["drop_total"] = drops
    print(f"\nPIXEL 8 VERIFIED RESULT ({onnx_path.name}):")
    print(json.dumps(metrics, indent=2))
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--set", type=Path, default=ROOT / "bench/public_bench.jsonl")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=15)
    args = ap.parse_args()
    run_benchmark(args.onnx, args.tokenizer, args.config, args.set, args.threads, args.warmup)


if __name__ == "__main__":
    main()
