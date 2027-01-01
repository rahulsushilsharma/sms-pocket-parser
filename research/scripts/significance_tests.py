#!/usr/bin/env python3
"""Paired significance tests, DROP-FP bounds, and decoder-ablation aggregates.

Runs the released INT8 ONNX bundles on the local real-inbox gold_test split (aggregate metrics
only; no SMS body is ever printed or written) and on public_bench, compares each extractor
against the locked 300M baseline with an exact McNemar test + paired bootstrap CI, reports
Clopper-Pearson bounds for DROP false positives, and measures the merchant-snapping gain.

Usage:
    python3 research/scripts/significance_tests.py \
        --gold-path /path/to/gold.jsonl \
        --gold-baseline-out /path/to/gold_test.jsonl.out.jsonl \
        --bench-baseline-out /path/to/public_bench.jsonl.out.jsonl \
        --out research/results/significance_tests.json

Requires: numpy, onnxruntime, scipy (for Clopper-Pearson bounds).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from ft_eval import TRAINED, norm, parse, snap  # noqa: E402
from infer_onnx import OnnxExtractor  # noqa: E402

MODELS = [
    "full_ext5m_bpe1024",
    "full_ext2m_bpe1024",
    "v2_ext5m_bpe1024_bankaug",
    "v2_ext2m_bpe1024_bankaug",
]


def split_of(template: str) -> str:
    return "dev" if int(hashlib.md5(template.encode()).hexdigest(), 16) % 2 == 0 else "test"


def load_gold_test(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    return [r for r in rows if r.get("verified") and split_of(r["template"]) == "test"]


def is_exact(want: dict, got: dict) -> bool:
    w, g = norm(want), norm(got)
    return all(w[f] == g[f] for f in TRAINED)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts b (A only) and c (B only)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    """Paired percentile bootstrap CI for mean(a) - mean(b) on per-row 0/1 correctness."""
    diff = a.astype(np.float64) - b.astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boots = diff[idx].mean(axis=1)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def drop_fp_bounds(fp: int, n: int) -> dict | None:
    """Exact Clopper-Pearson 95% interval and one-sided 95% upper bound for the DROP-FP rate."""
    if n <= 0:
        return None
    from scipy.stats import beta

    lo = 0.0 if fp == 0 else float(beta.ppf(0.025, fp, n - fp + 1))
    hi = float(beta.ppf(0.975, fp + 1, n - fp))
    upper_one_sided = float(beta.ppf(0.95, fp + 1, n - fp))
    return {
        "fp": fp,
        "n": n,
        "rate": round(fp / n, 4),
        "clopper_pearson_95": [round(lo, 4), round(hi, 4)],
        "one_sided_95_upper": round(upper_one_sided, 4),
    }


def compare_vectors(name_a: str, hits_a: np.ndarray, name_b: str, hits_b: np.ndarray) -> dict:
    """A minus B: discordant counts, exact McNemar p, paired bootstrap 95% CI of the difference."""
    b = int(np.sum((hits_a == 1) & (hits_b == 0)))
    c = int(np.sum((hits_a == 0) & (hits_b == 1)))
    lo, hi = paired_bootstrap_ci(hits_a, hits_b)
    return {
        "model_a": name_a,
        "model_b": name_b,
        "discordant_a_only": b,
        "discordant_b_only": c,
        "diff": round(float(hits_a.mean() - hits_b.mean()), 4),
        "diff_ci95": [round(lo, 4), round(hi, 4)],
        "mcnemar_exact_p": round(mcnemar_exact(b, c), 5),
    }


def baseline_preds(out_path: Path, bodies: list[str], require_snap: bool = True) -> list[dict]:
    """Load the locked baseline outputs (already parsed `app` dicts, else parse `answer`)."""
    rows = [json.loads(line) for line in open(out_path, encoding="utf-8") if line.strip()]
    if len(rows) != len(bodies):
        raise SystemExit(f"baseline rows {len(rows)} != reference rows {len(bodies)}")
    preds = []
    for row, body in zip(rows, bodies):
        if row.get("body") != body:
            raise SystemExit("baseline output rows do not align with reference rows by body")
        app = row.get("app")
        if isinstance(app, dict) and app:
            preds.append(app)
        else:
            preds.append(parse(row.get("answer"), body if require_snap else None))
    return preds


def evaluate_models(rows: list[dict], release_dir: Path, baseline_out: Path | None) -> dict:
    bodies = [r["body"] for r in rows]
    labels = [r.get("label", r) for r in rows]
    n = len(rows)
    drop_total = int(sum(norm(lab)["kind"] == "DROP" for lab in labels))

    model_hits: dict[str, np.ndarray] = {}
    model_out: dict[str, dict] = {}
    for name in MODELS:
        ext = OnnxExtractor.open(release_dir, prefix=name, threads=4)
        hits_snap, hits_raw = [], []
        drop_fp = 0
        for body, label in zip(bodies, labels):
            got = ext.predict(body)
            raw_exact = is_exact(label, got)
            got_snap = dict(got)
            if isinstance(got_snap.get("merchant"), str) and got_snap["merchant"]:
                got_snap["merchant"] = snap(got_snap["merchant"], body)
            snap_exact = is_exact(label, got_snap)
            hits_raw.append(int(raw_exact))
            hits_snap.append(int(snap_exact))
            if norm(label)["kind"] == "DROP" and norm(got_snap)["kind"] != "DROP":
                drop_fp += 1
        hits = np.asarray(hits_snap, dtype=np.int64)
        raw = np.asarray(hits_raw, dtype=np.int64)
        model_hits[name] = hits
        model_out[name] = {
            "n": n,
            "correct": int(hits.sum()),
            "exact": round(float(hits.mean()), 4),
            "drop_fp": drop_fp,
            "drop_fp_bounds": drop_fp_bounds(drop_fp, drop_total),
            "exact_without_merchant_snap": round(float(raw.mean()), 4),
            "merchant_snap_gain_correct": int(np.sum((hits == 1) & (raw == 0))),
            "merchant_snap_lost_correct": int(np.sum((hits == 0) & (raw == 1))),
        }

    result: dict = {
        "n": n,
        "drop_total": drop_total,
        "models": model_out,
    }

    if baseline_out is not None and baseline_out.exists():
        base_preds = baseline_preds(baseline_out, bodies)
        base_hits = np.asarray([int(is_exact(lab, got)) for lab, got in zip(labels, base_preds)], dtype=np.int64)
        base_fp = int(sum(
            norm(lab)["kind"] == "DROP" and norm(got)["kind"] != "DROP"
            for lab, got in zip(labels, base_preds)
        ))
        result["baseline"] = {
            "model": "MNN-Pocket-0.3B (LoRA r16, merged, int4 block-64)",
            "n": n,
            "correct": int(base_hits.sum()),
            "exact": round(float(base_hits.mean()), 4),
            "drop_fp": base_fp,
            "drop_fp_bounds": drop_fp_bounds(base_fp, drop_total),
        }
        result["mcnemar_vs_baseline"] = {
            name: compare_vectors(name, model_hits[name], "baseline", base_hits)
            for name in MODELS
        }

    pairwise = []
    for i, a in enumerate(MODELS):
        for b in MODELS[i + 1:]:
            pairwise.append(compare_vectors(a, model_hits[a], b, model_hits[b]))
    result["mcnemar_pairwise"] = pairwise
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold-path", type=Path, default=Path("out/gold.jsonl"))
    ap.add_argument("--gold-baseline-out", type=Path, default=None)
    ap.add_argument("--bench-path", type=Path, default=Path("bench/public_bench.jsonl"))
    ap.add_argument("--bench-baseline-out", type=Path, default=None)
    ap.add_argument("--release-dir", type=Path, default=Path("out/release_v2"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    report: dict = {
        "aggregate_only": True,
        "privacy_note": "No SMS text or local paths are stored; only aggregate counts and model names.",
        "methods": {
            "pairing": "same rows; exact two-sided McNemar on discordant pairs + 10k paired bootstrap CI",
            "drop_fp_bounds": "exact Clopper-Pearson 95% interval and one-sided 95% upper bound",
            "decoder_ablation": "exact with vs without tools/ft_eval.py merchant snapping (published scores assume snapping)",
        },
    }

    if args.gold_path.exists():
        gold_rows = load_gold_test(args.gold_path)
        report["gold_test"] = evaluate_models(gold_rows, args.release_dir, args.gold_baseline_out)
    else:
        print(f"skip gold_test: not found ({args.gold_path})", file=sys.stderr)

    if args.bench_path.exists():
        bench_rows = [json.loads(line) for line in open(args.bench_path, encoding="utf-8") if line.strip()]
        report["public_bench"] = evaluate_models(bench_rows, args.release_dir, args.bench_baseline_out)
    else:
        print(f"skip public_bench: not found ({args.bench_path})", file=sys.stderr)

    text = json.dumps(report, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
