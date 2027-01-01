#!/usr/bin/env python3
"""3-seed variance run for the recommended v2_ext5m bank-augmentation recipe.

Trains `extractor_5m` + BPE-1024 + Muon on `train_research.jsonl` (KOTAK/RBL held out) with
`--bank-aug-prob 0.35` for seeds 0, 1, 2 (exact command from run_colab_v2_closures.py; seed 0
is the shipped `v2_ext5m_bpe1024_bankaug`), evaluates each seed on val_unseen_tpl,
test_unseen_tpl, test_holdout_bank and public_bench, and writes aggregate mean +- SD to
`research/results/v2_bankaug_seeds.json`.

Usage (GPU strongly recommended; on a 4-thread CPU the full 3 seeds take many hours):
    python3 research/scripts/run_v2_bankaug_seeds.py
    python3 research/scripts/run_v2_bankaug_seeds.py --seeds 1 2 --skip-existing
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "out" / "research_splits"
RUNS = ROOT / "out" / "runs_bankaug_seeds"
OUT_JSON = ROOT / "research" / "results" / "v2_bankaug_seeds.json"
PY = sys.executable

SETS = [
    ("val_unseen_tpl", SPLITS / "val_unseen_tpl.jsonl"),
    ("test_unseen_tpl", SPLITS / "test_unseen_tpl.jsonl"),
    ("test_holdout_bank", SPLITS / "test_holdout_bank.jsonl"),
    ("public_bench", ROOT / "bench" / "public_bench.jsonl"),
]


def run(cmd: list[str], desc: str) -> str:
    t0 = time.time()
    print(f"\n=== {desc} ===\nCMD: {' '.join(str(c) for c in cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), text=True, capture_output=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout[-4000:])
        sys.stderr.write(proc.stderr[-4000:])
        raise SystemExit(f"FAILED: {desc}")
    print(f"DONE {desc} in {time.time() - t0:.1f}s", flush=True)
    return proc.stdout


def parse_record(stdout: str) -> dict:
    try:
        return json.loads(stdout[stdout.index("{"): stdout.rindex("}") + 1])
    except Exception as exc:  # pragma: no cover
        raise SystemExit(f"could not parse benchmark JSON: {exc}\n{stdout[-2000:]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=None, help="Debug-only optimizer step cap")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--no-reuse-shipped-seed0", action="store_true",
                    help="Retrain seed 0 instead of evaluating the shipped v2_ext5m_bpe1024_bankaug checkpoint")
    ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    args = ap.parse_args()

    shipped_seed0 = ROOT / "out" / "colab_artifacts_v2" / "checkpoints_v2" / "v2_ext5m_bpe1024_bankaug"
    per_seed: dict[str, dict] = {}
    for seed in args.seeds:
        out_dir = RUNS / f"seed_{seed}"
        source = "trained"
        if seed == 0 and not args.no_reuse_shipped_seed0 and (shipped_seed0 / "model.pt").is_file():
            out_dir = shipped_seed0
            source = "reused_shipped_v2_ext5m_bpe1024_bankaug"
        elif not (args.skip_existing and (out_dir / "model.pt").is_file()):
            cmd = [
                PY, "-u", "research/train.py",
                "--preset", "extractor_5m", "--tokenizer", "bpe", "--bpe-vocab", "1024",
                "--train", str(SPLITS / "train_research.jsonl"),
                "--val", str(SPLITS / "val_unseen_tpl.jsonl"),
                "--optim", "muon", "--epochs", str(args.epochs), "--bs", "64",
                "--dropout", "0.05", "--label-smoothing", "0.05",
                "--bank-aug-prob", "0.35", "--seed", str(seed),
                "--out", str(out_dir),
            ]
            if args.steps:
                cmd += ["--steps", str(args.steps)]
            run(cmd, f"Train v2_ext5m_bankaug seed {seed}")
        else:
            source = "existing_local_checkpoint"

        seed_rec: dict[str, dict] = {"source": source}
        for tag, set_path in SETS:
            if not set_path.is_file():
                continue
            cmd = [
                PY, "-u", "research/eval/benchmark.py",
                "--checkpoint", str(out_dir), "--set", str(set_path),
                "--name", f"v2_ext5m_bpe1024_bankaug_seed{seed}_{tag}",
                "--eval-bs", "64", "--cpu-bench", "0", "--show", "0", "--no-log",
            ]
            rec = parse_record(run(cmd, f"Eval seed {seed} on {tag}"))
            seed_rec[tag] = {
                "n": rec["n"],
                "exact": rec["exact"],
                "exact_ci95": rec["exact_ci95"],
                "drop_fp": rec["drop_fp"],
                "drop_total": rec["drop_total"],
            }
        per_seed[str(seed)] = seed_rec

    summary: dict[str, dict] = {}
    for tag, _ in SETS:
        vals = [per_seed[str(s)][tag]["exact"] for s in args.seeds if tag in per_seed[str(s)]]
        if not vals:
            continue
        seed_ids = [s for s in args.seeds if tag in per_seed.get(str(s), {})]
        summary[tag] = {
            "seeds": seed_ids,
            "complete_3_seeds": len(seed_ids) == 3,
            "exact_values": vals,
            "exact_mean": round(statistics.mean(vals), 4),
            "exact_sd": round(statistics.stdev(vals), 4) if len(vals) > 1 else None,
            "drop_fp_values": [per_seed[str(s)][tag]["drop_fp"] for s in seed_ids],
        }

    report = {
        "status": "complete" if len(per_seed) == 3 else "partial",
        "seeds_completed": sorted(int(s) for s in per_seed),
        "seeds_pending": [s for s in (0, 1, 2) if str(s) not in per_seed],
        "note": "Mean +- SD are only populated when all 3 seeds are present; partial output must not be cited as a 3-seed result.",
        "recipe": {
            "preset": "extractor_5m", "tokenizer": "bpe", "vocab_size": 1024, "optimizer": "muon",
            "epochs": args.epochs, "bs": 64, "dropout": 0.05, "label_smoothing": 0.05,
            "bank_aug_prob": 0.35, "train_split": "train_research (KOTAK/RBL held out)",
        },
        "per_seed": per_seed,
        "summary": summary,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
