# Colab L4/T4 GPU Sweep Runner for SMS Pocket Parser Architecture Research
# Paste cell-by-cell or run end-to-end on Google Colab (L4 GPU recommended).
# Upload data.tgz (from tools/build_sets.py --no-real --extra out/finee.jsonl out/synth.jsonl) to /content/.

# %% 1. Setup, Extract Data & Build Leak-Free OOD Splits
import glob, subprocess, tarfile
from pathlib import Path

REPO = "/content/sms-pocket-parser"
if not Path(REPO).exists():
    print("Upload/clone sms-pocket-parser on branch research/efficient-transformers into /content/sms-pocket-parser")

src = (glob.glob("/content/*.tgz") or glob.glob("/content/**/*.tgz", recursive=True))
if src:
    tarfile.open(src[0]).extractall("/content/data")
    print("Extracted:", src[0])

SPLITS = "/content/splits"
subprocess.run([
    "python3", f"{REPO}/research/scripts/make_splits.py",
    "--in", "/content/data/train.jsonl",
    "--bench", f"{REPO}/bench/public_bench.jsonl",
    "--holdout-banks", "KOTAK,RBL",
    "--out", SPLITS,
], check=True)

TRAIN = f"{SPLITS}/train_research.jsonl"
VAL_ID = f"{SPLITS}/val_id.jsonl"
VAL_UNSEEN = f"{SPLITS}/val_unseen_tpl.jsonl"
TEST_UNSEEN = f"{SPLITS}/test_unseen_tpl.jsonl"
TEST_BANK = f"{SPLITS}/test_holdout_bank.jsonl"
PUBLIC_BENCH = f"{REPO}/bench/public_bench.jsonl"

# %% 2. Stage 1 Iso-Parameter Architecture Sweep (~5M params, selected strictly on dev splits!)
SWEEP = [
    ("dense_5m_byte",             ["--preset", "dense_5m",             "--optim", "muon", "--epochs", "25", "--bs", "32", "--lr", "6e-4"]),
    ("looped_5m_byte",            ["--preset", "looped_5m",            "--optim", "muon", "--epochs", "25", "--bs", "32", "--lr", "6e-4", "--deep-sup", "0.2", "--loop-jitter"]),
    ("relaxed_recursive_5m_byte", ["--preset", "relaxed_recursive_5m", "--optim", "muon", "--epochs", "25", "--bs", "32", "--lr", "6e-4", "--deep-sup", "0.2"]),
    ("moe_5m_byte",               ["--preset", "moe_5m",               "--optim", "muon", "--epochs", "25", "--bs", "32", "--lr", "6e-4"]),
    ("looped_moe_5m_byte",        ["--preset", "looped_moe_5m",        "--optim", "muon", "--epochs", "25", "--bs", "32", "--lr", "6e-4", "--deep-sup", "0.2", "--loop-jitter"]),
    ("extractor_5m_byte",         ["--preset", "extractor_5m",         "--optim", "muon", "--epochs", "25", "--bs", "32", "--lr", "6e-4"]),
    ("looped_extractor_5m_byte",  ["--preset", "looped_extractor_5m",  "--optim", "muon", "--epochs", "25", "--bs", "32", "--lr", "6e-4", "--loop-jitter"]),
    ("bitnet_looped_5m_byte",     ["--preset", "bitnet_looped_5m",     "--optim", "adamw", "--epochs", "30", "--bs", "32", "--lr", "1e-3"]),
]

for run_name, extra_args in SWEEP:
    out_dir = f"/content/runs/{run_name}"
    cmd = ["python3", f"{REPO}/research/train.py", "--train", TRAIN, "--val", VAL_UNSEEN, "--out", out_dir, *extra_args]
    print("\n=== TRAIN:", run_name, "===")
    subprocess.run(cmd, check=True)
    # Protocol discipline: tune & compare Stage 1/2/3 on dev splits (val_id + val_unseen_tpl), not blind tests!
    for split_tag, split_path in [("val_id", VAL_ID), ("val_unseen", VAL_UNSEEN)]:
        subprocess.run([
            "python3", f"{REPO}/research/eval/benchmark.py",
            "--checkpoint", out_dir,
            "--set", split_path,
            "--max-new-tokens", "256",
            "--name", f"{run_name}_{split_tag}",
        ], check=True)

# %% 3. Stage 3 Test-Time Loop Scaling & LoopCD Probe (on dev split val_unseen_tpl)
for t_loops in [2, 4, 6, 8, 12]:
    for alpha in [0.0, 0.25, 0.5]:
        if t_loops == 2 and alpha > 0.0:
            continue
        subprocess.run([
            "python3", f"{REPO}/research/eval/benchmark.py",
            "--checkpoint", "/content/runs/looped_moe_5m_byte",
            "--set", VAL_UNSEEN,
            "--loops", str(t_loops),
            "--loop-cd-alpha", str(alpha),
            "--max-new-tokens", "256",
            "--name", f"looped_moe_5m_T{t_loops}_cd{alpha}",
        ], check=True)

# %% 4. Finalist Blind Evaluation (run ONCE per finalist chosen from dev splits)
FINALISTS = ["looped_moe_5m_byte", "looped_extractor_5m_byte", "dense_5m_byte"]
for run_name in FINALISTS:
    out_dir = f"/content/runs/{run_name}"
    for tag, split_path in [("public_bench", PUBLIC_BENCH), ("test_unseen", TEST_UNSEEN), ("test_bank", TEST_BANK)]:
        subprocess.run([
            "python3", f"{REPO}/research/eval/benchmark.py",
            "--checkpoint", out_dir,
            "--set", split_path,
            "--max-new-tokens", "256",
            "--name", f"{run_name}_{tag}",
        ], check=True)
