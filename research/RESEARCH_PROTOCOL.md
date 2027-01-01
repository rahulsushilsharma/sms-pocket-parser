# Experimental Research Protocol

This document defines the scientific controls for all architecture experiments on `research/efficient-transformers` so every result is reproducible, fair, and publishable.

## 1. Locked Baseline

All new architectures are compared against `research/baselines.json` (`MNN-Pocket-0.3B`, LoRA r16, merged, int4 MNN):
- **Public benchmark (`bench/public_bench.jsonl`, n=300)**: `91.7%` exact match across 6 fields (`kind`, `amount`, `direction`, `bank`, `last4`, `merchant`), `96.0%` kind, `0/100` DROP false positives, `635 ms` mean (`647 ms` p50) on Pixel 8 CPU, `~170 MB` disk, `490 MB` peak RSS.
- **Private blind test (n=162, local-only)**: `91.4%` exact, `98.0%` kind, `0/88` DROP false positives.

## 2. Evaluation Discipline, OOD Splits & Anti-Leakage Rules

1. **Exact scoring parity**: Every model (autoregressive LM or 1-pass extractive encoder) is evaluated through `research/eval/benchmark.py`, which imports `norm`, `parse`, `snap`, `score`, and `TRAINED` directly from `tools/ft_eval.py`. No custom or relaxed scoring.
2. **Mandatory OOD generalization splits**: `bench/public_bench.jsonl` shares ~97% of its template skeletons with `ft_public/train.jsonl` (only exact SMS bodies are disjoint). Scratch-trained 2M–15M models can memorize seen templates while failing on real unseen SMS. Therefore, `research/scripts/make_splits.py` builds 5 leak-free splits:
   - `train_research.jsonl` — training rows (0% overlap with `public_bench`, holdout banks, or unseen-template splits)
   - `val_id.jsonl` — in-distribution dev split (same template pool, disjoint bodies)
   - `val_unseen_tpl.jsonl` — **template-disjoint dev split** (0% skeleton overlap with train; primary checkpoint & architecture selection metric!)
   - `test_unseen_tpl.jsonl` — **template-disjoint blind test split** (0% skeleton overlap; scored once per finalist)
   - `test_holdout_bank.jsonl` — **bank-disjoint blind test split** (e.g. `KOTAK,RBL`; scored once per finalist)
3. **Blind test integrity**: Hyperparameter tuning, checkpoint selection, and Stage 1–3 ablations use `val_id` and `val_unseen_tpl` ONLY. `bench/public_bench.jsonl`, `test_unseen_tpl.jsonl`, `test_holdout_bank.jsonl`, and private `gold test` are evaluated once per finalist.
4. **Byte-safe decoding budget**: All byte-tokenized autoregressive models MUST be evaluated with `--max-new-tokens 256` (since 33.5% of non-DROP JSON targets on `public_bench.jsonl` exceed 96 bytes).
5. **Honest latency separation**: `benchmark.py` synchronizes CUDA around GPU timing (`gpu_ms_p50`) and separately measures CPU latency (`cpu_ms_p50`) via `--cpu-bench`, never mislabeling GPU time as CPU time.
6. **Zero real SMS in research commits**: All public/research experiments train strictly on synthetic (`tools/synth.py`), public (`Ranjit0034/finee-dataset`), re-filled real-inbox formats with fabricated values (`tools/resynth.py`), or teacher-distilled synthetic data.
7. **Statistical uncertainty**: `benchmark.py` computes 1,000-sample bootstrap 95% confidence intervals for `exact` and headline comparisons report multi-seed variance (`seed in {0, 1, 2}`).

## 3. Fair Comparison Axes (Iso-Param & Iso-FLOP)

To separate genuine architectural gains from capacity or compute scaling, experiments are grouped along two strict axes (verified by `test_iso_param_budgets`):

1. **Iso-Parameter Comparisons** (strictly within **±5%** of target `total_params`, unconfounded toggles):
   - **2M tier** (`2.00M–2.03M`): `dense_2m`, `looped_2m`, `extractor_2m`, `looped_extractor_2m`.
   - **5M tier** (`5.00M–5.05M`): `dense_5m`, `looped_5m`, `relaxed_recursive_5m`, `moe_5m`, `looped_moe_5m`, `bitnet_looped_5m`, `extractor_5m`, `looped_extractor_5m`.
   - **15M tier** (`15.02M–15.04M`): `dense_15m`, `looped_moe_15m`.
2. **Iso-FLOP Comparisons** (matched `flops_per_sms` ±10%, including both linear matmuls and `O(T²)` attention FLOPs using actual tokenizer-measured `mean_prompt_tokens` and `mean_gen_tokens`):
   - `dense_2m` (~803M FLOPs) vs `moe_5m` (~831M FLOPs)
   - `looped_2m` (~1,866M FLOPs) vs `dense_5m` (~1,941M FLOPs)
   - `looped_moe_5m` (~2,733M FLOPs) vs `looped_extractor_5m` (~2,742M FLOPs)

## 4. Required Logged Metrics per Run

Every experiment appends one JSON record to `research/results/results.jsonl` containing:
- **Accuracy**: `set`, `exact`, `exact_ci95`, per-field (`kind`, `amount`, `direction`, `bank`, `last4`, `merchant`), `drop_fp`, `drop_total`.
- **Footprint**: `total_params`, `active_params`, `embedding_params`, `est_fp16_mb`, `est_int4_mb`, `est_1p58_mb`.
- **Compute & Speed**: `flops_per_sms`, `linear_flops`, `attn_flops`, `mean_prompt_tokens`, `mean_gen_tokens`, `cpu_ms_p50`, `cpu_ms_p90`, `gpu_ms_p50`, `peak_rss_mb`.
- **Provenance**: `arch`, `task_head`, `tokenizer`, `vocab_size`, `eval_loops`, `loop_cd_alpha`, `seed`, `train_rows`, `epochs`, `optimizer`, `device`, `git_commit`.
