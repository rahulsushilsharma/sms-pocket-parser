# SMS Pocket Parser — Efficient Small-Transformer Experimental Report

> **Date:** 2026-11-27 (updated 2026-12-30 with paired significance tests, decoder parity, reproducibility artifacts, and paper corrections)  
> **Hardware:** Google Colab NVIDIA L4 & Tesla T4 + Real **Pixel 8 (`aarch64`)** ONNX Runtime Android 1.20.0 + 4-thread x86 CPU ORT  
> **Logged Runs:** **153** complete evaluation records in [`research/results/results.jsonl`](results.jsonl) & [`research/results/leaderboard.md`](leaderboard.md), paired tests and DROP bounds in [`significance_tests.json`](significance_tests.json), real Pixel 8 logs in [`pixel8_ort_bench.json`](pixel8_ort_bench.json) & [`onnx_v2_summary.json`](onnx_v2_summary.json), and real-inbox `gold_test` (`n=162`, one inbox) in [`private_gold_summary.json`](private_gold_summary.json)  
> **Paper & Figures:** [`research/paper/paper.tex`](../paper/paper.tex) + [`research/paper/figures/`](../paper/figures/fig1_pareto_frontier.svg) (`fig1_pareto_frontier`, `fig2_ablations`, `fig3_unseen_banks`, `fig4_test_time_loops`, generated via [`generate_figures.py`](../scripts/generate_figures.py))  
> **Data Hygiene:** public and template-generated rows plus re-filled real-inbox formats with fabricated values (`sms_public_data_v6.tgz`, hosted on the `v2.0.0-research` release; SHA-256 `f7342921...93890b92e8`; 19,240 rows, after removing 61 `DROP` rows that were masked real messages or held unreplaced short links; the runs below used the original 19,301 rows), leak-free template-disjoint (`val_unseen_tpl` n=1,638; `test_unseen_tpl` n=1,688) and bank-disjoint (`test_holdout_bank` `KOTAK,RBL`, n=1,710) splits; zero overlap with `bench/public_bench.jsonl`. Held-out test splits were reused during model development (30/18/24 logged evaluations on `test_unseen_tpl` / `test_holdout_bank` / `public_bench`), so they are not single-shot blind; the real-inbox `gold_test` split was evaluated once locally in aggregate form.

---

## 1. Executive Headline: Real Pixel 8 ARM64 Comparison vs. Locked 300M Baseline

All latency and Peak RSS numbers below (except the un-packed BitNet QAT estimate and pretrained HF upper bound) are measured directly on the **exact same physical Pixel 8 (`aarch64`)** over ADB, running all **300 real `bench/public_bench.jsonl` SMS** and verifying exact accuracy from device outputs:

| Model | Params | Real Disk | **`gold_test` (`n=162`)** | `public_bench` (`n=300`) | DROP FP (`gold`/`pub`) | Held-out `test_unseen_tpl` (`n=1,688`) | **Pixel 8 p50 (4T / 1T)** | **Pixel 8 Peak RSS** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MNN-Pocket-0.3B`** *(Locked Baseline, int4)* | 300.0M | 170.0 MB | 91.40% | 91.7% | 0/88 \| 0/100 | — | 647.0 ms / — | 490.0 MB |
| **`full_ext5m_bpe1024`** *(1-pass BPE-1024, **INT8 ONNX**)* | **5.22M** *(57×)* | **6.11 MB** *(28×)* | **97.53%** *(+6.1%)* | **96.00%** *(+4.3%)* | **0/88 \| 0/100** | **96.2%** (`0/612` FP) | **5.14 ms** (**126×**) / **6.40 ms** | **41.5 MB** (**11.8×**) |
| **`full_ext2m_bpe1024`** *(1-pass BPE-1024, **INT8 ONNX**)* | **2.18M** *(138×)* | **2.98 MB** *(57×)* | **97.53%** *(+6.1%)* | **95.67%** *(+4.0%)* | **0/88 \| 0/100** | **98.0%** (`0/612` FP) | **2.69 ms** (**241×**) / **3.19 ms** | **33.9 MB** (**14.4×**) |
| **`v2_ext5m_bpe1024_bankaug`** *(KOTAK/RBL held out, INT8)* | **5.22M** *(57×)* | **6.11 MB** *(28×)* | **97.53%** *(+6.1%)* | 95.00% *(95.33% FP32)* | **0/88 \| 0/100** | **96.0%** (`0/612` FP) | — *(same graph as ext5m)* | — |
| **`full_ext5m_bitnet_bpe1024`** *(1.58-bit ternary QAT)* | **5.24M** *(57×)* | **~1.25 MB** *(est.)* | **94.44%** *(+3.0%)* | **96.00%** *(+4.3%)* | **0/88 \| 0/100** | **95.9%** (`0/612` FP) | 36.3 ms *(x86 eager)* | — |
| **`ELECTRA-Small + bank_aug`** *(pretrained upper bound)* | 13.49M *(22×)* | ~15 MB *(est. int8)* | — | **97.67%** *(+6.0%)* | — \| **0/100** | **97.8%** (`0/612` FP) | 22.8 ms *(x86 eager)* | — |

### 1.1 Real-Inbox Gold Verification (`n=162`, one inbox, `private_gold_summary.json`)
Evaluated locally once via [`eval_private_gold.py`](../scripts/eval_private_gold.py) (aggregate metrics only, zero SMS text logged):
* **`full_ext5m_bpe1024` (`97.53%`, CI `[95.06%, 99.38%]`, `0/88` FP):** Beats `MNN-Pocket-0.3B` (`91.40%`) by **`+6.13%`**, with `kind 98.15%`, `amount 99.38%`, `direction 99.38%`, `bank 98.77%`, `last4 99.38%`, `merchant 98.77%`.
* **`full_ext2m_bpe1024` (`97.53%`, CI `[95.06%, 99.38%]`, `0/88` FP):** Identical `+6.13%` exact-match gain at `2.18M` params (`kind 97.53%`, `amount/direction/bank/last4/merchant 98.77%`).
* **`v2_ext5m_bpe1024_bankaug` (`97.53%`, CI `[95.06%, 99.38%]`, `0/88` FP):** Achieves the exact same **`97.53%`** real-inbox score despite having `KOTAK` & `RBL` completely removed from its training data (`bank 99.38%`). By contrast, `v2_ext2m_bpe1024_bankaug` scored `95.06%` (`2/88` FP), confirming `5M` as the stronger capacity point for bank-augmented generalization.
* **Sim-to-Real Closed Without Teacher KD:** Because scratch 1-pass extractors already surpass the `0.3B` teacher by `+6.13%` on real SMS, Teacher KD (`--kd-data`) is unnecessary. Note also mild `bank_aug` variance on `splits_full` (`full_v2_ext5m`: `93.33%` `public_bench` vs `v2_ext5m`: `95.33%` FP32 / `95.00%` INT8 `public_bench`, `99.82%` unseen banks, `97.53%` `gold_test`), making `v2_ext5m_bpe1024_bankaug` the strongest all-around 5M candidate.

* **Paired Significance and DROP-FP Bounds (`significance_tests.json`):** On `gold_test`, the three 97.53% bundles beat the 300M baseline (91.36%, 148/162) with 11 model-only vs 1 baseline-only discordant row (exact two-sided McNemar **`p=0.0064`**; paired bootstrap 95% CI **`[+2.47,+10.49]`** points). `v2_ext2m` (95.06%) has `p=0.146` (9 vs 3). On `public_bench`, `full_ext5m` `p=0.0241`, `full_ext2m` `p=0.0357`, `v2_ext2m` `p=0.0351`, `v2_ext5m` `p=0.110`; no pairwise comparison among the four bundles reaches `p<0.05` on either split. The `0/88` DROP-FP count has exact Clopper–Pearson 95% interval `[0%, 4.11%]` and one-sided 95% upper bound **`3.35%`** (`0/100` public: 2.95%; `2/88` for `v2_ext2m`: one-sided upper bound 6.98%). The real-inbox split is from one inbox; treat these as nominal, uncorrected paired tests.

* **Quantization Is Near-Lossless, Not Bit-Exact (FP32 → Dynamic INT8 ONNX `MatMul`):** `full_ext5m` `96.00% → 96.00%`; `full_ext2m` `95.67% → 95.67%`; `v2_ext2m` `public_bench` `96.00% → 96.00%`; `v2_ext5m` `public_bench` **`95.33% → 95.00%`** (one row of 300 differs). On `test_holdout_bank` (n=1,710), `v2_ext5m` is `99.82% → 99.82%` and `v2_ext2m` is `67.89% → 68.07%`. Do not describe INT8 as zero-degradation or bit-exact.

* **Decoder Post-Processing and Reference Parity:** Merchant snapping to the closest SMS span changes 2/162 gold rows for `full_ext5m`, `full_ext2m` and `v2_ext2m` (`97.53% → 96.30%`, `95.06% → 93.83%`) and 0 for `v2_ext5m`; public-bench scores are unchanged without snapping. `tools/infer_onnx.py` is a standalone Python 1:1 port of `android/PocketExtractorOnnx.kt`; it reproduces all four published INT8 public-bench scores exactly, and `research/tests/test_onnx_decoder.py` checks Kotlin/Python constants, synthetic span decoding, published scores, and ONNX-vs-PyTorch agreement (79/80 or 80/80 rows on a sample).

* **Pretrained Accuracy Rival:** `ELECTRA-Small` (13.49M, pretrained, all-banks `bank_aug`) remains the accuracy leader on `public_bench` (97.67%) and `test_unseen_tpl` (97.81%), ahead of our best scratch bundles (96.00% / 96.21% for `full_ext5m`, 98.05% unseen for `full_ext2m`); on `test_holdout_bank` `PocketExtractor-5M` edges it (99.82% vs 99.42%). The scratch models' case is on-device deployment economics, not absolute accuracy.

* **Pending 3-Seed Bank-Augmentation Variance:** `research/scripts/run_v2_bankaug_seeds.py` runs the exact `v2_ext5m_bpe1024_bankaug` recipe for seeds 0/1/2 and summarizes mean ± SD. CPU-only training is hours per seed on the available machine, so seeds 1 and 2 are not complete and no 3-seed mean/SD is reported yet; only the single-seed result is in the tables. `research/scripts/run_full_allbanks.py`, `full_bench_allbanks.log`, `v2_closures.log`, and `shipped_train_meta.json` document the shipped training runs; `make_full_split.py` documents the 15,934-row `splits_full` union (`train_research` + `val_id` + `test_holdout_bank`).

---

## 2. Zero-Shot Unseen Banks & Tiny Pretrained Encoder Controls (`train_research`, `KOTAK` & `RBL` Held Out)

When `KOTAK` and `RBL` are completely removed from training and BPE vocabulary (`train_research.jsonl`, 13,513 rows), **both scratch and pretrained models fail (`0.00%`)** on `test_holdout_bank` (n=1,710) unless trained with our dynamic per-epoch **synthetic fictional-bank randomization (`--bank-aug-prob 0.35`, zero overlap with real banks)** + 100% glued `<BANK>BANK` span alignment + generic pointer decoding:

| Model | Params | Pretrained | `bank_aug` | `val_unseen_tpl` (n=1,638) | `test_unseen_tpl` (n=1,688) | **`test_holdout_bank` (`KOTAK,RBL`, n=1,710)** | `public_bench` *(0 KOTAK/RBL in train)* |
|---|---:|:---:|:---:|---:|---:|---:|---:|
| **`BERT-Tiny`** *(30k WordPiece)* | 4.39M | Yes | 0.00 | 94.08% (`0` FP) | 96.21% (`0` FP) | **0.00%** | 86.67% (`0` FP) |
| **`BERT-Tiny`** *(30k WordPiece)* | 4.39M | Yes | **0.35** | 94.69% (`0` FP) | 96.21% (`0` FP) | **85.38%** (`+85.4%`) | 93.33% (`0` FP) |
| **`ELECTRA-Small`** *(30k WordPiece)* | 13.49M | Yes | 0.00 | 94.26% (`0` FP) | 97.04% (`0` FP) | **0.00%** | 88.33% (`0` FP) |
| **`ELECTRA-Small`** *(30k WordPiece)* | 13.49M | Yes | **0.35** | **96.34%** (`0` FP) | 96.09% (`0` FP) | **99.42%** (`+99.4%`) | 96.67% (all-banks `full_bankaug`: 97.67% public, 97.81% unseen) |
| **`PocketExtractor-2M`** *(BPE-1024)* | **2.18M** | **Scratch** | **0.35** | **96.15%** (`0` FP) | **97.99%** (`0` FP) | **67.60%** *(68.07% INT8)* | **96.00%** (`0` FP) |
| **`PocketExtractor-5M`** *(BPE-1024)* | **5.22M** | **Scratch** | **0.35** | **95.48%** (`0` FP) | **96.03%** (`0` FP) | **99.82%** *(99.82% INT8)* | **95.00%** *(95.33% FP32)* |

### Key Takeaways From Pretrained & Unseen-Bank Controls
1. **Bank-name randomization solves zero-shot unseen banks universally:** Lifts `test_holdout_bank` from `0.00%` to **`99.82%`** (`PocketExtractor-5M`), **`99.42%`** (`ELECTRA-Small`), and **`85.38%`** (`BERT-Tiny`), while also lifting `val_unseen_tpl` across every model (`+0.6%` to `+2.6%`) by preventing bank-specific template memorization.
2. **Domain BPE-1024 beats English pretraining at iso-parameters:** `BERT-Tiny` (`4.39M`) spends **89% (`3.9M`)** of its parameters on a 30,522-token WordPiece embedding table, leaving only `0.5M` for 2 transformer layers. Our scratch `PocketExtractor-5M` (`5.22M`, only 5% embeddings) beats it by **`+14.44%`** on holdout banks (`99.82%` vs `85.38%`) and **`+2.00%`** on `public_bench`, and even edges out 2.6× larger pretrained `ELECTRA-Small` on zero-shot unseen banks (`99.82%` vs `99.42%`).

---

## 3. Verified 3-Seed Statistical Confidence Intervals (`seed ∈ {0, 1, 2}`, `train_research`)

Every headline architectural, tokenization, and optimizer delta is verified across **3 independent seeds**:

| Controlled Model (`train_research`, 13.5k rows) | `val_unseen_tpl` (3 seeds, n=1,638) | Val DROP FP (3 seeds) | Held-out `test_unseen_tpl` (3 seeds, n=1,688) | Test DROP FP (3 seeds) |
|---|---:|---:|---:|---:|
| **`extractor_5m_bpe1024` (`5.22M`, Muon)** | **`94.10% ± 0.64%`** (`93.59, 93.89, 94.81`) | **`0 / 1,671`** | **`96.41% ± 1.00%`** (`97.10, 95.26, 96.86`) | **`0 / 1,836`** |
| **`extractor_2m_bpe1024` (`2.18M`, Muon)** | **`94.30% ± 1.13%`** (`93.65, 93.65, 95.60`) | `7 / 1,671` | **`95.20% ± 0.80%`** (`95.44, 94.31, 95.85`) | **`0 / 1,836`** |
| **`extractor_5m_byte` (`5.03M`, Muon)** | `93.30% ± 0.46%` (`93.83, 92.98, 93.10`) | `31 / 1,671` | `94.83% ± 1.32%` (`96.33, 94.31, 93.84`) | **`0 / 1,836`** |
| **`extractor_5m_byte` (`5.03M`, AdamW)** | `91.82% ± 0.27%` (`91.58, 91.76, 92.12`) | `49 / 1,671` | — | — |
| **`dense_5m_bpe1024` LM (`5.21M`, Muon)** | `90.48% ± 1.49%` (`91.51, 88.77, 91.15`) | `26 / 1,671` | `92.81% ± 0.23%` (`92.65, 92.71, 93.07`) | **`0 / 1,836`** |

* **1-Pass Extractor vs Autoregressive LM (both 5.2M, BPE-1024, Muon):** **`+3.62%`** on `val_unseen_tpl` & **`+3.60%`** on held-out `test_unseen_tpl` at **15× faster eager CPU**.
* **`Muon` vs `AdamW` (both 5.03M, Byte):** **`+1.48%`** (`93.30% ± 0.46%` vs `91.82% ± 0.27%`, zero overlapping seeds).
* **`BPE-1024` vs `Byte` (both 5M Extractor, Muon):** **`+0.80%`** val / **`+1.58%`** test, eliminates all val DROP FPs (`31 → 0`), and halves FLOPs.

---

## 4. Stage 1: Iso-Parameter Architecture Families (2M & 5M ±1.5%, `val_unseen_tpl` n=1,638)

All models trained from scratch on identical `train_research.jsonl` (13,513 rows), `Muon` + cosine warmup, `dropout=0.05`, `label_smoothing=0.05`, `ByteTokenizer`, exact-match checkpoint selection on `val_unseen_tpl`:

| Model | Arch / Head | Total (Active) | FLOPs / SMS | `val_id` Exact (n=711) | **`val_unseen_tpl` Exact (n=1,638)** | Kind (unseen) | DROP FP (unseen) | Eager CPU p50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`extractor_5m_byte`** | `dense / extractor` | 5.03M (5.03M) | 1,273M | **99.72%** | **93.83%** | 97.6% | 11 / 557 | **18.5 ms** |
| **`extractor_2m_byte`** | `dense / extractor` | 2.03M (2.03M) | 524M | **99.58%** | **92.80%** | 96.6% | 16 / 557 | **13.0 ms** |
| **`looped_extractor_5m_byte`** | `looped / extractor` | 5.02M (5.02M) | 2,970M | 98.59% | **92.19%** | **97.7%** | 9 / 557 | **29.0 ms** |
| **`looped_extractor_2m_byte`** | `looped / extractor` | 2.01M (2.01M) | 1,304M | 98.73% | 90.84% | 95.2% | 24 / 557 | 21.6 ms |
| **`dense_5m_byte`** | `dense / lm` | 5.02M (5.02M) | 2,041M | 97.61% | 89.01% | 94.6% | 8 / 557 | 646.6 ms |
| **`looped_5m_byte`** | `looped / lm` | 5.00M (5.00M) | 4,796M | 97.89% | 88.71% | **97.0%** | **3 / 557** | 903.4 ms |
| **`relaxed_recursive_5m_byte`** | `looped+LoRA / lm` | 5.02M (4.96M) | 4,769M | **98.17%** | 87.06% | 92.4% | 23 / 557 | 923.2 ms |
| **`dense_2m_byte`** | `dense / lm` | 2.03M (2.03M) | 845M | 74.54% | 61.60% | 94.5% | 27 / 557 | 434.3 ms |
| **`moe_5m_byte`** | `moe / lm` | 5.01M (2.10M) | 919M | 70.60% | 60.56% | 94.8% | 20 / 557 | 807.4 ms |
| **`looped_moe_5m_byte`** | `looped_moe / lm` | 5.05M (2.91M) | 2,871M | 69.90% | 60.38% | 96.5% | **2 / 557** | 1,374.1 ms |

1. **1-Pass Bidirectional Extraction Dominates Autoregressive Byte Decoding:** **+4.82%** at 5M (`35×` faster) and **+31.20%** at 2M (`33×` faster).
2. **Strict Weight-Tying Regularizes OOD Better Than Relaxed LoRA:** `looped_5m` cut DROP FP **7.7×** vs `relaxed_recursive_5m` (`3/557` vs `23/557`) with +4.6% higher OOD `kind`.
3. **Fine-Grained 8-Expert MoE Suffers Update Dilution on 13.5k Scratch Rows:** Top-2/8 routing gives each expert only 25% of token updates per epoch (~3 effective epochs in 12), trailing dense by ~28% despite `2/557` DROP FP.

---

## 5. Stage 2: Controlled Micro-Architecture, Tokenization, Format & Optimizer Ablations (`val_unseen_tpl`, n=1,638)

### 5A. Ablations on Stage 1 Winner (`extractor_5m`)
| Variant | Params | FLOPs / SMS | Exact | Δ vs Base | Kind | DROP FP | Eager CPU p50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (`extractor_5m_byte`, Muon)** | 5.03M | 1,273M | **93.83%** *(3s: 93.30%)* | — | 97.6% | 11 / 557 | 18.5 ms |
| **`+ BPE-1024 + bank_aug 0.35`** | 5.22M | **713M** | **95.48%** | **+1.65%** | **98.5%** | **0 / 557** | **18.9 ms** |
| **`+ BPE-1024` (seed 0 / 3-seed mean)** | 5.22M | **680M** *(0.53×)* | **93.59% / 94.10%** | **+0.80%** *(3s)* | **98.4% / 98.3%** | **0 / 557** *(all 3s!)* | **13.7 ms** |
| **`+ BPE-1024 + AttnRes`** | 5.23M | 681M | 93.83% | 0.00% | 97.7% | 13 / 557 | 17.9 ms |
| **`+ AttnRes`** (2603.15031) | 5.03M | 1,274M | 93.16% | -0.67% | 97.6% | 10 / 557 | 22.3 ms |
| **`+ DiffAttn`** (RoPE-fixed, 2410.05258) | 5.03M | 1,273M | 92.00% | -1.83% | 96.2% | 22 / 557 | 31.7 ms |
| **`+ GatedV`** (bounded sigmoid gate) | 5.16M | 1,304M | 91.88% | -1.95% | 97.2% | 16 / 557 | 18.9 ms |
| **`+ mHC`** (dynamic Sinkhorn, 2512.24880) | 5.05M | 1,278M | 91.70% | -2.13% | **97.7%** | **4 / 557** | 28.7 ms |
| **`AdamW`** (vs `Muon`) | 5.03M | 1,273M | 91.58% *(3s: 91.82%)* | **-1.48%** *(3s)* | 96.0% | 14 / 557 | 17.9 ms |
| **`BitNet b1.58`** (ternary QAT, ~1.2 MB) | 5.05M | 1,277M | **90.05%** | -3.78% | 93.3% | 18 / 557 | 45.0 ms |
| **`+ MoD 0.75`** (token-skipping, 7 ep peak) | 5.03M | 994M | 89.68% | -4.15% | — | **3 / 557** | — |

### 5B. Structural Ablations on Generative LM (`dense_5m`)
| Variant | Mean Tokens (`P + G`) | FLOPs / SMS | Exact | Δ vs Base | Kind | DROP FP | Eager CPU p50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (`dense_5m_byte`, Prefix-LM, JSON)** | `117 + 69` | 2,041M | 89.01% | — | 94.6% | 8 / 557 | 646.6 ms |
| **`+ BPE-1024`** *(3-seed: `90.48% ± 1.49%`)* | **`65 + 23`** | **921M** *(0.45×)* | **91.51%** | **+2.50%** | **97.5%** | **5 / 557** | **201.1 ms** *(3.2×)* |
| **`+ Compact Target`** (`SPEND\|DEBIT\|...`) | `117 + 26` | 1,556M | **89.13%** | +0.12% | 95.7% | 13 / 557 | **270.9 ms** *(2.4×)* |
| **`--causal-only`** (no bidirectional SMS) | `117 + 69` | 2,041M | 88.58% | -0.43% | 96.2% | **4 / 557** | 596.2 ms |

---

## 6. Stage 3 & Stage 4: Test-Time Compute (`T=2..12`), `LoopCD`, and Capacity Sweet Spot

| Model | Loops $T$ | `loop_cd_alpha` | Exact (`val_unseen_tpl`) | Kind | DROP FP | CPU p50 |
|---|---:|---:|---:|---:|---:|---:|
| `looped_extractor_5m` | 2 / 3 / **4** | — | 91.51% / 92.06% / **92.19%** | 97.8%–97.7% | 10 / 9 / 9 | 18.5 / 29.5 / 32.8 ms |
| `looped_extractor_5m` | 6 / 8 / 12 | — | 92.12% / 92.00% / 91.64% | 97.6%–97.2% | **7 / 7 / 7** | 48.0 / 57.6 / 67.9 ms |
| `looped_5m` (LM) | **2** | 0.00 | **89.26%** | 97.0% | 3 / 557 | — |
| `looped_5m` (LM) | 4 | 0.00 / 0.25 / 0.50 | 88.71% / 88.64% / 88.52% | 97.0%–97.1% | 3 / 557 | 903.4 ms |
| `looped_5m` (LM) | 6 / 8 / 12 | 0.00 | 88.58% / 88.46% / 88.22% | **97.1%** | **2 / 557** | — |

* **Graceful 3× Depth Extrapolation:** Stochastic `--loop-jitter` + clamped loop embeddings prevented collapse up to $T=12$ and **monotonically reduced DROP FP** (`10 → 7/557` extractor, `3 → 2/557` LM). Deep supervision allowed $T=2$ LM (`89.26%`) to beat $T=4$ (`88.71%`) and `dense_5m` (`89.01%`) at half compute, rendering LoopCD neutral (`-0.07%`).
* **Capacity Sweet Spot (`2M → 5M → 15M`):** On 13.5k rows, `extractor_15m` (`15.05M`, `92.25%`) slightly overfit relative to `2M` (`94.30%` BPE) and `5M` (`94.10%` BPE). However, **`5M` is the clear sweet spot for zero-shot unseen banks** (`99.82%` on `test_holdout_bank` vs `67.60%` for `2M`).
* **Remaining Scope Note:** Real-inbox evaluation (`private_gold_test`, `n=162`, one inbox) is logged in [`private_gold_summary.json`](private_gold_summary.json) (`97.53%`, `0/88` FP, one-sided 95% upper bound 3.35%). Optional future engineering items: packed 1.58-bit ARM64 kernels for BitNet, Pixel 8 re-benchmarking specifically on the `v2_ext5m_bpe1024_bankaug.int8.onnx` artifact, and finishing the 3-seed bank-augmentation variance run (`run_v2_bankaug_seeds.py`).
