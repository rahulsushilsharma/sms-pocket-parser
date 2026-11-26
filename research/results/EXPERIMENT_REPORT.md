# SMS Pocket Parser — Efficient Small-Transformer Experimental Report

> **Date:** 2026-11-26  
> **Hardware:** Google Colab NVIDIA L4 (23.7 GB VRAM, PyTorch 2.14.1+cu130, bf16) + 4-thread CPU ONNX Runtime  
> **Logged Runs:** **106** complete evaluation records in [`research/results/results.jsonl`](results.jsonl) & [`research/results/leaderboard.md`](leaderboard.md)  
> **Data Hygiene:** 100% synthetic/public (`sms_public_data_v6.tgz`), leak-free template-disjoint (`val_unseen_tpl` n=1,638; `test_unseen_tpl` n=1,688) and bank-disjoint (`test_holdout_bank` `KOTAK,RBL`, n=1,710) splits; zero overlap with `bench/public_bench.jsonl`.

---

## 1. Executive Headline: Beating the 300M Baseline at 57×–138× Smaller Size & >100× Lower Latency

| Model | Params | Real Disk Size | `public_bench` Exact (n=300) | Kind | DROP FP | `test_unseen_tpl` Exact (n=1,688) | 4-Thread CPU p50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`MNN-Pocket-0.3B`** *(Locked Baseline, int4)* | 300.0M | 170.0 MB | 91.7% | 96.0% | 0 / 100 | — | 647 ms *(Pixel 8 MNN)* |
| **`full_ext5m_bpe1024`** *(1-pass BPE-1024, **INT8 ONNX**)* | **5.22M** *(57×)* | **6.11 MB** *(28×)* | **96.00%** *(+4.3%)* | **100.0%** | **0 / 100** | **96.2%** (`0/612` FP) | **6.24 ms** *(ORT CPU)* |
| **`full_ext2m_bpe1024`** *(1-pass BPE-1024, **INT8 ONNX**)* | **2.18M** *(138×)* | **2.98 MB** *(57×)* | **95.67%** *(+4.0%)* | **99.7%** | **0 / 100** | **98.0%** (`0/612` FP) | **3.92 ms** *(ORT CPU)* |
| **`full_ext5m_bitnet_bpe1024`** *(1-pass **1.58-bit ternary**)* | **5.24M** *(57×)* | **~1.25 MB** *(est. ternary)* | **96.00%** *(+4.3%)* | **100.0%** | **0 / 100** | **95.9%** (`0/612` FP) | 45 ms *(eager PyTorch QAT)* |

* **Zero Quantization Degradation:** Both `full_ext5m_bpe1024` (`96.00% → 96.00%`) and `full_ext2m_bpe1024` (`95.67% → 95.67%`) suffer **0.00% exact-match loss** moving from FP32 ONNX to dynamic INT8 ONNX (`MatMul` QInt8), while shrinking to **6.11 MB** and **2.98 MB** respectively.
* **Three-Seed Reliability (`ext5m_bpe1024`, holdout-bank split `train_research` 13.5k rows):**
  * `val_unseen_tpl` (n=1,638, 345 unseen templates): **`94.10% ± 0.64%`** (`93.59%`, `93.89%`, `94.81%`), **`0 / 1,671` DROP FP** across all 3 seeds!
  * `test_unseen_tpl` (n=1,688, 368 unseen templates): **`96.41% ± 1.00%`** (`97.10%`, `95.26%`, `96.86%`), **`0 / 1,836` DROP FP** across all 3 seeds!

---

## 2. Stage 1: Iso-Parameter Architecture Families (2M & 5M ±1.5%, `val_unseen_tpl` n=1,638)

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

### Key Stage 1 Findings
1. **1-Pass Bidirectional Extraction Dominates Autoregressive Byte Decoding:** At identical 5.0M params, `extractor_5m_byte` beats `dense_5m_byte` by **+4.82%** on unseen templates (`93.83%` vs `89.01%`) while running **35× faster** (`18.5 ms` vs `646.6 ms` eager CPU). At 2.0M params, the gap widens to **+31.20%** (`92.80%` vs `61.60%`, **33× faster**).
2. **Strict Weight-Tying Regularizes OOD Better Than Relaxed LoRA:** `relaxed_recursive_5m` had the highest in-distribution LM score (`98.17%`), but strict weight-tied `looped_5m` had +4.6% higher OOD kind (`97.0%` vs `92.4%`) and **7.7× fewer DROP false positives** (`3/557` vs `23/557`).
3. **Fine-Grained 8-Expert MoE Suffers Sample-Efficiency Dilution in Low-Data Scratch Training:** With top-2/8 routing, each expert only receives 25% of token updates per epoch (~3 effective epochs in a 12-epoch budget), causing a ~28% lag behind dense/looped models on 13.5k rows (even though `looped_moe_5m` achieved the lowest Stage 1 DROP FP at `2/557`).

---

## 3. Stage 2: Controlled Micro-Architecture, Tokenization, Format & Optimizer Ablations (`val_unseen_tpl`, n=1,638)

### 3A. Ablations on Stage 1 Winner (`extractor_5m`)
| Variant | Params | FLOPs / SMS | Exact | Δ vs Base | Kind | DROP FP | Eager CPU p50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (`extractor_5m_byte`, Muon)** | 5.03M | 1,273M | **93.83%** | — | 97.6% | 11 / 557 | 18.5 ms |
| **`+ BPE-1024` (seed 0 / 3-seed mean)** | 5.22M | **680M** *(0.53×)* | **93.59% / 94.10%** | **+0.27%** | **98.4% / 98.3%** | **0 / 557** *(all 3 seeds!)* | **13.7 ms** |
| **`+ BPE-1024 + AttnRes`** | 5.23M | 681M | 93.83% | 0.00% | 97.7% | 13 / 557 | 17.9 ms |
| **`+ AttnRes`** (2603.15031) | 5.03M | 1,274M | 93.16% | -0.67% | 97.6% | 10 / 557 | 22.3 ms |
| **`+ DiffAttn`** (RoPE-fixed, 2410.05258) | 5.03M | 1,273M | 92.00% | -1.83% | 96.2% | 22 / 557 | 31.7 ms |
| **`+ GatedV`** (bounded sigmoid gate) | 5.16M | 1,304M | 91.88% | -1.95% | 97.2% | 16 / 557 | 18.9 ms |
| **`+ mHC`** (dynamic Sinkhorn, 2512.24880) | 5.05M | 1,278M | 91.70% | -2.13% | **97.7%** | **4 / 557** | 28.7 ms |
| **`AdamW`** (vs `Muon`) | 5.03M | 1,273M | 91.58% | **-2.25%** | 96.0% | 14 / 557 | 17.9 ms |
| **`BitNet b1.58`** (ternary QAT, ~1.2 MB) | 5.05M | 1,277M | **90.05%** | -3.78% | 93.3% | 18 / 557 | 45.0 ms |
| **`+ MoD 0.75`** (token-skipping, 7 ep peak) | 5.03M | 994M | 89.68% | -4.15% | — | **3 / 557** | — |

### 3B. Structural Ablations on Generative LM (`dense_5m`)
| Variant | Mean Tokens (`P + G`) | FLOPs / SMS | Exact | Δ vs Base | Kind | DROP FP | Eager CPU p50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (`dense_5m_byte`, Prefix-LM, JSON)** | `117 + 69` | 2,041M | 89.01% | — | 94.6% | 8 / 557 | 646.6 ms |
| **`+ BPE-1024`** | **`65 + 23`** | **921M** *(0.45×)* | **91.51%** | **+2.50%** | **97.5%** | **5 / 557** | **201.1 ms** *(3.2×)* |
| **`+ Compact Target`** (`SPEND\|DEBIT\|...`) | `117 + 26` | 1,556M | **89.13%** | +0.12% | 95.7% | 13 / 557 | **270.9 ms** *(2.4×)* |
| **`--causal-only`** (no bidirectional SMS) | `117 + 69` | 2,041M | 88.58% | -0.43% | 96.2% | **4 / 557** | 596.2 ms |

### Key Stage 2 Findings
1. **Domain Compact BPE-1024 is the Single Biggest Win Across Both Families:** Cuts sequence length ~2×, slashes FLOPs ~2×, drives `extractor_5m` DROP FP to **0 / 557 across all 3 seeds** (and `13.7 ms` eager / **`6.24 ms` INT8 ORT**), and lifts generative LM exact match by **+2.50%** (`89.01% → 91.51%`, `3.2×` faster).
2. **Muon Beats AdamW by +2.25% Exact (`93.83%` vs `91.58%`)** on scratch small-transformer training with identical hyperparameters.
3. **1.58-Bit Ternary BitNet Scales Cleanly When Paired With BPE-1024:** On full all-banks data + BPE-1024, `full_ext5m_bitnet_bpe1024` (~1.25 MB ternary!) matches FP32 on `public_bench` (**`96.0%`**, `0/100` FP) and hits **`95.9%`** (`0/612` FP) on 1,688 unseen templates!
4. **Architectural Complexity Doesn't Automatically Beat Clean Modern Primitives at 5M Scale:** On short 65-token SMS sequences, `AttnRes` nearly matched standard PreNorm (`93.16%`) and `mHC` cut DROP FP 2.75× (`4/557`), while `DiffAttn`, `GatedV`, and `MoD 0.75` underperformed clean `RMSNorm + RoPE + GQA + SwiGLU`.

---

## 4. Stage 3: Test-Time Compute Scaling & Coda-Aligned LoopCD (`val_unseen_tpl`, n=1,638)

| Model | Loops $T$ | `loop_cd_alpha` | Exact | Kind | DROP FP | CPU p50 |
|---|---:|---:|---:|---:|---:|---:|
| `looped_extractor_5m` | 2 | — | 91.51% | 97.8% | 10 / 557 | 18.5 ms |
| `looped_extractor_5m` | 3 | — | 92.06% | 97.8% | 9 / 557 | 29.5 ms |
| `looped_extractor_5m` | 4 | — | **92.19%** | 97.7% | 9 / 557 | 32.8 ms |
| `looped_extractor_5m` | 6 | — | 92.12% | 97.6% | **7 / 557** | 48.0 ms |
| `looped_extractor_5m` | 8 | — | 92.00% | 97.3% | **7 / 557** | 57.6 ms |
| `looped_extractor_5m` | 12 | — | 91.64% | 97.2% | **7 / 557** | 67.9 ms |
| `looped_5m` (LM) | **2** | 0.00 | **89.26%** | 97.0% | 3 / 557 | — |
| `looped_5m` (LM) | 4 | 0.00 / 0.25 / 0.50 | 88.71% / 88.64% / 88.52% | 97.0%–97.1% | 3 / 557 | 903.4 ms |
| `looped_5m` (LM) | 6 / 8 / 12 | 0.00 | 88.58% / 88.46% / 88.22% | **97.1%** | **2 / 557** | — |

* **Graceful Extrapolation to 3× Depth:** Stochastic loop jitter + clamped loop embeddings prevented collapse up to $T=12$, and increasing test-time loops **monotonically reduced DROP false positives** in both families (`10 → 7/557` for extractor, `3 → 2/557` for LM).
* **Deep Supervision Enables Half-Depth Decoding:** `looped_5m` LM at $T=2$ (`89.26%`, `3/557` FP) outperformed $T=4$ (`88.71%`) and `dense_5m` (`89.01%`) at half the loop compute; because early loops were already tightly aligned by deep supervision, LoopCD contrastive weighting was neutral (`-0.07%`).

---

## 5. Stage 4 Scaling & Fundamental Scratch-Training Limitation (Unseen Banks)

1. **Capacity Sweet Spot (`2M → 5M → 15M`):** On 13.5k rows, `extractor_15m` (`15.05M`) scored **`92.25%`** on `val_unseen_tpl` — trailing both `extractor_5m` (`93.83%`) and `extractor_2m` (`92.80%`) due to over-parameterization. On 15.9k all-banks rows with BPE-1024, `full_ext2m_bpe1024` (**2.18M**) even surpassed `full_ext5m_bpe1024` on `test_unseen_tpl` (**`98.0%`** vs `96.2%`).
2. **Critical OOD Finding — Zero-Shot Unseen Banks (`test_holdout_bank`, `KOTAK` & `RBL` completely removed from training):**
   * Every scratch-trained model — **both 1-pass extractors and autoregressive LMs** — achieved **`98%–100%` `kind`**, `amount`, `direction`, `last4`, and `merchant` on `test_holdout_bank`, yet scored **`0.0%` (`1.5%` via raw `bank_span` pointer)** on `bank`!
   * **Why & Remedy:** Without world-knowledge pretraining or synthetic bank-name randomization (e.g., substituting random fictional bank tokens into training SMS so the `bank_span` pointer learns positional cues instead of memorizing 15 bank names), scratch models cannot recognize an unseen bank string as a bank. Adding **synthetic bank-name augmentation** or **teacher KD from `MNN-Pocket-0.3B`** is the clear next step for true zero-shot bank generalization and real-inbox (`private_gold_test`) parity.
