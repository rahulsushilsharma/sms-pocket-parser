# SMS Pocket Parser — Efficient Small-Transformer Research Plan & Implementation Summary

> **Branch:** `research/efficient-transformers`  
> **Date:** 2026-11-25  
> **Goal:** Push small, efficient transformer architectures (1-pass Bidirectional Extractors, Looped / Recurrent-Depth, Fine-Grained MoE, Looped-MoE, BitNet 1.58-bit, Differential Attention, Mixture-of-Depths, mHC, AttnRes, compact/byte tokenization, Muon) to their academic and on-device limits on Indian bank/card SMS structured extraction, using the shipped `MNN-Pocket-0.3B` model as the locked baseline.

---

## 1. Locked Baseline & Target Frontier

Source: `bench/public_bench.result.json`, `model_card.md`, and `research/baselines.json`.

| Metric | Locked Baseline (`MNN-Pocket-0.3B`, int4) | Engineering Target | Academic Extreme-Small Target |
|---|---:|---:|---:|
| **Total Parameters** | ~300M | ≤ 25M active | ≤ 5M total (2M stretch) |
| **Disk Footprint** | ~170 MB (int4) | ≤ 20 MB | ≤ 5 MB (~1.2 MB ternary) |
| **Public Bench Exact (n=300)** | **91.7%** | **≥ 91.7%** | **≥ 90.0%** |
| **Public Bench Kind** | **96.0%** | ≥ 96.0% | ≥ 95.0% |
| **DROP False Positives** | **0 / 100** | **0 / 100** | ≤ 1 / 100 |
| **Private Blind Gold Exact (n=162)** | **91.4%** (`0/88` FP) | ≥ 91.4% | — |
| **Pixel 8 CPU Latency** | **635 ms** mean (647 ms p50) | **< 100 ms** p50 | **< 50 ms** p50 (<20 ms 1-pass extractor) |
| **Peak RSS** | 490 MB | < 100 MB | < 50 MB |

### Why This Task Is an Ideal Academic Testbed
1. **Massive Embedding Waste**: A 65k general-purpose vocabulary consumes a huge fraction of small-model capacity; our domain byte (260 tokens) or compact BPE (1k–4k tokens) cuts embedding parameters by **>93%–99%** and avoids fragmenting Indian UPI IDs (`priya31@okicici`), amounts (`89,250.00`), and account masks (`XX5808`).
2. **Bidirectional Encoding & 1-Pass Extraction vs. Autoregressive Decoding**: SMS bodies are short (≤ 600 chars) while autoregressive JSON decoding accounts for ~70% of latency. Comparing **1-pass bidirectional classification + span-pointer extractors (`PocketExtractor`)** directly against **Prefix-LM generative decoders (`PocketTransformer`)** (with KV-cache and optional compact positional targets) tests the highest-leverage structural trade-off.
3. **OOD Generalization Beyond Synthetic Templates**: Because `bench/public_bench.jsonl` shares ~97% of its template skeletons with `ft_public/train.jsonl`, scratch-trained 2M–15M models must be evaluated on **template-disjoint (`val_unseen_tpl`, `test_unseen_tpl`)** and **bank-disjoint (`test_holdout_bank`)** splits built by `research/scripts/make_splits.py` (and compared with teacher KD from the 0.3B model for real-world generalization).

---

## 2. Research Plan & 4-Stage Academic Ablation Roadmap

Defined in `research/RESEARCH_PROTOCOL.md` and `research/experiments/ablation_matrix.json`.

| Stage | Research Question | Controlled Experiments |
|---|---|---|
| **Stage 1: Iso-Parameter Families (2M & 5M ±5%)** | At matched 2M and 5M parameters (unconfounded toggles), which architecture family yields the best OOD accuracy/param and accuracy/FLOP Pareto frontier? | **2M:** `dense_2m`, `looped_2m`, `extractor_2m`, `looped_extractor_2m`<br>**5M:** `dense_5m`, `looped_5m`, `relaxed_recursive_5m`, `moe_5m`, `looped_moe_5m`, `extractor_5m`, `looped_extractor_5m` |
| **Stage 2: Micro-Architecture, Format & Optimizer Ablations** | Which 2024–2026 innovations produce statistically significant gains on `val_unseen_tpl`? | Prefix-LM vs `--causal-only`; `--relaxed-lora-rank 8`; `--diff-attn` (RoPE-correct DiffAttn); `--gated-v` (bounded input gate); `--mod-capacity 0.75` (causally valid token-skipping MoD); `--residual-type mhc` (dynamic non-negative Sinkhorn) & `attnres` (output-aggregating); `--mtp-heads 2`; `--compact-target`; `muon` vs `adamw`; `byte` vs `bpe` (1024 vocab) |
| **Stage 3: Test-Time Compute & Depth Scaling** | Can a stochastic-depth + deep-supervised Looped / Looped-MoE model scale accuracy with test-time loops $T$ and coda-aligned **LoopCD** without adding parameters? | Evaluate trained checkpoints across $T \in \{2, 4, 6, 8, 12\}$ and `loop_cd_alpha` $\in \{0.0, 0.25, 0.5\}$ on `val_unseen_tpl` |
| **Stage 4: Scaling Tier (15M), 1.58-bit Quantization, KD & ONNX Deployment** | Can a 15M Looped-MoE or KD-trained 5M Extractor beat the 300M baseline on unseen templates, and how fast is INT8 ONNX on CPU/mobile? | `dense_15m`, `looped_moe_15m`, `bitnet_looped_5m` (`--kd-data` optional teacher KD + `research/scripts/export_onnx.py --quantize-int8 --bench-ort`) |

### Scientific Controls
- **Exact Scoring Parity**: All models (generative and 1-pass extractor) are scored via `tools/ft_eval.py`'s exact `norm`, `parse`, `snap`, and `score` functions.
- **Blind Test & OOD Integrity**: Model selection uses `val_id` and template-disjoint `val_unseen_tpl`; `public_bench.jsonl`, `test_unseen_tpl`, `test_holdout_bank`, and private `gold test` are scored once per finalist.
- **Byte-Safe Decoding & Honest Latency**: Default `--max-new-tokens 256` (avoiding the 96-byte truncation ceiling), KV-cached generation, CUDA synchronization, and separate CPU vs GPU latency logging.
- **Statistical Rigor**: 1,000-sample bootstrap 95% CIs on `exact` plus multi-seed runs (`seed ∈ {0, 1, 2}`).

---

## 3. Fetched Papers Catalog (30 Verified arXiv Papers, 2015–2026)

Fetched live from the official arXiv API via `research/scripts/fetch_papers.py` into `research/papers/papers_metadata.json` and `research/papers/bibliography.bib` (synthesized in `research/LITERATURE_SURVEY.md`).

*(See `research/LITERATURE_SURVEY.md` and `research/papers/bibliography.bib` for full details on all 30 papers across Looped/Recurrent Depth, MoE/MoD, Small/Edge Architectures, BitNet 1.58-bit, Differential Attention, mHC, AttnRes, BLT, MTP, GLiNER, and KD.)*

---

## 4. Everything Built on `research/efficient-transformers`

| File | Purpose |
|---|---|
| `research/baselines.json` | Locked baseline numbers from `bench/public_bench.result.json` and `model_card.md` + target thresholds. |
| `research/RESEARCH_PROTOCOL.md` | Experimental controls (OOD split rules, ±5% iso-param & iso-FLOP axes, bootstrap CIs, honest latency schema). |
| `research/LITERATURE_SURVEY.md` | Academic synthesis mapping all 30 papers directly to SMS extraction bottlenecks. |
| `research/papers/*` | Curated manifest (`paper_list.json`), fetched arXiv metadata (`papers_metadata.json`), and `bibliography.bib`. |
| `research/scripts/fetch_papers.py` | Live arXiv API fetcher + optional PDF downloader. |
| `research/scripts/make_splits.py` | Builds leak-free `train_research`, `val_id`, `val_unseen_tpl`, `test_unseen_tpl`, and `test_holdout_bank` splits (supports `--synth-only`). |
| `research/scripts/export_onnx.py` | ONNX export + dynamic INT8 quantization + ONNX Runtime CPU latency benchmark for mobile deployment. |
| `research/scripts/bench_pixel8_ort.py` & `pixel_ort_bench.cpp` | Cross-compiled ARM64 ONNX Runtime Android 1.20.0 benchmark & accuracy verifier over ADB. |
| `research/scripts/eval_private_gold.py` | Privacy-preserving local-only evaluator for real-inbox blind `gold_test` (aggregate counts only). |
| `research/scripts/generate_figures.py` | Pure-Python generator producing publication SVG & PGFPlots `.tex` figures from logged JSON/JSONL data. |
| `research/arch/config.py` | `PocketConfig` dataclass + 14 strictly iso-parameter presets across **2M**, **5M**, and **15M** tiers (±1.5% actual variance). |
| `research/arch/components.py` | `RMSNorm`, offset-aware `RotaryEmbedding`, `SwiGLU`, `Attention` (GQA + QK-Norm + KV-cache + RoPE-correct `DiffAttn` + bounded `GatedV`), padding-safe `FineGrainedMoE`, zero-dead-slot `DepthwiseLoRA`, causally valid token-skipping `MixtureOfDepths`, dynamic non-negative `mHCStreamMixer`, output-aggregating `AttnResAggregator`, `BitLinear`. |
| `research/arch/models.py` | `PocketTransformer` (Prefix-LM + KV-cache + coda-aligned LoopCD + deep supervision + MTP + compact targets) and `PocketExtractor` (1-pass bidirectional classifier + pointer spans), with exact linear + attention `profile_stats()`. |
| `research/arch/tokenizer.py` | 260-token `ByteTokenizer` and fast word-frequency-weighted `CompactBPETokenizer` (both with exact UTF-8 byte offsets). |
| `research/arch/optim.py` | `Muon` + `AdamW` hybrid optimizer (excluding routers, mHC, AttnRes, LoRA, embeddings, and small heads from Muon) + unified cosine warmup LR scheduler. |
| `research/train.py` | Unified trainer for `PocketTransformer` and `PocketExtractor` with warmup+cosine LR, template-disjoint validation & best-checkpoint selection, `--loop-jitter`, `--deep-sup`, `--kd-data`, and clean in-memory synthetic `--smoke` mode. |
| `research/train_hf_baseline.py` | Tiny pretrained encoder controls (`BERT-Tiny`, `ELECTRA-Small`) with identical 1-pass heads, `--bank-aug-prob`, and `ft_eval.py` scoring. |
| `research/train_colab.py` | Cell-based Google Colab L4 runner building OOD splits, selecting on dev splits, probing Stage 3 (`T` & `loop_cd_alpha`), and evaluating finalists once on blind sets. |
| `research/eval/benchmark.py` | Unified evaluator & Pareto profiler (`--max-new-tokens 256`, `--loop-cd-alpha`, KV-cache, CUDA sync + `--cpu-bench`, tokenizer-accurate FLOPs, split-aware `leaderboard.md`). |
| `research/results/*` | 153-run `results.jsonl`, `leaderboard.md`, `EXPERIMENT_REPORT.md`, `pixel8_ort_bench.json`, `onnx_v2_summary.json`, and `private_gold_summary.json`. |
| `research/paper/*` | Complete arXiv-ready LaTeX manuscript (`paper.tex`, `extra_refs.bib`) and 4 vector figures (`figures/fig1..fig4.{svg,tex}`). |
| `research/tests/test_arch.py` | 13 unit & regression tests covering ±5% iso-param budgets, DiffAttn RoPE invariance, AttnRes gradients & coda invariance, GatedV sign/bounds, causal MoD zero-leakage, MoE padding safety, KV-cache bit-exactness, Muon filtering, BPE speed/offsets, extractor roundtrips, and glued/synthetic bank augmentation. |

---

## 5. Experimental Results & Verification

> **Full 153-Run Experimental Report & Paper:** See [`research/results/EXPERIMENT_REPORT.md`](results/EXPERIMENT_REPORT.md), [`research/results/leaderboard.md`](results/leaderboard.md), [`research/results/private_gold_summary.json`](results/private_gold_summary.json), [`research/paper/paper.tex`](paper/paper.tex), and raw logs in [`research/results/results.jsonl`](results.jsonl).

### Headline Deployable Champions vs. Locked 300M Baseline (Colab L4 + Physical Pixel 8 ARM64 + Blind Real-Inbox `gold_test`)

| Model | Params | Real Disk Size | `gold_test` (`n=162`) | `public_bench` (`n=300`) | DROP FP (`gold`/`pub`) | `test_unseen_tpl` (`n=1,688`) | Pixel 8 ARM64 p50 (RSS) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`MNN-Pocket-0.3B`** *(Locked Baseline, int4)* | 300.0M | 170.0 MB | 91.40% | 91.7% | 0/88 \| 0/100 | — | 647.0 ms (490 MB) |
| **`full_ext5m_bpe1024`** *(1-pass BPE-1024, **INT8 ONNX**)* | **5.22M** | **6.11 MB** | **97.53%** | **96.00%** | **0/88 \| 0/100** | **96.2%** (`0/612` FP) | **5.14 ms** (41.5 MB) |
| **`full_ext2m_bpe1024`** *(1-pass BPE-1024, **INT8 ONNX**)* | **2.18M** | **2.98 MB** | **97.53%** | **95.67%** | **0/88 \| 0/100** | **98.0%** (`0/612` FP) | **2.69 ms** (33.9 MB) |
| **`v2_ext5m_bpe1024_bankaug`** *(KOTAK/RBL held out, INT8)* | **5.22M** | **6.11 MB** | **97.53%** | 95.33% | **0/88 \| 0/100** | **96.0%** (`0/612` FP) | — *(same graph)* |
| **`full_ext5m_bitnet_bpe1024`** *(1-pass **1.58-bit ternary**)* | **5.24M** | **~1.25 MB** *(est.)* | **94.44%** | **96.00%** | **0/88 \| 0/100** | **95.9%** (`0/612` FP) | 36.3 ms *(x86 eager)* |

### Unit & Regression Tests (`~/.venvs/pocketdec/bin/python`, PyTorch 2.8.0+cpu)
All **13 / 13** tests passed:
- `test_iso_param_budgets` — PASS
- `test_all_presets_forward_backward_and_stats` — PASS
- `test_diff_attn_rope_relative_invariance` — PASS
- `test_attnres_loop_embed_inj_gate_and_coda_invariance` — PASS
- `test_gated_v_preserves_sign_and_bounded_gain` — PASS
- `test_mod_causal_no_future_leakage_and_padding_safe` — PASS
- `test_moe_padding_does_not_affect_router_bias` — PASS
- `test_kv_cache_matches_full_forward_and_generate` — PASS
- `test_bitlinear_ste_and_mhc_doubly_stochastic` — PASS
- `test_muon_filtering_and_cosine_scheduler` — PASS
- `test_deep_supervision_and_mtp` — PASS
- `test_byte_max_new_tokens_and_compact_target_and_bpe_speed` — PASS
- `test_bank_span_glued_and_synthetic_bank_augmentation` — PASS

### Verified Iso-Parameter Preset Table (ByteTokenizer, `P=108`, `G=70` LM / `G=0` Extractor; linear + attention FLOPs)

| Preset | Arch / Head | Total Params | Active Params | Est. Int4 MB | FLOPs / SMS |
|---|---|---:|---:|---:|---:|
| `dense_2m` | `dense/lm` | 2.03M | 2.03M | 1.06 | 803.2M |
| `looped_2m` | `looped/lm` | 2.00M | 2.00M | 1.05 | 1,865.7M |
| `extractor_2m` | `dense/extractor` | 2.03M | 2.03M | 1.07 | 482.0M |
| `looped_extractor_2m` | `looped/extractor` | 2.01M | 2.01M | 1.05 | 1,120.3M |
| `dense_5m` | `dense/lm` | 5.02M | 5.02M | 2.63 | 1,941.0M |
| `looped_5m` | `looped/lm` | 5.00M | 5.00M | 2.62 | 4,546.3M |
| `relaxed_recursive_5m` | `looped/lm` | 5.02M | 4.96M | 2.64 | 4,520.8M |
| `moe_5m` | `moe/lm` | 5.01M | 2.10M | 2.63 | 831.1M |
| `looped_moe_5m` | `looped_moe/lm` | 5.05M | 2.91M | 2.65 | 2,733.0M |
| `bitnet_looped_5m` | `looped/lm` | 5.01M | 5.01M | 2.63 (~1.2 MB ternary) | 4,556.5M |
| `extractor_5m` | `dense/extractor` | 5.03M | 5.03M | 2.64 | 1,167.5M |
| `looped_extractor_5m` | `looped/extractor` | 5.02M | 5.02M | 2.63 | 2,741.8M |
| `dense_15m` | `dense/lm` | 15.04M | 15.04M | 7.89 | 5,651.7M |
| `looped_moe_15m` | `looped_moe/lm` | 15.02M | 7.84M | 7.88 | 10,944.9M |

---

## 6. Quick Commands to Run Research

```bash
# 1. Build leak-free OOD splits (or use --in out/ft/train.jsonl)
python3 research/scripts/make_splits.py --synth-only --synth-n 6000 --out out/research_splits

# 2. Train a 5M Looped-MoE LM with cosine warmup, deep supervision & loop jitter
python3 research/train.py --preset looped_moe_5m \
    --train out/research_splits/train_research.jsonl \
    --val out/research_splits/val_unseen_tpl.jsonl \
    --optim muon --epochs 25 --bs 32 --deep-sup 0.2 --loop-jitter \
    --out out/research/looped_moe_5m

# 3. Train a 1-pass bidirectional 5M Looped Extractor (zero autoregressive decode!)
python3 research/train.py --preset looped_extractor_5m \
    --train out/research_splits/train_research.jsonl \
    --val out/research_splits/val_unseen_tpl.jsonl \
    --optim muon --epochs 25 --bs 32 --loop-jitter \
    --out out/research/looped_extractor_5m

# 4. Evaluate on unseen-template dev split with KV-cache & byte-safe max_new_tokens=256
python3 research/eval/benchmark.py --checkpoint out/research/looped_moe_5m \
    --set out/research_splits/val_unseen_tpl.jsonl --max-new-tokens 256 --name looped_moe_5m_val

# 5. Stage 3 test-time compute + coda-aligned LoopCD probe
python3 research/eval/benchmark.py --checkpoint out/research/looped_moe_5m \
    --set out/research_splits/val_unseen_tpl.jsonl --loops 8 --loop-cd-alpha 0.25 --name looped_moe_5m_T8_cd0.25

# 6. Export 1-pass extractor to ONNX + dynamic INT8 + ORT CPU benchmark
python3 research/scripts/export_onnx.py --checkpoint out/research/looped_extractor_5m \
    --out out/research/looped_extractor_5m/model.onnx --quantize-int8 --bench-ort 50
```
