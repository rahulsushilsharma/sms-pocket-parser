# SMS Pocket Parser — Complete Research & Engineering Session Log

> **Date:** 2026-11-25 → 2026-11-26  
> **Repository / Branch:** `sms-pocket-parser` (`research/efficient-transformers`, base commit `1dcc8c1`, research commit `0713894`)  
> **Compute:** Google Colab NVIDIA L4 (`23.7 GB VRAM`, PyTorch `2.14.1+cu130`, `bf16`) + 4-thread CPU ONNX Runtime (`onnxruntime`) + Local CPU (`PyTorch 2.8.0+cpu`)  
> **Scope:** Full technical audit of `research/` & `PLAN.md` → 20+ architectural/methodology bug fixes → 106 logged GPU/CPU experiments across 4 ablation stages → multi-seed & once-only blind OOD evaluations → real FP32/INT8 ONNX export & verification → local artifact archival & git commit.

---

## Table of Contents
1. [Executive Achievements](#1-executive-achievements)
2. [Dataset, Splits & Privacy Hygiene Knowledge](#2-dataset-splits--privacy-hygiene-knowledge)
3. [Pre-Flight Audit: Architectural, Math & Methodology Bugs Found & Fixed](#3-pre-flight-audit-architectural-math--methodology-bugs-found--fixed)
4. [Live Colab L4 Training, Systems & ONNX Export Errors (and Exact Fixes)](#4-live-colab-l4-training-systems--onnx-export-errors-and-exact-fixes)
5. [Complete Scientific Findings & Experimental Data (106 Runs)](#5-complete-scientific-findings--experimental-data-106-runs)
6. [Saved Artifacts, Checksums & Verification](#6-saved-artifacts-checksums--verification)
7. [Open Limitations & Highest-Leverage Next Steps](#7-open-limitations--highest-leverage-next-steps)

---

## 1. Executive Achievements

We started from an unverified small-transformer codebase with showstopper correctness bugs and a locked 300M-parameter baseline (`MNN-Pocket-0.3B`, `170 MB int4`, `91.7%` on `public_bench.jsonl`, `647 ms` p50 on Pixel 8 CPU), and ended with **deployable 2.2M–5.2M INT8 ONNX models** that beat the 300M baseline by **+4.0% to +4.3%** at **28×–57× smaller disk size**, **zero quantization accuracy loss**, **zero DROP false positives**, and **3.9–6.2 ms** 4-thread CPU latency:

| Model | Params | Real Disk Size | `public_bench` Exact (`n=300`) | Kind | DROP FP | Blind `test_unseen_tpl` (`n=1,688`) | 4-Thread CPU p50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`MNN-Pocket-0.3B`** *(Locked Baseline, int4)* | 300.0M | 170.0 MB | 91.7% | 96.0% | 0 / 100 | — | 647 ms *(Pixel 8 MNN)* |
| **`full_ext5m_bpe1024`** *(1-pass BPE-1024, **INT8 ONNX**)* | **5.22M** *(57×)* | **6.11 MB** *(28×)* | **96.00%** *(+4.3%)* | **100.0%** | **0 / 100** | **96.2%** (`0/612` FP) | **6.24 ms** *(ORT CPU)* |
| **`full_ext2m_bpe1024`** *(1-pass BPE-1024, **INT8 ONNX**)* | **2.18M** *(138×)* | **2.98 MB** *(57×)* | **95.67%** *(+4.0%)* | **99.7%** | **0 / 100** | **98.0%** (`0/612` FP) | **3.92 ms** *(ORT CPU)* |
| **`full_ext5m_bitnet_bpe1024`** *(1-pass **1.58-bit ternary**)* | **5.24M** *(57×)* | **~1.25 MB** *(est. ternary)* | **96.00%** *(+4.3%)* | **100.0%** | **0 / 100** | **95.9%** (`0/612` FP) | 45.0 ms *(eager PyTorch QAT)* |

### Core Milestones Completed
- **Architectural breakthrough:** Designed and built `PocketExtractor` (1-pass bidirectional encoder + classification & pointer-span heads) directly alongside `PocketTransformer` (KV-cached Prefix-LM decoder). On unseen templates, 1-pass extraction beat iso-parameter autoregressive byte decoding by **+4.82%** at 5M (`35×` faster) and **+31.20%** at 2M (`33×` faster).
- **Zero INT8 quantization drop:** Dynamic QInt8 `MatMul` ONNX quantization preserved exact match identically on `public_bench.jsonl` (`full_ext5m_bpe1024`: `21.24 MB → 6.11 MB`, `96.00% → 96.00%`; `full_ext2m_bpe1024`: `9.37 MB → 2.98 MB`, `95.67% → 95.67%`).
- **3-seed statistical reliability (`ext5m_bpe1024` on holdout-bank `train_research` 13.5k rows):**
  - `val_unseen_tpl` (`n=1,638`, 345 unseen skeletons): **`94.10% ± 0.64%`** (`93.59%`, `93.89%`, `94.81%`), **`0 / 1,671` DROP FP** across all 3 seeds.
  - Blind `test_unseen_tpl` (`n=1,688`, 368 unseen skeletons): **`96.41% ± 1.00%`** (`97.10%`, `95.26%`, `96.86%`), **`0 / 1,836` DROP FP** across all 3 seeds.
- **12/12 regression tests** in `research/tests/test_arch.py` locking every bug fix, **106 complete experiment records** in `research/results/results.jsonl`, full report in `research/results/EXPERIMENT_REPORT.md`, clean git commit `0713894`, and all verified ONNX + FP32 PyTorch finalist artifacts archived locally (`58 MB` with SHA-256 manifest).

---

## 2. Dataset, Splits & Privacy Hygiene Knowledge

### 2.1 Critical Discovery: `public_bench.jsonl` Has 97% Template Overlap With `train.jsonl`
- Running `tools/templates.py:skeleton()` across `train.jsonl` (19,301 rows) and `bench/public_bench.jsonl` (300 rows) revealed that **291 / 300 rows (97.0%)** of `public_bench.jsonl` share an exact template skeleton with `train.jsonl`.
- **Root cause:** `tools/bench.py` deduplicated exact SMS bodies, not template skeletons.
- **Implication:** For the pretrained `MNN-Pocket-0.3B`, `public_bench` was only a public sanity check alongside the private blind `gold_test`. For **scratch-trained 2M–15M models**, `public_bench` alone measures template memorization rather than OOD generalization.

### 2.2 Leak-Free Research Splits (`research/scripts/make_splits.py`)
Built from the original 19,301-row `train.jsonl` (the splits have 0 overlap with `bench/public_bench.jsonl`). Correction, 2027-01-01: 5,782 of those rows are re-filled real-inbox formats, and 61 `DROP` rows were masked real messages or held unreplaced short links. The released `sms_public_data_v6.tgz` omits the 61 rows (19,240 remain):

| Split File | Rows | Purpose & Isolation Guarantee |
|---|---:|---|
| `train_research.jsonl` | 13,513 | Controlled Stage 1–4 training (2,836 skeletons; **`KOTAK` & `RBL` completely removed**) |
| `val_id.jsonl` | 711 | In-distribution dev check (same skeleton pool, disjoint rows) |
| `val_unseen_tpl.jsonl` | 1,638 | **Primary model-selection dev set** (345 strictly unseen template skeletons; 557 DROP rows) |
| `test_unseen_tpl.jsonl` | 1,688 | **Once-only blind OOD test** (368 strictly unseen template skeletons; 612 DROP rows) |
| `test_holdout_bank.jsonl` | 1,710 | **Once-only blind holdout-bank test** (100% `KOTAK` & `RBL` — zero examples in `train_research`) |
| `splits_full` (all-banks train) | 15,934 | Head-to-head deployable comparison against `MNN-Pocket-0.3B` on `public_bench.jsonl` (all banks included; `val_unseen_tpl` & `test_unseen_tpl` remain strictly template-disjoint; 0 overlap with `public_bench`) |

### 2.3 Repository Hygiene Rules Enforced
- **`PLAN.md` was obsolete & contained local private paths** from Run 5 (already shipped in `1dcc8c1` / `model_card.md`). Added `PLAN.md` and `research/papers/pdfs/` to `.gitignore`.
- **Branch isolation:** Left all 9 pre-existing modified tracked files (`README.md`, `android/*`, `tools/*`) untouched while committing only `research/` + `.gitignore` cleanly to `research/efficient-transformers` (`0713894`).

---

## 3. Pre-Flight Audit: Architectural, Math & Methodology Bugs Found & Fixed

Every bug below was identified in the initial audit before running Colab sweeps, fixed in code, and locked with a dedicated regression test in `research/tests/test_arch.py`.

### 3.1 Showstopper Correctness Bugs

| # | Bug & Location | Exact Root Cause & Verified Evidence | Fix Applied & Regression Test |
|---|---|---|---|
| **B1** | **Byte-level `max_new_tokens=96` truncation ceiling** (`benchmark.py`, `models.py`, `config.py`) | Inherited `96` from the BPE-tokenized 0.3B baseline. On `public_bench.jsonl`, compact non-DROP JSON byte targets are **70–120 bytes** (mean `95.7`, p90 `115`); **67 / 200 (33.5%) exceed 96 bytes**. Even a 100%-accurate byte oracle would clip mid-JSON, fail `json.loads()`, fall back to `DROP`, and cap at **≤77.7% exact** — creating a fake +20% win for BPE. | Raised default `max_new_tokens` to **`256`** and `max_seq_len` from `768` to **`1024`** so 600-byte SMS + long JSON never clip. Locked by `test_byte_max_new_tokens_and_compact_target_and_bpe_speed`. |
| **B2** | **`DifferentialAttention` broke RoPE relative-position invariance** (`components.py`) | Applied split-half `apply_rope()` to full `head_dim` *before* slicing `q1, q2 = q[..., :d_half], q[..., d_half:]`. This put all real rotary components into `q1, k1` and all imaginary components into `q2, k2`. Verified: at constant offset `m - n = 2`, full RoPE gave constant `-9.348`, while sliced `q1 · k1` oscillated `[-5.619, -8.302, -10.286, -7.543, -5.797, ...]` (spurious `cos((m+n)θ)` absolute-position terms). | Instantiated `RotaryEmbedding(head_dim // 2)` and applied QK-Norm + RoPE **independently** to `(q1, k1)` and `(q2, k2)`. Locked by `test_diff_attn_rope_relative_invariance`. |
| **B3** | **`AttnRes` killed `loop_embed`/`inj_gate` gradients & shifted coda weights on variable `T`** (`models.py`, `components.py`) | (1) Looped `loop_embed` + `inj_gate` added to `state`, not `history`, which `_apply_block()` ignored when computing `x_in = agg(history)` — verified `loop_embed.weight.grad == None` and `inj_gate.weight.grad == None`. (2) `mhc_mixers` & `attnres_aggs` used a shared `step_idx`: training at `T=4` trained `coda` at index 9; evaluating at `T=8` ran coda's weights inside core loop 5 and untrained index 17 for coda. (3) Paper fidelity: AttnRes attends over layer *outputs* (`delta`), not summed states; `mHCStreamMixer` had static weights and unconstrained (negative) `h_out`. | (1) Injected `loop_embed` + `inj_gate` into both `history` and first core block input, aggregated `delta`, and added final `AttnResAggregator` before `final_norm`. (2) Separated `prelude`, `core`, and `coda` into dedicated mixer/aggregator lists. (3) Upgraded `mHCStreamMixer` to dynamic zero-init projections, non-negative `H_pre`/`H_post` (`2 * sigmoid`), and 10-step Sinkhorn `H_res`. Locked by `test_attnres_loop_embed_inj_gate_and_coda_invariance` & `test_bitlinear_ste_and_mhc_doubly_stochastic`. |
| **B4** | **`GatedV` computed `v² · sigmoid(v)`** (`components.py`, `config.py`) | `v = v * F.silu(v)` equals `v² · sigmoid(v) ≥ 0` everywhere — destroying all negative value signs and causing quadratic blowup. It also silently contaminated `bitnet_looped_5m`. | Replaced with learnable bounded input gate `v * sigmoid(v_gate(x))` preserving sign and unit gain; set `use_gated_v=False` in `bitnet_looped_5m`. Locked by `test_gated_v_preserves_sign_and_bounded_gain`. |
| **B5** | **`MixtureOfDepths` leaked future tokens, saved zero FLOPs, and corrupted on padding** (`components.py`) | (1) `torch.topk(r_scores, k, dim=-1)` ranked across the entire sequence including future JSON target tokens (causal leakage + train/eval mismatch during autoregressive decoding). (2) Ran full attention+FFN on *all* tokens and multiplied by a sparse mask (0 actual FLOP reduction while `profile_stats()` claimed `0.75×`). (3) Included right-padding tokens (`PAD_ID=0`) in `topk`! | Prefix-LM/Extractor MoD runs `topk` strictly over valid prefix tokens while keeping all target tokens; causal-only MoD uses previous-step EMA threshold routing (verified **0.0** future-token leakage). Both gather only kept tokens before attention+FFN for genuine FLOP reduction. Locked by `test_mod_causal_no_future_leakage_and_padding_safe`. |
| **B6** | **`FineGrainedMoE` padding hijack & 4×/step router bias shock** (`components.py`, `config.py`) | Right-padding (`PAD_ID=0`, up to 70% of batch tokens on 68–600 byte SMS) flowed through the MoE router and skewed `router_bias` counts. In `looped_moe`, `router_bias` updated 4× per step with `bias_lr=0.01` on softmax probs. | Masked out padding tokens via `valid_mask` before counting loads, switched to DeepSeek-V3 sigmoid affinity, lowered `aux_free_bias_lr=0.001` scaled by `1 / loops`. Locked by `test_moe_padding_does_not_affect_router_bias`. |
| **B7** | **`profile_stats()` negative `non_core` params & 245.8K dead `DepthwiseLoRA` weights** (`models.py`, `components.py`, `benchmark.py`) | (1) `non_core = active_params - emb_params - core_params` double-subtracted inactive MoE params, producing **`-0.03M`** (`looped_moe_5m`) and **`-0.14M`** (`looped_moe_15m`). (2) `DepthwiseLoRA` allocated `max_loops=16` pairs when `num_loops=4`, leaving 245.8K dead weights (~5.1% of `relaxed_recursive_5m`) multiplied 4× in FLOPs. (3) `benchmark.py` hardcoded `prompt_len=80, gen_len=28` regardless of tokenizer and omitted `O(T²)` attention FLOPs. | Allocated `loop_slots` (`= num_loops`, zero dead weights), fixed `non_core` accounting (counting 1 active LoRA slot/loop), added `O(T²)` attention FLOPs, and passed measured mean prompt/gen lengths from each tokenizer. Locked by `test_iso_param_budgets`. |

### 3.2 Methodology, Optimizer & Harness Flaws Fixed Pre-Colab

| # | Flaw | Fix Applied |
|---|---|---|
| **M1** | **Non-iso-parameter & confounded presets:** 5M tier spanned `4.19M–5.31M` (21% spread); 15M spanned `9.95M–15.59M` (36% spread); 2M tier missing; `looped_moe_5m` silently enabled `relaxed_lora_rank=8`; `bitnet_looped_5m` silently enabled `use_gated_v=True`. | Rebuilt **14 strictly iso-parameter presets** across **2M** (`2.00M–2.03M`), **5M** (`5.00M–5.05M`), and **15M** (`15.02M–15.04M`) — ±1.5% actual variance — with unconfounded toggles. Locked by `test_iso_param_budgets`. |
| **M2** | **`Muon` misrouted 104 small/control parameters at 20× LR:** Routed `(1, D)` `mod_router`, `(8, D)` MoE `router`, `(2, 2)` `mhc.H_logits`, and zero-init `lora.B` into Muon (`lr=0.012`). | Added `is_muon_param()` excluding routers, `mhc`/`mixers`, `attnres`/`aggs`, `lora`, embeddings, `lm_head`, and any tensor with `min(shape) < 32`. Locked by `test_muon_filtering_and_cosine_scheduler`. |
| **M3** | **Constant LR, no validation split, `--smoke` trained on `public_bench[:64]`:** `train.py` had no LR warmup/decay, no `--val`, only saved last epoch, and leaked `public_bench.jsonl` in `--smoke` mode. | Added unified `HybridOptimizer.set_lr_scale()` + `cosine_warmup_scale()`, `--val` (auto template-disjoint fallback), best-checkpoint selection, and in-memory synthetic `--smoke` via `tools/synth.py`. |
| **M4** | **Stage 3 test-time loop scaling & `LoopCD` broken:** Fixed `num_loops=4` left `loop_embed[4..15]` as random `N(0, 0.02)` noise; `LoopCD` was missing from `benchmark.py` CLI and contrasted unaligned pre-coda logits. | Added `--loop-jitter` + clamped loop indices + `--deep-sup 0.2`, passed intermediate LoopCD states through `self.coda` (with dedicated early-loop KV-cache slots), and wired `--loop-cd-alpha` into `benchmark.py`. |
| **M5** | **No KV-cache (`O(T³)` decode), dishonest async CUDA timing logged as `cpu_ms_p50`, slow pure-Python BPE:** Recomputing full prefix every token wasted ~75× compute; async CUDA calls wrote GPU times into `cpu_ms_p50`; pure-Python BPE took minutes. | Implemented full **KV-cache** across all arch variants (verified bit-for-bit identical via `test_kv_cache_matches_full_forward_and_generate`), added `torch.cuda.synchronize()` + separate `gpu_ms_p50` vs `--cpu-bench` `cpu_ms_p50`, and rewrote `CompactBPETokenizer.train()` to word-frequency-weighted chunks (~50–100× faster) + `encode_with_offsets()`. |
| **M6** | **No mobile export path & no 1-pass extractive baseline:** MNN `llmexport.py` cannot export custom ops (`PocketTransformer`, loops, MoE, BitLinear), and all presets were slow byte-by-byte JSON decoders. | Added **`PocketExtractor`** (1-pass bidirectional classifier + pointer-span heads), optional `--compact-target` pipe schema for LMs, and **`research/scripts/export_onnx.py`** (ONNX export + INT8 quantization + ORT CPU benchmark). |

---

## 4. Live Colab L4 Training, Systems & ONNX Export Errors (and Exact Fixes)

These are the real-world ML & systems issues encountered *during* execution on Colab L4 — every one of them yielded a permanent improvement in the repo or operational playbook:

| # | Incident / Error | Exact Root Cause | Permanent Fix & Lesson Learned |
|---|---|---|---|
| **E1** | **`colab-mcp` missing in Antigravity session** | Server was configured only in `~/.claude.json`, not `~/.gemini/config/mcp_config.json`; running sessions do not hot-load newly added MCP servers. | Registered via `agy mcp add colab-mcp uvx git+https://github.com/googlecolab/colab-mcp`, then resumed session via `agy --continue`. |
| **E2** | **Colab connected to CPU-only runtime** | Default Colab runtime had `CUDA: False`, `PyTorch 2.14.1+cpu`. | Switched runtime to **NVIDIA L4** (`23.7 GB VRAM`, `bf16`, `PyTorch 2.14.1+cu130`) and uploaded compact `out/research_bundle.tar.xz` (`649 KB`). |
| **E3** | **`colab-mcp` `run_code_cell` 3-minute timeout** | Any training sweep longer than 180s timed out the synchronous MCP tool call and lost stdout streaming. | Launched sweeps as detached `subprocess.Popen(..., start_new_session=True)` workers writing to `/content/*.log` + `.pid` files, monitored by a lightweight 1-second status cell. |
| **E4** | **20-min training & CUDA OOM on `looped_extractor_5m`** | Random mini-batches of 64 padded every batch to the longest SMS (~602 bytes), wasting >5× compute & memory on padding tokens. | Added **length-bucketed mini-batching** in `train.py` (~5–8× faster: `looped_extractor_5m` dropped to **25s/epoch with zero OOM**) + **batched GPU eval (`--eval-bs 64`)** via `predict_batch()` and left-padded shift-invariant `PocketTransformer.generate()` (verified bit-for-bit identical to `B=1`). |
| **E5** | **The OOD `val_loss` Checkpoint-Selection Trap** *(major ML finding!)* | On unseen OOD templates (`val_unseen_tpl`), uncalibrated cross-entropy `val_loss` bottomed out on **epoch 1–3** (when logits were still soft) and rose thereafter even as actual exact-match accuracy climbed steeply — causing `extractor_5m_drop05` to save an undertrained ep-3 checkpoint (`90.66%`, `30/557` FP instead of `93.83%`, `11/557` FP!). | Added `--label-smoothing 0.05` and switched `train.py` best-checkpoint selection from raw `val_loss` to **actual `val_exact`** (computed every epoch on all 1,638 `val_unseen_tpl` rows for extractors; every 3 epochs + final on 300 rows for LMs). Immediately boosted `extractor_5m_byte` from `91.82%` → **`93.83%`**! |
| **E6** | **`label_smoothing=0.05` on `-1e4` masked pointer logits blew up `train_loss` (+160 offset)** | `F.cross_entropy(..., label_smoothing=0.05)` puts `0.05 / L` probability mass on *masked* padding positions set to `-1e4`, adding `0.05 * 1e4 ≈ +500` penalty per head! | Hot-patched `PocketExtractor.forward()` in `models.py` to apply `label_smoothing` **only to the 3 fixed-vocab classification heads** (`kind`, `direction`, `bank`), keeping `label_smoothing=0.0` on masked span pointer logits. |
| **E7** | **CUDA OOM at `bs=64` on `DiffAttn` & `looped_extractor_2m`** | In the longest 600-byte length bucket, `DiffAttn` materializes two explicit `T×T` attention matrices (cannot fuse into SDPA), exceeding 23.7 GB VRAM at `bs=64`. | Re-ran `s2_ext5m_diff_attn` and `s1_looped_extractor_2m` cleanly at `--bs 32`. |
| **E8** | **Slow Python gather loop in `MoD 0.75` (`198s/epoch`)** | Per-sample Python token-gather loop inside `MixtureOfDepths` added Python overhead; accuracy peaked early at ep 3 (`89.68%`, `-4.15%` below baseline, `3/557` FP). | Early-stopped after epoch 7 to preserve L4 budget once plateau was clear (confirmed skipping 25% of byte tokens hurts exact extractive span boundaries). |
| **E9** | **Legacy ONNX dynamic INT8 quantization corrupted graph node** | Legacy `torch.onnx.export` + default `quantize_dynamic` across all ops produced an invalid node (`/model/layers.0/norm1/Cast_1_output_0`) that failed to load in `onnxruntime`. | Updated `research/scripts/export_onnx.py` to use `dynamo=True` (with legacy fallback) + `quant_pre_process(..., skip_symbolic_shape=True)` + `quantize_dynamic(..., op_types_to_quantize=["MatMul"])`. Verified in 4-thread ORT CPU with **0.00% exact-match degradation**. |
| **E10** | **Printing 5 MB base64 to Colab stdout froze Chrome DOM & dropped `colab-mcp`** | `colab-mcp` routes cell outputs through the live Colab browser tab; printing a 6.7 MB single-line base64 string hung Chrome's DOM renderer, timing out MCP (`context deadline exceeded`). | **Rule:** Never print >100 KB of base64 to Colab cell stdout. Reloading the tab clears the DOM while keeping `/content/` alive; pack into a single `.tar` and transfer via `from google.colab import files; files.download(...)` — transferred `54.84 MB` straight to local disk in ~3 seconds with bit-for-bit SHA-256 verification. |
| **E11** | **Local `/` partition tight on disk space (`1.1 GB → 846 MB` free)** | Downloading 600 MB of intermediate Stage 1/2 ablation checkpoints locally would risk filling `/`. | Downloaded only the 58 MB deployable finalist package (verified INT8 ONNX models, all 3 FP32 finalist PyTorch checkpoints, tokenizers, configs, and all Colab logs/scripts) and cleaned up redundant `.tar` wrappers immediately after SHA-256 verification. |

---

## 5. Complete Scientific Findings & Experimental Data (106 Runs)

Full raw data: [`research/results/results.jsonl`](results/results.jsonl) & [`research/results/leaderboard.md`](results/leaderboard.md). Full tables: [`research/results/EXPERIMENT_REPORT.md`](results/EXPERIMENT_REPORT.md).

### 5.1 Stage 1 — Iso-Parameter Architecture Families (`train_research` 13.5k rows, `ByteTokenizer`, `Muon`, `val_unseen_tpl` n=1,638)

| Model | Arch / Head | Total (Active) | FLOPs / SMS | `val_id` Exact | **`val_unseen_tpl` Exact** | Kind (unseen) | DROP FP | Eager CPU p50 |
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

**Takeaways:**
1. **Task-matched architecture beats generic autoregressive decoding by a landslide:** 1-pass bidirectional extraction eliminates JSON syntax errors, token-by-token drift, and KV-caching overhead — **+4.82%** at 5M (`35×` faster) and **+31.20%** at 2M (`33×` faster).
2. **Strict weight tying regularizes OOD better than relaxed LoRA:** `relaxed_recursive_5m` scored highest in-distribution (`98.17%`), but strict weight-tied `looped_5m` beat it OOD (`kind 97.0%` vs `92.4%`) with **7.7× fewer DROP FP** (`3/557` vs `23/557`).
3. **Sparse 8-expert MoE suffers update dilution in low-data scratch regimes:** Top-2/8 routing gives each expert only 25% of token updates per epoch (~3 effective epochs in a 12-epoch budget), trailing dense/looped models by ~28% (though `looped_moe_5m` achieved the lowest Stage 1 DROP FP at `2/557`).

### 5.2 Stage 2 — Controlled Micro-Architecture, Tokenization, Format & Optimizer Ablations (`val_unseen_tpl`, n=1,638)

#### A. On `extractor_5m` (Baseline: `93.83%`, `11/557` FP, `18.5 ms` CPU, `1,273M` FLOPs)
- **`+ Compact BPE-1024` (Pareto champion):** Seed 0 `93.59%`, **3-seed mean `94.10% ± 0.64%`**, **`98.3%` kind**, **`0 / 1,671` DROP FP across all 3 seeds**, halved FLOPs (`680M`), cut eager CPU to **`13.7 ms`** (`6.24 ms` INT8 ORT).
- **`Muon` vs `AdamW`:** Muon beat AdamW by **`+2.25%`** exact (`93.83%` vs `91.58%`, kind `97.6%` vs `96.0%`) at identical architecture, data, LR, and epochs.
- **`+ AttnRes` (`2603.15031`):** `93.16%` (`10/557` FP, `22.3 ms`; with BPE-1024: `93.83%`, `13/557` FP) — competitive but adds complexity without beating clean PreNorm + BPE-1024 (`0/557` FP).
- **`+ mHC` (`2512.24880`):** `91.70%`, cut byte-level DROP FP **2.75×** (`11 → 4/557`, `28.7 ms`).
- **`+ DiffAttn` (RoPE-fixed, `2410.05258`):** `92.00%` (`22/557` FP, `31.7 ms`).
- **`+ GatedV` (bounded sigmoid):** `91.88%` (`16/557` FP, `18.9 ms`).
- **`+ BitNet b1.58` (strict ternary `{-1, 0, +1}`, ~1.2 MB):** `90.05%` on byte (`18/557` FP), and when paired with **BPE-1024 on all-banks data**, matched FP32 on `public_bench` (**`96.00%`**, `0/100` FP) and hit **`95.9%`** (`0/612` FP) on blind `test_unseen_tpl`!
- **`+ MoD 0.75`:** `89.68%` peak at ep 3 (`-4.15%`, `3/557` FP) — dropping 25% of byte tokens harms exact extractive span pointers.

#### B. On Generative LM (`dense_5m`, Baseline: `89.01%`, `P=117, G=69`, `2,041M` FLOPs, `646.6 ms` CPU)
- **`+ BPE-1024`:** **`91.51%`** (**+2.50%**), `kind 97.5%`, `5/557` FP, tokens `65 + 23`, FLOPs `921M` (`0.45×`), CPU **`201.1 ms` (3.2× faster)**.
- **`+ Compact Target` (`SPEND|DEBIT|...`):** **`89.13%`** (+0.12%, **`93.01%`** blind `test_unseen_tpl`), generated tokens `69 → 26`, CPU **`270.9 ms` (2.4× faster)**.
- **`--causal-only` (no bidirectional SMS prefix):** `88.58%` (`-0.43%`, `4/557` FP, `596.2 ms`) — confirms Prefix-LM helps SMS extraction.

### 5.3 Stage 3 — Test-Time Loop Scaling (`T=2..12`) & Coda-Aligned `LoopCD`
- **Graceful 3× depth extrapolation:** Stochastic `--loop-jitter` + clamped loop embeddings prevented collapse up to `T=12`, and deeper loops **monotonically cut DROP FP** in both families:
  - `looped_extractor_5m`: `T=2: 91.51% (10 FP)` → `T=4: 92.19% (9 FP)` → `T=6: 92.12% (7 FP)` → `T=8: 92.00% (7 FP)` → `T=12: 91.64% (7 FP)`.
  - `looped_5m` LM: **`T=2: 89.26% (3 FP)`** (beats `T=4` `88.71%` and `dense_5m` `89.01%` at half loop depth!) → `T=6/8/12: 88.58% / 88.46% / 88.22%` with FP falling to **`2/557`**.
- **Why `LoopCD` (`alpha = 0.25, 0.50`) was neutral (`-0.07%`):** Deep supervision (`--deep-sup 0.2`) already aligned early-loop (`T=2`) and late-loop (`T=4`) logits so tightly that contrastive amplification had almost no residual error to subtract.

### 5.4 Stage 4 — Scaling Sweet Spot & The Zero-Shot Unseen-Bank Discovery
1. **Capacity sweet spot (`2M → 5M → 15M`):** On 13.5k rows, `extractor_15m` (`15.05M`, `92.25%`) slightly overfit relative to `extractor_5m` (`93.83%`) and `extractor_2m` (`92.80%`). On 15.9k all-banks rows + BPE-1024, `full_ext2m_bpe1024` (`2.18M`) even beat `full_ext5m_bpe1024` on blind `test_unseen_tpl` (**`98.0%`** vs `96.2%`).
2. **Critical OOD Discovery — Zero-Shot Unseen Banks (`test_holdout_bank`, `KOTAK` & `RBL` removed from training):**
   - Initially, `train_research` finalists scored `86–88%` on `public_bench.jsonl` despite `99–100%` `kind` and `0/100` FP — purely because ~12–13% of `public_bench` rows are `KOTAK`/`RBL`!
   - On `test_holdout_bank` (`n=1,710`), **every scratch-trained model (both 1-pass extractors and autoregressive LMs)** achieved **`98–100%`** on `kind`, `amount`, `direction`, `last4`, and `merchant`, yet scored **`0.0%`** (`1.52%` via raw `bank_span` pointer) on `bank`.
   - **Why:** Without world-knowledge pretraining or synthetic bank-name randomization during training (so the pointer head learns positional/syntactic cues instead of memorizing 15 fixed bank strings), a scratch model cannot know that an unseen string like `KOTAK` or `RBL` is a bank name.

---

## 6. Saved Artifacts, Checksums & Verification

### 6.1 Git Repository (`research/efficient-transformers` @ `0713894`)
25 tracked files cleanly committed (`5,968` insertions, `796 KB` total, zero binaries, zero private paths):
- Architecture & training: `research/arch/{config,components,models,optim,tokenizer,__init__}.py`, `research/train.py`, `research/train_colab.py`
- Evaluation, splits & export: `research/eval/benchmark.py`, `research/scripts/{make_splits,export_onnx,fetch_papers}.py`, `research/tests/test_arch.py`
- Protocol, literature & results: `research/{baselines.json,LITERATURE_SURVEY.md,RESEARCH_PROTOCOL.md,RESEARCH_PLAN_AND_SUMMARY.md}`, `research/experiments/ablation_matrix.json`, `research/papers/*`, `research/results/{results.jsonl,leaderboard.md,EXPERIMENT_REPORT.md}`
- All **12 / 12** tests in `research/tests/test_arch.py` pass locally after final edits (`PyTorch 2.8.0+cpu`).

### 6.2 Downloaded & SHA-256 Verified Colab Finalist Artifacts (`out/colab_artifacts/`, `58 MB`, gitignored)
Every outer and inner archive matched its Colab SHA-256 bit-for-bit; full unpacked checksum manifest at `out/colab_artifacts/SHA256SUMS.txt`:

| Artifact Path (`out/colab_artifacts/...`) | Size | Key SHA-256 (prefix) | Verified Status |
|---|---:|---|---|
| `onnx_int8/full_ext2m_bpe1024.int8.onnx` (+ `.tokenizer.json`, `.config.json`) | **3.0 MB** | `6d8b595811cf...` | Verified `95.67%` on `public_bench`, `3.92 ms` 4-thread ORT CPU |
| `onnx_int8/full_ext5m_bpe1024.int8.onnx` (+ `.tokenizer.json`, `.config.json`) | **6.2 MB** | `462dcd401b66...` | Verified `96.00%` on `public_bench`, `6.24 ms` 4-thread ORT CPU |
| `checkpoints/full_ext2m_bpe1024/{model.pt,config.json,tokenizer.json,train_meta.json}` | 8.4 MB | `4a7f4f53f884...` | Loaded locally in PyTorch; exact on `SPEND`, `INCOME`, `DROP` |
| `checkpoints/full_ext5m_bpe1024/{model.pt,config.json,tokenizer.json,train_meta.json}` | 20.0 MB | `8e42d69beb3b...` | Loaded locally in PyTorch; exact on `SPEND`, `INCOME`, `DROP` |
| `checkpoints/full_ext5m_bitnet_bpe1024/{model.pt,config.json,tokenizer.json,train_meta.json}` | 21.0 MB | `b2d863694f81...` | Loaded locally in PyTorch; exact `kind/amount/dir/bank/last4` |
| `logs_and_scripts/{stage1,stage2,finale,full_bench}.log` + `run_*.py` | 260 KB | `a0dd9247ebce...` | Complete reproducible Colab execution logs & runner scripts |

---

## 7. Publication-Closure Sprint (v2: 2026-11-27, Runs 107–153 + Real Pixel 8 Hardware)

After completing the initial 106-run L4 sweep, we closed all four publication & deployment items one by one:

### 7.1 Real Pixel 8 (`aarch64`) ARM64 Hardware Verification — CLOSED
Cross-compiled a standalone ONNX Runtime Android 1.20.0 C-API harness (`research/scripts/pixel_ort_bench.cpp`, `research/scripts/bench_pixel8_ort.py`, `-static-libstdc++`) with Android NDK r30 and ran all **300 real `bench/public_bench.jsonl` SMS** directly on the **exact same physical Pixel 8** used for the `647 ms / 490 MB` baseline (`research/results/pixel8_ort_bench.json`):
- **`full_ext2m_bpe1024.int8.onnx` (`2.98 MB`):** **`2.69 ms` p50** (4T) / **`3.19 ms` p50** (1T), **`33.9 MB` Peak RSS (`VmHWM`)**, **`95.67%` exact**, **`0/100` DROP FP** → **`241×` faster** & **`14.4×` lower RAM** than `MNN-Pocket-0.3B`!
- **`full_ext5m_bpe1024.int8.onnx` (`6.11 MB`):** **`5.14 ms` p50** (4T) / **`6.40 ms` p50** (1T), **`41.5 MB` Peak RSS (`VmHWM`)**, **`96.00%` exact**, **`0/100` DROP FP** → **`126×` faster** & **`11.8×` lower RAM** than `MNN-Pocket-0.3B`!

### 7.2 Zero-Shot Unseen Banks (`0.00% → 99.82%`) — CLOSED
- **Bug found & fixed in bank span extraction:** `_find_byte_span_bank()` missed glued `<BANK>BANK` strings (`KOTAKBANK`, `ICICIBANK`, `IDFCBANK`, `SBIBANK`, `INDUSINDBANK`). Allowing optional glued `bank` lookahead lifted span coverage to **`100.00%`** (`7,397/7,397` train, `1,710/1,710` holdout, `191/191` public_bench).
- **Dynamic per-epoch synthetic bank randomization (`--bank-aug-prob 0.35`):** Replaced all occurrences of labeled bank mentions (outside merchant VPAs) with strictly fictional synthetic bank names (50% fictional words + 50% random 3–4 letter codes, zero overlap with any real Indian/global bank), routing `bank_head → "OTHER"` and raising `bank_span` loss weight `0.4 → 1.0`, plus generic `clean_extracted_bank()` normalization (`test_bank_span_glued_and_synthetic_bank_augmentation` added; **13/13** tests pass).
- **Breakthrough results on `test_holdout_bank` (`KOTAK,RBL`, 1,710 SMS, completely removed from train & BPE vocab):**
  - `PocketExtractor-5M` (`5.22M` scratch): **`0.00% → 99.82%`** (**`99.82%`** preserved identically in **6.11 MB INT8 ONNX**!), `val_unseen_tpl` jumped `93.59% → 95.48%` (`0/557` FP), `public_bench` **`95.33%`** (`0/100` FP).
  - `PocketExtractor-2M` (`2.18M` scratch): **`0.00% → 67.60%`** (`68.07%` INT8), while hitting **`96.15%`** `val_unseen_tpl`, **`97.99%`** `test_unseen_tpl`, and **`96.00%`** `public_bench` (`0/100` FP).

### 7.3 Tiny Pretrained Encoder Baselines & 3-Seed Statistical CIs — CLOSED
- Built `research/train_hf_baseline.py` (identical 1-pass heads + `--bank-aug-prob` + `ft_eval.py` scoring). Resolved two `transformers 5.x` / T4 issues live: legacy `prajjwal1/bert-tiny` lacked `model_type` & fast tokenizer → switched to official `google/bert_uncased_L-2_H-128_A-2` (`4.39M`) + `BertModel`/fast-tokenizer fallback + `GradScaler` FP16; fixed `None`-formatting bug in `benchmark.py:render_leaderboard()`; dropped byte-tokenizer CI runs to `bs=32` for T4 14.6 GB VRAM.
- **Pretrained control findings (`train_research`, `KOTAK,RBL` held out):**
  - Without `bank_aug`, **even pretrained `BERT-Tiny` (`4.39M`) and `ELECTRA-Small` (`13.49M`) scored `0.00%`** on `test_holdout_bank`!
  - With `bank_aug 0.35`, `BERT-Tiny` jumped to `85.38%` (trailed our `5.22M` scratch model's `99.82%` by **-14.44%** because 89% of `BERT-Tiny`'s params sit in its 30k WordPiece embeddings), and `ELECTRA-Small` jumped to `99.42%` (`97.67%` all-banks `public_bench` upper bound).
- **Verified 3-seed CIs (`seed ∈ {0, 1, 2}`, 153 total logged runs in `results.jsonl`):**
  - `ext5m_bpe1024`: `94.10% ± 0.64%` val (`0/1,671` FP) | `96.41% ± 1.00%` test (`0/1,836` FP)
  - `ext2m_bpe1024`: `94.30% ± 1.13%` val | `95.20% ± 0.80%` test (`0/1,836` FP)
  - `ext5m_byte (Muon)` vs `(AdamW)`: **`93.30% ± 0.46%`** vs **`91.82% ± 0.27%`** (`+1.48%`, zero overlapping seeds!)
  - `lm5m_bpe1024`: `90.48% ± 1.49%` val | `92.81% ± 0.23%` test (`-3.60%` vs iso-param 1-pass extractor)

### 7.4 Archived v2 Artifacts & Remaining Release Steps
- **Downloaded & SHA-256 verified v2 Colab archive (`out/colab_artifacts_v2/`, `47 MB`, 24 files, gitignored):** `pocket_v2_closures.tar.gz` verified bit-exact (`sha256=49506381223575344274c07d18e2e11e6af0d09f85e049edd215426cf7668b75`, unpacked manifest in `out/colab_artifacts_v2/SHA256SUMS.txt`), containing all 4 v2 bank-aug INT8 ONNX models (`v2_ext5m_bpe1024_bankaug.int8.onnx` `6.2 MB`, `v2_ext2m_bpe1024_bankaug.int8.onnx` `3.0 MB`, `full_v2_ext5m_bpe1024_bankaug.int8.onnx`, `full_v2_ext2m_bpe1024_bankaug.int8.onnx`), their `.tokenizer.json` / `.config.json`, FP32 PyTorch checkpoints (`v2_ext5m_bpe1024_bankaug`, `v2_ext2m_bpe1024_bankaug`), `onnx_v2_summary.json`, and `v2_closures.log`.
1. **Local private blind gold check (`private_gold_test`, n=162) — CLOSED (2026-12-04):** Evaluated all 5 archived finalist checkpoints locally via `research/scripts/eval_private_gold.py` (aggregate counts only in `research/results/private_gold_summary.json`, zero SMS text leaked):
   - `full_ext5m_bpe1024`: **`97.53%`** (95% CI `[95.06%, 99.38%]`, **`0/88` DROP FP**) — **`+6.13%`** over `MNN-Pocket-0.3B` (`91.4%`, `0/88` FP).
   - `full_ext2m_bpe1024`: **`97.53%`** (95% CI `[95.06%, 99.38%]`, **`0/88` DROP FP**).
   - `v2_ext5m_bpe1024_bankaug` (trained with `KOTAK,RBL` held out): **`97.53%`** (95% CI `[95.06%, 99.38%]`, **`0/88` DROP FP**, `bank 99.38%`).
   - `full_ext5m_bitnet_bpe1024`: **`94.44%`** (`0/88` DROP FP); `v2_ext2m_bpe1024_bankaug`: `95.06%` (`2/88` FP).
2. **Publication figures & LaTeX manuscript — CLOSED (2026-12-04):** Created `research/scripts/generate_figures.py` generating 4 reproducible SVG + PGFPlots figures (`research/paper/figures/fig1..fig4.{svg,tex}`) and complete arXiv-ready LaTeX manuscript (`research/paper/paper.tex`, `research/paper/extra_refs.bib`).
3. **Optional Pixel 8 re-benchmark on v2 bank-aug ONNX:** Run `research/scripts/bench_pixel8_ort.py` on `out/colab_artifacts_v2/onnx_int8_v2/v2_ext5m_bpe1024_bankaug.int8.onnx` when the Pixel 8 is connected over ADB.
4. **Separate `main` commits & GitHub release:** Commit the 9 untouched tracked edits (`README.md`, `android/*`, `tools/*`) to `main`, add a git remote, push, and attach the verified `2.98 MB` & `6.11 MB` INT8 ONNX files + `SHA256SUMS.txt` to a GitHub Release.
