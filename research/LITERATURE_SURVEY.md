# Transformer Architecture Literature Survey for Small, High-Efficiency Structured Extraction

> **Metadata & Citations**: All 30 papers below were fetched directly from the arXiv API (`research/papers/papers_metadata.json` and `research/papers/bibliography.bib`). Run `python3 research/scripts/fetch_papers.py --download-pdfs` to download full PDFs locally.

## Why SMS Pocket Parser Is an Ideal Academic Testbed

The current production baseline (`MNN-Pocket-0.3B`, LoRA r16, int4) achieves **91.7% exact match** (`0/100` DROP FP) on `bench/public_bench.jsonl` at **300M parameters (~170 MB)** and **635 ms mean latency** on a Pixel 8 CPU. Three structural bottlenecks make this problem uniquely suited for pushing small transformer architectures to their theoretical limits:

1. **Embedding & Vocabulary Waste**: A 65k general-purpose vocabulary consumes a huge share of a small model's parameters, yet Indian bank/card SMS + compact JSON use a tiny, structured domain alphabet (bank codes, amounts, UPI IDs, dates, JSON syntax).
2. **Causal Blindness on Short Inputs**: SMS bodies are short (typically 30–120 tokens, capped at 600 chars), and autoregressive decoding of the 15–40 token JSON target accounts for ~70% of on-device latency. Bidirectional encoding over the SMS (Prefix-LM or Encoder-Decoder) eliminates wasted left-to-right blindness.
3. **Noise vs. Precision Trade-off**: Hard negatives (OTPs, loan promos, reverse-pickup alerts, pending-reversal notices) share exact keywords and currency amounts with real transactions. High precision requires deep compositional discrimination, not massive world-knowledge memorization.

---

## 1. Looped & Recurrent-Depth Transformers (Decoupling Depth from Parameters)

| Paper | arXiv | Core Mechanism | Direct Relevance to SMS Pocket Parser |
|---|---|---|---|
| **Universal Transformers** (Dehghani et al., 2018) | [1807.03819](https://arxiv.org/abs/1807.03819) | Weight-tied transformer block iterated recurrently with Adaptive Computation Time (ACT). | Foundational inductive bias for algorithmic parsing with minimal weights. |
| **Relaxed Recursive Transformers** (Bae et al., 2024) | [2410.20672](https://arxiv.org/abs/2410.20672) | Shares one core block across loops while injecting lightweight **depth-wise LoRA adapters** per loop. | Bridges the gap between strict weight-tying and unique layers at <2% extra params; also applicable directly to compressing `MNN-Pocket-0.3B`. |
| **Recurrent Depth / Huginn** (Geiping et al., 2025) | [2502.05171](https://arxiv.org/abs/2502.05171) | Prelude → Recurrent Core ($T$ iterations with input injection) → Coda; scales test-time compute in latent space. | Enables variable compute at inference: simple OTPs/promos need fewer loops than ambiguous UPI reversals. |
| **Reasoning with Latent Thoughts** (Saunshi et al., 2025) | [2502.17416](https://arxiv.org/abs/2502.17416) | Proves $k$-layer transformer looped $L$ times simulates $L$-step latent CoT and matches $kL$-layer dense depth. | Theoretical justification for trading physical parameter count for recurrent depth on multi-field extraction. |
| **Hierarchical Reasoning Model (HRM)** (Wang et al., 2025) | [2506.21734](https://arxiv.org/abs/2506.21734) | 27M dual-timescale recurrent transformer (slow planner + fast worker) solving hard symbolic tasks from ~1k samples. | Shows small recurrent models generalize with extreme sample efficiency (~12k SMS rows is plenty). |
| **Tiny Recursive Model (TRM)** (Jolicoeur-Martineau, 2025) | [2510.04871](https://arxiv.org/abs/2510.04871) | Single 2-layer (~5–7M) recursive network iteratively refining latent state and answer. | Inspires our extreme-small (<5M param) recursive SMS parser target. |
| **Memory-Efficient Looped Transformer (MELT)** (2026) | [2605.07721](https://arxiv.org/abs/2605.07721) | Decouples loop depth from KV-cache memory by sharing KV states across iterations. | Critical for mobile RAM (keeping peak RSS far below 490 MB). |
| **LoopCD: Decoding Looped Transformers Better** (2026) | [2610.02185](https://arxiv.org/abs/2610.02185) | Uses intermediate loop logits to contrastively guide final decoding, cutting required loops in half. | Free test-time speedup/accuracy boost for looped SMS decoders. |

**Key Architectural Hypothesis**: A 2–4 layer core block looped $T=4\text{--}8$ times (with loop embeddings + depth-wise LoRA) can match or exceed a 12–24 layer dense model at **3–5× fewer parameters**.

---

## 2. Mixture-of-Experts (MoE) & Dynamic Compute Allocation

| Paper | arXiv | Core Mechanism | Direct Relevance to SMS Pocket Parser |
|---|---|---|---|
| **DeepSeekMoE** (Dai et al., 2024) | [2401.06066](https://arxiv.org/abs/2401.06066) | **Fine-grained expert segmentation** ($mN$ small experts) + **shared expert isolation** (always-active common knowledge). | Bank SMS naturally cluster into distinct schemas (UPI, Credit Card, ATM, Refunds, Hard-Negative Promos) — ideal for routed specialization + shared JSON syntax expert. |
| **Auxiliary-Loss-Free Load Balancing** (Wang et al., 2024) | [2408.15664](https://arxiv.org/abs/2408.15664) | Dynamic per-expert bias update for routing balance without auxiliary loss interference. | Prevents auxiliary-loss degradation on tiny datasets (~12k rows). |
| **Mixture-of-Depths (MoD)** (Raposo et al., 2024) | [2404.02258](https://arxiv.org/abs/2404.02258) | Static-capacity top-$k$ router lets unimportant tokens bypass attention+FFN via residual connection. | Boilerplate SMS disclaimers ("Not You? Call 18002586161/SMS BLOCK...") can skip middle layers, cutting FLOPs 30–50%. |

**Novel Hybrid Axis — Looped-MoE**: Combining a **weight-tied looped core** with **Fine-Grained MoE** allows each token to visit *different experts on different loop iterations* (e.g., loop 1 routes to bank/format classification experts; loop 2 routes to span/amount/merchant extraction experts; loop 3 verifies DROP vs. transaction). This achieves both **tiny parameter footprint** and **high conditional capacity**.

---

## 3. Small / Edge-Optimal Architectures & Extreme Quantization

| Paper | arXiv | Core Mechanism | Direct Relevance to SMS Pocket Parser |
|---|---|---|---|
| **MobileLLM** (Liu et al., 2024) | [2402.14905](https://arxiv.org/abs/2402.14905) | **Deep-and-thin** scaling, SwiGLU, GQA, embedding sharing, immediate block-wise weight sharing. | Sets our modern dense baseline design rules for sub-30M models. |
| **SmolLM2** (Allal et al., 2025) | [2502.02737](https://arxiv.org/abs/2502.02737) | Compact Llama-style SLMs (135M–1.7B) with data-centric training recipes. | Reference point for compact dense SLMs. |
| **ModernBERT** (Warner et al., 2024) | [2412.13663](https://arxiv.org/abs/2412.13663) | RoPE, GeGLU, alternating local/global attention, sequence unpadding. | Blueprint for fast bidirectional SMS encoding. |
| **Hymba** (Dong et al., 2024) | [2411.13676](https://arxiv.org/abs/2411.13676) | Parallel hybrid Attention + SSM heads, learnable meta-tokens, cross-layer KV sharing. | Demonstrates learnable prefix/meta-tokens absorb attention sinks in small models. |
| **Mamba-2** (Dao & Gu, 2024) | [2405.21060](https://arxiv.org/abs/2405.21060) | State Space Duality connecting linear SSMs and structured attention. | Reference for sub-quadratic sequence mixing. |
| **BitNet b1.58** (Ma et al., 2024) | [2402.17764](https://arxiv.org/abs/2402.17764) | Native ternary weights $\{-1, 0, +1\}$ via `BitLinear` QAT + absmean scaling. | Compresses a 10M model to **~2 MB** and replaces float matmuls with integer additions on phone CPUs! |

---

## 4. Attention, Residual Stream, Tokenization & Optimization Innovations

| Paper | arXiv | Core Mechanism | Direct Relevance to SMS Pocket Parser |
|---|---|---|---|
| **Differential Transformer** (Ye et al., 2024) | [2410.05258](https://arxiv.org/abs/2410.05258) | Subtracts two softmax attention maps ($\text{Attn}_1 - \lambda \text{Attn}_2$) to cancel common-mode attention noise. | Directly targets noisy SMS ads/disclaimers and improves exact merchant/amount span focus. |
| **Hyper-Connections** (Zhu et al., 2024) & **mHC** (2025) | [2409.19606](https://arxiv.org/abs/2409.19606), [2512.24880](https://arxiv.org/abs/2512.24880) | Multi-stream residual topologies projected onto doubly stochastic matrices (Sinkhorn-Knopp) to preserve identity mapping. | Expands effective width in deep-and-thin / looped models without instability. |
| **Attention Residuals (AttnRes)** (2026) | [2603.15031](https://arxiv.org/abs/2603.15031) | Replaces uniform residual summation with learned softmax attention over preceding layer/loop states. | Prevents PreNorm dilution across deep recurrent loops ($T=4\text{--}12$). |
| **RoPE** (Su et al., 2021), **SwiGLU** (Shazeer, 2020), **GQA** (Ainslie et al., 2023), **MLA** (DeepSeek-V2, 2024) | [2104.09864](https://arxiv.org/abs/2104.09864), [2002.05202](https://arxiv.org/abs/2002.05202), [2305.13245](https://arxiv.org/abs/2305.13245), [2405.04434](https://arxiv.org/abs/2405.04434) | Standard modern transformer building blocks for positional generalization, FFN expressivity, and KV compression. | Default backbone primitives across all our models. |
| **Byte Latent Transformer (BLT)** (Pagnoni et al., 2024) | [2412.09871](https://arxiv.org/abs/2412.09871) | Tokenizer-free raw byte processing with dynamic entropy patching. | Eliminates BPE fragmentation of UPI IDs (`priya31@okicici`), amounts (`89,250.00`), and `XX5808`. |
| **Multi-Token Prediction (MTP)** (Gloeckle et al., 2024) | [2404.19737](https://arxiv.org/abs/2404.19737) | Auxiliary heads predicting $t+1\dots t+k$ simultaneously. | Accelerates structured JSON decoding (`{"kind":"SPEND","amount":"...`) and improves sample efficiency. |
| **GLiNER** (Zaratiana et al., 2023) & **Knowledge Distillation** (Hinton et al., 2015) | [2311.08526](https://arxiv.org/abs/2311.08526), [1503.02531](https://arxiv.org/abs/1503.02531) | Bidirectional span extraction & teacher-student logit/sequence distillation. | Motivates distilling the 0.3B teacher into <10M custom architectures. |
