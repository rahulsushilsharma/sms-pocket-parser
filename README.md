# SMS Pocket Parser

Offline parser for Indian bank and card SMS. A 1-pass bidirectional transformer (`PocketExtractor`, 2.18M–5.22M
parameters) reads one SMS and returns a compact JSON transaction, or `{"kind":"DROP"}` for OTPs, offers and
reminders. Exported to dynamic INT8 ONNX (2.98 MB / 6.11 MB), it runs in **2.69 ms / 5.14 ms median** on a Pixel 8 CPU
(4 threads) with **33.9 / 41.5 MB** peak RSS.

On a blind real-inbox test split (n=162, 88 non-transactions), the 2M and 5M models score **97.53% exact match** with
**0/88 DROP false positives**. The earlier generative baseline (`MNN-Pocket-0.3B` LoRA, 170 MB int4) scored 91.4% at
647 ms and 490 MB. The recommended `v2_ext5m_bpe1024_bankaug` bundle also reaches **99.82%** on banks held out of
training.

## Models

The four bundles are attached to GitHub release
[`v2.0.0-research`](https://github.com/rahulsushilsharma/sms-pocket-parser/releases/tag/v2.0.0-research) with
`SHA256SUMS.txt`. Each bundle is three files: `<name>.int8.onnx`, `<name>.tokenizer.json`, `<name>.config.json`.
`model_card.md` is the Hugging Face model card.

| bundle | params | disk | real-inbox gold | public bench | unseen templates | unseen banks | Pixel 8 p50 (4T) | peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2_ext5m_bpe1024_bankaug` (recommended) | 5.22M | 6.11 MB | **97.53%** (0/88 FP) | 95.00% | 96.03% | **99.82%** | 5.14 ms | 41.5 MB |
| `full_ext5m_bpe1024` | 5.22M | 6.11 MB | **97.53%** (0/88 FP) | **96.00%** | 96.21% | — | 5.14 ms | 41.5 MB |
| `full_ext2m_bpe1024` | 2.18M | **2.98 MB** | **97.53%** (0/88 FP) | 95.67% | **98.05%** | — | **2.69 ms** | **33.9 MB** |
| `v2_ext2m_bpe1024_bankaug` | 2.18M | **2.98 MB** | 95.06% (2/88 FP) | **96.00%** | 97.99% | 67.60% | **2.69 ms** | **33.9 MB** |

- `full_*` bundles train on all banks (`splits_full`, 15,934 rows). `v2_*` bundles train on `train_research` (13,513
  rows) with `KOTAK` and `RBL` completely held out, plus synthetic bank augmentation (`--bank-aug-prob 0.35`).
- `public bench` = `bench/public_bench.jsonl` (n=300). `unseen templates` = `test_unseen_tpl` (n=1,688) and
  `unseen banks` = `test_holdout_bank` (n=1,710). `public_bench` shares 97% of template skeletons with the public
  training pool, so treat it as a sanity check; `test_unseen_tpl` is the out-of-distribution test.
- Pixel 8 timings (ONNX Runtime Android 1.20.0 C API, CPU, 4 threads) were measured on the `full_*` INT8 graphs; `v2_*`
  are the same architecture and file size. 1-thread p50 is 6.40 ms (5M) and 3.19 ms (2M).
- `v2_ext5m_bpe1024_bankaug`'s public-bench number is its INT8 score (95.33% in FP32; one row of 300 differs). All
  other bundles match FP32 exactly.

## How it works

- **Tokenizer:** `CompactBPETokenizer` (byte-level BPE, vocab 1024, exact UTF-8 byte offsets). One SMS is clipped to
  600 characters and encoded as `[BOS=1] + tokens + [SEP=3]`, max 1022 body tokens.
- **Encoder:** dense PreNorm transformer with RMSNorm, RoPE, QK-norm, SwiGLU and grouped-query attention.
  5M = 8 layers, d_model 256, 8 heads, 2 KV heads, d_ff 592. 2M = 6 layers, d_model 192, 6 heads, 2 KV heads,
  d_ff 400. No autoregressive decoding: one forward pass, so no JSON syntax errors or truncation.
- **Heads:** pooled sequence logits for `kind` (6 classes), `direction` (3) and `bank` (21 labels: `NONE`, 19 short
  codes, `OTHER`); per-token pointer logits for four start/end spans in the order `amount`, `last4`, `merchant`,
  `bank`.
- **Decoding:** argmax for the labels; best start/end span for each field (max widths 24 / 10 / 64 / 24 tokens).
  Spans index the input sequence (body token `i` sits at position `i+1`) and slice bytes from the original body.
  `amount` is normalized to 2 decimals, `last4` to 4 digits. A `NONE` bank is omitted; an `OTHER` bank slices the
  bank span and cleans it. A `DROP` kind returns `{"kind":"DROP"}` immediately. Merchant snapping to the closest
  span of the SMS is applied by the app parser and is assumed by the published scores.

## Output

Compact JSON on one line; null fields are left out.

```json
{"kind":"SPEND","amount":"35937.00","direction":"DEBIT","bank":"SBI","last4":"5808","merchant":"Flipkart"}
```

```json
{"kind":"DROP"}
```

| field | values |
|---|---|
| `kind` | `SPEND`, `INCOME`, `REFUND`, `CARD_PAYMENT`, `TRANSFER`, `DROP` |
| `amount` | decimal string, 2 places, no commas |
| `direction` | `DEBIT`, `CREDIT` |
| `bank` | short code (`SBI`, `HDFC`, `ICICI`, `AXIS`, `BOB`, `IDFC`, `KOTAK`, `RBL`, ...) or a cleaned name for `OTHER` |
| `last4` | last 4 digits of the account or card |
| `merchant` | payee or payer as written in the SMS (name or UPI ID) |

Only these six fields are emitted. There is no `balance`, `ref`, `accountType` or `cardType` output. A field can be
missing when its span is empty or invalid, and `bank` is omitted when the label is `NONE`. Parse defensively and
treat a malformed answer as `DROP`.

## Android

`android/` holds the ONNX Runtime Android integration used in an Android app (no custom JNI):

- `PocketExtractorOnnx.kt`: implements `FallbackModel`. Loads the ONNX graph, tokenizer and config, runs one
  forward pass, decodes the outputs and returns the compact JSON above.
- `CompactBpeTokenizer.kt`: Kotlin port of the BPE tokenizer with byte offsets.
- `FallbackJson.kt`: parses the answer, snaps the merchant to the SMS text and maps it to the app's types.
- `ONNX_INTEGRATION.md`: Gradle dependency (`com.microsoft.onnxruntime:onnxruntime-android:1.20.0`), model file
  placement and a usage example.

```kotlin
val model = PocketExtractorOnnx.open(modelDir, prefix = "v2_ext5m_bpe1024_bankaug", threads = 4) ?: return
val parsed = FallbackJson.parse(model.answer(smsBody), smsBody)
```

The Kotlin files reference the app's own types (`Parsed`, `Kind`, ...); adapt the package and types to your project.
`MnnLlm.kt`, `sms_llm_jni.cpp` and `CMakeLists.txt` are the previous 0.3B MNN generative integration, kept as the
baseline.

## Python (ONNX Runtime)

```python
import numpy as np
import onnxruntime as ort
from research.arch.tokenizer import load_tokenizer

name = "v2_ext5m_bpe1024_bankaug"
tok = load_tokenizer(f"{name}.tokenizer.json")
sms = "SBI Card XX5808: Rs.35937 spent at Flipkart on 26-08-2025."
ids = [tok.bos_id] + tok.encode(sms[:600])[:1022] + [tok.sep_id]

sess = ort.InferenceSession(f"{name}.int8.onnx", providers=["CPUExecutionProvider"])
kind_logits, dir_logits, bank_logits, span_logits = sess.run(
    None, {"input_ids": np.asarray([ids], dtype=np.int64)}
)
# Decode as in android/PocketExtractorOnnx.kt (answer / bestSpan / sliceSpan),
# or research/scripts/run_colab_v2_closures.py:verify_onnx_accuracy.
```

## Train, evaluate, export

```sh
# Data tools build train.jsonl from public + synthetic sources; then make leak-free splits:
python3 research/scripts/make_splits.py --synth-only --synth-n 6000 --out out/research_splits

python3 research/train.py --preset extractor_5m --tokenizer bpe --bpe-vocab 1024 \
  --train out/research_splits/train_research.jsonl --val out/research_splits/val_unseen_tpl.jsonl \
  --optim muon --epochs 16 --bs 64 --dropout 0.05 --label-smoothing 0.05 --bank-aug-prob 0.35 \
  --seed 0 --out out/runs/ext5m

python3 research/eval/benchmark.py --checkpoint out/runs/ext5m \
  --set out/research_splits/test_unseen_tpl.jsonl --name ext5m_unseen

python3 research/scripts/export_onnx.py --checkpoint out/runs/ext5m \
  --out out/runs/ext5m/model.onnx --quantize-int8 --bench-ort 50
```

`research/scripts/run_colab_v2_closures.py` has the exact commands used for the released v2 bundles and the Colab L4
runners. The previous generative 0.3B training path lives in `tools/train_colab.py` and `tools/ft_eval.py`.

## Layout

| path | what |
|---|---|
| `research/arch/` | `PocketExtractor`, `PocketTransformer`, tokenizers, presets and the Muon+AdamW optimizer |
| `research/train.py` | training loop (length-bucketed batches, bank augmentation, exact-match checkpoint selection) |
| `research/eval/benchmark.py` | checkpoint evaluation and leaderboard logging |
| `research/scripts/export_onnx.py` | ONNX export, dynamic INT8 MatMul quantization and ORT CPU benchmark |
| `research/scripts/make_splits.py` | leak-free research splits (`train_research`, `val_id`, `val_unseen_tpl`, `test_unseen_tpl`, `test_holdout_bank`) |
| `research/scripts/eval_private_gold.py` | local private-gold evaluator (aggregate metrics only) |
| `research/scripts/bench_pixel8_ort.py`, `pixel_ort_bench.cpp` | Pixel 8 ARM64 ONNX Runtime benchmark harness |
| `research/scripts/generate_figures.py`, `research/paper/` | paper source and figures |
| `research/results/` | raw results, reports and deployment summaries |
| `research/SESSION_KNOWLEDGE_LOG.md` | full research and engineering log |
| `research/tests/test_arch.py` | regression tests |
| `android/` | ONNX Runtime Android integration (`PocketExtractorOnnx.kt`, `CompactBpeTokenizer.kt`, `FallbackJson.kt`), `ONNX_INTEGRATION.md`, plus the legacy MNN files |
| `tools/` | data generation (`synth`, `finee`, `resynth`, `leak_check`, `build_sets`) and the legacy MNN train/eval/bench scripts |
| `bench/public_bench.jsonl` | 300 labelled synthetic benchmark rows (100 DROP, 40 per other kind) |
| `model_card.md` | Hugging Face model card with the complete evaluation and limits |

## License

Apache-2.0.
