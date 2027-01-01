# SMS Pocket Parser

Offline parser for Indian bank and card SMS. A 1-pass bidirectional transformer (`PocketExtractor`, 2.18M–5.22M
parameters) reads one SMS and returns a compact JSON transaction, or `{"kind":"DROP"}` for OTPs, offers and
reminders. Exported to dynamic INT8 ONNX (2.98 MB / 6.11 MB), it runs in **2.69 ms / 5.14 ms median** on a Pixel 8 CPU
(4 threads) with **33.9 / 41.5 MB** peak RSS.

On a hand-verified real-inbox test split from one inbox (n=162, 88 non-transactions), the 2M and 5M models score
**97.53% exact match** with **0/88 DROP false positives**. The earlier generative baseline (`MNN-Pocket-0.3B` LoRA,
170 MB int4) scored 91.4% at 647 ms and 490 MB. Against that baseline the paired exact McNemar test is p=0.0064
(11 model-only vs 1 baseline-only discordant rows; paired bootstrap 95% CI +2.47 to +10.49 points). The 0/88 DROP
false-positive count has a one-sided 95% upper bound of 3.35% (exact Clopper–Pearson interval 0–4.11%), so do not read
it as a zero error rate. The recommended `v2_ext5m_bpe1024_bankaug` bundle also reaches **99.82%** on banks held out of
training.

**Not absolute accuracy SOTA:** pretrained 13.49M `ELECTRA-Small` scores 97.67% on `public_bench` and 97.81% on
unseen templates (99.42% on unseen banks) versus 96.00% / 96.21% / 99.82% for our best scratch 5M bundle. The case for
these models is on-device deployment economics (6.11 MB INT8, 5.14 ms Pixel 8, 1024-token domain tokenizer), not
beating every pretrained encoder on accuracy.

## Models

The four bundles and the public dataset archive `sms_public_data_v6.tgz` are attached to GitHub release
[`v2.0.0-research`](https://github.com/rahulsushilsharma/sms-pocket-parser/releases/tag/v2.0.0-research) with
`SHA256SUMS.txt`. Each model bundle is three files: `<name>.int8.onnx`, `<name>.tokenizer.json`,
`<name>.config.json`. `model_card.md` is the Hugging Face model card.

| bundle | params | disk | real-inbox gold | public bench | unseen templates | unseen banks | Pixel 8 p50 (4T) | peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2_ext5m_bpe1024_bankaug` (recommended) | 5.22M | 6.11 MB | **97.53%** (0/88 FP) | 95.00% | 96.03% | **99.82%** | 5.14 ms | 41.5 MB |
| `full_ext5m_bpe1024` | 5.22M | 6.11 MB | **97.53%** (0/88 FP) | **96.00%** | 96.21% | — | 5.14 ms | 41.5 MB |
| `full_ext2m_bpe1024` | 2.18M | **2.98 MB** | **97.53%** (0/88 FP) | 95.67% | **98.05%** | — | **2.69 ms** | **33.9 MB** |
| `v2_ext2m_bpe1024_bankaug` | 2.18M | **2.98 MB** | 95.06% (2/88 FP) | **96.00%** | 97.99% | 67.60% | **2.69 ms** | **33.9 MB** |

- `full_*` bundles train on all banks (`splits_full`, 15,934 rows = `train_research` + `val_id` +
  `test_holdout_bank`). `v2_*` bundles train on `train_research` (13,513 rows) with `KOTAK` and `RBL` completely held
  out, plus synthetic bank augmentation (`--bank-aug-prob 0.35`). `test_holdout_bank` is therefore only an unseen-bank
  test for `v2_*` models, never for `full_*`.
- `public bench` = `bench/public_bench.jsonl` (n=300). `unseen templates` = `test_unseen_tpl` (n=1,688) and
  `unseen banks` = `test_holdout_bank` (n=1,710). `public_bench` shares 97% of template skeletons with the public
  training pool, so treat it as a sanity check; `test_unseen_tpl` is the template-disjoint test.
- Pixel 8 timings (ONNX Runtime Android 1.20.0 C API, CPU, 4 threads) were measured on the `full_*` INT8 graphs; `v2_*`
  are the same architecture and file size but were not separately re-benchmarked on hardware. 1-thread p50 is 6.40 ms
  (5M) and 3.19 ms (2M).
- Dynamic INT8 is near-lossless, not bit-exact. `v2_ext5m_bpe1024_bankaug`'s public-bench score is 95.00% INT8 vs
  95.33% FP32 (one row of 300 differs); the other three public-bench FP32/INT8 pairs match exactly. On unseen banks,
  `v2_ext5m` is 99.82% in both precisions and `v2_ext2m` moves from 67.89% to 68.07%.
- Unseen-template scores in the table are FP32. The INT8 files score 96.03% (`v2_ext5m`), 95.97% (`full_ext5m`) and
  97.81% (`full_ext2m`, `v2_ext2m`) on the same 1,688 rows.
- Held-out template and bank test sets were reused during model development (30 logged evaluations on
  `test_unseen_tpl`, 18 on `test_holdout_bank`, 24 on `public_bench` in `research/results/results.jsonl`); they are
  not single-shot blind. The real-inbox gold split was evaluated once locally and is reported as aggregates only.
  All paired tests and decoder ablations are in `research/results/significance_tests.json`.
- A 3-seed variance study for the `v2_ext5m` bank-augmentation recipe is scripted in
  `research/scripts/run_v2_bankaug_seeds.py`, but is not complete yet (CPU-only training is hours per seed); only the
  single-seed `v2_ext5m` result is reported here.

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
  span of the SMS is applied by the app parser and is assumed by the published scores; on the gold split it changes
  2/162 rows for `full_ext5m`, `full_ext2m` and `v2_ext2m`, and 0 rows for `v2_ext5m`.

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

`tools/infer_onnx.py` is a standalone Python reference decoder that mirrors `android/PocketExtractorOnnx.kt` 1:1
(label heads, span search and width clamps, byte slicing, bank/amount/last4 normalization, DROP, optional merchant
snap). It needs only `numpy` and `onnxruntime` for inference (`research/arch/tokenizer.py` for the tokenizer JSON has
no torch dependency).

```sh
# One SMS from stdin:
python3 tools/infer_onnx.py \
  --model-dir out/release_v2 --prefix v2_ext5m_bpe1024_bankaug --stdin

# Evaluate a JSONL split (aggregate metrics only):
python3 tools/infer_onnx.py \
  --model-dir out/release_v2 --prefix v2_ext5m_bpe1024_bankaug \
  --set bench/public_bench.jsonl
```

```python
import sys
sys.path.insert(0, "tools")
from infer_onnx import OnnxExtractor

ext = OnnxExtractor.open("out/release_v2", prefix="v2_ext5m_bpe1024_bankaug")
print(ext.answer("SBI Card XX5808: Rs.35937 spent at Flipkart on 26-08-2025."))
```

The decoder reproduces all four published INT8 `public_bench` scores exactly. `research/tests/test_onnx_decoder.py`
checks Kotlin/Python constants, synthetic span decoding, published scores, and ONNX-vs-PyTorch checkpoint agreement.
Paired significance tests and DROP-FP bounds are produced by `research/scripts/significance_tests.py` (needs
`numpy`, `onnxruntime`, `scipy`).

## Train, evaluate, export

`sms_public_data_v6.tgz` is attached to the `v2.0.0-research` release (SHA-256
`f7342921885122a379248470b60c9fad19ab51afda061f7e297fe693890b92e8`). It contains `train.jsonl`
(19,240 rows): 13,519 public or template-generated rows, and 5,721 rows that keep the wording of real messages from one
inbox with fabricated amounts, accounts, names, merchants and links.

The released models were trained on an earlier build with 61 more `DROP` rows (19,301). Those rows were masked real
messages or held unreplaced short links, so they were removed before release, along with two masked evaluation files. Splits
rebuilt from the archive are therefore slightly smaller (for example `train_research` 13,470 instead of 13,513 and
`test_unseen_tpl` 1,680 instead of 1,688). INT8 scores on the smaller `test_unseen_tpl` change by at most 0.02 points.

```sh
# Rebuild the leak-free splits from the public archive:
python3 research/scripts/make_splits.py \
  --in data/train.jsonl --out out/research_splits
python3 research/scripts/make_full_split.py --splits out/research_splits

# The released v2_ext5m_bpe1024_bankaug recipe (KOTAK/RBL held out):
python3 research/train.py --preset extractor_5m --tokenizer bpe --bpe-vocab 1024 \
  --train out/research_splits/train_research.jsonl --val out/research_splits/val_unseen_tpl.jsonl \
  --optim muon --epochs 16 --bs 64 --dropout 0.05 --label-smoothing 0.05 --bank-aug-prob 0.35 \
  --seed 0 --out out/runs/ext5m

python3 research/eval/benchmark.py --checkpoint out/runs/ext5m \
  --set out/research_splits/test_unseen_tpl.jsonl --name ext5m_unseen

python3 research/scripts/export_onnx.py --checkpoint out/runs/ext5m \
  --out out/runs/ext5m/model.onnx --quantize-int8 --bench-ort 50
```

The exact shipped `full_*` commands are archived in `research/scripts/run_full_allbanks.py` with training log
`research/results/full_bench_allbanks.log` and metadata `research/results/shipped_train_meta.json`; the v2 closures
(including `v2_ext5m` / `v2_ext2m` and ONNX verification) are in `research/scripts/run_colab_v2_closures.py` and
`research/results/v2_closures.log`. The `full_*` launch script was originally written for a Colab L4 at
`/content/sms-pocket-parser`; on a local machine adjust those paths (see the script header) and point `--train` at
`out/research_splits/train_full_allbanks.jsonl`. The previous generative 0.3B training path lives in
`tools/train_colab.py` and `tools/ft_eval.py`.

## Layout

| path | what |
|---|---|
| `research/arch/` | `PocketExtractor`, `PocketTransformer`, tokenizers, presets and the Muon+AdamW optimizer |
| `research/train.py` | training loop (length-bucketed batches, bank augmentation, exact-match checkpoint selection) |
| `research/eval/benchmark.py` | checkpoint evaluation and leaderboard logging |
| `research/scripts/export_onnx.py` | ONNX export, dynamic INT8 MatMul quantization and ORT CPU benchmark |
| `research/scripts/make_splits.py`, `make_full_split.py` | leak-free research splits and the all-banks 15,934-row union |
| `research/scripts/significance_tests.py` | paired McNemar/bootstrap tests, DROP-FP bounds, merchant-snap ablation |
| `research/scripts/run_v2_bankaug_seeds.py` | 3-seed runner for the bank-augmented 5M recipe (not yet complete) |
| `research/scripts/run_full_allbanks.py`, `run_colab_v2_closures.py` | exact shipped training/export commands |
| `research/scripts/eval_private_gold.py` | local private-gold evaluator (aggregate metrics only) |
| `research/scripts/bench_pixel8_ort.py`, `pixel_ort_bench.cpp` | Pixel 8 ARM64 ONNX Runtime benchmark harness |
| `research/scripts/generate_figures.py`, `research/paper/` | paper source and figures |
| `research/results/` | raw results, significance tests, shipped logs/metadata and reports |
| `research/SESSION_KNOWLEDGE_LOG.md` | full research and engineering log |
| `research/tests/test_arch.py`, `test_onnx_decoder.py` | architecture and decoder parity regression tests |
| `android/` | ONNX Runtime Android integration (`PocketExtractorOnnx.kt`, `CompactBpeTokenizer.kt`, `FallbackJson.kt`), `ONNX_INTEGRATION.md`, plus the legacy MNN files |
| `tools/` | data generation (`synth`, `finee`, `resynth`, `leak_check`, `build_sets`), `infer_onnx.py`, and the legacy MNN train/eval/bench scripts. `resynth.py` needs a private masked inbox and is included for the method only |
| `bench/public_bench.jsonl` | 300 labelled synthetic benchmark rows (100 DROP, 40 per other kind) |
| `model_card.md` | Hugging Face model card with the complete evaluation and limits |

## License

Apache-2.0.
