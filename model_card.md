---
license: apache-2.0
language:
- en
library_name: onnx
pipeline_tag: token-classification
tags:
- onnx
- onnxruntime
- int8
- on-device
- sms
- information-extraction
- finance
- india
- encoder
---

# SMS Pocket Parser (INT8 ONNX, 2M / 5M)

A 1-pass bidirectional transformer that reads one Indian bank or card SMS and returns a compact JSON transaction, or
`{"kind":"DROP"}` when the SMS is not a transaction (OTP, offer, due reminder, failed or declined payment). It runs
fully offline on a phone through ONNX Runtime.

It is trained from scratch on public and synthetic SMS (not fine-tuned from a language model), exported to ONNX and
quantized to dynamic INT8 `MatMul` weights. It replaces the earlier generative baseline: a LoRA fine-tune of
MNN-Pocket-0.3B (300M parameters, 170 MB int4, 647 ms median and 490 MB peak RSS on a Pixel 8, 91.4% exact on the
private real-inbox test).

**Positioning:** these models are not absolute accuracy SOTA. Pretrained 13.49M `ELECTRA-Small` scores 97.67% on
`public_bench` and 97.81% on unseen templates (99.42% on unseen banks), versus 96.00% / 96.21% / 99.82% for our best
scratch 5M bundle. The case for the 2M/5M extractors is on-device deployment economics: 2.98–6.11 MB INT8 files,
2.69–5.14 ms Pixel 8 latency, and a 1024-token domain tokenizer. On the real-inbox test split (n=162, 88 DROP, one
inbox), the 97.53% score beats the 300M baseline (91.4%) by 6.1 points (exact two-sided McNemar p=0.0064, paired
bootstrap 95% CI +2.47 to +10.49 points), and 0/88 DROP false positives has a one-sided 95% Clopper–Pearson upper
bound of 3.35% (not zero).

## Models

Four verified bundles and the public archive `sms_public_data_v6.tgz` are attached to GitHub release
[`v2.0.0-research`](https://github.com/rahulsushilsharma/sms-pocket-parser/releases/tag/v2.0.0-research) with
`SHA256SUMS.txt`. Each model bundle is three files: `<name>.int8.onnx`, `<name>.tokenizer.json`,
`<name>.config.json`.

| bundle | params | disk | real-inbox gold (n=162) | public bench (n=300) | unseen templates (n=1,688) | unseen banks (n=1,710) | Pixel 8 p50 (4T) | peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v2_ext5m_bpe1024_bankaug`** (recommended) | 5.22M | 6.11 MB | **97.53%** (0/88 FP) | 95.00% | 96.03% | **99.82%** | 5.14 ms | 41.5 MB |
| `full_ext5m_bpe1024` | 5.22M | 6.11 MB | **97.53%** (0/88 FP) | **96.00%** | 96.21% | — | 5.14 ms | 41.5 MB |
| `full_ext2m_bpe1024` | 2.18M | **2.98 MB** | **97.53%** (0/88 FP) | 95.67% | **98.05%** | — | **2.69 ms** | **33.9 MB** |
| `v2_ext2m_bpe1024_bankaug` | 2.18M | **2.98 MB** | 95.06% (2/88 FP) | **96.00%** | 97.99% | 67.60% | **2.69 ms** | **33.9 MB** |

- `full_*` bundles train on all banks (`splits_full`, 15,934 rows = `train_research` + `val_id` +
  `test_holdout_bank`). `v2_*` bundles train on `train_research` (13,513 rows) with `KOTAK` and `RBL` completely
  held out, plus synthetic bank augmentation (`--bank-aug-prob 0.35`). `test_holdout_bank` is only an unseen-bank
  test for `v2_*` models, never for `full_*`.
- `v2_ext5m_bpe1024_bankaug` is the strongest all-round choice: it keeps 97.53% on real SMS and 99.82% when the bank
  never appeared in training. `full_ext2m_bpe1024` is the smallest and fastest, with the best seen-bank unseen-template
  score. `v2_ext2m_bpe1024_bankaug` is weaker on real SMS and unseen banks.
- `public_bench` shares 97% of template skeletons with the original public training pool, so it is a sanity check, not
  an out-of-distribution test. `test_unseen_tpl` (368 unseen skeletons) and `test_holdout_bank` (only `KOTAK`/`RBL`)
  are the OOD tests; they were reused during model development (see the evaluation note below), not single-shot blind.
- Pixel 8 timings (ONNX Runtime Android 1.20.0 C API, CPU, 4 threads) were measured on the `full_*` INT8 graphs; the
  `v2_*` bundles have the same architecture and file size. 1-thread p50 is 6.40 ms (5M) and 3.19 ms (2M).
- Dynamic INT8 is near-lossless, not bit-exact: the `v2_ext5m_bpe1024_bankaug` public-bench score is the INT8
  result (95.33% in FP32; one row of 300 differs), and the other three public-bench scores match FP32 exactly. On
  unseen banks, `v2_ext5m` is 99.82% in both precisions while `v2_ext2m` moves from 67.89% to 68.07%.
- Pixel 8 timings were measured on the `full_*` INT8 graphs; `v2_*` has the same architecture and file size but was
  not separately re-benchmarked. Held-out template/bank test sets were reused during model development (30/18/24
  logged evaluations on `test_unseen_tpl` / `test_holdout_bank` / `public_bench`) and are not single-shot blind.
  Paired tests, bootstrap CIs and DROP-FP bounds are in `research/results/significance_tests.json`. A 3-seed variance
  run for the bank-augmented 5M recipe is scripted in `research/scripts/run_v2_bankaug_seeds.py` but is not yet
  complete; only the single-seed `v2_ext5m` result is reported.

## Files

| file | what |
|---|---|
| `<name>.int8.onnx` | ONNX graph with dynamic INT8 `MatMul` weights |
| `<name>.tokenizer.json` | `CompactBPETokenizer` merges (vocab 1024) |
| `<name>.config.json` | architecture config, `max_seq_len` and `bank_vocab` |
| `SHA256SUMS.txt` | SHA-256 of every asset in the release |

## Architecture and inference contract

- **Tokenizer:** byte-level BPE, vocab 1024 (special ids: `PAD=0`, `BOS=1`, `EOS=2`, `SEP=3`). Clip the SMS to 600
  characters, encode, cap the body at `max_seq_len - 2` tokens (1022), and build
  `input_ids = [1] + body_tokens + [3]`. Single sequence, shape `[1, T]`, `int64`.
- **Encoder:** dense PreNorm transformer with RMSNorm, RoPE, QK-norm, SwiGLU and grouped-query attention.
  5M = 8 layers, d_model 256, 8 heads, 2 KV heads, d_ff 592. 2M = 6 layers, d_model 192, 6 heads, 2 KV heads,
  d_ff 400. There is no autoregressive decoding: one forward pass and no generated JSON.
- **Outputs**, in order:
  1. `kind_logits` `[1, 6]` — `DROP`, `SPEND`, `INCOME`, `REFUND`, `CARD_PAYMENT`, `TRANSFER`
  2. `dir_logits` `[1, 3]` — `NONE`, `DEBIT`, `CREDIT`
  3. `bank_logits` `[1, 21]` — `NONE`, `AXIS`, `BOB`, `BOI`, `CANARA`, `CITI`, `FEDERAL`, `HDFC`, `HSBC`, `ICICI`,
     `IDBI`, `IDFC`, `INDUSIND`, `KOTAK`, `PNB`, `RBL`, `SBI`, `SC`, `UNION`, `YES`, `OTHER`
  4. `span_logits` `[1, T, 8]` — start/end logits for `amount`, `last4`, `merchant`, `bank` in that order
- **Decoding:**
  - If argmax `kind` is `DROP`, return `{"kind":"DROP"}`.
  - Otherwise take argmax for direction and bank. If bank is `NONE`, omit it. If bank is `OTHER`, slice the bank span
    and clean it (strip punctuation, drop `BANK`, map several multi-word bank names such as `state bank` to `SBI`).
  - Pick the highest-scoring start/end token span for each field (start and end are scored independently; max width
    24 tokens for amount, 10 for last4, 64 for merchant, 24 for bank). Spans index the full input sequence; body
    token `i` is input position `i + 1`. Convert each token's byte range back to the clipped SMS UTF-8 bytes.
  - `amount`: first number matching `\d[\d,]*(?:\.\d{1,2})?`, normalized to a 2-decimal string without commas.
    `last4`: last 4 digits of the span. `merchant`: sliced text, then snapped to the closest span of up to 7 SMS
    tokens (`FallbackJson.snap` / `tools/ft_eval.py:snap`; the published scores assume this snap).
  - `android/PocketExtractorOnnx.kt` is the reference decoder; `tools/infer_onnx.py` is a standalone Python 1:1
    port (no torch required) and `research/tests/test_onnx_decoder.py` checks Kotlin/Python constant parity,
    synthetic decoding, published INT8 scores, and ONNX-vs-PyTorch checkpoint agreement. `research/scripts/run_colab_v2_closures.py`
    (`verify_onnx_accuracy`) is the older inline Python equivalent.

## Output

Compact JSON on one line. Fields that are absent or invalid are left out.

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
| `bank` | short bank code, for example `SBI`, `HDFC`, `ICICI`, `AXIS`, `BOB`, `IDFC`, or a cleaned name for `OTHER` |
| `last4` | last 4 digits of the account or card |
| `merchant` | payee or payer as written in the SMS (name or UPI ID) |

Only these six fields are emitted. There is no `balance`, `ref`, `accountType` or `cardType` output. A non-DROP
answer can still omit a field when its span is empty or invalid (for example `last4` when the span has no 4 digits).
Parse defensively, treat malformed output as `DROP`, and keep rejected/low-confidence rows for user review.

## Usage

### Android

```kotlin
dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.7.3")
}
```

Put the three files for one bundle into a directory, then:

```kotlin
val modelDir = File(context.filesDir, "pocket_onnx")
val model = PocketExtractorOnnx.open(modelDir, prefix = "v2_ext5m_bpe1024_bankaug", threads = 4) ?: return
val parsed = FallbackJson.parse(model.answer(smsBody), smsBody)
```

The Kotlin files reference the app's own types (`Parsed`, `Kind`, ...); adapt the package and types to your project.
`android/ONNX_INTEGRATION.md` has the full guide.

### Python (ONNX Runtime)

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
# Decode as in android/PocketExtractorOnnx.kt or verify_onnx_accuracy in run_colab_v2_closures.py.
```

## Training data

Most training rows are public or template-generated. About 30% keep the wording of real messages from one inbox, with
fabricated amounts, accounts, names, merchants and links.

- Leak-checked archive `sms_public_data_v6.tgz` (attached to the release; SHA-256
  `f7342921885122a379248470b60c9fad19ab51afda061f7e297fe693890b92e8`), built from
  [Ranjit0034/finee-dataset](https://huggingface.co/datasets/Ranjit0034/finee-dataset) (synthetic Indian bank SMS,
  labelled by a rule-based parser) and template-generated synthetic SMS: card payments, ATM and self transfers,
  refunds, and hard negatives (offers, OTPs, due and statement reminders, declined and failed payments, mandates,
  collect requests), plus 5,721 re-filled real-inbox formats (`tools/resynth.py`). It has `train.jsonl` (19,240 rows);
  rebuild splits with `research/scripts/make_splits.py`.
- The released models were trained on an earlier build with 61 more `DROP` rows (19,301), which were masked real
  messages or held unreplaced short links. They were removed before release, so rebuilt splits are slightly smaller than the
  row counts on this card.
- `splits_full` for the `full_*` bundles: 15,934 rows, all banks (`make_full_split.py`).
- `train_research` for the `v2_*` bundles: 13,513 rows with `KOTAK` and `RBL` removed.
- **Bank augmentation:** with probability 0.35 per row, labelled bank mentions are replaced with fictional bank names
  or random 3–4 letter codes (zero overlap with real banks) and the bank label becomes `OTHER`, so the pointer head
  learns to read unseen bank names from context.
- Tokenizer trained on domain SMS with `CompactBPETokenizer` (vocab 1024).
- Training: 16 epochs, batch 64, hybrid Muon + AdamW, cosine warmup/decay, dropout 0.05, label smoothing 0.05 on the
  three classification heads only (never on masked span logits). Best checkpoint chosen by actual `val_exact` on
  `val_unseen_tpl`.
- Export: dynamic-shape ONNX (`input_ids` sequence dimension 4..1024), `quant_pre_process`, then dynamic INT8
  quantization of `MatMul` weights only.

## Evaluation

Exact match means all 6 fields are correct after the shared normalization in `tools/ft_eval.py`: `kind`, `amount`,
`direction`, `bank`, `last4`, `merchant` (case-folding, money to 2 decimals, last-4 digits, and merchant snapping).
"DROP FP" counts non-transactions (offers, OTPs, reminders) read as transactions.

| set | n | what it is |
|---|---:|---|
| `public_bench` | 300 | labelled synthetic rows (100 DROP, 40 per other kind), not in the training set; 97% of template skeletons occur in the public training pool |
| `test_unseen_tpl` | 1,688 | rows from 368 template skeletons never seen in training (612 DROP) |
| `test_holdout_bank` | 1,710 | rows from `KOTAK` and `RBL`, both removed from `train_research` |
| real-inbox `gold_test` | 162 | hand-verified real SMS from one person's inbox (88 DROP), scored locally on the device; released as aggregate metrics only, not as data |

Results for all four bundles are in the table at the top. On the real-inbox gold split (single inbox, n=162, 88
DROP), `full_ext5m_bpe1024`, `full_ext2m_bpe1024` and `v2_ext5m_bpe1024_bankaug` each score 97.53% (95% CI
95.06–99.38%, 0/88 DROP FP; one-sided 95% upper bound on DROP-FP rate 3.35%), versus 91.4% (0/88 DROP FP) for the
300M MNN-Pocket-0.3B baseline on the same split. The paired exact McNemar test is p=0.0064 (11 vs 1 discordant;
bootstrap 95% CI +2.47 to +10.49 points); `v2_ext2m_bpe1024_bankaug` is 95.06% (2/88 FP, upper bound 6.98%,
p=0.146). On the full 300-row public benchmark, `full_ext5m` / `full_ext2m` score 96.00% / 95.67% (INT8) against
91.7% for the baseline; `v2_ext5m` is 95.00% INT8 (95.33% FP32) with paired p=0.110. `ELECTRA-Small` (13.49M
pretrained) leads at 97.67% on public_bench and 97.81% on unseen templates, and 99.42% on unseen banks. See
`research/results/significance_tests.json` for all paired tests and DROP bounds, and
`research/results/EXPERIMENT_REPORT.md` for the full suite.

Latency and memory on a Google Pixel 8 (Tensor G3, Android, arm64-v8a, ONNX Runtime Android 1.20.0, 4 threads):

| model | threads | mean | p50 | p90 | p99 | peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| `full_ext5m_bpe1024.int8.onnx` | 4 | 5.30 ms | 5.14 ms | 6.55 ms | 8.93 ms | 41.5 MB |
| `full_ext5m_bpe1024.int8.onnx` | 1 | 6.51 ms | 6.40 ms | 7.92 ms | 10.19 ms | 41.1 MB |
| `full_ext2m_bpe1024.int8.onnx` | 4 | 2.71 ms | 2.69 ms | 3.25 ms | 4.07 ms | 33.9 MB |
| `full_ext2m_bpe1024.int8.onnx` | 1 | 3.26 ms | 3.19 ms | 4.02 ms | 5.71 ms | 33.6 MB |

The baseline MNN-Pocket-0.3B took 635 ms mean / 647 ms p50, 490 MB peak RSS and 170 MB disk on the same device.
That is up to 241x faster, 14.4x less RAM and 57x smaller.

## Limits

- The real-inbox gold split is small (n=162, 88 DROP) and from one inbox; the 0/88 DROP FP count has a one-sided
  95% upper bound of 3.35%. It is not a population estimate. Held-out template/bank test sets were reused during
  development and results are not single-shot blind.
- Dynamic INT8 is near-lossless, not bit-exact (one public-bench row differs for `v2_ext5m`); Pixel 8 timing was not
  separately measured on the `v2_*` graph. The 3-seed bank-augmentation variance run is scripted but not complete.
- Indian bank, card and UPI SMS in English only. Regional-language and Hinglish SMS are not supported.
- SMS bodies are clipped to 600 characters; the model reads at most 1022 tokens.
- The merchant span is sometimes cut to the first word of a long merchant name; snapping to the SMS text fixes most
  cases.
- A non-DROP SMS may be missing one or more fields (no span); `DROP` means "not a transaction", not "parse failed".
- Unseen bank formats are only reliable on `v2_ext5m_bpe1024_bankaug` (99.82% on held-out `KOTAK`/`RBL`). The
  `full_*` bundles and `v2_ext2m_bpe1024_bankaug` were not shown to generalise to unseen banks.
- The bank `OTHER` cleaner returns a cleaned uppercase token from the bank span, not a canonical bank code.
- Use it as a fallback behind rules, with user review. Do not use it to make financial decisions without a human
  check.

## License

Apache-2.0, the same as the finee dataset. The model is trained from scratch and does not include MNN-Pocket-0.3B
weights.
