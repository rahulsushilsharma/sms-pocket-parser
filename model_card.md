---
license: apache-2.0
base_model: taobao-mnn/MNN-Pocket-0.3B
language:
- en
library_name: mnn
pipeline_tag: text-generation
tags:
- mnn
- on-device
- sms
- information-extraction
- finance
- india
- int4
---

# SMS Pocket Parser (MNN, int4)

A 0.3B model that reads one Indian bank or card SMS and returns a JSON transaction, or `{"kind":"DROP"}` when the SMS
is not a transaction (OTP, offer, due reminder, failed or declined payment). It runs fully offline on a phone through
[MNN](https://github.com/alibaba/MNN).

It is a LoRA fine-tune of [taobao-mnn/MNN-Pocket-0.3B](https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B), merged and
exported to MNN with int4 weights (block 64). Download size is about 170 MB.

It was built as the fallback parser of an offline expense tracker: a regex parser handles known formats, and this
model handles SMS the regex drops or scores low.

## Files

| file | what |
|---|---|
| `config.json` | MNN runtime config (point `Llm::createLLM` here) |
| `llm.mnn`, `llm.mnn.weight` | graph and int4 weights |
| `llm_config.json` | model and chat template config |
| `tokenizer.mtok` | tokenizer |

## Prompt

One user turn in the model's chat template, with no system prompt:

```
Extract this bank SMS as JSON with kind, amount, direction, bank, last4, merchant.
SMS: <sms body, first 600 characters>
```

Use greedy decoding and `max_new_tokens` 96. The shipped `config.json` uses a sampling decoder; override it:

```json
{"sampler_type": "greedy", "max_new_tokens": 96}
```

The prompt must match exactly. Other wording or a longer body lowers accuracy.

## Output

Compact JSON on one line. Fields that are null are left out.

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
| `bank` | short bank code, for example `SBI`, `HDFC`, `ICICI`, `AXIS`, `BOB`, `IDFC` |
| `last4` | last 4 digits of the account or card |
| `accountType` | `BANK`, `CARD` |
| `cardType` | `CREDIT`, `DEBIT` |
| `merchant` | payee or payer as written in the SMS (name or UPI ID) |
| `balance` | available balance, when stated |
| `ref` | UPI or transaction reference |

`accountType`, `cardType`, `balance` and `ref` are emitted but not reliable (public benchmark: accountType 37%,
cardType 85%, ref 56%). Do not depend on them. The model can emit invalid JSON or a merchant that differs from the SMS by a word. Parse defensively, and treat a
parse failure as `DROP`. Snapping the merchant to the nearest span of the SMS text fixes most merchant misses.

## Usage (MNN Python)

```python
import MNN.llm as llm

m = llm.create("sms-pocket-public-mnn/config.json")
m.load()
m.set_config('{"sampler_type":"greedy","max_new_tokens":96}')
sms = "SBI Card XX5808: Rs.35937 spent at Flipkart on 26-08-2025. Available limit Rs.442,352"
prompt = "Extract this bank SMS as JSON with kind, amount, direction, bank, last4, merchant.\nSMS: " + sms[:600]
print(m.response(prompt))  # {"kind":"SPEND","amount":"35937.00",...,"merchant":"Flipkart"}
```

On Android, load it through the MNN C++ `Llm` API (JNI) with the same prompt and overrides.

## Training data

All training data is public or synthetic. No real user SMS is in the training set.

- [Ranjit0034/finee-dataset](https://huggingface.co/datasets/Ranjit0034/finee-dataset) (Apache-2.0, synthetic Indian
  bank SMS), labelled by a rule-based parser.
- Template-generated synthetic SMS: card payments, ATM and self transfers, refunds, and hard negatives (offers, OTPs,
  due and statement reminders, declined and failed payments, mandates, collect requests).
- Synthetic SMS in common bank formats, filled with fabricated amounts, accounts, names and merchants.

A leak check confirmed that no training row carries digits, UPI IDs, names or merchants from real messages.

Training: LoRA r16, alpha 32, dropout 0.05, 3 epochs, lr 2e-4 (one-cycle), bf16, about 12k rows.

## Evaluation

Exact match means all 6 prompted fields are correct: `kind`, `amount`, `direction`, `bank`, `last4`, `merchant`. "Drop false positives" counts non-transactions read as transactions: an
offer or OTP that would create a fake expense.

| set | n | exact | kind | drop false positives |
|---|---|---|---|---|
| Public benchmark, Pixel 8, int4 | 300 | 91.7% | 96% | 0 / 100 |
| Private real SMS, blind test split, Pixel 8, int4 | 162 | 91.4% | 98% | 0 / 88 |

The public benchmark is 300 synthetic rows that are not in the training set (100 DROP, 40 of each other kind). The
private set is real SMS from one person's inbox, scored only on their device. It is not released.

Latency on a Google Pixel 8 (Tensor G3), CPU, 4 threads, public benchmark:

| mean | p50 | p90 | p99 | load | peak RSS |
|---|---|---|---|---|---|
| 635 ms | 647 ms | 940 ms | 1116 ms | 0.5 s | 490 MB |

## Limits

- Indian bank, card and UPI SMS in English only. Regional language and Hinglish SMS are not supported.
- Long merchant names are sometimes cut to the first word.
- "Transaction reversed" SMS are sometimes read as `DROP`.
- "Self transfer" SMS are sometimes read as `SPEND` instead of `TRANSFER`.
- Formats from banks not seen in training may fail. Use it as a fallback behind rules, with user review.
- Do not use it to make financial decisions without a human check.

## License

Apache-2.0, the same as the base model and the finee dataset.
