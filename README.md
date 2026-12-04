# SMS Pocket Parser

Offline parser for Indian bank and card SMS. A 0.3B model (LoRA fine-tune of
[taobao-mnn/MNN-Pocket-0.3B](https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B), int4 MNN) reads one SMS and returns
a JSON transaction, or `{"kind":"DROP"}` for OTPs, offers and reminders. It runs on a phone CPU in about 0.65 s.

Model weights and the model card: Hugging Face (link added at release). `model_card.md` is the same card.

## Layout

| path | what |
|---|---|
| `tools/synth.py` | template-generated synthetic SMS with ground-truth labels |
| `tools/finee.py` | ingests [finee-dataset](https://huggingface.co/datasets/Ranjit0034/finee-dataset), labelled by a rule-based parser |
| `tools/resynth.py` | re-fills masked private SMS formats with fake values (needs a private masked inbox; shipped for method) |
| `tools/leak_check.py` | checks a train set carries no digits, UPI IDs, names or merchants from real messages |
| `tools/build_sets.py` | merges sources into `train.jsonl` with per-template caps (`--no-real --extra ...`) |
| `tools/train_colab.py` | LoRA training, eval and MNN export; Colab cells (`# %%`), L4 GPU, about 4 min |
| `tools/ft_eval.py` | scores an MNN model on a labelled set (`--set FILE`) |
| `tools/bench.py` | builds and scores the on-device benchmark |
| `tools/mask.py`, `tools/templates.py` | helpers imported by the scripts above |
| `bench/public_bench.jsonl` | 300 synthetic benchmark rows (100 DROP, 40 per other kind) and their Pixel 8 result |
| `android/` | Kotlin wrapper (`MnnLlm.kt`), JNI glue (`sms_llm_jni.cpp`, `CMakeLists.txt`) and answer parser (`FallbackJson.kt`) |

## Rebuild the training set and train

```sh
python3 tools/synth.py                          # -> out/synth.jsonl
python3 -I tools/finee.py --labels DIR/labels.jsonl --out out/finee.jsonl   # labels: rule-based parser output
python3 tools/build_sets.py --no-real --extra out/finee.jsonl out/synth.jsonl --out out/ft
tar czf data.tgz -C out/ft train.jsonl          # upload to Colab, run tools/train_colab.py
pip install MNN
python3 tools/ft_eval.py --model DIR --set bench/public_bench.jsonl
```

The released model also trained on about 6k extra rows: real SMS formats from one inbox, re-filled with fabricated
amounts, accounts, names and merchants. Its inputs stay private (`tools/resynth.py` is included for the method), so a
rebuild from this repo gives a close but not identical model. `finee.py` needs labels from a rule-based parser; the one
used is not in this repo.

## Android

`android/` is the integration used in an Android app: `MnnLlm.kt` loads the model through JNI and sends the exact
training prompt; `FallbackJson.kt` parses the answer and snaps the merchant to the SMS text. Build the JNI library
against MNN with `-DMNN_BUILD_LLM=ON` for arm64-v8a. The Kotlin files reference the app's own types (`Parsed`); adapt
the package and types to your project.

## License

Apache-2.0.
