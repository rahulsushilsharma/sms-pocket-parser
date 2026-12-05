# Android ONNX Integration (`PocketExtractor` 2M / 5M INT8)

Drop-in replacement for `MnnLlm.kt` using official ONNX Runtime Android (`1.20.0`) with zero custom C++ JNI compilation.

## 1. Gradle Dependency

```kotlin
dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.7.3")
}
```

## 2. Model Files

Download one of the verified INT8 ONNX bundles from the `v2.0.0-research` release (`SHA256SUMS.txt` included) and place all three files into `context.filesDir.resolve("pocket_onnx")`:

- **Recommended 5M (99.82% zero-shot unseen banks, 97.53% real-inbox `gold_test`, 6.11 MB):**
  - `v2_ext5m_bpe1024_bankaug.int8.onnx`
  - `v2_ext5m_bpe1024_bankaug.tokenizer.json`
  - `v2_ext5m_bpe1024_bankaug.config.json`
- **Ultra-small 2M (97.53% real-inbox `gold_test`, 2.98 MB, 2.69 ms Pixel 8):**
  - `full_ext2m_bpe1024.int8.onnx`
  - `full_ext2m_bpe1024.tokenizer.json`
  - `full_ext2m_bpe1024.config.json`

## 3. Kotlin Usage

`PocketExtractorOnnx` implements `FallbackModel` (`android/MnnLlm.kt`) and emits compact JSON directly compatible with `FallbackJson.parse(answer, body)`:

```kotlin
val modelDir = File(context.filesDir, "pocket_onnx")
val model: FallbackModel = PocketExtractorOnnx.open(
    modelDir = modelDir,
    prefix = "v2_ext5m_bpe1024_bankaug",
    threads = 4,
) ?: return

val jsonAnswer = model.answer(smsBody)
val parsed = FallbackJson.parse(jsonAnswer, smsBody)
```

## 4. Verified Pixel 8 ARM64 Performance vs. `MNN-Pocket-0.3B`

| Model | Params | Disk | Real `gold_test` (`n=162`) | Pixel 8 p50 (4T / 1T) | Peak RSS |
|---|---:|---:|---:|---:|---:|
| `MNN-Pocket-0.3B` (int4) | 300.0M | 170.0 MB | 91.40% (`0/88` FP) | 647.0 ms / — | 490.0 MB |
| `full_ext5m_bpe1024` (INT8 ONNX) | 5.22M | 6.11 MB | **97.53%** (`0/88` FP) | **5.14 ms** / 6.40 ms | **41.5 MB** |
| `full_ext2m_bpe1024` (INT8 ONNX) | 2.18M | 2.98 MB | **97.53%** (`0/88` FP) | **2.69 ms** / 3.19 ms | **33.9 MB** |
| `v2_ext5m_bpe1024_bankaug` (INT8 ONNX) | 5.22M | 6.11 MB | **97.53%** (`0/88` FP) | *(same graph)* | *(same)* |
