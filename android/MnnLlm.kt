package com.spendtrail.app.ingest

import android.util.Log
import java.io.File

/** On-device fallback model: the raw JSON answer for one SMS. See engine `FallbackJson` for the format. */
interface FallbackModel : AutoCloseable {
    /** Changes when the model files change, so cached answers from an older model are recomputed. */
    val version: String
    fun answer(body: String): String
}

/**
 * MNN LLM runtime via the prebuilt JNI bridge (app/src/main/cpp/sms_llm_jni.cpp, arm64-v8a only).
 * shortcut: model is sideloaded with adb run-as into filesDir/model; add the in-app download + SHA-256
 * check once the model has a public host.
 */
class MnnLlm private constructor(private var handle: Long, override val version: String) : FallbackModel {
    @Synchronized
    override fun answer(body: String): String {
        check(handle != 0L) { "closed" }
        // Must match training (tools/train_colab.py: INSTR + body[:600]) or accuracy drops.
        return String(nativeResponse(handle, "$INSTR\nSMS: ${body.take(600)}"), Charsets.UTF_8)
    }

    @Synchronized
    override fun close() {
        if (handle != 0L) nativeRelease(handle)
        handle = 0
    }

    companion object {
        private const val TAG = "SpendTrailMnn"
        const val INSTR = "Extract this bank SMS as JSON with kind, amount, direction, bank, last4, merchant."
        private const val CONFIG = """{"sampler_type":"greedy","max_new_tokens":96}"""

        private val nativeOk: Boolean by lazy {
            runCatching { System.loadLibrary("smsllm") }.onFailure { Log.w(TAG, "native lib unavailable", it) }.isSuccess
        }

        /** Null when the model is not installed, the device is not arm64, or loading fails. */
        fun open(modelDir: File?): MnnLlm? {
            val config = modelDir?.resolve("config.json")?.takeIf { it.isFile }
            val weight = modelDir?.resolve("llm.mnn.weight")?.takeIf { it.isFile }
            if (config == null || weight == null) { Log.i(TAG, "no model at $modelDir"); return null }
            if (!nativeOk) return null
            val h = nativeLoad(config.absolutePath, CONFIG)
            if (h == 0L) { Log.w(TAG, "model load failed: $modelDir"); return null }
            return MnnLlm(h, "${weight.length()}-${weight.lastModified()}")
        }

        @JvmStatic private external fun nativeLoad(configPath: String, overrides: String): Long
        @JvmStatic private external fun nativeResponse(handle: Long, prompt: String): ByteArray
        @JvmStatic private external fun nativeRelease(handle: Long)
    }
}
