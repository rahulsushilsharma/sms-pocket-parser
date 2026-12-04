package com.spendtrail.app.ingest

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.util.Log
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import java.io.File
import java.nio.LongBuffer
import java.util.Locale

/**
 * 1-pass INT8 ONNX runtime for `PocketExtractor` (2M / 5M BPE-1024), implementing [FallbackModel].
 *
 * Uses official `com.microsoft.onnxruntime:onnxruntime-android:1.20.0` (no custom C++ JNI required)
 * and emits compact JSON compatible with [com.spendtrail.engine.parse.FallbackJson.parse].
 */
class PocketExtractorOnnx private constructor(
    private val env: OrtEnvironment,
    private val session: OrtSession,
    private val tokenizer: CompactBpeTokenizer,
    private val maxSeqLen: Int,
    private val bankVocab: List<String>,
    override val version: String,
) : FallbackModel {

    @Synchronized
    override fun answer(body: String): String {
        val clipped = body.take(CompactBpeTokenizer.MAX_BODY_CHARS)
        val bodyBytes = clipped.toByteArray(Charsets.UTF_8)
        val (inputIds, enc) = tokenizer.buildInputIds(clipped, maxSeqLen)
        val seqLen = inputIds.size

        val shape = longArrayOf(1L, seqLen.toLong())
        return OnnxTensor.createTensor(env, LongBuffer.wrap(inputIds), shape).use { tensor ->
            session.run(mapOf("input_ids" to tensor)).use { results ->
                val kindLogits = (results[0].value as Array<FloatArray>)[0]
                val dirLogits = (results[1].value as Array<FloatArray>)[0]
                val bankLogits = (results[2].value as Array<FloatArray>)[0]
                val spanLogits = (results[3].value as Array<Array<FloatArray>>)[0]

                val kind = KINDS[argmax(kindLogits)]
                if (kind == "DROP") return """{"kind":"DROP"}"""

                val direction = DIRECTIONS[argmax(dirLogits)]
                val bankLabel = bankVocab[argmax(bankLogits)]

                val amtSpan = bestSpan(spanLogits, seqLen, 0, 1, 24)
                val l4Span = bestSpan(spanLogits, seqLen, 2, 3, 10)
                val merSpan = bestSpan(spanLogits, seqLen, 4, 5, 64)
                val bnkSpan = bestSpan(spanLogits, seqLen, 6, 7, 24)

                val amtRaw = sliceSpan(bodyBytes, enc, amtSpan)
                val amount = amtRaw?.let { raw ->
                    AMOUNT_RE.find(raw)?.value?.replace(",", "")?.toDoubleOrNull()
                        ?.let { String.format(Locale.US, "%.2f", it) }
                }

                val l4Raw = sliceSpan(bodyBytes, enc, l4Span)
                val last4 = l4Raw?.filter(Char::isDigit)?.takeLast(4)?.takeIf { it.length == 4 }

                val merchant = sliceSpan(bodyBytes, enc, merSpan)?.takeIf { it.isNotEmpty() }

                val bank = when (bankLabel) {
                    "NONE" -> null
                    "OTHER" -> cleanExtractedBank(sliceSpan(bodyBytes, enc, bnkSpan))
                    else -> bankLabel
                }

                buildJsonObject {
                    put("kind", kind)
                    if (amount != null) put("amount", amount)
                    if (direction != "NONE") put("direction", direction)
                    if (bank != null) put("bank", bank)
                    if (last4 != null) put("last4", last4)
                    if (merchant != null) put("merchant", merchant)
                }.toString()
            }
        }
    }

    @Synchronized
    override fun close() {
        runCatching { session.close() }
    }

    companion object {
        private const val TAG = "PocketExtractorOnnx"
        private val KINDS = listOf("DROP", "SPEND", "INCOME", "REFUND", "CARD_PAYMENT", "TRANSFER")
        private val DIRECTIONS = listOf("NONE", "DEBIT", "CREDIT")
        private val DEFAULT_BANKS = listOf(
            "NONE", "AXIS", "BOB", "BOI", "CANARA", "CITI", "FEDERAL", "HDFC", "HSBC",
            "ICICI", "IDBI", "IDFC", "INDUSIND", "KOTAK", "PNB", "RBL", "SBI", "SC",
            "UNION", "YES", "OTHER",
        )
        private val AMOUNT_RE = Regex("""\d[\d,]*(?:\.\d{1,2})?""")
        private val NON_ALNUM_SPACE_RE = Regex("""[^A-Z0-9 ]""")
        private val BANK_WORD_RE = Regex("""BANK\b""")
        private val BANK_STOPWORDS = setOf("THE", "OF", "A", "C", "AC", "FROM", "BY", "VIA", "YOUR", "DEAR")
        private val CANON_PHRASE_MAP = listOf(
            "state bank" to "SBI",
            "punjab national" to "PNB",
            "bank of baroda" to "BOB",
            "bank of india" to "BOI",
            "standard chartered" to "SC",
            "citibank" to "CITI",
        )

        fun open(
            modelDir: File?,
            prefix: String = "v2_ext5m_bpe1024_bankaug",
            threads: Int = 4,
        ): PocketExtractorOnnx? {
            if (modelDir == null || !modelDir.isDirectory) return null

            val onnxFile = modelDir.resolve("$prefix.int8.onnx").takeIf { it.isFile }
                ?: modelDir.resolve("$prefix.onnx").takeIf { it.isFile }
                ?: modelDir.listFiles { f -> f.isFile && f.name.endsWith(".onnx") }?.firstOrNull()
                ?: run {
                    Log.i(TAG, "no ONNX model in $modelDir")
                    return null
                }

            val stem = onnxFile.name.removeSuffix(".int8.onnx").removeSuffix(".onnx")
            val tokFile = modelDir.resolve("$stem.tokenizer.json").takeIf { it.isFile }
                ?: modelDir.resolve("tokenizer.json").takeIf { it.isFile }
                ?: return null
            val cfgFile = modelDir.resolve("$stem.config.json").takeIf { it.isFile }
                ?: modelDir.resolve("config.json").takeIf { it.isFile }
                ?: return null

            return runCatching {
                val tokenizer = CompactBpeTokenizer.load(tokFile)
                val cfgObj = Json.parseToJsonElement(cfgFile.readText(Charsets.UTF_8)).jsonObject
                val maxSeqLen = cfgObj["max_seq_len"]?.jsonPrimitive?.intOrNull ?: 1024
                val bankVocab = cfgObj["bank_vocab"]?.jsonArray?.map { it.jsonPrimitive.content } ?: DEFAULT_BANKS

                val env = OrtEnvironment.getEnvironment()
                val opts = OrtSession.SessionOptions().apply {
                    setIntraOpNumThreads(threads)
                    setInterOpNumThreads(1)
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                }
                val session = env.createSession(onnxFile.absolutePath, opts)
                val version = "${onnxFile.name}-${onnxFile.length()}-${onnxFile.lastModified()}"
                PocketExtractorOnnx(env, session, tokenizer, maxSeqLen, bankVocab, version)
            }.onFailure {
                Log.w(TAG, "Failed to load ONNX extractor from $modelDir", it)
            }.getOrNull()
        }

        private fun argmax(logits: FloatArray): Int {
            var best = 0
            var bestVal = logits[0]
            for (i in 1 until logits.size) {
                if (logits[i] > bestVal) {
                    bestVal = logits[i]
                    best = i
                }
            }
            return best
        }

        private fun bestSpan(
            spanLogits: Array<FloatArray>,
            seqLen: Int,
            si: Int,
            ei: Int,
            maxW: Int,
        ): Pair<Int, Int> {
            var bestScore = spanLogits[0][si] + spanLogits[0][ei]
            var bs = 0
            var be = 0
            val contentEnd = if (seqLen > 1) seqLen - 1 else 1
            for (s in 1 until contentEnd) {
                val eHi = minOf(contentEnd, s + maxW)
                val sVal = spanLogits[s][si]
                for (e in s until eHi) {
                    val sc = sVal + spanLogits[e][ei]
                    if (sc > bestScore) {
                        bestScore = sc
                        bs = s
                        be = e
                    }
                }
            }
            return bs to be
        }

        private fun sliceSpan(
            bodyBytes: ByteArray,
            enc: CompactBpeTokenizer.EncodedTokens,
            span: Pair<Int, Int>,
        ): String? {
            val (s, e) = span
            if (s <= 0 || s - 1 >= enc.ids.size || e - 1 >= enc.ids.size || e < s) return null
            val b0 = enc.byteStarts[s - 1].coerceIn(0, bodyBytes.size)
            val b1 = enc.byteEnds[e - 1].coerceIn(b0, bodyBytes.size)
            if (b1 <= b0) return null
            return String(bodyBytes, b0, b1 - b0, Charsets.UTF_8).trim().takeIf { it.isNotEmpty() }
        }

        /** Generic canonical bank cleaner matching `research/arch/models.py:clean_extracted_bank()`. */
        internal fun cleanExtractedBank(raw: String?): String? {
            val s = raw?.trim(' ', '\t', '\r', '\n', '.', ',', ':', ';', '/', '-', '|', '(', ')', '[', ']', '{', '}', '"', '\'')
                ?: return null
            if (s.isEmpty()) return null
            val low = s.lowercase(Locale.US)
            for ((phrase, canon) in CANON_PHRASE_MAP) {
                if (phrase in low) return canon
            }
            var cleaned = NON_ALNUM_SPACE_RE.replace(s.uppercase(Locale.US), " ")
            cleaned = BANK_WORD_RE.replace(cleaned, "")
            cleaned = cleaned.replace("BANK", " ")
            return cleaned.split(' ')
                .firstOrNull { it.isNotEmpty() && it !in BANK_STOPWORDS }
        }
    }
}
