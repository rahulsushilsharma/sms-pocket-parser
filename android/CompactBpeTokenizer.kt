package com.spendtrail.app.ingest

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.io.File

/**
 * Exact Kotlin port of `research/arch/tokenizer.py` (`ByteTokenizer` + `CompactBPETokenizer`)
 * with 1:1 UTF-8 byte offsets for 1-pass `PocketExtractor` span decoding on Android.
 */
class CompactBpeTokenizer private constructor(
    val kind: String,
    val vocabSize: Int,
    merges: List<Pair<Int, Int>>,
) {
    val padId = PAD_ID
    val bosId = BOS_ID
    val eosId = EOS_ID
    val sepId = SEP_ID

    private val mergeMap: Map<Long, Int>
    private val idToByteLen: IntArray
    private val chunkCache = HashMap<String, IntArray>(512)

    init {
        val m = HashMap<Long, Int>(merges.size * 2)
        val lengths = IntArray(SPECIAL_COUNT + 256 + merges.size)
        for (b in 0 until 256) {
            lengths[SPECIAL_COUNT + b] = 1
        }
        for (i in merges.indices) {
            val (a, b) = merges[i]
            val id = SPECIAL_COUNT + 256 + i
            m[packPair(a, b)] = id
            lengths[id] = lengths[a] + lengths[b]
        }
        mergeMap = m
        idToByteLen = lengths
    }

    data class EncodedTokens(
        val ids: IntArray,
        val byteStarts: IntArray,
        val byteEnds: IntArray,
    )

    private fun encodeChunk(chunk: String): IntArray {
        if (kind == "byte") {
            val raw = chunk.toByteArray(Charsets.UTF_8)
            return IntArray(raw.size) { SPECIAL_COUNT + (raw[it].toInt() and 0xFF) }
        }
        chunkCache[chunk]?.let { return it }
        val raw = chunk.toByteArray(Charsets.UTF_8)
        var ids = IntArray(raw.size) { SPECIAL_COUNT + (raw[it].toInt() and 0xFF) }
        while (ids.size >= 2) {
            var bestRank = Int.MAX_VALUE
            var bestA = -1
            var bestB = -1
            for (i in 0 until ids.size - 1) {
                val r = mergeMap[packPair(ids[i], ids[i + 1])]
                if (r != null && r < bestRank) {
                    bestRank = r
                    bestA = ids[i]
                    bestB = ids[i + 1]
                }
            }
            if (bestRank == Int.MAX_VALUE) break
            val next = IntArray(ids.size)
            var outLen = 0
            var j = 0
            while (j < ids.size) {
                if (j + 1 < ids.size && ids[j] == bestA && ids[j + 1] == bestB) {
                    next[outLen++] = bestRank
                    j += 2
                } else {
                    next[outLen++] = ids[j]
                    j += 1
                }
            }
            ids = next.copyOf(outLen)
        }
        if (chunkCache.size < 4096) {
            chunkCache[chunk] = ids
        }
        return ids
    }

    fun encodeWithOffsets(text: String): EncodedTokens {
        if (kind == "byte") {
            val raw = text.toByteArray(Charsets.UTF_8)
            val ids = IntArray(raw.size) { SPECIAL_COUNT + (raw[it].toInt() and 0xFF) }
            val starts = IntArray(raw.size) { it }
            val ends = IntArray(raw.size) { it + 1 }
            return EncodedTokens(ids, starts, ends)
        }
        val collected = ArrayList<Int>(text.length)
        for (match in PRETOK_RE.findAll(text)) {
            val chunkIds = encodeChunk(match.value)
            for (tid in chunkIds) collected.add(tid)
        }
        val n = collected.size
        val ids = IntArray(n)
        val starts = IntArray(n)
        val ends = IntArray(n)
        var pos = 0
        for (i in 0 until n) {
            val tid = collected[i]
            val blen = idToByteLen[tid]
            ids[i] = tid
            starts[i] = pos
            ends[i] = pos + blen
            pos += blen
        }
        return EncodedTokens(ids, starts, ends)
    }

    /**
     * Build `[BOS] + body_tokens[:maxSeqLen-2] + [SEP]` for 1-pass `PocketExtractor` inference.
     */
    fun buildInputIds(smsBody: String, maxSeqLen: Int): Pair<LongArray, EncodedTokens> {
        val clipped = smsBody.take(MAX_BODY_CHARS)
        val enc = encodeWithOffsets(clipped)
        val maxBody = (maxSeqLen - 2).coerceAtLeast(1)
        val bodyLen = minOf(enc.ids.size, maxBody)
        val seq = LongArray(bodyLen + 2)
        seq[0] = bosId.toLong()
        for (i in 0 until bodyLen) {
            seq[i + 1] = enc.ids[i].toLong()
        }
        seq[bodyLen + 1] = sepId.toLong()
        val trimmed = if (bodyLen == enc.ids.size) enc else EncodedTokens(
            enc.ids.copyOf(bodyLen),
            enc.byteStarts.copyOf(bodyLen),
            enc.byteEnds.copyOf(bodyLen),
        )
        return seq to trimmed
    }

    companion object {
        const val PAD_ID = 0
        const val BOS_ID = 1
        const val EOS_ID = 2
        const val SEP_ID = 3
        const val SPECIAL_COUNT = 4
        const val MAX_BODY_CHARS = 600

        private val PRETOK_RE = Regex("""\s+|[A-Za-z]+|[0-9]+|[^\sA-Za-z0-9]+""")

        private fun packPair(a: Int, b: Int): Long =
            (a.toLong() shl 32) or (b.toLong() and 0xffffffffL)

        fun load(tokenizerFile: File): CompactBpeTokenizer {
            val obj = Json.parseToJsonElement(tokenizerFile.readText(Charsets.UTF_8)).jsonObject
            val kind = obj["kind"]?.jsonPrimitive?.content ?: error("Missing tokenizer kind")
            if (kind == "byte") {
                val vs = obj["vocab_size"]?.jsonPrimitive?.int ?: (SPECIAL_COUNT + 256)
                return CompactBpeTokenizer("byte", vs, emptyList())
            }
            require(kind == "bpe") { "Unknown tokenizer kind: $kind" }
            val mergesArr = obj["merges"]?.jsonArray ?: error("Missing BPE merges")
            val merges = mergesArr.map { pairEl ->
                val p = pairEl.jsonArray
                p[0].jsonPrimitive.int to p[1].jsonPrimitive.int
            }
            val vs = obj["vocab_size"]?.jsonPrimitive?.int ?: (SPECIAL_COUNT + 256 + merges.size)
            return CompactBpeTokenizer("bpe", vs, merges)
        }
    }
}
