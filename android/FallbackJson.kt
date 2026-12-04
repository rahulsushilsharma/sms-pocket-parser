package com.spendtrail.engine.parse

import com.spendtrail.engine.model.Direction
import com.spendtrail.engine.model.Kind
import com.spendtrail.engine.model.Money
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive

/**
 * Reads the on-device fallback model's answer, e.g. `{"kind":"SPEND","amount":"250.00","direction":"DEBIT",...}`
 * (nulls omitted, a non-transaction is `{"kind":"DROP"}`). Model output is untrusted: anything malformed is null.
 */
object FallbackJson {
    /** Model rows always land in the review inbox: below [Parsed.LOW_CONFIDENCE]. */
    const val CONFIDENCE = 0.6

    private val OBJECT = Regex("""\{[^{}]*\}""")

    /** [body]: the SMS, used to snap the model's merchant to text actually in it. Null skips snapping. */
    fun parse(answer: String, body: String? = null): Parsed? {
        val o = OBJECT.find(answer)?.value?.let { runCatching { Json.parseToJsonElement(it).jsonObject }.getOrNull() } ?: return null
        val kind = o.str("kind")?.uppercase()?.let { k -> Kind.entries.firstOrNull { it.name == k } } ?: return null
        if (kind == Kind.IGNORED) return null
        val amount = o.str("amount")?.let { runCatching { Money.parse(it) }.getOrNull() }?.takeIf { it > Money.ZERO } ?: return null
        val direction = o.str("direction")?.uppercase()?.let { d -> Direction.entries.firstOrNull { it.name == d } }
        return Parsed(
            amount = amount, direction = direction, kind = kind,
            last4 = o.str("last4")?.filter(Char::isDigit)?.takeLast(4)?.takeIf { it.length == 4 },
            accountType = null, cardType = null,
            bank = o.str("bank")?.uppercase()?.replace("BANK", "")?.trim()?.split(Regex("\\s+"))?.firstOrNull()?.takeIf { it.isNotEmpty() },
            merchant = o.str("merchant")?.let { m -> if (body != null && m.isNotBlank()) snap(m, body) else m }
                ?.let(Parser::normalizeMerchant)?.takeIf { it.isNotEmpty() },
            balance = null, ref = null, confidence = CONFIDENCE,
        )
    }

    private val TOKEN = Regex("""[\w@.\-*]+""")

    /**
     * The model re-spells merchants ("airteel"); replace with the closest span of up to 7 SMS words.
     * Port of tools/ft_eval.py snap(): keep both in sync, the published scores assume it.
     */
    internal fun snap(merchant: String, body: String): String {
        if ('@' in merchant && body.contains(merchant, ignoreCase = true)) return merchant // verbatim VPA
        val toks = TOKEN.findAll(body).map { it.value }.toList()
        var best = merchant
        var score = 0.0
        val m = merchant.lowercase()
        for (i in toks.indices) for (j in i + 1..minOf(i + 7, toks.size)) {
            val span = toks.subList(i, j).joinToString(" ")
            val r = ratio(m, span.lowercase())
            if (r > score) { best = span; score = r }
        }
        return if (score >= 0.6) best else merchant
    }

    /** difflib.SequenceMatcher(None, a, b).ratio(): 2 * matched chars / total, Ratcliff/Obershelp. */
    internal fun ratio(a: String, b: String): Double =
        if (a.isEmpty() && b.isEmpty()) 1.0 else 2.0 * matched(a, 0, a.length, b, 0, b.length) / (a.length + b.length)

    private fun matched(a: String, alo: Int, ahi: Int, b: String, blo: Int, bhi: Int): Int {
        // longest common block; ties go to the earliest in a, then in b (difflib's find_longest_match)
        var bi = alo; var bj = blo; var k = 0
        var prev = IntArray(bhi - blo + 1)
        for (i in alo until ahi) {
            val cur = IntArray(bhi - blo + 1)
            for (j in blo until bhi) if (a[i] == b[j]) {
                val n = prev[j - blo] + 1
                cur[j - blo + 1] = n
                if (n > k) { k = n; bi = i - n + 1; bj = j - n + 1 }
            }
            prev = cur
        }
        if (k == 0) return 0
        return k + matched(a, alo, bi, b, blo, bj) + matched(a, bi + k, ahi, b, bj + k, bhi)
    }

    private fun JsonObject.str(k: String) = this[k]?.let { runCatching { it.jsonPrimitive.contentOrNull }.getOrNull() }
}
