"""PocketTransformer & PocketExtractor: unified small-transformer model families for SMS extraction.

Supports:
- Backbones: dense, looped, moe, looped_moe
- Task heads:
  - "lm": Prefix-LM / causal generative decoder with KV-cache, coda-aligned LoopCD, MTP, and compact targets
  - "extractor": 1-pass bidirectional encoder with classification (kind/dir/bank) + pointer spans (amount/last4/merchant/bank)
- Innovations: RoPE-correct DiffAttn, bounded GatedV, padding-safe FineGrainedMoE, causally valid token-skipping MoD,
  dynamic non-negative mHC, output-aggregating AttnRes (preserving loop_embed/inj_gate & coda invariance), BitNet b1.58.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

from .components import (
    AttnResAggregator,
    RMSNorm,
    RotaryEmbedding,
    TransformerBlock,
    mHCStreamMixer,
)
from .config import DIRECTIONS, KINDS, PocketConfig

TRAINED_FIELDS = ["kind", "amount", "direction", "bank", "last4", "merchant"]
BANK_ALIASES = {
    "HDFC": ["hdfc"],
    "ICICI": ["icici"],
    "SBI": ["state bank of india", "state bank", "sbi"],
    "AXIS": ["axis"],
    "KOTAK": ["kotak mahindra", "kotak"],
    "IDFC": ["idfc first", "idfc"],
    "YES": ["yes bank", "yesbank"],
    "PNB": ["punjab national bank", "punjab national", "pnb"],
    "BOB": ["bank of baroda", "bob"],
    "INDUSIND": ["indusind"],
    "CITI": ["citibank", "citi"],
    "RBL": ["rbl"],
    "FEDERAL": ["federal"],
    "BOI": ["bank of india", "boi"],
    "CANARA": ["canara"],
    "UNION": ["union bank of india", "union bank"],
    "IDBI": ["idbi"],
    "HSBC": ["hsbc"],
    "SC": ["standard chartered bank", "standard chartered"],
}

# Multi-word English bank names -> canonical short code (strictly generic public abbreviations; never holdout-specific)
_CANON_PHRASE_MAP = [
    ("state bank", "SBI"),
    ("punjab national", "PNB"),
    ("bank of baroda", "BOB"),
    ("bank of india", "BOI"),
    ("standard chartered", "SC"),
    ("citibank", "CITI"),
]

# Strictly fictional bank names (disjoint from all real Indian/global banks) for zero-shot unseen-bank augmentation
_FICTIONAL_BANK_WORDS = [
    "ZORVA", "KESTREL", "VELOX", "NORDIA", "AUREX", "TRIDEX", "SOLARA", "ORION",
    "NEXA", "BALTIC", "FLINT", "GARNET", "HELIX", "IVORY", "QUARTZ", "ZENITH",
    "MERIDIAN", "CREST", "VERVE", "PRISM", "COBALT", "ONYX", "CEDAR", "HARBOR",
    "BEACON", "VALORA", "LUMINA", "STRATA", "KOVA", "MAREN", "TALIS", "VEXIS",
    "CALIX", "ROVAN", "SABLE", "DORIAN", "ORBIS", "KALEN", "TEREN", "NAVOR",
    "BRIXTON", "VALKOR", "SOREN", "ALDER", "BRAVA", "CORVA", "DELMAR", "ELARA",
    "FERON", "GALEON", "HALDOR", "ILION", "JORVIK", "KARON", "LORAN", "MIREX",
    "NOLAN", "OPALIS", "PELOR", "QUOR", "RIVEN", "SYLVA", "TORIN", "ULRIK",
    "VARON", "WARDEN", "XYLAR", "YORIK", "ZELIX", "VANTAGE", "ARCADIA", "SOLSTICE",
]
_REAL_BANK_BLOCKLIST = {
    "HDFC", "ICICI", "SBI", "AXIS", "KOTAK", "IDFC", "YES", "PNB", "BOB", "BOI",
    "INDUSIND", "CITI", "RBL", "FEDERAL", "CANARA", "UNION", "IDBI", "HSBC", "SC",
    "AMEX", "DBS", "AU", "BANDHAN", "UCO", "IOB", "KVB", "CUB", "CSB", "DCB",
    "SIB", "TMB", "EQUITAS", "UJJIVAN", "PAYTM", "AIRTEL", "JIO", "SARASWAT",
    "CENTRAL", "INDIAN", "MAHARASHTRA", "STANDARD", "BANK", "CARD", "UPI", "ATM",
    "SMS", "OTP", "INR", "EMI", "NEFT", "IMPS", "RTGS", "THE", "FOR", "AND", "YOU",
}
_CONSONANTS = "BCDFGHJKLMNPQRSTVWXZ"
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _sample_fictional_bank(rnd) -> str:
    """Sample a strictly synthetic bank code (50% fictional word, 50% random 3-4 letter acronym)."""
    if rnd.random() < 0.5:
        return rnd.choice(_FICTIONAL_BANK_WORDS)
    for _ in range(20):
        k = 3 if rnd.random() < 0.7 else 4
        code = "".join(rnd.choice(_CONSONANTS if i == 0 else _LETTERS) for i in range(k))
        if code not in _REAL_BANK_BLOCKLIST:
            return code
    return "ZORVA"


def _match_case(src: str, replacement: str) -> str:
    """Match casing style of src span (ALLCAPS / Titlecase / lowercase) while keeping short acronyms crisp."""
    letters = [c for c in src if c.isalpha()]
    if not letters:
        return replacement
    if all(c.isupper() for c in letters):
        return replacement.upper()
    if all(c.islower() for c in letters):
        return replacement.lower()
    if len(replacement) <= 3 and replacement.isupper():
        return replacement.upper()
    return replacement.capitalize()


def _bank_alias_pattern(alias: str) -> re.Pattern:
    """Match standalone bank alias OR glued `<alias>bank` (e.g., ICICIBANK, KOTAKBANK) without matching inside VPAs."""
    esc = re.escape(alias)
    if alias.endswith("bank"):
        return re.compile(r"(?i)(?<![a-z0-9])" + esc + r"(?![a-z0-9])")
    return re.compile(r"(?i)(?<![a-z0-9])" + esc + r"(?=bank(?![a-z0-9])|(?![a-z0-9]))")


def augment_bank_row(row: dict, rnd, prob: float = 0.35) -> dict:
    """Dynamically substitute a bank mention with a synthetic unseen bank name (zero holdout bank leakage).

    For non-DROP rows: replaces all occurrences of the labeled bank in `body` (outside merchant span) with a
    fictional bank code and updates `label["bank"]` to that code (routing PocketExtractor bank_head -> "OTHER"
    and supervising bank_span on unseen multi-subword bank names).
    For DROP rows: with 0.25*prob, swaps any known bank mention to a fictional bank to prevent unseen-bank DROP FPs.
    """
    if prob <= 0.0:
        return row
    body = row["body"]
    lab = row["label"]
    kind = (lab.get("kind") or "DROP").upper()

    if kind == "DROP":
        if rnd.random() >= 0.25 * prob:
            return row
        for code, aliases in BANK_ALIASES.items():
            if code in ("YES", "SC"):  # avoid replacing common English word 'yes' in DROP text
                aliases = [a for a in aliases if len(a) >= 4]
            for a in aliases:
                rx = _bank_alias_pattern(a)
                if rx.search(body):
                    fake = _sample_fictional_bank(rnd)
                    new_body = rx.sub(lambda m: _match_case(m.group(0), fake), body)
                    return {"body": new_body, "label": lab}
        return row

    if rnd.random() >= prob:
        return row
    bank_raw = (lab.get("bank") or "").upper().replace("BANK", "").strip()
    bank_code = bank_raw.split()[0] if bank_raw else ""
    if not bank_code or bank_code == "NONE":
        return row

    cands = BANK_ALIASES.get(bank_code, [bank_code.lower()])
    # Protect merchant char span from accidental overwrite
    mer_bspan = _find_byte_span_merchant(body[:600], lab.get("merchant"))
    mer_cspan = None
    if mer_bspan:
        prefix_bytes = body[:600].encode("utf-8")
        mc0 = len(prefix_bytes[:mer_bspan[0]].decode("utf-8", errors="ignore"))
        mc1 = len(prefix_bytes[:mer_bspan[1]].decode("utf-8", errors="ignore"))
        mer_cspan = (mc0, mc1)

    fake = _sample_fictional_bank(rnd)
    new_body = body
    replaced = False
    for a in cands:
        rx = _bank_alias_pattern(a)
        matches = list(rx.finditer(new_body))
        if not matches:
            continue
        # Rebuild from right to left skipping any overlap with merchant span
        parts = list(new_body)
        for m in reversed(matches):
            if mer_cspan and not (m.end() <= mer_cspan[0] or m.start() >= mer_cspan[1]):
                continue
            orig = m.group(0)
            rep = _match_case(orig, fake)
            # If replacing a multi-word phrase like 'State Bank of India' or 'Yes Bank', keep grammatical 'Bank'
            if "bank" in orig.lower() and not new_body[m.end():m.end() + 5].lower().startswith("bank"):
                rep = f"{rep} Bank" if orig[0].isupper() and not orig.isupper() else f"{rep} BANK"
            parts[m.start():m.end()] = list(rep)
            replaced = True
        new_body = "".join(parts)

    if not replaced:
        return row
    new_lab = dict(lab)
    new_lab["bank"] = fake
    return {"body": new_body, "label": new_lab}


def clean_extracted_bank(raw: str | None) -> str | None:
    """Clean a pointer-extracted bank span into a canonical uppercase bank code (generic, zero holdout hardcoding)."""
    if not raw:
        return None
    s = raw.strip(" \t\r\n.,:;/-|()[]{}\"'")
    if not s:
        return None
    low = s.lower()
    for phrase, canon in _CANON_PHRASE_MAP:
        if phrase in low:
            return canon
    cleaned = re.sub(r"[^A-Z0-9 ]", " ", s.upper())
    cleaned = re.sub(r"BANK\b", "", cleaned)
    cleaned = cleaned.replace("BANK", " ")
    toks = [t for t in cleaned.split() if t and t not in ("THE", "OF", "A", "C", "AC", "FROM", "BY", "VIA", "YOUR", "DEAR")]
    return toks[0] if toks else None


def format_target(lab: dict, compact: bool = False) -> str:
    """Serialize target label as compact JSON or positional pipe-delimited schema."""
    kind = (lab.get("kind") or "DROP").upper()
    if compact:
        if kind == "DROP":
            return "DROP"
        vals = [
            kind,
            str(lab.get("direction") or ""),
            str(lab.get("bank") or ""),
            str(lab.get("last4") or ""),
            str(lab.get("amount") or ""),
            str(lab.get("merchant") or ""),
        ]
        return "|".join(vals)
    if kind == "DROP":
        return '{"kind":"DROP"}'
    return json.dumps({f: lab.get(f) for f in TRAINED_FIELDS if lab.get(f) is not None}, separators=(",", ":"))


def decode_compact_target(text: str) -> dict:
    """Parse compact positional format back into a dict compatible with ft_eval.norm()."""
    s = (text or "").strip().splitlines()[0].strip() if text and text.strip() else ""
    if not s or s.upper().startswith("DROP"):
        return {"kind": "DROP"}
    parts = s.split("|")
    if len(parts) < 2:
        return {}
    keys = ["kind", "direction", "bank", "last4", "amount", "merchant"]
    out = {}
    for k, v in zip(keys, parts):
        v = v.strip()
        if v:
            out[k] = v
    return out


class _BackboneMixin(nn.Module):
    """Shared transformer backbone supporting dense/looped/moe/looped_moe, KV-cache, mHC, AttnRes."""

    def _init_backbone(self, cfg: PocketConfig):
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        head_dim = cfg.d_model // cfg.n_heads
        rope_dim = (head_dim // 2) if cfg.use_diff_attn else head_dim
        self.rope = RotaryEmbedding(rope_dim, cfg.max_seq_len, cfg.rope_theta)

        self.is_looped = cfg.arch in ("looped", "looped_moe")
        self.loop_slots = cfg.effective_loop_slots()

        if self.is_looped:
            self.prelude = nn.ModuleList([
                TransformerBlock(cfg, layer_idx=i, allow_moe=False, allow_lora=False)
                for i in range(cfg.n_prelude)
            ])
            self.core = nn.ModuleList([
                TransformerBlock(cfg, layer_idx=cfg.n_prelude + i, allow_moe=cfg.use_moe, allow_lora=True)
                for i in range(cfg.n_core)
            ])
            self.coda = nn.ModuleList([
                TransformerBlock(cfg, layer_idx=cfg.n_prelude + cfg.n_core + i, allow_moe=False, allow_lora=False)
                for i in range(cfg.n_coda)
            ])
            self.loop_embed = nn.Embedding(self.loop_slots, cfg.d_model) if cfg.use_loop_embed else None
            self.inj_gate = nn.Linear(cfg.d_model * 2, cfg.d_model, bias=True) if cfg.use_input_injection else None

            if cfg.residual_type == "mhc":
                self.prelude_mixers = nn.ModuleList([mHCStreamMixer(cfg.d_model, cfg.mhc_streams) for _ in range(cfg.n_prelude)])
                self.core_mixers = nn.ModuleList([mHCStreamMixer(cfg.d_model, cfg.mhc_streams) for _ in range(cfg.n_core * self.loop_slots)])
                self.coda_mixers = nn.ModuleList([mHCStreamMixer(cfg.d_model, cfg.mhc_streams) for _ in range(cfg.n_coda)])
            elif cfg.residual_type == "attnres":
                self.prelude_aggs = nn.ModuleList([AttnResAggregator(cfg.d_model) for _ in range(cfg.n_prelude)])
                self.core_aggs = nn.ModuleList([AttnResAggregator(cfg.d_model) for _ in range(cfg.n_core * self.loop_slots)])
                self.coda_aggs = nn.ModuleList([AttnResAggregator(cfg.d_model) for _ in range(cfg.n_coda)])
                self.final_attnres = AttnResAggregator(cfg.d_model)
        else:
            self.layers = nn.ModuleList([
                TransformerBlock(cfg, layer_idx=i, allow_moe=cfg.use_moe, allow_lora=False)
                for i in range(cfg.n_layers)
            ])
            if cfg.residual_type == "mhc":
                self.layer_mixers = nn.ModuleList([mHCStreamMixer(cfg.d_model, cfg.mhc_streams) for _ in range(cfg.n_layers)])
            elif cfg.residual_type == "attnres":
                self.layer_aggs = nn.ModuleList([AttnResAggregator(cfg.d_model) for _ in range(cfg.n_layers)])
                self.final_attnres = AttnResAggregator(cfg.d_model)

        self.final_norm = RMSNorm(cfg.d_model)

    def _init_weights_common(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        # Preserve zero-initialized dynamic projections on mHCStreamMixer so training begins at exact identity manifold
        for m in self.modules():
            if isinstance(m, mHCStreamMixer):
                nn.init.zeros_(m.proj_pre.weight)
                nn.init.zeros_(m.proj_post.weight)
                nn.init.zeros_(m.proj_res.weight)

    def _apply_block(
        self,
        block: TransformerBlock,
        state: torch.Tensor,
        history: list[torch.Tensor],
        mixer_or_agg,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor | None,
        loop_idx: int | None = None,
        valid_mask: torch.Tensor | None = None,
        prefix_lens: torch.Tensor | None = None,
        past_kv=None,
        use_cache: bool = False,
        moe_bias_scale: float = 1.0,
        attnres_extra: torch.Tensor | None = None,
    ):
        if self.cfg.residual_type == "mhc":
            x_in = mixer_or_agg.collapse(state)
            delta, present_kv = block(
                x_in, cos, sin, mask, loop_idx=loop_idx, valid_mask=valid_mask,
                prefix_lens=prefix_lens, past_kv=past_kv, use_cache=use_cache, moe_bias_scale=moe_bias_scale,
            )
            return mixer_or_agg.update(state, delta), history, present_kv
        elif self.cfg.residual_type == "attnres":
            # AttnRes (2603.15031): aggregate preceding layer outputs, add optional loop_embed/inj_gate signal
            x_in = mixer_or_agg(history)
            if attnres_extra is not None:
                x_in = x_in + attnres_extra
            delta, present_kv = block(
                x_in, cos, sin, mask, loop_idx=loop_idx, valid_mask=valid_mask,
                prefix_lens=prefix_lens, past_kv=past_kv, use_cache=use_cache, moe_bias_scale=moe_bias_scale,
            )
            history.append(delta)
            return x_in + delta, history, present_kv
        else:
            delta, present_kv = block(
                state, cos, sin, mask, loop_idx=loop_idx, valid_mask=valid_mask,
                prefix_lens=prefix_lens, past_kv=past_kv, use_cache=use_cache, moe_bias_scale=moe_bias_scale,
            )
            return state + delta, history, present_kv

    def _run_coda(
        self,
        state: torch.Tensor,
        history: list[torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor | None,
        valid_mask: torch.Tensor | None,
        prefix_lens: torch.Tensor | None,
        past_kvs: list | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, list]:
        coda_state = state
        coda_hist = list(history)
        coda_present = []
        for idx, blk in enumerate(self.coda):
            ma = (
                self.coda_mixers[idx] if self.cfg.residual_type == "mhc"
                else self.coda_aggs[idx] if self.cfg.residual_type == "attnres"
                else None
            )
            pkv = past_kvs[idx] if past_kvs is not None else None
            coda_state, coda_hist, p_kv = self._apply_block(
                blk, coda_state, coda_hist, ma, cos, sin, mask,
                valid_mask=valid_mask, prefix_lens=prefix_lens, past_kv=pkv, use_cache=use_cache,
            )
            if use_cache:
                coda_present.append(p_kv)
        if self.cfg.residual_type == "mhc":
            h_out = coda_state.mean(dim=2)
        elif self.cfg.residual_type == "attnres":
            h_out = self.final_attnres(coda_hist)
        else:
            h_out = coda_state
        return self.final_norm(h_out), coda_present

    def _forward_backbone(
        self,
        input_ids: torch.Tensor,
        mask: torch.Tensor | None,
        valid_mask: torch.Tensor | None = None,
        prefix_lens: torch.Tensor | None = None,
        num_loops: int | None = None,
        pos_offset: int = 0,
        past_key_values: dict | None = None,
        use_cache: bool = False,
        collect_early_coda: bool = False,
        early_coda_loop: int | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], dict | None]:
        B, T = input_ids.shape
        x = self.tok_emb(input_ids)
        cos, sin = self.rope(x, T, pos_offset=pos_offset)

        state = x.unsqueeze(2).expand(-1, -1, self.cfg.mhc_streams, -1).clone() if self.cfg.residual_type == "mhc" else x
        history = [x]
        early_h_outs: list[torch.Tensor] = []

        present: dict | None = {"main": [], "early_coda": None} if use_cache else None
        main_past = past_key_values["main"] if past_key_values is not None else None
        early_past = past_key_values.get("early_coda") if past_key_values is not None else None
        kv_idx = 0

        if self.is_looped:
            loops = num_loops if num_loops is not None else self.cfg.num_loops
            for idx, blk in enumerate(self.prelude):
                ma = (
                    self.prelude_mixers[idx] if self.cfg.residual_type == "mhc"
                    else self.prelude_aggs[idx] if self.cfg.residual_type == "attnres"
                    else None
                )
                pkv = main_past[kv_idx] if main_past is not None else None
                state, history, p_kv = self._apply_block(
                    blk, state, history, ma, cos, sin, mask,
                    valid_mask=valid_mask, prefix_lens=prefix_lens, past_kv=pkv, use_cache=use_cache,
                )
                if use_cache:
                    present["main"].append(p_kv)
                kv_idx += 1

            prelude_x = state.mean(dim=2) if self.cfg.residual_type == "mhc" else state
            bias_scale = 1.0 / max(1, loops)

            for l_idx in range(loops):
                loop_delta = None
                if self.loop_embed is not None:
                    slot = min(l_idx, self.loop_slots - 1)
                    le = self.loop_embed(torch.tensor(slot, device=input_ids.device)).view(1, 1, -1)
                    loop_delta = le if loop_delta is None else (loop_delta + le)
                if self.inj_gate is not None and l_idx > 0:
                    cur = state.mean(dim=2) if self.cfg.residual_type == "mhc" else state
                    g = torch.sigmoid(self.inj_gate(torch.cat([cur, prelude_x], dim=-1)))
                    inj = g * prelude_x
                    loop_delta = inj if loop_delta is None else (loop_delta + inj)

                if loop_delta is not None:
                    if self.cfg.residual_type == "mhc":
                        state = state + loop_delta.unsqueeze(2)
                    elif self.cfg.residual_type == "attnres":
                        # Inject loop_delta directly into history AND the first core block input so grads always flow!
                        history.append(loop_delta.expand(B, T, -1))
                    else:
                        state = state + loop_delta

                slot_base = min(l_idx, self.loop_slots - 1) * self.cfg.n_core
                for b_idx, blk in enumerate(self.core):
                    ma = (
                        self.core_mixers[slot_base + b_idx] if self.cfg.residual_type == "mhc"
                        else self.core_aggs[slot_base + b_idx] if self.cfg.residual_type == "attnres"
                        else None
                    )
                    pkv = main_past[kv_idx] if main_past is not None else None
                    extra = loop_delta if (self.cfg.residual_type == "attnres" and b_idx == 0) else None
                    state, history, p_kv = self._apply_block(
                        blk, state, history, ma, cos, sin, mask,
                        loop_idx=l_idx, valid_mask=valid_mask, prefix_lens=prefix_lens,
                        past_kv=pkv, use_cache=use_cache, moe_bias_scale=bias_scale, attnres_extra=extra,
                    )
                    if use_cache:
                        present["main"].append(p_kv)
                    kv_idx += 1

                # Coda-aligned intermediate loop outputs (for LoopCD-Logits & deep supervision)
                if early_coda_loop is not None and l_idx == early_coda_loop and l_idx < loops - 1:
                    eh, e_kv = self._run_coda(
                        state, history, cos, sin, mask, valid_mask, prefix_lens,
                        past_kvs=early_past, use_cache=use_cache,
                    )
                    early_h_outs.append(eh)
                    if use_cache:
                        present["early_coda"] = e_kv
                elif collect_early_coda and l_idx < loops - 1:
                    eh, _ = self._run_coda(state, history, cos, sin, mask, valid_mask, prefix_lens, use_cache=False)
                    early_h_outs.append(eh)

            coda_past = main_past[kv_idx:kv_idx + self.cfg.n_coda] if main_past is not None else None
            h_out, coda_present = self._run_coda(
                state, history, cos, sin, mask, valid_mask, prefix_lens,
                past_kvs=coda_past, use_cache=use_cache,
            )
            if use_cache:
                present["main"].extend(coda_present)
        else:
            for idx, blk in enumerate(self.layers):
                ma = (
                    self.layer_mixers[idx] if self.cfg.residual_type == "mhc"
                    else self.layer_aggs[idx] if self.cfg.residual_type == "attnres"
                    else None
                )
                pkv = main_past[kv_idx] if main_past is not None else None
                state, history, p_kv = self._apply_block(
                    blk, state, history, ma, cos, sin, mask,
                    valid_mask=valid_mask, prefix_lens=prefix_lens, past_kv=pkv, use_cache=use_cache,
                )
                if use_cache:
                    present["main"].append(p_kv)
                kv_idx += 1
            if self.cfg.residual_type == "mhc":
                h_out = state.mean(dim=2)
            elif self.cfg.residual_type == "attnres":
                h_out = self.final_attnres(history)
            else:
                h_out = state
            h_out = self.final_norm(h_out)

        return h_out, early_h_outs, present

    def profile_stats(self, prompt_len: int = 108, gen_len: int = 70, num_loops: int | None = None) -> dict:
        """Return exact total/active params and FLOPs per SMS (linear + quadratic attention, MoE/MoD/LoRA-exact)."""
        total_params = sum(p.numel() for p in self.parameters())
        emb_params = self.tok_emb.weight.numel()

        def _inactive_moe(module: nn.Module) -> int:
            if not (self.cfg.use_moe and self.cfg.num_routed_experts > self.cfg.top_k_experts):
                return 0
            frac = (self.cfg.num_routed_experts - self.cfg.top_k_experts) / self.cfg.num_routed_experts
            return sum(
                int(sum(p.numel() for p in m.routed_experts.parameters()) * frac)
                for m in module.modules() if hasattr(m, "routed_experts")
            )

        inactive_moe = _inactive_moe(self)
        # DepthwiseLoRA: only 1 slot is active on any given loop step
        lora_inactive = 0
        if self.is_looped and self.cfg.relaxed_lora_rank > 0:
            for blk in self.core:
                if blk.lora is not None and blk.lora.num_slots > 1:
                    lora_tot = sum(p.numel() for p in blk.lora.parameters())
                    lora_inactive += lora_tot - (lora_tot // blk.lora.num_slots)

        active_params = total_params - inactive_moe - lora_inactive

        # Exact linear params per executed token (separating prelude/coda/other from looped core cleanly)
        if self.is_looped:
            loops = num_loops if num_loops is not None else self.cfg.num_loops
            core_tot = sum(p.numel() for p in self.core.parameters())
            core_active = core_tot - _inactive_moe(self.core) - lora_inactive
            # non_core = prelude + coda + heads/norms/inj_gate (excluding tok_emb and core)
            non_core = total_params - emb_params - core_tot
            eff_linear_params_per_tok = non_core + core_active * loops
            eff_layers = self.cfg.n_prelude + self.cfg.n_core * loops + self.cfg.n_coda
        else:
            non_core = 0
            eff_linear_params_per_tok = active_params - emb_params
            eff_layers = self.cfg.n_layers

        # Actual token budgets (1-pass extractor has gen_len = 0!)
        P = max(1, prompt_len)
        G = 0 if self.cfg.task_head == "extractor" else max(0, gen_len)
        cap = self.cfg.mod_capacity

        # Prefix-only MoD skips (1 - cap) of prefix tokens; target tokens run at 100%
        eff_P = P * cap if cap < 1.0 else P
        eff_G = G * cap if (cap < 1.0 and not self.cfg.use_prefix_lm and self.cfg.task_head == "lm") else G
        eff_tokens = eff_P + eff_G

        linear_flops = 2.0 * eff_linear_params_per_tok * eff_tokens

        # Exact attention QK^T + AV FLOPs: 4 * n_heads * head_dim * (#query-key pairs) * eff_layers
        # Prefix-LM/Extractor: P*P bidirectional pairs; Causal prefix: P*(P+1)/2; Gen: G*(P + (G+1)/2)
        if self.cfg.use_prefix_lm or self.cfg.task_head == "extractor":
            prefix_pairs = eff_P * eff_P
        else:
            prefix_pairs = eff_P * (eff_P + 1.0) / 2.0
        gen_pairs = eff_G * (eff_P + (eff_G + 1.0) / 2.0)
        attn_flops = 4.0 * eff_layers * self.cfg.d_model * (prefix_pairs + gen_pairs)

        flops_per_sms = int(linear_flops + attn_flops)
        return {
            "total_params": total_params,
            "active_params": active_params,
            "embedding_params": emb_params,
            "non_core_params": non_core,
            "eff_layers": eff_layers,
            "linear_flops": int(linear_flops),
            "attn_flops": int(attn_flops),
            "flops_per_sms": flops_per_sms,
            "profile_prompt_len": P,
            "profile_gen_len": G,
        }

    def save_pretrained(self, out_dir: str | Path):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.cfg.save(out_dir / "config.json")
        torch.save(self.state_dict(), out_dir / "model.pt")


class PocketTransformer(_BackboneMixin):
    """Autoregressive Prefix-LM / Causal Decoder with KV-cache, coda-aligned LoopCD, and MTP."""

    def __init__(self, cfg: PocketConfig):
        super().__init__()
        self._init_backbone(cfg)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self.mtp_projs = nn.ModuleList([
            nn.Linear(cfg.d_model, cfg.d_model, bias=False) for _ in range(cfg.mtp_heads)
        ])
        self._init_weights_common()

    def _build_mask(
        self,
        T: int,
        device: torch.device,
        prefix_lens: torch.Tensor | None,
        valid_mask: torch.Tensor | None,
        past_len: int = 0,
        kv_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if past_len > 0 and T == 1:
            # Single-token decode attends to all valid cached keys + itself (supports left-padded batches)
            if kv_valid_mask is not None and not bool(kv_valid_mask.all()):
                return kv_valid_mask[:, None, None, :]
            return None
        causal = torch.tril(torch.ones(T, T, device=device, dtype=torch.bool))
        if self.cfg.use_prefix_lm and prefix_lens is not None:
            pos = torch.arange(T, device=device)[None, :]
            in_prefix = pos < prefix_lens[:, None]
            bidir = in_prefix[:, :, None] & in_prefix[:, None, :]
            mask = (causal[None, :, :] | bidir)[:, None, :, :]
        else:
            mask = causal[None, None, :, :]

        if valid_mask is not None:
            # Prevent real tokens from attending to padding keys while keeping pad rows non-empty (self-attend)
            key_ok = valid_mask[:, None, None, :]
            diag = torch.eye(T, device=device, dtype=torch.bool)[None, None, :, :]
            mask = (mask & key_ok) | (diag & (~valid_mask[:, None, :, None]))
        return mask

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        prefix_lens: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        num_loops: int | None = None,
        pos_offset: int = 0,
        past_key_values: dict | None = None,
        use_cache: bool = False,
        return_loop_logits: bool = False,
        early_coda_loop: int | None = None,
        kv_valid_mask: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ) -> dict:
        B, T = input_ids.shape
        if valid_mask is None and past_key_values is None:
            valid_mask = input_ids != 0  # PAD_ID = 0
        mask = self._build_mask(T, input_ids.device, prefix_lens, valid_mask, past_len=pos_offset, kv_valid_mask=kv_valid_mask)

        want_deep_sup = (
            labels is not None
            and self.is_looped
            and self.cfg.deep_supervision_weight > 0.0
        )
        h_out, early_h_outs, present_kv = self._forward_backbone(
            input_ids, mask, valid_mask=valid_mask, prefix_lens=prefix_lens,
            num_loops=num_loops, pos_offset=pos_offset, past_key_values=past_key_values,
            use_cache=use_cache, collect_early_coda=(return_loop_logits or want_deep_sup) and early_coda_loop is None,
            early_coda_loop=early_coda_loop,
        )
        logits = self.lm_head(h_out)
        out: dict = {"logits": logits}
        if use_cache:
            out["past_key_values"] = present_kv

        if return_loop_logits or want_deep_sup:
            loop_logits = [self.lm_head(eh) for eh in early_h_outs]
            if return_loop_logits:
                out["loop_logits"] = loop_logits

        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.cfg.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
                label_smoothing=label_smoothing,
            )

            # Optional deep supervision on coda-projected intermediate loops (aligns LoopCD & test-time scaling)
            if want_deep_sup and early_h_outs:
                ds_loss = 0.0
                for el in loop_logits:
                    ds_loss = ds_loss + F.cross_entropy(
                        el[:, :-1, :].contiguous().view(-1, self.cfg.vocab_size),
                        shift_labels.view(-1),
                        ignore_index=-100,
                        label_smoothing=label_smoothing,
                    )
                loss = loss + self.cfg.deep_supervision_weight * ds_loss / len(loop_logits)

            # Optional Multi-Token Prediction auxiliary loss (2404.19737)
            if self.cfg.mtp_heads > 0:
                mtp_loss = 0.0
                for k, proj in enumerate(self.mtp_projs, start=2):
                    if T <= k:
                        break
                    h_k = self.final_norm(proj(h_out[:, :-k, :]))
                    l_k = self.lm_head(h_k)
                    y_k = labels[:, k:].contiguous()
                    mtp_loss = mtp_loss + F.cross_entropy(
                        l_k.view(-1, self.cfg.vocab_size), y_k.view(-1), ignore_index=-100,
                    )
                loss = loss + 0.2 * mtp_loss / max(1, self.cfg.mtp_heads)
            out["loss"] = loss

        return out

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 256,
        eos_token_id: int = 2,
        num_loops: int | None = None,
        loop_cd_alpha: float = 0.0,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Greedy decoding with KV-cache, Prefix-LM bidirectional prompt, and coda-aligned LoopCD."""
        B, prompt_len = input_ids.shape
        prefix_lens = torch.full((B,), prompt_len, dtype=torch.long, device=input_ids.device)
        seq = input_ids
        finished = torch.zeros(B, dtype=torch.bool, device=input_ids.device)

        loops = num_loops if num_loops is not None else self.cfg.num_loops
        use_loop_cd = loop_cd_alpha > 0.0 and self.is_looped and loops >= 2
        early_loop_idx = (loops // 2 - 1) if use_loop_cd else None

        # MoD with B > 1 can have ragged per-sample kept prefix lengths; disable cache only in that edge case
        can_cache = use_cache and not (self.cfg.mod_capacity < 1.0 and B > 1)
        past_kv = None
        full_valid = (seq != 0)

        for step in range(max_new_tokens):
            if seq.shape[1] >= self.cfg.max_seq_len:
                break
            if can_cache and past_kv is not None:
                step_in = seq[:, -1:]
                pos_off = seq.shape[1] - 1
                v_mask = torch.ones(B, 1, device=input_ids.device, dtype=torch.bool)
                kv_vmask = full_valid
            else:
                step_in = seq
                pos_off = 0
                v_mask = full_valid
                kv_vmask = None

            out = self.forward(
                step_in,
                prefix_lens=prefix_lens,
                valid_mask=v_mask,
                num_loops=num_loops,
                pos_offset=pos_off,
                past_key_values=past_kv if can_cache else None,
                use_cache=can_cache,
                return_loop_logits=use_loop_cd,
                early_coda_loop=early_loop_idx,
                kv_valid_mask=kv_vmask,
            )
            if can_cache:
                past_kv = out["past_key_values"]

            next_logits = out["logits"][:, -1, :]
            if use_loop_cd and out.get("loop_logits"):
                early_logits = out["loop_logits"][-1][:, -1, :]
                next_logits = next_logits + loop_cd_alpha * (next_logits - early_logits)

            next_tok = next_logits.argmax(dim=-1, keepdim=True)
            next_tok = torch.where(finished[:, None], torch.full_like(next_tok, eos_token_id), next_tok)
            seq = torch.cat([seq, next_tok], dim=1)
            full_valid = torch.cat([full_valid, torch.ones(B, 1, device=input_ids.device, dtype=torch.bool)], dim=1)
            finished |= (next_tok.squeeze(-1) == eos_token_id)
            if finished.all():
                break
        return seq

    @classmethod
    def from_pretrained(cls, ckpt_dir: str | Path, map_location: str = "cpu") -> tuple["PocketTransformer", PocketConfig]:
        ckpt_dir = Path(ckpt_dir)
        cfg = PocketConfig.load(ckpt_dir / "config.json")
        model = cls(cfg).to(map_location)
        state = torch.load(ckpt_dir / "model.pt", map_location=map_location, weights_only=True)
        model.load_state_dict(state)
        return model, cfg


def _char_span_to_tok_span(offsets: list[tuple[int, int]], byte_start: int, byte_end: int, max_len: int) -> tuple[int, int]:
    """Map UTF-8 byte span [byte_start, byte_end) in body to 1-based token span (offset by BOS at index 0)."""
    s_tok = e_tok = None
    for idx, (ts, te) in enumerate(offsets):
        tok_pos = idx + 1  # +1 for BOS at 0
        if tok_pos >= max_len - 1:
            break
        if te > byte_start and ts < byte_end:
            if s_tok is None:
                s_tok = tok_pos
            e_tok = tok_pos
    if s_tok is None or e_tok is None:
        return 0, 0
    return s_tok, e_tok


def _find_byte_span_amount(body: str, amount_val) -> tuple[int, int] | None:
    if amount_val in (None, "", "null"):
        return None
    try:
        target = round(float(str(amount_val).replace(",", "")), 2)
    except ValueError:
        return None
    matches = []
    for m in re.finditer(r"\d[\d,]*(?:\.\d{1,2})?", body):
        try:
            v = round(float(m.group(0).replace(",", "")), 2)
        except ValueError:
            continue
        if abs(v - target) < 0.005:
            ctx = body[max(0, m.start() - 8):m.start()].lower()
            prio = 1 if re.search(r"(?:rs\.?|inr|₹)", ctx) else 0
            matches.append((prio, -m.start(), m.start(), m.end()))
    if not matches:
        return None
    matches.sort(reverse=True)
    _, _, cs, ce = matches[0]
    return len(body[:cs].encode("utf-8")), len(body[:ce].encode("utf-8"))


def _find_byte_span_last4(body: str, last4_val) -> tuple[int, int] | None:
    digits = re.sub(r"\D", "", str(last4_val or ""))[-4:]
    if len(digits) != 4:
        return None
    matches = []
    for m in re.finditer(r"(?<!\d)" + re.escape(digits) + r"(?!\d)", body):
        ctx = body[max(0, m.start() - 16):m.start()].lower()
        prio = 1 if re.search(r"(?:x|\*|ending|a/c|ac|card|acct|no\.?)", ctx) else 0
        matches.append((prio, -m.start(), m.start(), m.end()))
    if not matches:
        return None
    matches.sort(reverse=True)
    _, _, cs, ce = matches[0]
    return len(body[:cs].encode("utf-8")), len(body[:ce].encode("utf-8"))


def _find_byte_span_merchant(body: str, merchant_val) -> tuple[int, int] | None:
    if not merchant_val:
        return None
    ms = str(merchant_val).strip()
    if not ms:
        return None
    idx = body.lower().find(ms.lower())
    if idx >= 0:
        return len(body[:idx].encode("utf-8")), len(body[:idx + len(ms)].encode("utf-8"))
    toks = [re.escape(t) for t in re.split(r"[^a-z0-9@.]+", ms.lower()) if t]
    if not toks:
        return None
    rx = re.compile(r"(?i)(?<![A-Za-z0-9])" + r"[^A-Za-z0-9@]{1,3}".join(toks) + r"(?![A-Za-z0-9])")
    m = rx.search(body)
    if m:
        return len(body[:m.start()].encode("utf-8")), len(body[:m.end()].encode("utf-8"))
    return None


def _find_byte_span_bank(body: str, bank_val) -> tuple[int, int] | None:
    if not bank_val:
        return None
    code = str(bank_val).upper().strip()
    cands = BANK_ALIASES.get(code, [code.lower()])
    for c in cands:
        m = _bank_alias_pattern(c).search(body)
        if m:
            return len(body[:m.start()].encode("utf-8")), len(body[:m.end()].encode("utf-8"))
    return None


def encode_extractor_example(body: str, label: dict, tok, cfg: PocketConfig) -> dict:
    """Encode one SMS + label into 1-pass bidirectional extractor tensors/targets."""
    text = body[:600]
    ids, offsets = tok.encode_with_offsets(text)
    max_body = cfg.max_seq_len - 2
    ids = ids[:max_body]
    offsets = offsets[:max_body]
    input_ids = [tok.bos_id] + ids + [tok.sep_id]
    L = len(input_ids)

    kind_str = (label.get("kind") or "DROP").upper()
    kind_id = KINDS.index(kind_str) if kind_str in KINDS else 0

    if kind_str == "DROP":
        dir_id, bank_id = 0, 0
        amt_span = l4_span = mer_span = bnk_span = (0, 0)
    else:
        dir_str = (label.get("direction") or "NONE").upper()
        dir_id = DIRECTIONS.index(dir_str) if dir_str in DIRECTIONS else 0

        bank_raw = (label.get("bank") or "").upper().replace("BANK", "").strip()
        bank_code = bank_raw.split()[0] if bank_raw else "NONE"
        if bank_code in cfg.bank_vocab:
            bank_id = cfg.bank_vocab.index(bank_code)
        elif "OTHER" in cfg.bank_vocab:
            bank_id = cfg.bank_vocab.index("OTHER")
        else:
            bank_id = 0

        def _map(bspan):
            return _char_span_to_tok_span(offsets, bspan[0], bspan[1], L) if bspan else (0, 0)

        amt_span = _map(_find_byte_span_amount(text, label.get("amount")))
        l4_span = _map(_find_byte_span_last4(text, label.get("last4")))
        mer_span = _map(_find_byte_span_merchant(text, label.get("merchant")))
        bnk_span = _map(_find_byte_span_bank(text, bank_code if bank_code != "NONE" else None))

    return {
        "input_ids": input_ids,
        "kind": kind_id,
        "direction": dir_id,
        "bank": bank_id,
        "amount_span": amt_span,
        "last4_span": l4_span,
        "merchant_span": mer_span,
        "bank_span": bnk_span,
    }


def _best_span(start_logits: torch.Tensor, end_logits: torch.Tensor, valid_len: int, max_width: int = 64) -> tuple[int, int]:
    """Decode highest-scoring valid span (s, e) with 0 <= s <= e < valid_len; (0, 0) = null."""
    s_log = start_logits[:valid_len]
    e_log = end_logits[:valid_len]
    best_score = float((s_log[0] + e_log[0]).item())
    best = (0, 0)
    # Exclude BOS (0) and SEP (valid_len - 1) from non-null content spans
    content_end = max(1, valid_len - 1)
    for s in range(1, content_end):
        e_hi = min(content_end, s + max_width)
        scores = s_log[s] + e_log[s:e_hi]
        rel = int(scores.argmax().item())
        sc = float(scores[rel].item())
        if sc > best_score:
            best_score = sc
            best = (s, s + rel)
    return best


class PocketExtractor(_BackboneMixin):
    """1-pass bidirectional encoder + classification (kind/direction/bank) + pointer spans (amount/last4/merchant/bank).

    Eliminates autoregressive JSON decoding (1 forward pass instead of ~100 decode steps) and guarantees zero JSON
    syntax errors or truncation while sharing the exact same backbone innovations (dense, looped, MoE, DiffAttn, etc.).
    """

    def __init__(self, cfg: PocketConfig):
        super().__init__()
        cfg.task_head = "extractor"
        self._init_backbone(cfg)
        D = cfg.d_model
        self.kind_head = nn.Linear(D, len(KINDS))
        self.dir_head = nn.Linear(D, len(DIRECTIONS))
        self.bank_head = nn.Linear(D, len(cfg.bank_vocab))
        # Pointer heads: 4 fields x (start, end) = 8 scalar logits per token position
        self.span_head = nn.Linear(D, 8)
        self._init_weights_common()

    def forward(
        self,
        input_ids: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        targets: dict[str, torch.Tensor] | None = None,
        num_loops: int | None = None,
        label_smoothing: float = 0.0,
    ) -> dict:
        B, T = input_ids.shape
        if valid_mask is None:
            valid_mask = input_ids != 0
        # Full bidirectional attention among valid tokens (padding rows self-attend to avoid NaN softmax)
        bidir = valid_mask[:, None, :, None] & valid_mask[:, None, None, :]
        diag = torch.eye(T, device=input_ids.device, dtype=torch.bool)[None, None, :, :]
        mask = bidir | (diag & (~valid_mask[:, None, :, None]))

        h_out, _, _ = self._forward_backbone(
            input_ids, mask, valid_mask=valid_mask, prefix_lens=valid_mask.sum(dim=1),
            num_loops=num_loops,
        )
        # Pool BOS + masked mean for sequence classification
        vm = valid_mask.unsqueeze(-1).type_as(h_out)
        mean_pool = (h_out * vm).sum(dim=1) / vm.sum(dim=1).clamp(min=1.0)
        seq_repr = 0.5 * (h_out[:, 0, :] + mean_pool)

        kind_logits = self.kind_head(seq_repr)
        dir_logits = self.dir_head(seq_repr)
        bank_logits = self.bank_head(seq_repr)
        span_logits = self.span_head(h_out)  # (B, T, 8)
        # Mask invalid padding positions out of pointer softmax
        span_logits = span_logits.masked_fill(~valid_mask.unsqueeze(-1), -1e4)

        out = {
            "kind_logits": kind_logits,
            "dir_logits": dir_logits,
            "bank_logits": bank_logits,
            "span_logits": span_logits,
        }

        if targets is not None:
            loss = (
                F.cross_entropy(kind_logits, targets["kind"], label_smoothing=label_smoothing)
                + F.cross_entropy(dir_logits, targets["direction"], label_smoothing=label_smoothing)
                + F.cross_entropy(bank_logits, targets["bank"], label_smoothing=label_smoothing)
            )
            span_specs = [
                ("amount_s", "amount_e", 0, 1, 1.0),
                ("last4_s", "last4_e", 2, 3, 1.0),
                ("merchant_s", "merchant_e", 4, 5, 1.0),
                ("bank_s", "bank_e", 6, 7, 1.0),
            ]
            for sk, ek, si, ei, w in span_specs:
                # Do not apply label_smoothing to masked variable-length pointer logits (-1e4 pad entries)
                loss = loss + w * 0.5 * (
                    F.cross_entropy(span_logits[:, :, si], targets[sk])
                    + F.cross_entropy(span_logits[:, :, ei], targets[ek])
                )
            out["loss"] = loss

        return out

    def _decode_one(self, kind_row, dir_row, bank_row, sp, L: int, body_bytes: bytes, offsets: list[tuple[int, int]]) -> dict:
        kind = KINDS[int(kind_row.argmax().item())]
        if kind == "DROP":
            return {"kind": "DROP"}

        direction = DIRECTIONS[int(dir_row.argmax().item())]
        bank = self.cfg.bank_vocab[int(bank_row.argmax().item())]

        def _extract(si: int, ei: int, max_w: int = 64) -> str | None:
            s, e = _best_span(sp[:, si], sp[:, ei], L, max_width=max_w)
            if s == 0 or s - 1 >= len(offsets) or e - 1 >= len(offsets):
                return None
            b0, b1 = offsets[s - 1][0], offsets[e - 1][1]
            val = body_bytes[b0:b1].decode("utf-8", errors="replace").strip()
            return val or None

        amt_raw = _extract(0, 1, max_w=24)
        amt = None
        if amt_raw:
            m = re.search(r"\d[\d,]*(?:\.\d{1,2})?", amt_raw)
            if m:
                try:
                    amt = f"{float(m.group(0).replace(',', '')):.2f}"
                except ValueError:
                    amt = None

        l4_raw = _extract(2, 3, max_w=10)
        last4 = re.sub(r"\D", "", l4_raw)[-4:] if l4_raw else None
        if last4 and len(last4) != 4:
            last4 = None

        merchant = _extract(4, 5, max_w=64)

        if bank == "NONE":
            bank_out = None
        elif bank == "OTHER":
            bank_out = clean_extracted_bank(_extract(6, 7, max_w=24))
        else:
            bank_out = bank

        res = {"kind": kind}
        if amt is not None:
            res["amount"] = amt
        if direction != "NONE":
            res["direction"] = direction
        if bank_out:
            res["bank"] = bank_out
        if last4:
            res["last4"] = last4
        if merchant:
            res["merchant"] = merchant
        return res

    @torch.no_grad()
    def predict(self, body: str, tok, num_loops: int | None = None) -> dict:
        """Run a single bidirectional pass and decode a structured transaction dict."""
        return self.predict_batch([body], tok, num_loops=num_loops)[0]

    @torch.no_grad()
    def predict_batch(self, bodies: list[str], tok, num_loops: int | None = None) -> list[dict]:
        """Run a single batched bidirectional pass for fast GPU evaluation."""
        max_body = self.cfg.max_seq_len - 2
        items = []
        for body in bodies:
            text = body[:600]
            body_bytes = text.encode("utf-8", errors="replace")
            ids, offsets = tok.encode_with_offsets(text)
            ids, offsets = ids[:max_body], offsets[:max_body]
            input_ids = [tok.bos_id] + ids + [tok.sep_id]
            items.append((input_ids, body_bytes, offsets))
        max_L = max(len(x[0]) for x in items)
        device = next(self.parameters()).device
        x = torch.tensor(
            [it[0] + [tok.pad_id] * (max_L - len(it[0])) for it in items],
            dtype=torch.long, device=device,
        )
        out = self.forward(x, valid_mask=(x != tok.pad_id), num_loops=num_loops)
        k_log = out["kind_logits"].cpu()
        d_log = out["dir_logits"].cpu()
        b_log = out["bank_logits"].cpu()
        s_log = out["span_logits"].cpu()
        return [
            self._decode_one(k_log[i], d_log[i], b_log[i], s_log[i], len(it[0]), it[1], it[2])
            for i, it in enumerate(items)
        ]

    @classmethod
    def from_pretrained(cls, ckpt_dir: str | Path, map_location: str = "cpu") -> tuple["PocketExtractor", PocketConfig]:
        ckpt_dir = Path(ckpt_dir)
        cfg = PocketConfig.load(ckpt_dir / "config.json")
        model = cls(cfg).to(map_location)
        state = torch.load(ckpt_dir / "model.pt", map_location=map_location, weights_only=True)
        model.load_state_dict(state)
        return model, cfg


def build_model(cfg: PocketConfig) -> PocketTransformer | PocketExtractor:
    return PocketExtractor(cfg) if cfg.task_head == "extractor" else PocketTransformer(cfg)


def load_model(ckpt_dir: str | Path, map_location: str = "cpu") -> tuple[PocketTransformer | PocketExtractor, PocketConfig]:
    ckpt_dir = Path(ckpt_dir)
    cfg = PocketConfig.load(ckpt_dir / "config.json")
    cls = PocketExtractor if cfg.task_head == "extractor" else PocketTransformer
    return cls.from_pretrained(ckpt_dir, map_location=map_location)
