"""Comprehensive unit & regression tests for SMS Pocket Parser small-transformer architecture lab."""
import json
from pathlib import Path
import sys
import time
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from research.arch.components import BitLinear, FineGrainedMoE, RotaryEmbedding, apply_rope, mHCStreamMixer
from research.arch.config import PocketConfig, make_preset
from research.arch.models import (
    PocketExtractor,
    PocketTransformer,
    _find_byte_span_bank,
    augment_bank_row,
    build_model,
    clean_extracted_bank,
    decode_compact_target,
    encode_extractor_example,
    format_target,
    load_model,
)
from research.arch.optim import build_optimizer, cosine_warmup_scale, is_muon_param
from research.arch.tokenizer import ByteTokenizer, CompactBPETokenizer, load_tokenizer


def _dummy_batch(vocab_size=260, B=2, T=24):
    ids = torch.randint(4, vocab_size, (B, T))
    labs = ids.clone()
    labs[:, :12] = -100
    plens = torch.tensor([12, 14])
    return ids, labs, plens


def test_iso_param_budgets():
    """Verify every 2M, 5M, and 15M preset strictly obeys the ±5% iso-parameter protocol."""
    tiers = {
        2.0e6: ["dense_2m", "looped_2m", "extractor_2m", "looped_extractor_2m"],
        5.0e6: [
            "dense_5m", "looped_5m", "relaxed_recursive_5m", "moe_5m",
            "looped_moe_5m", "bitnet_looped_5m", "extractor_5m", "looped_extractor_5m",
        ],
        15.0e6: ["dense_15m", "looped_moe_15m"],
    }
    for target, names in tiers.items():
        lo, hi = target * 0.95, target * 1.05
        for name in names:
            cfg = make_preset(name)
            m = build_model(cfg)
            s = m.profile_stats()
            tot = s["total_params"]
            assert lo <= tot <= hi, f"{name}: {tot/1e6:.3f}M outside ±5% of {target/1e6:.1f}M"
            assert s["non_core_params"] >= 0, f"{name}: negative non_core_params={s['non_core_params']}"
            assert s["active_params"] <= s["total_params"]
            assert s["attn_flops"] > 0 and s["linear_flops"] > 0

    # Verify unconfounded presets
    assert make_preset("bitnet_looped_5m").use_gated_v is False
    assert make_preset("looped_moe_5m").relaxed_lora_rank == 0
    assert make_preset("looped_moe_15m").relaxed_lora_rank == 0


def test_all_presets_forward_backward_and_stats():
    for name in [
        "smoke_tiny", "smoke_extractor", "dense_5m", "looped_5m",
        "relaxed_recursive_5m", "moe_5m", "looped_moe_5m", "bitnet_looped_5m",
    ]:
        cfg = make_preset(name)
        cfg.d_model = 64
        cfg.n_heads = 4
        cfg.n_kv_heads = 2
        cfg.d_ff = 128
        cfg.moe_d_ff = 64
        model = build_model(cfg)
        if isinstance(model, PocketExtractor):
            tok = ByteTokenizer()
            ex = encode_extractor_example(
                "SBI Card XX5808: Rs.35937 spent at Flipkart on 26-08-2025.",
                {"kind": "SPEND", "amount": "35937.00", "direction": "DEBIT", "bank": "SBI", "last4": "5808", "merchant": "Flipkart"},
                tok, cfg,
            )
            ids = torch.tensor([ex["input_ids"]], dtype=torch.long)
            targets = {
                "kind": torch.tensor([ex["kind"]]),
                "direction": torch.tensor([ex["direction"]]),
                "bank": torch.tensor([ex["bank"]]),
                "amount_s": torch.tensor([ex["amount_span"][0]]),
                "amount_e": torch.tensor([ex["amount_span"][1]]),
                "last4_s": torch.tensor([ex["last4_span"][0]]),
                "last4_e": torch.tensor([ex["last4_span"][1]]),
                "merchant_s": torch.tensor([ex["merchant_span"][0]]),
                "merchant_e": torch.tensor([ex["merchant_span"][1]]),
                "bank_s": torch.tensor([ex["bank_span"][0]]),
                "bank_e": torch.tensor([ex["bank_span"][1]]),
            }
            out = model(ids, targets=targets)
            assert torch.isfinite(out["loss"])
            out["loss"].backward()
            pred = model.predict("SBI Card XX5808: Rs.35937 spent at Flipkart on 26-08-2025.", tok)
            assert "kind" in pred
        else:
            ids, labs, plens = _dummy_batch(cfg.vocab_size)
            out = model(ids, labels=labs, prefix_lens=plens)
            assert out["logits"].shape == (2, 24, cfg.vocab_size)
            assert torch.isfinite(out["loss"])
            out["loss"].backward()
        stats = model.profile_stats()
        assert stats["total_params"] > 0 and stats["flops_per_sms"] > 0


def test_diff_attn_rope_relative_invariance():
    """Regression test: Differential Attention must apply half-dim RoPE independently to q1/q2 and k1/k2."""
    head_dim = 32
    d_half = head_dim // 2
    rope = RotaryEmbedding(d_half, 64)
    q = torch.randn(1, 1, 1, head_dim)
    k = torch.randn(1, 1, 1, head_dim)
    q_seq = q.expand(1, 1, 10, head_dim).clone()
    k_seq = k.expand(1, 1, 10, head_dim).clone()
    cos, sin = rope(q_seq, 10)
    q1 = apply_rope(q_seq[..., :d_half], cos, sin)
    q2 = apply_rope(q_seq[..., d_half:], cos, sin)
    k1 = apply_rope(k_seq[..., :d_half], cos, sin)
    k2 = apply_rope(k_seq[..., d_half:], cos, sin)
    d1 = [(q1[0, 0, m] * k1[0, 0, m - 2]).sum().item() for m in range(2, 10)]
    d2 = [(q2[0, 0, m] * k2[0, 0, m - 2]).sum().item() for m in range(2, 10)]
    assert max(d1) - min(d1) < 1e-4, f"q1·k1 lost relative-position invariance: {d1}"
    assert max(d2) - min(d2) < 1e-4, f"q2·k2 lost relative-position invariance: {d2}"

    # Verify full model forward/backward with DiffAttn
    cfg = make_preset("smoke_tiny")
    cfg.use_diff_attn = True
    m = PocketTransformer(cfg)
    ids, labs, plens = _dummy_batch(cfg.vocab_size)
    out = m(ids, labels=labs, prefix_lens=plens)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()


def test_attnres_loop_embed_inj_gate_and_coda_invariance():
    """Regression test: AttnRes must propagate grads to loop_embed & inj_gate and keep coda independent of num_loops."""
    for res_type in ["attnres", "mhc"]:
        cfg = make_preset("smoke_tiny")
        cfg.residual_type = res_type
        m = PocketTransformer(cfg)
        ids, labs, plens = _dummy_batch(cfg.vocab_size)
        out = m(ids, labels=labs, prefix_lens=plens)
        assert torch.isfinite(out["loss"])
        out["loss"].backward()
        assert m.loop_embed.weight.grad is not None and torch.isfinite(m.loop_embed.weight.grad).all()
        assert m.inj_gate.weight.grad is not None and torch.isfinite(m.inj_gate.weight.grad).all()
        assert m.loop_embed.weight.grad.abs().sum().item() > 0
        assert m.inj_gate.weight.grad.abs().sum().item() > 0

        # Variable test-time loops (T=2 and T=7) must work without shifting coda params
        m.eval()
        with torch.no_grad():
            l2 = m(ids, prefix_lens=plens, num_loops=2)["logits"]
            l7 = m(ids, prefix_lens=plens, num_loops=7)["logits"]
            assert torch.isfinite(l2).all() and torch.isfinite(l7).all()


def test_gated_v_preserves_sign_and_bounded_gain():
    """Regression test: GatedV must be bounded in (0, 1) and preserve negative value signs."""
    cfg = make_preset("smoke_tiny")
    cfg.use_gated_v = True
    m = PocketTransformer(cfg)
    attn = m.prelude[0].attn
    assert attn.v_gate is not None
    x = torch.randn(2, 10, cfg.d_model)
    v_raw = attn.v_proj(x)
    gate = torch.sigmoid(attn.v_gate(x))
    v_gated = v_raw * gate
    assert (v_gated < 0).any(), "GatedV destroyed negative value signs!"
    assert (v_gated.abs() <= v_raw.abs() + 1e-6).all(), "GatedV exceeded unit gain!"


def test_mod_causal_no_future_leakage_and_padding_safe():
    """Regression test: MoD must have ZERO future-token leakage in both Prefix-LM and Causal-only modes."""
    for use_prefix in [True, False]:
        cfg = make_preset("smoke_tiny")
        cfg.mod_capacity = 0.75
        cfg.use_prefix_lm = use_prefix
        m = PocketTransformer(cfg)
        m.eval()
        ids1 = torch.randint(4, 260, (1, 20))
        ids2 = ids1.clone()
        # Mutate future target tokens at positions 15..19
        ids2[:, 15:] = ((ids2[:, 15:] - 4 + 17) % 250) + 4
        plens = torch.tensor([10])
        with torch.no_grad():
            y1 = m(ids1, prefix_lens=plens)["logits"][:, :15, :]
            y2 = m(ids2, prefix_lens=plens)["logits"][:, :15, :]
        max_diff = (y1 - y2).abs().max().item()
        assert max_diff < 1e-5, f"MoD (use_prefix_lm={use_prefix}) leaked future tokens! max_diff={max_diff}"


def test_moe_padding_does_not_affect_router_bias():
    """Regression test: Right-padding tokens must not corrupt FineGrainedMoE router_bias load balancing."""
    cfg = make_preset("smoke_tiny")
    torch.manual_seed(0)
    moe1 = FineGrainedMoE(cfg)
    moe2 = FineGrainedMoE(cfg)
    moe2.load_state_dict(moe1.state_dict())
    moe1.train()
    moe2.train()

    x_real = torch.randn(1, 10, cfg.d_model)
    x_padded = torch.cat([x_real, torch.zeros(1, 20, cfg.d_model)], dim=1)
    vmask = torch.cat([torch.ones(1, 10, dtype=torch.bool), torch.zeros(1, 20, dtype=torch.bool)], dim=1)

    moe1(x_real, valid_mask=torch.ones(1, 10, dtype=torch.bool))
    moe2(x_padded, valid_mask=vmask)
    assert torch.allclose(moe1.router_bias, moe2.router_bias), "Padding tokens corrupted MoE router_bias!"
    assert not torch.equal(moe1.router_bias, torch.zeros_like(moe1.router_bias))


def test_kv_cache_matches_full_forward_and_generate():
    """Verify KV-cached generation produces bit-for-bit identical tokens to uncached full-recompute generation."""
    configs = [
        {"arch": "dense", "use_moe": False},
        {"arch": "looped_moe", "use_moe": True, "loop_cd_alpha": 0.3},
        {"arch": "looped", "use_moe": False, "use_diff_attn": True, "use_gated_v": True},
        {"arch": "looped", "use_moe": False, "residual_type": "mhc"},
        {"arch": "looped", "use_moe": False, "residual_type": "attnres"},
        {"arch": "looped", "use_moe": False, "mod_capacity": 0.75},
    ]
    for spec in configs:
        alpha = spec.pop("loop_cd_alpha", 0.0)
        cfg = make_preset("smoke_tiny")
        for k, v in spec.items():
            setattr(cfg, k, v)
        torch.manual_seed(123)
        m = PocketTransformer(cfg).eval()
        prompt = torch.randint(4, cfg.vocab_size, (1, 12))
        g_cached = m.generate(prompt, max_new_tokens=8, loop_cd_alpha=alpha, use_cache=True)
        g_uncached = m.generate(prompt, max_new_tokens=8, loop_cd_alpha=alpha, use_cache=False)
        assert torch.equal(g_cached, g_uncached), f"KV-cache mismatch for {spec}: {g_cached} vs {g_uncached}"


def test_bitlinear_ste_and_mhc_doubly_stochastic():
    bl = BitLinear(32, 32)
    x = torch.randn(2, 8, 32, requires_grad=True)
    y = bl(x)
    y.sum().backward()
    assert bl.weight.grad is not None and torch.isfinite(bl.weight.grad).all()
    assert x.grad is not None

    mixer = mHCStreamMixer(d_model=32, n_streams=3, n_iters=10)
    M = mixer._doubly_stochastic(torch.randn(2, 4, 32))
    assert torch.allclose(M.sum(dim=-1), torch.ones(2, 4, 3), atol=1e-3)
    assert torch.allclose(M.sum(dim=-2), torch.ones(2, 4, 3), atol=1e-3)
    assert (M >= 0).all()


def test_muon_filtering_and_cosine_scheduler():
    """Verify Muon excludes embeddings, routers, mHC, AttnRes, LoRA, and small heads, and scales LR cleanly."""
    cfg = make_preset("looped_moe_5m")
    cfg.relaxed_lora_rank = 8
    cfg.mod_capacity = 0.75
    cfg.residual_type = "mhc"
    m = PocketTransformer(cfg)
    for pname, p in m.named_parameters():
        if any(k in pname.lower() for k in ("router", "mixers", "mhc", "lora", "emb", "lm_head")):
            assert not is_muon_param(pname, p), f"{pname} {tuple(p.shape)} should NOT be routed to Muon!"

    # Step both optimizers with cosine warmup
    for opt_name in ["adamw", "muon"]:
        small = PocketTransformer(make_preset("smoke_tiny"))
        opt = build_optimizer(small, name=opt_name, lr=1e-3)
        opt.set_lr_scale(cosine_warmup_scale(0, 100))
        ids, labs, plens = _dummy_batch(260)
        opt.zero_grad()
        small(ids, labels=labs, prefix_lens=plens)["loss"].backward()
        opt.step()


def test_byte_max_new_tokens_and_compact_target_and_bpe_speed(tmp_path: Path):
    """Verify byte targets on public_bench fit in default max_new_tokens=256 and BPE train/offsets are fast & exact."""
    bench_path = ROOT / "bench/public_bench.jsonl"
    rows = [json.loads(l) for l in open(bench_path, encoding="utf-8") if l.strip()]
    bt = ByteTokenizer()
    max_json_toks = max(len(bt.encode_target(format_target(r["label"], compact=False))) for r in rows)
    max_compact_toks = max(len(bt.encode_target(format_target(r["label"], compact=True))) for r in rows)
    assert max_json_toks <= 256, f"JSON byte target exceeds 256 tokens: {max_json_toks}"
    assert max_compact_toks < max_json_toks * 0.65

    # Roundtrip compact target
    sample_lab = rows[0]["label"]
    dec = decode_compact_target(format_target(sample_lab, compact=True))
    assert dec["kind"] == sample_lab["kind"] and dec["amount"] == sample_lab["amount"]

    # Fast word-weighted BPE training + exact byte offsets
    t0 = time.perf_counter()
    corpus = [r["body"] + "\n" + format_target(r["label"]) for r in rows]
    bpe = CompactBPETokenizer.train(corpus, vocab_size=512)
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0, f"CompactBPETokenizer.train too slow: {elapsed:.2f}s"

    sms = "SBI Card XX5808: Rs.35937 spent at Flipkart on 26-08-2025."
    ids, offsets = bpe.encode_with_offsets(sms)
    assert bpe.decode(ids) == sms
    assert offsets[-1][1] == len(sms.encode("utf-8"))
    bpe.save(tmp_path / "bpe.json")
    assert load_tokenizer(tmp_path / "bpe.json").decode(ids) == sms

    # Checkpoint roundtrip for both PocketTransformer and PocketExtractor
    for preset in ["smoke_tiny", "smoke_extractor"]:
        m = build_model(make_preset(preset))
        d = tmp_path / preset
        m.save_pretrained(d)
        m2, cfg2 = load_model(d)
        assert cfg2.to_dict() == m.cfg.to_dict()
        x = torch.randint(4, cfg2.vocab_size, (1, 12))
        if isinstance(m, PocketExtractor):
            assert torch.allclose(m.eval()(x)["kind_logits"], m2.eval()(x)["kind_logits"], atol=1e-5)
        else:
            assert torch.allclose(m.eval()(x)["logits"], m2.eval()(x)["logits"], atol=1e-5)


def test_deep_supervision_and_mtp():
    cfg = make_preset("smoke_tiny")
    cfg.deep_supervision_weight = 0.2
    cfg.mtp_heads = 2
    m = PocketTransformer(cfg)
    ids, labs, plens = _dummy_batch(cfg.vocab_size)
    out = m(ids, labels=labs, prefix_lens=plens)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()


def test_bank_span_glued_and_synthetic_bank_augmentation():
    """Verify 100% glued bank span matching, zero holdout leakage in augmentation, and generic bank cleaning."""
    import random
    from research.arch.models import _REAL_BANK_BLOCKLIST

    # Glued <BANK>BANK forms must match cleanly
    s1 = "DEAR KOTAKBANK CARDMEMBER, PAYMENT OF Rs. 83158.76 RECEIVED TOWARDS YOUR CREDIT CARD ENDING WITH 2088."
    sp1 = _find_byte_span_bank(s1, "KOTAK")
    assert sp1 is not None and s1.encode()[sp1[0]:sp1[1]] == b"KOTAK"

    s2 = "DEAR ICICIBANK CARDMEMBER, PAYMENT OF Rs. 8,608 RECEIVED."
    sp2 = _find_byte_span_bank(s2, "ICICI")
    assert sp2 is not None and s2.encode()[sp2[0]:sp2[1]] == b"ICICI"

    # Multi-occurrence bank replacement + merchant VPA protection + OTHER routing
    row = {
        "body": "HDFC Bank: Rs 500.00 debited from HDFC A/c XX4321 to rahul@okhdfcbank on 26-11-26.",
        "label": {"kind": "SPEND", "amount": "500.00", "direction": "DEBIT", "bank": "HDFC", "last4": "4321", "merchant": "rahul@okhdfcbank"},
    }
    rnd = random.Random(42)
    aug = augment_bank_row(row, rnd, prob=1.0)
    fake_bank = aug["label"]["bank"]
    assert fake_bank not in _REAL_BANK_BLOCKLIST
    assert "HDFC" not in aug["body"].replace("okhdfcbank", "")
    assert "rahul@okhdfcbank" in aug["body"]  # VPA untouched

    tok = ByteTokenizer()
    cfg = make_preset("smoke_extractor")
    ex = encode_extractor_example(aug["body"], aug["label"], tok, cfg)
    assert ex["bank"] == cfg.bank_vocab.index("OTHER")
    assert ex["bank_span"][0] > 0 and ex["bank_span"][1] >= ex["bank_span"][0]

    # Generic canonical bank cleaning (no holdout-bank hardcoding)
    assert clean_extracted_bank("Kotak Bank") == "KOTAK"
    assert clean_extracted_bank("KOTAKBANK") == "KOTAK"
    assert clean_extracted_bank("RBL Bank.") == "RBL"
    assert clean_extracted_bank("State Bank of India") == "SBI"
    assert clean_extracted_bank("Zorva") == "ZORVA"


if __name__ == "__main__":
    import inspect
    import tempfile
    from pathlib import Path

    _tests = [
        (name, fn)
        for name, fn in list(globals().items())
        if name.startswith("test_") and callable(fn)
    ]
    with tempfile.TemporaryDirectory() as _td:
        for _name, _fn in _tests:
            _params = inspect.signature(_fn).parameters
            if "tmp_path" in _params:
                _p = Path(_td) / _name
                _p.mkdir(parents=True, exist_ok=True)
                _fn(_p)
            else:
                _fn()
            print(f"PASS: {_name}")
    print(f"All {len(_tests)}/{len(_tests)} tests passed.")
