"""Configuration dataclasses and strict iso-parameter presets (±5%) for PocketTransformer / PocketExtractor."""
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path

KINDS = ["DROP", "SPEND", "INCOME", "REFUND", "CARD_PAYMENT", "TRANSFER"]
DIRECTIONS = ["NONE", "DEBIT", "CREDIT"]
DEFAULT_BANKS = [
    "NONE", "AXIS", "BOB", "BOI", "CANARA", "CITI", "FEDERAL", "HDFC", "HSBC",
    "ICICI", "IDBI", "IDFC", "INDUSIND", "KOTAK", "PNB", "RBL", "SBI", "SC",
    "UNION", "YES", "OTHER",
]


@dataclass
class PocketConfig:
    # Backbone architecture family: "dense", "looped", "moe", "looped_moe"
    arch: str = "dense"
    # Task head: "lm" (Prefix-LM / causal generative JSON) or "extractor" (1-pass bidirectional classifier + span pointers)
    task_head: str = "lm"
    vocab_size: int = 260
    max_seq_len: int = 1024
    d_model: int = 256
    n_heads: int = 8
    n_kv_heads: int = 2
    d_ff: int = 592
    dropout: float = 0.0
    rope_theta: float = 10000.0
    tie_embeddings: bool = True

    # Layer topology (dense / moe use n_layers; looped / looped_moe use prelude + core*loops + coda)
    n_layers: int = 8
    n_prelude: int = 1
    n_core: int = 2
    n_coda: int = 1
    num_loops: int = 4
    max_loops: int = 16
    # Number of loop embeddings / LoRA slots allocated (0 = match num_loops so zero parameters go untrained)
    loop_slots: int = 0
    use_loop_embed: bool = True
    use_input_injection: bool = True
    relaxed_lora_rank: int = 0  # >0 enables depth-wise LoRA per loop (Relaxed Recursive Transformer)

    # Attention & Value innovations
    use_prefix_lm: bool = True   # Bidirectional over SMS prompt, causal over JSON target
    use_qk_norm: bool = True
    use_diff_attn: bool = False  # Differential Transformer (2410.05258)
    use_gated_v: bool = False    # Input-gated value projection (GatedV)

    # Fine-Grained MoE (DeepSeekMoE 2401.06066 + Aux-Loss-Free 2408.15664)
    use_moe: bool = False
    num_shared_experts: int = 1
    num_routed_experts: int = 8
    top_k_experts: int = 2
    moe_d_ff: int = 192
    aux_free_bias_lr: float = 0.001

    # Conditional depth & residual stream innovations
    mod_capacity: float = 1.0          # <1.0 enables Mixture-of-Depths token skipping (2404.02258)
    residual_type: str = "standard"    # "standard" | "mhc" (2512.24880) | "attnres" (2603.15031)
    mhc_streams: int = 2

    # Extreme quantization, training objectives & target serialization
    use_bitnet: bool = False           # BitNet b1.58 ternary BitLinear QAT (2402.17764)
    mtp_heads: int = 0                 # Multi-Token Prediction auxiliary heads (2404.19737)
    deep_supervision_weight: float = 0.0  # Auxiliary coda loss on intermediate loops for LoopCD / test-time scaling
    compact_target: bool = False       # Compact positional output format instead of verbose JSON keys

    # Extractor head vocabulary (used when task_head == "extractor")
    bank_vocab: list[str] = field(default_factory=lambda: list(DEFAULT_BANKS))

    def effective_loop_slots(self) -> int:
        return self.loop_slots if self.loop_slots > 0 else max(1, self.num_loops)

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "PocketConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        # Forward/backward compatible loading if older checkpoints lack newly added optional fields
        valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def make_preset(name: str, vocab_size: int = 260) -> PocketConfig:
    """Return curated iso-parameter presets strictly within ±5% of 2M, 5M, and 15M budgets."""
    presets = {
        # Tiny fast CPU smoke-test models (~0.17M params)
        "smoke_tiny": PocketConfig(
            arch="looped_moe", vocab_size=vocab_size, d_model=64, n_heads=4, n_kv_heads=2,
            d_ff=128, n_prelude=1, n_core=1, n_coda=1, num_loops=3,
            use_moe=True, num_shared_experts=1, num_routed_experts=4, top_k_experts=2, moe_d_ff=64,
            relaxed_lora_rank=4,
        ),
        "smoke_extractor": PocketConfig(
            arch="looped", task_head="extractor", vocab_size=vocab_size, d_model=64, n_heads=4, n_kv_heads=2,
            d_ff=128, n_prelude=1, n_core=1, n_coda=1, num_loops=3,
        ),

        # ~2M iso-parameter tier (target: 2.00M ± 5%, i.e., 1.90M - 2.10M)
        "dense_2m": PocketConfig(
            arch="dense", vocab_size=vocab_size, d_model=192, n_heads=6, n_kv_heads=2,
            d_ff=400, n_layers=6, use_prefix_lm=True, use_qk_norm=True,
        ),
        "looped_2m": PocketConfig(
            arch="looped", vocab_size=vocab_size, d_model=224, n_heads=8, n_kv_heads=2,
            d_ff=496, n_prelude=1, n_core=2, n_coda=1, num_loops=4,
            use_loop_embed=True, use_input_injection=True,
        ),
        "extractor_2m": PocketConfig(
            arch="dense", task_head="extractor", vocab_size=vocab_size, d_model=192, n_heads=6, n_kv_heads=2,
            d_ff=400, n_layers=6, use_prefix_lm=True, use_qk_norm=True,
        ),
        "looped_extractor_2m": PocketConfig(
            arch="looped", task_head="extractor", vocab_size=vocab_size, d_model=224, n_heads=8, n_kv_heads=2,
            d_ff=496, n_prelude=1, n_core=2, n_coda=1, num_loops=4,
            use_loop_embed=True, use_input_injection=True,
        ),

        # ~5M iso-parameter tier (target: 5.00M ± 5%, i.e., 4.75M - 5.25M; unconfounded toggles)
        "dense_5m": PocketConfig(
            arch="dense", vocab_size=vocab_size, d_model=256, n_heads=8, n_kv_heads=2,
            d_ff=592, n_layers=8, use_prefix_lm=True, use_qk_norm=True,
        ),
        "looped_5m": PocketConfig(
            arch="looped", vocab_size=vocab_size, d_model=320, n_heads=8, n_kv_heads=2,
            d_ff=960, n_prelude=1, n_core=2, n_coda=1, num_loops=4,
            use_loop_embed=True, use_input_injection=True, relaxed_lora_rank=0,
        ),
        "relaxed_recursive_5m": PocketConfig(
            arch="looped", vocab_size=vocab_size, d_model=320, n_heads=8, n_kv_heads=2,
            d_ff=944, n_prelude=1, n_core=2, n_coda=1, num_loops=4,
            use_loop_embed=True, use_input_injection=True, relaxed_lora_rank=16,
        ),
        "moe_5m": PocketConfig(
            arch="moe", vocab_size=vocab_size, d_model=192, n_heads=6, n_kv_heads=2,
            d_ff=400, n_layers=6, use_moe=True,
            num_shared_experts=1, num_routed_experts=8, top_k_experts=2, moe_d_ff=140,
        ),
        "looped_moe_5m": PocketConfig(
            arch="looped_moe", vocab_size=vocab_size, d_model=256, n_heads=8, n_kv_heads=2,
            d_ff=640, n_prelude=1, n_core=2, n_coda=1, num_loops=4,
            use_moe=True, num_shared_experts=1, num_routed_experts=8, top_k_experts=2, moe_d_ff=232,
            relaxed_lora_rank=0,
        ),
        "bitnet_looped_5m": PocketConfig(
            arch="looped", vocab_size=vocab_size, d_model=320, n_heads=8, n_kv_heads=2,
            d_ff=960, n_prelude=1, n_core=2, n_coda=1, num_loops=4,
            use_loop_embed=True, use_input_injection=True, use_bitnet=True, use_gated_v=False,
        ),
        "extractor_5m": PocketConfig(
            arch="dense", task_head="extractor", vocab_size=vocab_size, d_model=256, n_heads=8, n_kv_heads=2,
            d_ff=592, n_layers=8, use_prefix_lm=True, use_qk_norm=True,
        ),
        "looped_extractor_5m": PocketConfig(
            arch="looped", task_head="extractor", vocab_size=vocab_size, d_model=320, n_heads=8, n_kv_heads=2,
            d_ff=960, n_prelude=1, n_core=2, n_coda=1, num_loops=4,
            use_loop_embed=True, use_input_injection=True,
        ),

        # ~15M iso-parameter scaling tier (target: 15.00M ± 5%, i.e., 14.25M - 15.75M)
        "dense_15m": PocketConfig(
            arch="dense", vocab_size=vocab_size, d_model=384, n_heads=8, n_kv_heads=2,
            d_ff=976, n_layers=10, use_prefix_lm=True, use_qk_norm=True,
        ),
        "looped_moe_15m": PocketConfig(
            arch="looped_moe", vocab_size=vocab_size, d_model=384, n_heads=8, n_kv_heads=2,
            d_ff=1024, n_prelude=1, n_core=2, n_coda=1, num_loops=6,
            use_moe=True, num_shared_experts=1, num_routed_experts=8, top_k_experts=2, moe_d_ff=520,
            relaxed_lora_rank=0,
        ),
    }
    if name not in presets:
        raise ValueError(f"Unknown preset {name!r}. Available: {sorted(presets)}")
    return presets[name]
