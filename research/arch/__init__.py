"""Modular small-transformer architecture lab for SMS Pocket Parser research."""
from .config import DIRECTIONS, KINDS, PocketConfig, make_preset
from .models import (
    PocketExtractor,
    PocketTransformer,
    build_model,
    decode_compact_target,
    encode_extractor_example,
    format_target,
    load_model,
)
from .optim import HybridOptimizer, Muon, build_optimizer, cosine_warmup_scale, is_muon_param
from .tokenizer import ByteTokenizer, CompactBPETokenizer, load_tokenizer

__all__ = [
    "KINDS",
    "DIRECTIONS",
    "PocketConfig",
    "make_preset",
    "PocketTransformer",
    "PocketExtractor",
    "build_model",
    "load_model",
    "format_target",
    "decode_compact_target",
    "encode_extractor_example",
    "ByteTokenizer",
    "CompactBPETokenizer",
    "load_tokenizer",
    "Muon",
    "HybridOptimizer",
    "build_optimizer",
    "cosine_warmup_scale",
    "is_muon_param",
]
