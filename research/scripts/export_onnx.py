#!/usr/bin/env python3
"""Export trained PocketExtractor (1-pass) or PocketTransformer checkpoints to ONNX + optional INT8 & ORT benchmark.

Provides a concrete on-device deployment path (ONNX -> ONNX Runtime Mobile / LiteRT / MNN-convert)
for custom architectures not supported by MNN's HuggingFace-only `llmexport.py`.

Usage:
    ~/.venvs/pocketdec/bin/python research/scripts/export_onnx.py \
        --checkpoint out/research/smoke_ext \
        --out out/research/smoke_ext/model.onnx \
        [--quantize-int8] [--bench-ort 50]
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.arch.models import PocketExtractor, load_model  # noqa: E402


class _ExtractorOnnxWrapper(nn.Module):
    def __init__(self, model: PocketExtractor, num_loops: int | None = None):
        super().__init__()
        self.model = model
        self.num_loops = num_loops

    def forward(self, input_ids: torch.Tensor):
        out = self.model(input_ids, num_loops=self.num_loops)
        return out["kind_logits"], out["dir_logits"], out["bank_logits"], out["span_logits"]


class _LmOnnxWrapper(nn.Module):
    def __init__(self, model, num_loops: int | None = None):
        super().__init__()
        self.model = model
        self.num_loops = num_loops

    def forward(self, input_ids: torch.Tensor, prefix_lens: torch.Tensor):
        out = self.model(input_ids, prefix_lens=prefix_lens, num_loops=self.num_loops)
        return out["logits"]


def export_checkpoint(
    ckpt_dir: Path,
    out_path: Path,
    seq_len: int = 128,
    loops: int | None = None,
    quantize_int8: bool = False,
    bench_ort: int = 0,
):
    model, cfg = load_model(ckpt_dir, map_location="cpu")
    model.eval()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    is_ext = isinstance(model, PocketExtractor)
    dummy_ids = torch.randint(4, cfg.vocab_size, (1, seq_len), dtype=torch.long)

    if is_ext:
        wrapper = _ExtractorOnnxWrapper(model, num_loops=loops)
        inputs = (dummy_ids,)
        in_names = ["input_ids"]
        out_names = ["kind_logits", "dir_logits", "bank_logits", "span_logits"]
        dyn = {
            "input_ids": {0: "batch", 1: "seq"},
            "kind_logits": {0: "batch"},
            "dir_logits": {0: "batch"},
            "bank_logits": {0: "batch"},
            "span_logits": {0: "batch", 1: "seq"},
        }
    else:
        wrapper = _LmOnnxWrapper(model, num_loops=loops)
        dummy_plen = torch.tensor([seq_len // 2], dtype=torch.long)
        inputs = (dummy_ids, dummy_plen)
        in_names = ["input_ids", "prefix_lens"]
        out_names = ["logits"]
        dyn = {
            "input_ids": {0: "batch", 1: "seq"},
            "prefix_lens": {0: "batch"},
            "logits": {0: "batch", 1: "seq"},
        }

    exported_dynamo = False
    if is_ext:
        try:
            seq_dim = torch.export.Dim("seq", min=4, max=cfg.max_seq_len)
            ep = torch.onnx.export(
                wrapper, inputs, dynamo=True,
                input_names=in_names, output_names=out_names,
                dynamic_shapes={"input_ids": {1: seq_dim}},
            )
            ep.save(str(out_path))
            exported_dynamo = True
        except Exception:
            exported_dynamo = False

    if not exported_dynamo:
        torch.onnx.export(
            wrapper,
            inputs,
            str(out_path),
            input_names=in_names,
            output_names=out_names,
            dynamic_axes=dyn,
            opset_version=17,
            dynamo=False,
        )
    fp32_mb = out_path.stat().st_size / (1024 ** 2)
    print(f"Exported ONNX ({'extractor' if is_ext else 'lm'}, dynamo={exported_dynamo}) -> {out_path} ({fp32_mb:.2f} MB)")

    final_onnx = out_path
    if quantize_int8:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic
            from onnxruntime.quantization.shape_inference import quant_pre_process
        except ImportError as e:
            raise SystemExit(f"Install onnxruntime to use --quantize-int8: {e}")
        prep_path = out_path.with_suffix(".prep.onnx")
        q_path = out_path.with_suffix(".int8.onnx")
        quant_pre_process(str(out_path), str(prep_path), skip_symbolic_shape=True)
        # Restrict dynamic quantization to MatMul weights for clean RMSNorm/Cast graph validity
        quantize_dynamic(str(prep_path), str(q_path), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"])
        prep_path.unlink(missing_ok=True)
        int8_mb = q_path.stat().st_size / (1024 ** 2)
        print(f"Quantized INT8 ONNX -> {q_path} ({int8_mb:.2f} MB)")
        final_onnx = q_path

    if bench_ort > 0:
        try:
            import numpy as np
            import onnxruntime as ort
        except ImportError as e:
            raise SystemExit(f"Install onnxruntime to use --bench-ort: {e}")
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 4
        sess = ort.InferenceSession(str(final_onnx), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        feed = {"input_ids": dummy_ids.numpy().astype(np.int64)}
        if not is_ext:
            feed["prefix_lens"] = np.array([seq_len // 2], dtype=np.int64)
        for _ in range(5):
            sess.run(None, feed)
        times = []
        for _ in range(bench_ort):
            t0 = time.perf_counter()
            sess.run(None, feed)
            times.append((time.perf_counter() - t0) * 1000.0)
        times.sort()
        print(
            f"ORT CPU (4 threads, seq={seq_len}, n={bench_ort}): "
            f"mean={statistics.mean(times):.2f}ms p50={times[len(times)//2]:.2f}ms p90={times[int(0.9*len(times))]:.2f}ms"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--loops", type=int, default=None)
    ap.add_argument("--quantize-int8", action="store_true")
    ap.add_argument("--bench-ort", type=int, default=0)
    args = ap.parse_args()
    export_checkpoint(args.checkpoint, args.out, args.seq_len, args.loops, args.quantize_int8, args.bench_ort)


if __name__ == "__main__":
    main()
