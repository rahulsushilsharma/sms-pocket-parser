#!/usr/bin/env python3
"""Unified evaluation & Pareto-profiling harness for SMS Pocket Parser research.

Scores any PocketTransformer or PocketExtractor checkpoint on any labelled JSONL using the exact
norm/parse/snap/score logic from tools/ft_eval.py. Uses KV-cached decoding, tokenizer-accurate FLOP
profiling, proper CUDA synchronization, and separate CPU vs GPU latency reporting.

Usage:
    ~/.venvs/pocketdec/bin/python research/eval/benchmark.py \
        --checkpoint out/research/smoke \
        --set bench/public_bench.jsonl \
        [--limit 300] [--loops 4] [--loop-cd-alpha 0.25] [--max-new-tokens 256] [--name my_run]
"""
import argparse
import json
import random
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from ft_eval import TRAINED, norm, parse, score, snap  # noqa: E402

BASELINES_PATH = ROOT / "research/baselines.json"
RESULTS_JSONL = ROOT / "research/results/results.jsonl"
LEADERBOARD_MD = ROOT / "research/results/leaderboard.md"


def bootstrap_ci(hits: list[int], n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    if not hits:
        return 0.0, 0.0
    rnd = random.Random(seed)
    n = len(hits)
    means = sorted(sum(hits[rnd.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return round(means[int(0.025 * n_boot)], 4), round(means[int(0.975 * n_boot)], 4)


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return round(s[min(len(s) - 1, int(q * len(s)))], 2)


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT).decode().strip()
    except Exception:
        return "unknown"


def render_leaderboard():
    baseline = json.loads(BASELINES_PATH.read_text(encoding="utf-8"))
    rows = []
    if RESULTS_JSONL.exists():
        rows = [json.loads(l) for l in RESULTS_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]

    lines = [
        "# SMS Pocket Parser — Architecture Research Leaderboard",
        "",
        "All models are scored with exact `tools/ft_eval.py` normalization + merchant snapping.",
        "Always inspect **template-disjoint (`test_unseen_tpl`)** and **bank-disjoint (`test_holdout_bank`)** splits alongside `public_bench.jsonl` (which shares 97% of its synthetic template skeletons with `train.jsonl`).",
        "",
        "| Run / Model | Split | Arch / Head | Total Params | Active Params | Est. Int4 MB | FLOPs/SMS (M) | Exact (%) | 95% CI | Kind (%) | Drop FP | CPU p50 (ms) |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|",
        (
            f"| **{baseline['baseline_name']}** *(Baseline)* | `public_bench` | Dense 0.3B / lm | "
            f"{baseline['params']['total_params']/1e6:.1f}M | {baseline['params']['active_params']/1e6:.1f}M | "
            f"{baseline['params']['disk_mb']:.1f} | — | "
            f"**{baseline['public_bench']['exact']*100:.1f}%** | — | "
            f"{baseline['public_bench']['kind']*100:.1f}% | "
            f"{baseline['public_bench']['drop_fp']}/{baseline['public_bench']['drop_total']} | "
            f"{baseline['public_bench']['latency_ms']['p50']} *(Pixel 8)* |"
        ),
    ]
    for r in sorted(rows, key=lambda x: (x.get("set", ""), -x["exact"], x["active_params"])):
        ci = f"[{r['exact_ci95'][0]*100:.1f}, {r['exact_ci95'][1]*100:.1f}]"
        head = r.get("task_head", "lm")
        cpu_str = f"{r['cpu_ms_p50']:.1f}" if r.get("cpu_ms_p50") is not None else f"— *(GPU {r.get('gpu_ms_p50', 0):.1f})*"
        lines.append(
            f"| {r['name']} | `{r['set'].replace('.jsonl', '')}` | `{r['arch']}/{head}` | "
            f"{r['total_params']/1e6:.2f}M | {r['active_params']/1e6:.2f}M | "
            f"{r['est_int4_mb']:.2f} | {r['flops_per_sms']/1e6:.1f} | "
            f"{r['exact']*100:.1f}% | {ci} | {r['kind']*100:.1f}% | "
            f"{r['drop_fp']}/{r['drop_total']} | {cpu_str} |"
        )
    LEADERBOARD_MD.parent.mkdir(parents=True, exist_ok=True)
    LEADERBOARD_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _sync(device: str):
    import torch
    if device == "cuda":
        torch.cuda.synchronize()


def _predict_row(model, cfg, tok, body: str, device: str, max_new_tokens: int,
                 loops: int | None, loop_cd_alpha: float, use_cache: bool) -> tuple[dict, int, int]:
    import torch
    from research.arch.models import PocketExtractor, decode_compact_target

    if isinstance(model, PocketExtractor):
        p_len = len(tok.encode_prompt(body))
        got = model.predict(body, tok, num_loops=loops)
        if isinstance(got.get("merchant"), str) and got["merchant"]:
            got["merchant"] = snap(got["merchant"], body)
        return got, p_len, 0

    prompt_ids = tok.encode_prompt(body)
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out_ids = model.generate(
        x,
        max_new_tokens=max_new_tokens,
        eos_token_id=tok.eos_id,
        num_loops=loops,
        loop_cd_alpha=loop_cd_alpha,
        use_cache=use_cache,
    )[0].tolist()
    gen_ids = out_ids[len(prompt_ids):]
    gen_text = tok.decode(gen_ids)
    if cfg.compact_target:
        got = decode_compact_target(gen_text)
        if isinstance(got.get("merchant"), str) and got["merchant"]:
            got["merchant"] = snap(got["merchant"], body)
    else:
        got = parse(gen_text, body)
    return got, len(prompt_ids), len(gen_ids)


def _predict_batch(
    model, cfg, tok, bodies: list[str], device: str, max_new_tokens: int,
    loops: int | None, loop_cd_alpha: float, use_cache: bool,
) -> list[tuple[dict, int, int]]:
    import torch
    from research.arch.models import PocketExtractor, decode_compact_target

    if isinstance(model, PocketExtractor):
        preds = model.predict_batch(bodies, tok, num_loops=loops)
        res = []
        for body, got in zip(bodies, preds):
            if isinstance(got.get("merchant"), str) and got["merchant"]:
                got["merchant"] = snap(got["merchant"], body)
            res.append((got, len(tok.encode_prompt(body)), 0))
        return res

    # Left-padded batched autoregressive generation (RoPE is shift-invariant -> exact parity with B=1!)
    if len(bodies) == 1 or cfg.mod_capacity < 1.0:
        return [_predict_row(model, cfg, tok, b, device, max_new_tokens, loops, loop_cd_alpha, use_cache) for b in bodies]

    prompts = [tok.encode_prompt(b) for b in bodies]
    max_p = max(len(p) for p in prompts)
    padded = [[tok.pad_id] * (max_p - len(p)) + p for p in prompts]
    x = torch.tensor(padded, dtype=torch.long, device=device)
    out_ids = model.generate(
        x,
        max_new_tokens=max_new_tokens,
        eos_token_id=tok.eos_id,
        num_loops=loops,
        loop_cd_alpha=loop_cd_alpha,
        use_cache=use_cache,
    ).tolist()

    res = []
    for body, p, full_seq in zip(bodies, prompts, out_ids):
        gen_raw = full_seq[max_p:]
        if tok.eos_id in gen_raw:
            gen_raw = gen_raw[:gen_raw.index(tok.eos_id) + 1]
        gen_text = tok.decode(gen_raw)
        if cfg.compact_target:
            got = decode_compact_target(gen_text)
            if isinstance(got.get("merchant"), str) and got["merchant"]:
                got["merchant"] = snap(got["merchant"], body)
        else:
            got = parse(gen_text, body)
        res.append((got, len(p), len(gen_raw)))
    return res


def evaluate_checkpoint(
    ckpt_dir: Path,
    set_path: Path,
    limit: int | None,
    loops: int | None,
    loop_cd_alpha: float,
    max_new_tokens: int,
    name: str | None,
    show: int,
    log_result: bool,
    device_arg: str = "auto",
    cpu_bench_n: int = 30,
    no_cache: bool = False,
    eval_bs: int = 32,
):
    import torch
    from research.arch.models import load_model
    from research.arch.tokenizer import load_tokenizer

    if device_arg == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = device_arg

    model, cfg = load_model(ckpt_dir, map_location=device)
    model.eval()
    tok = load_tokenizer(ckpt_dir / "tokenizer.json")

    rows = [json.loads(l) for l in open(set_path, encoding="utf-8") if l.strip()]
    if limit:
        rows = rows[:limit]

    pairs = []
    latencies_ms = []
    prompt_lens = []
    gen_lens = []
    hits = []
    ok_fields = {f: 0 for f in TRAINED}
    drops = fp = 0

    bs = eval_bs if (device == "cuda" and eval_bs > 1) else 1
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    # Sort indices by prompt length for tight batch padding, then restore original order
    order = sorted(range(len(rows)), key=lambda idx: len(rows[idx]["body"])) if bs > 1 else list(range(len(rows)))
    preds_by_idx: dict[int, tuple[dict, int, int]] = {}

    with torch.no_grad(), torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
        for i in range(0, len(order), bs):
            chunk_idx = order[i:i + bs]
            chunk_bodies = [rows[idx]["body"] for idx in chunk_idx]
            _sync(device)
            t0 = time.perf_counter()
            outs = _predict_batch(
                model, cfg, tok, chunk_bodies, device, max_new_tokens, loops, loop_cd_alpha, use_cache=not no_cache,
            )
            _sync(device)
            per_item_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(chunk_idx))
            for idx, item in zip(chunk_idx, outs):
                preds_by_idx[idx] = item
                latencies_ms.append(per_item_ms)

    for idx, r in enumerate(rows):
        body = r["body"]
        want = r["label"]
        got, p_len, g_len = preds_by_idx[idx]
        prompt_lens.append(p_len)
        gen_lens.append(g_len)
        pairs.append((body, want, got))

        w, g = norm(want), norm(got)
        bad = [f for f in TRAINED if w[f] != g[f]]
        for f in TRAINED:
            ok_fields[f] += f not in bad
        hits.append(int(not bad))
        drops += int(w["kind"] == "DROP")
        fp += int(w["kind"] == "DROP" and g["kind"] != "DROP")

    # Separate real CPU latency measurement when main eval ran on CUDA (never mislabel CUDA time as CPU!)
    cpu_latencies_ms: list[float] | None = None
    gpu_latencies_ms: list[float] | None = None
    if device == "cpu":
        cpu_latencies_ms = latencies_ms
    else:
        gpu_latencies_ms = latencies_ms
        if cpu_bench_n > 0:
            cpu_model, _ = load_model(ckpt_dir, map_location="cpu")
            cpu_model.eval()
            cpu_latencies_ms = []
            with torch.no_grad():
                for r in rows[:min(cpu_bench_n, len(rows))]:
                    t0 = time.perf_counter()
                    _predict_row(
                        cpu_model, cfg, tok, r["body"], "cpu", max_new_tokens, loops, loop_cd_alpha, use_cache=not no_cache,
                    )
                    cpu_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    exact = score(pairs, TRAINED, show=show)
    n = len(rows)
    ci_low, ci_high = bootstrap_ci(hits)
    mean_p = max(1, int(round(statistics.mean(prompt_lens)))) if prompt_lens else 108
    mean_g = int(round(statistics.mean(gen_lens))) if gen_lens else 0
    stats = model.profile_stats(prompt_len=mean_p, gen_len=mean_g, num_loops=loops)
    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)

    train_meta_path = ckpt_dir / "train_meta.json"
    train_meta = json.loads(train_meta_path.read_text(encoding="utf-8")) if train_meta_path.exists() else {}

    record = {
        "name": name or ckpt_dir.name,
        "arch": cfg.arch,
        "task_head": cfg.task_head,
        "tokenizer": tok.kind,
        "vocab_size": tok.vocab_size,
        "set": set_path.name,
        "n": n,
        "exact": round(exact, 4),
        "exact_ci95": [ci_low, ci_high],
        "kind": round(ok_fields["kind"] / n, 4),
        "fields": {f: round(ok_fields[f] / n, 4) for f in TRAINED},
        "drop_fp": fp,
        "drop_total": drops,
        "total_params": stats["total_params"],
        "active_params": stats["active_params"],
        "embedding_params": stats["embedding_params"],
        "est_fp16_mb": round(stats["total_params"] * 2 / (1024 ** 2), 2),
        "est_int4_mb": round(stats["total_params"] * 0.55 / (1024 ** 2), 2),
        "est_1p58_mb": round(stats["total_params"] * 0.25 / (1024 ** 2), 2),
        "flops_per_sms": stats["flops_per_sms"],
        "linear_flops": stats["linear_flops"],
        "attn_flops": stats["attn_flops"],
        "mean_prompt_tokens": mean_p,
        "mean_gen_tokens": mean_g,
        "cpu_ms_mean": round(statistics.mean(cpu_latencies_ms), 2) if cpu_latencies_ms else None,
        "cpu_ms_p50": pct(cpu_latencies_ms, 0.5) if cpu_latencies_ms else None,
        "cpu_ms_p90": pct(cpu_latencies_ms, 0.9) if cpu_latencies_ms else None,
        "gpu_ms_p50": pct(gpu_latencies_ms, 0.5) if gpu_latencies_ms else None,
        "peak_rss_mb": rss_mb,
        "eval_loops": loops or cfg.num_loops,
        "loop_cd_alpha": loop_cd_alpha,
        "device": device,
        "seed": train_meta.get("seed"),
        "optimizer": train_meta.get("optimizer"),
        "train_rows": train_meta.get("train_rows"),
        "epochs": train_meta.get("epochs"),
        "git_commit": git_rev(),
    }

    print(json.dumps(record, indent=2))
    if log_result:
        RESULTS_JSONL.parent.mkdir(parents=True, exist_ok=True)
        with open(RESULTS_JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        render_leaderboard()
        print(f"Updated {RESULTS_JSONL.relative_to(ROOT)} and {LEADERBOARD_MD.relative_to(ROOT)}")
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="Checkpoint dir containing config.json, model.pt, tokenizer.json")
    ap.add_argument("--set", default=str(ROOT / "bench/public_bench.jsonl"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--loops", type=int, default=None, help="Override recurrent loop count at test time")
    ap.add_argument("--loop-cd-alpha", type=float, default=0.0, help="LoopCD contrastive guidance alpha (e.g. 0.25)")
    ap.add_argument("--max-new-tokens", type=int, default=256, help="Safe default for byte-level JSON targets (up to ~180 bytes)")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--cpu-bench", type=int, default=30, help="Rows to time on CPU when evaluating on CUDA (0 to skip)")
    ap.add_argument("--eval-bs", type=int, default=32, help="Batch size for fast GPU evaluation (CPU always uses B=1)")
    ap.add_argument("--no-cache", action="store_true", help="Disable KV cache during autoregressive generation")
    ap.add_argument("--name", default=None)
    ap.add_argument("--show", type=int, default=10)
    ap.add_argument("--no-log", action="store_true", help="Do not append to results.jsonl / leaderboard.md")
    args = ap.parse_args()
    evaluate_checkpoint(
        Path(args.checkpoint),
        Path(args.set),
        args.limit,
        args.loops,
        args.loop_cd_alpha,
        args.max_new_tokens,
        args.name,
        args.show,
        not args.no_log,
        device_arg=args.device,
        cpu_bench_n=args.cpu_bench,
        no_cache=args.no_cache,
        eval_bs=args.eval_bs,
    )


if __name__ == "__main__":
    main()
