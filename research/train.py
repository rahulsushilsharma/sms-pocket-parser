#!/usr/bin/env python3
"""Unified trainer for SMS Pocket Parser small-transformer architecture research.

Supports both PocketTransformer (Prefix-LM / causal generative) and PocketExtractor (1-pass bidirectional
classification + span pointers), warmup + cosine LR scheduling for AdamW & Muon, template-disjoint validation
with best-checkpoint selection, stochastic loop jitter, deep supervision, and optional KD data mixing.

Examples:
    # Fast local CPU smoke run (auto-generates in-memory synthetic rows via tools/synth.py; never touches public_bench):
    python3 research/train.py --preset smoke_tiny --smoke --steps 15 --optim muon --out out/research/smoke

    # 1-pass bidirectional extractor smoke run:
    python3 research/train.py --preset smoke_extractor --smoke --steps 15 --optim muon --out out/research/smoke_ext

    # Full GPU run with OOD template-disjoint validation & best-checkpoint selection:
    python3 research/train.py --preset looped_moe_5m --train out/splits/train_research.jsonl \\
        --val out/splits/val_unseen_tpl.jsonl --epochs 25 --bs 32 --optim muon --out out/research/looped_moe_5m
"""
import argparse
import copy
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from ft_eval import TRAINED, norm, parse, snap  # noqa: E402
from templates import skeleton  # noqa: E402
import synth  # noqa: E402
from research.arch.config import DEFAULT_BANKS, PocketConfig, make_preset  # noqa: E402
from research.arch.models import (  # noqa: E402
    PocketExtractor,
    augment_bank_row,
    build_model,
    decode_compact_target,
    encode_extractor_example,
    format_target,
)
from research.arch.optim import build_optimizer, cosine_warmup_scale  # noqa: E402
from research.arch.tokenizer import ByteTokenizer, CompactBPETokenizer  # noqa: E402


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT).decode().strip()
    except Exception:
        return "unknown"


def generate_smoke_rows(n: int = 96, seed: int = 0) -> list[dict]:
    """Generate clean in-memory synthetic rows via tools/synth.py (never touches blind bench/public_bench.jsonl)."""
    rnd = random.Random(seed)
    rows = []
    for i in range(n):
        t = synth.TEMPLATES[i % len(synth.TEMPLATES)]
        body, lab = synth.make(rnd, t)
        rows.append({"body": body, "label": lab})
    return rows


def load_rows(path: Path | None, smoke: bool, seed: int = 0) -> list[dict]:
    if path and path.exists():
        return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if smoke:
        return generate_smoke_rows(n=96, seed=seed)
    raise FileNotFoundError(f"Training file not found: {path}")


def split_template_val(rows: list[dict], val_frac: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Template-disjoint automatic validation split grouped by skeleton(body)."""
    if val_frac <= 0.0 or len(rows) < 20:
        return rows, []
    by_skel: dict[str, list[dict]] = {}
    for r in rows:
        by_skel.setdefault(skeleton(r["body"]), []).append(r)
    skels = sorted(by_skel.keys())
    rnd = random.Random(seed)
    rnd.shuffle(skels)
    n_val_skels = max(1, int(round(len(skels) * val_frac)))
    val_skels = set(skels[:n_val_skels])
    tr, va = [], []
    for sk, grp in by_skel.items():
        (va if sk in val_skels else tr).extend(grp)
    if not tr:
        return rows, []
    return tr, va


def encode_lm_dataset(rows: list[dict], tok, max_len: int, compact: bool) -> list[tuple[list[int], list[int], int]]:
    encoded = []
    for r in rows:
        p = tok.encode_prompt(r["body"])
        t = tok.encode_target(format_target(r["label"], compact=compact))
        ids = (p + t)[:max_len]
        labs = ([-100] * len(p) + t)[:max_len]
        encoded.append((ids, labs, min(len(p), max_len)))
    return encoded


def collate_lm(batch: list[tuple[list[int], list[int], int]], pad_id: int, device: str):
    L = max(len(x) for x, _, _ in batch)
    ids = torch.tensor([x + [pad_id] * (L - len(x)) for x, _, _ in batch], dtype=torch.long, device=device)
    labs = torch.tensor([y + [-100] * (L - len(y)) for _, y, _ in batch], dtype=torch.long, device=device)
    plens = torch.tensor([p for _, _, p in batch], dtype=torch.long, device=device)
    vmask = ids != pad_id
    return ids, labs, plens, vmask


def encode_extractor_dataset(rows: list[dict], tok, cfg: PocketConfig) -> list[dict]:
    return [encode_extractor_example(r["body"], r["label"], tok, cfg) for r in rows]


def collate_extractor(batch: list[dict], pad_id: int, device: str):
    L = max(len(x["input_ids"]) for x in batch)
    ids = torch.tensor([x["input_ids"] + [pad_id] * (L - len(x["input_ids"])) for x in batch], dtype=torch.long, device=device)
    vmask = ids != pad_id
    targets = {
        "kind": torch.tensor([x["kind"] for x in batch], dtype=torch.long, device=device),
        "direction": torch.tensor([x["direction"] for x in batch], dtype=torch.long, device=device),
        "bank": torch.tensor([x["bank"] for x in batch], dtype=torch.long, device=device),
        "amount_s": torch.tensor([x["amount_span"][0] for x in batch], dtype=torch.long, device=device),
        "amount_e": torch.tensor([x["amount_span"][1] for x in batch], dtype=torch.long, device=device),
        "last4_s": torch.tensor([x["last4_span"][0] for x in batch], dtype=torch.long, device=device),
        "last4_e": torch.tensor([x["last4_span"][1] for x in batch], dtype=torch.long, device=device),
        "merchant_s": torch.tensor([x["merchant_span"][0] for x in batch], dtype=torch.long, device=device),
        "merchant_e": torch.tensor([x["merchant_span"][1] for x in batch], dtype=torch.long, device=device),
        "bank_s": torch.tensor([x["bank_span"][0] for x in batch], dtype=torch.long, device=device),
        "bank_e": torch.tensor([x["bank_span"][1] for x in batch], dtype=torch.long, device=device),
    }
    return ids, vmask, targets


def make_length_bucketed_batches(data: list, bs: int, is_extractor: bool, shuffle: bool = True) -> list[list]:
    """Group similarly-sized SMS into mini-batches (5-10x faster & lower VRAM than random padding to 600 bytes)."""
    def _seq_len(item) -> int:
        return len(item["input_ids"]) if is_extractor else len(item[0])

    if shuffle:
        keyed = [(_seq_len(x) + random.randint(0, 24), random.random(), x) for x in data]
        keyed.sort(key=lambda t: (t[0], t[1]))
        ordered = [t[2] for t in keyed]
    else:
        ordered = sorted(data, key=_seq_len)

    batches = [ordered[i:i + bs] for i in range(0, len(ordered), bs)]
    if shuffle:
        random.shuffle(batches)
    return batches


@torch.no_grad()
def eval_val_loss(model, val_data, bs: int, pad_id: int, device: str, use_bf16: bool, is_extractor: bool) -> float:
    if not val_data:
        return float("nan")
    model.eval()
    tot, n = 0.0, 0
    for batch in make_length_bucketed_batches(val_data, bs, is_extractor, shuffle=False):
        with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
            if is_extractor:
                ids, vmask, targets = collate_extractor(batch, pad_id, device)
                loss = model(ids, valid_mask=vmask, targets=targets)["loss"]
            else:
                ids, labs, plens, vmask = collate_lm(batch, pad_id, device)
                loss = model(ids, labels=labs, prefix_lens=plens, valid_mask=vmask)["loss"]
        tot += float(loss.item()) * len(batch)
        n += len(batch)
    return tot / max(1, n)


@torch.no_grad()
def eval_val_exact(
    model, cfg: PocketConfig, tok, val_rows: list[dict], device: str, use_bf16: bool,
    is_extractor: bool, max_rows: int = 1638, bs: int = 64,
) -> tuple[float, int, int]:
    """Compute exact-match accuracy & DROP false positives on val_rows for true task-metric checkpoint selection."""
    if not val_rows:
        return 0.0, 0, 0
    model.eval()
    sub = val_rows[:max_rows]
    exact = drops = fp = 0
    if is_extractor:
        with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
            for i in range(0, len(sub), bs):
                chunk = sub[i:i + bs]
                preds = model.predict_batch([r["body"] for r in chunk], tok)
                for r, got in zip(chunk, preds):
                    if isinstance(got.get("merchant"), str) and got["merchant"]:
                        got["merchant"] = snap(got["merchant"], r["body"])
                    w, g = norm(r["label"]), norm(got)
                    exact += int(all(w[f] == g[f] for f in TRAINED))
                    drops += int(w["kind"] == "DROP")
                    fp += int(w["kind"] == "DROP" and g["kind"] != "DROP")
    else:
        order = sorted(range(len(sub)), key=lambda idx: len(sub[idx]["body"]))
        eval_bs = 1 if (cfg.mod_capacity < 1.0 or device == "cpu") else min(bs, 32)
        with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
            for i in range(0, len(order), eval_bs):
                c_idx = order[i:i + eval_bs]
                chunk = [sub[idx] for idx in c_idx]
                prompts = [tok.encode_prompt(r["body"]) for r in chunk]
                max_p = max(len(p) for p in prompts)
                padded = [[tok.pad_id] * (max_p - len(p)) + p for p in prompts]
                x = torch.tensor(padded, dtype=torch.long, device=device)
                outs = model.generate(x, max_new_tokens=256, eos_token_id=tok.eos_id, use_cache=True).tolist()
                for r, seq in zip(chunk, outs):
                    gen = seq[max_p:]
                    if tok.eos_id in gen:
                        gen = gen[:gen.index(tok.eos_id) + 1]
                    txt = tok.decode(gen)
                    if cfg.compact_target:
                        got = decode_compact_target(txt)
                        if isinstance(got.get("merchant"), str) and got["merchant"]:
                            got["merchant"] = snap(got["merchant"], r["body"])
                    else:
                        got = parse(txt, r["body"])
                    w, g = norm(r["label"]), norm(got)
                    exact += int(all(w[f] == g[f] for f in TRAINED))
                    drops += int(w["kind"] == "DROP")
                    fp += int(w["kind"] == "DROP" and g["kind"] != "DROP")
    return exact / len(sub), fp, drops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="dense_5m", help="Config preset name from research/arch/config.py")
    ap.add_argument("--train", type=Path, default=None, help="Path to train.jsonl")
    ap.add_argument("--val", type=Path, default=None, help="Optional validation JSONL (recommended: val_unseen_tpl.jsonl)")
    ap.add_argument("--val-frac", type=float, default=0.08, help="Auto template-disjoint val fraction when --val is omitted")
    ap.add_argument("--kd-data", type=Path, default=None, help="Optional teacher-generated sequence-KD JSONL mixed into train")
    ap.add_argument("--out", type=Path, required=True, help="Output checkpoint directory")
    ap.add_argument("--tokenizer", choices=["byte", "bpe"], default="byte")
    ap.add_argument("--bpe-vocab", type=int, default=1024)
    ap.add_argument("--optim", choices=["adamw", "muon"], default="muon")
    ap.add_argument("--scheduler", choices=["cosine", "constant"], default="cosine")
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--steps", type=int, default=None, help="Optional hard cap on optimizer steps")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--dropout", type=float, default=None, help="Override dropout probability (e.g. 0.1)")
    ap.add_argument("--label-smoothing", type=float, default=0.05, help="Label smoothing for OOD calibration")
    ap.add_argument("--bank-aug-prob", type=float, default=0.0, help="Per-epoch synthetic unseen-bank substitution prob (e.g. 0.35)")
    ap.add_argument("--val-exact-every", type=int, default=3, help="Evaluate LM exact-match on val every N epochs (extractors run every epoch)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="Quick local CPU smoke test mode (in-memory synth data)")

    # Micro-architecture & training objective overrides
    ap.add_argument("--task-head", choices=["lm", "extractor"], default=None)
    ap.add_argument("--loops", type=int, default=None)
    ap.add_argument("--loop-jitter", action="store_true", help="Stochastic loop depth sampling during training for test-time scaling")
    ap.add_argument("--relaxed-lora-rank", type=int, default=None)
    ap.add_argument("--diff-attn", action="store_true")
    ap.add_argument("--gated-v", action="store_true")
    ap.add_argument("--bitnet", action="store_true")
    ap.add_argument("--mod-capacity", type=float, default=None)
    ap.add_argument("--residual-type", choices=["standard", "mhc", "attnres"], default=None)
    ap.add_argument("--causal-only", action="store_true", help="Disable Prefix-LM bidirectional SMS attention")
    ap.add_argument("--mtp-heads", type=int, default=None)
    ap.add_argument("--deep-sup", type=float, default=None, help="Auxiliary intermediate-loop coda loss weight (e.g. 0.2)")
    ap.add_argument("--compact-target", action="store_true", help="Use compact positional target instead of verbose JSON")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    all_rows = load_rows(args.train, args.smoke, seed=args.seed)
    if args.val and args.val.exists():
        train_rows = all_rows
        val_rows = [json.loads(l) for l in open(args.val, encoding="utf-8") if l.strip()]
    else:
        train_rows, val_rows = split_template_val(all_rows, args.val_frac, seed=args.seed)

    if args.kd_data and args.kd_data.exists():
        kd_rows = [json.loads(l) for l in open(args.kd_data, encoding="utf-8") if l.strip()]
        train_rows = train_rows + kd_rows
        print(f"Mixed {len(kd_rows)} teacher KD rows into train (total train={len(train_rows)})")

    cfg = make_preset(args.preset)
    if args.task_head is not None:
        cfg.task_head = args.task_head
    if args.loops is not None:
        cfg.num_loops = args.loops
    if args.loop_jitter:
        cfg.loop_slots = max(cfg.num_loops + 2, cfg.effective_loop_slots())
    if args.relaxed_lora_rank is not None:
        cfg.relaxed_lora_rank = args.relaxed_lora_rank
    if args.diff_attn:
        cfg.use_diff_attn = True
    if args.gated_v:
        cfg.use_gated_v = True
    if args.bitnet:
        cfg.use_bitnet = True
    if args.mod_capacity is not None:
        cfg.mod_capacity = args.mod_capacity
    if args.residual_type is not None:
        cfg.residual_type = args.residual_type
    if args.causal_only:
        cfg.use_prefix_lm = False
    if args.mtp_heads is not None:
        cfg.mtp_heads = args.mtp_heads
    if args.deep_sup is not None:
        cfg.deep_supervision_weight = args.deep_sup
    if args.compact_target:
        cfg.compact_target = True
    if args.dropout is not None:
        cfg.dropout = args.dropout

    if args.tokenizer == "byte":
        tok = ByteTokenizer()
    else:
        corpus = [r["body"][:600] + "\n" + format_target(r["label"], compact=cfg.compact_target) for r in train_rows[:6000]]
        tok = CompactBPETokenizer.train(corpus, vocab_size=args.bpe_vocab)
    cfg.vocab_size = tok.vocab_size

    # Expand extractor bank_vocab with any additional bank codes seen in train_rows
    if cfg.task_head == "extractor":
        known = list(DEFAULT_BANKS)
        seen_banks = set(known)
        for r in train_rows:
            bk = (r["label"].get("bank") or "").upper().replace("BANK", "").strip()
            bk = bk.split()[0] if bk else ""
            if bk and bk not in seen_banks:
                known.insert(-1, bk)  # keep OTHER last
                seen_banks.add(bk)
        cfg.bank_vocab = known

    model = build_model(cfg).to(device)
    is_extractor = isinstance(model, PocketExtractor)

    if is_extractor:
        train_data = encode_extractor_dataset(train_rows, tok, cfg)
        val_data = encode_extractor_dataset(val_rows, tok, cfg)
        mean_p = int(round(sum(len(x["input_ids"]) for x in train_data) / max(1, len(train_data))))
        mean_g = 0
    else:
        train_data = encode_lm_dataset(train_rows, tok, cfg.max_seq_len, compact=cfg.compact_target)
        val_data = encode_lm_dataset(val_rows, tok, cfg.max_seq_len, compact=cfg.compact_target)
        mean_p = int(round(sum(p for _, _, p in train_data) / max(1, len(train_data))))
        mean_g = int(round(sum(len(x) - p for x, _, p in train_data) / max(1, len(train_data))))

    stats = model.profile_stats(prompt_len=mean_p, gen_len=mean_g)
    print(
        f"Model preset={args.preset} arch={cfg.arch} head={cfg.task_head} tok={tok.kind}({tok.vocab_size}) "
        f"device={device} total={stats['total_params']/1e6:.2f}M active={stats['active_params']/1e6:.2f}M "
        f"flops/sms={stats['flops_per_sms']/1e6:.1f}M (P={mean_p}, G={mean_g}) "
        f"train={len(train_data)} val={len(val_data)}"
    )

    opt = build_optimizer(model, name=args.optim, lr=args.lr, weight_decay=args.wd)
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    steps_per_epoch = max(1, (len(train_data) + args.bs - 1) // args.bs)
    total_steps = args.steps if args.steps else args.epochs * steps_per_epoch

    step = 0
    losses = []
    best_val_loss = float("inf")
    best_val_exact = -1.0
    best_state = None
    t0 = time.time()

    for ep in range(args.epochs):
        model.train()
        ep_loss, nb = 0.0, 0
        if args.bank_aug_prob > 0.0:
            aug_rnd = random.Random(args.seed * 10007 + ep * 97 + 13)
            ep_data = []
            for base_item, raw_row in zip(train_data, train_rows):
                aug_row = augment_bank_row(raw_row, aug_rnd, prob=args.bank_aug_prob)
                if aug_row is raw_row:
                    ep_data.append(base_item)
                elif is_extractor:
                    ep_data.append(encode_extractor_example(aug_row["body"], aug_row["label"], tok, cfg))
                else:
                    p = tok.encode_prompt(aug_row["body"])
                    t = tok.encode_target(format_target(aug_row["label"], compact=cfg.compact_target))
                    ids_l = (p + t)[:cfg.max_seq_len]
                    labs_l = ([-100] * len(p) + t)[:cfg.max_seq_len]
                    ep_data.append((ids_l, labs_l, min(len(p), cfg.max_seq_len)))
        else:
            ep_data = train_data
        for batch in make_length_bucketed_batches(ep_data, args.bs, is_extractor, shuffle=True):
            if args.scheduler == "cosine":
                scale = cosine_warmup_scale(step, total_steps, args.warmup_frac, args.min_lr_ratio)
                opt.set_lr_scale(scale)

            train_loops = None
            if args.loop_jitter and model.is_looped:
                lo = max(2, cfg.num_loops - 1)
                hi = min(cfg.loop_slots, cfg.num_loops + 2)
                train_loops = random.randint(lo, hi)

            opt.zero_grad()
            with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
                if is_extractor:
                    ids, vmask, targets = collate_extractor(batch, tok.pad_id, device)
                    loss = model(ids, valid_mask=vmask, targets=targets, num_loops=train_loops,
                                 label_smoothing=args.label_smoothing)["loss"]
                else:
                    ids, labs, plens, vmask = collate_lm(batch, tok.pad_id, device)
                    loss = model(ids, labels=labs, prefix_lens=plens, valid_mask=vmask, num_loops=train_loops,
                                 label_smoothing=args.label_smoothing)["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            lv = float(loss.item())
            ep_loss += lv
            losses.append(lv)
            nb += 1
            step += 1
            if args.steps and step >= args.steps:
                break

        val_loss = eval_val_loss(model, val_data, args.bs, tok.pad_id, device, use_bf16, is_extractor)
        val_str = f" | val_loss {val_loss:.4f}" if val_data else ""
        is_last = (ep == args.epochs - 1) or bool(args.steps and step >= args.steps)
        run_exact = bool(val_rows) and not args.smoke and (
            is_extractor or is_last or ((ep + 1) % max(1, args.val_exact_every) == 0)
        )
        if run_exact:
            max_r = len(val_rows) if is_extractor else min(300, len(val_rows))
            vex, vfp, vdr = eval_val_exact(model, cfg, tok, val_rows, device, use_bf16, is_extractor, max_rows=max_r)
            val_str += f" | val_exact {vex*100:.2f}% (fp {vfp}/{vdr})"
            if vex > best_val_exact or (vex == best_val_exact and val_loss < best_val_loss):
                best_val_exact = vex
                best_val_loss = min(best_val_loss, val_loss)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                val_str += " *"
        elif val_data and best_val_exact < 0 and val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            val_str += " *"

        print(
            f"epoch {ep + 1:2d} | step {step:5d} | train_loss {ep_loss / max(1, nb):.4f}"
            f"{val_str} | elapsed {time.time() - t0:.1f}s",
            flush=True,
        )
        if args.steps and step >= args.steps:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save(args.out / "tokenizer.json")
    meta = {
        "preset": args.preset,
        "arch": cfg.arch,
        "task_head": cfg.task_head,
        "tokenizer": tok.kind,
        "vocab_size": tok.vocab_size,
        "optimizer": args.optim,
        "scheduler": args.scheduler,
        "lr": args.lr,
        "dropout": cfg.dropout,
        "label_smoothing": args.label_smoothing,
        "bank_aug_prob": args.bank_aug_prob,
        "seed": args.seed,
        "epochs": args.epochs,
        "steps": step,
        "train_rows": len(train_data),
        "val_rows": len(val_data),
        "final_train_loss": losses[-1] if losses else None,
        "best_val_loss": None if best_state is None else round(best_val_loss, 5),
        "best_val_exact": None if best_val_exact < 0 else round(best_val_exact, 4),
        "stats": stats,
        "git_commit": git_rev(),
    }
    (args.out / "train_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Saved checkpoint -> {args.out}")


if __name__ == "__main__":
    main()
