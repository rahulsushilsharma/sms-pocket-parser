#!/usr/bin/env python3
"""Pretrained tiny Hugging Face encoder baseline (BERT-Tiny 4.4M, ELECTRA-Small 13.5M) with identical 1-pass heads.

Provides an apples-to-apples academic control comparing general-purpose English pretraining (WordPiece 30k)
against our scratch-trained domain BPE-1024 PocketExtractor (2.2M & 5.2M) using the exact same classification
and span-pointer heads, synthetic bank augmentation, exact-match checkpointing, and tools/ft_eval.py scoring.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from ft_eval import TRAINED, norm, score, snap  # noqa: E402
from research.arch.config import DEFAULT_BANKS, DIRECTIONS, KINDS  # noqa: E402
from research.arch.models import (  # noqa: E402
    _best_span,
    _find_byte_span_amount,
    _find_byte_span_bank,
    _find_byte_span_last4,
    _find_byte_span_merchant,
    augment_bank_row,
    clean_extracted_bank,
)
from research.arch.optim import cosine_warmup_scale  # noqa: E402
from research.eval.benchmark import RESULTS_JSONL, bootstrap_ci, pct, render_leaderboard  # noqa: E402


def _char_to_byte_offsets(text: str, char_offsets: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Convert HF fast-tokenizer character offsets to UTF-8 byte offsets (handles multi-byte ₹ safely)."""
    c2b = [0] * (len(text) + 1)
    acc = 0
    for i, ch in enumerate(text):
        acc += len(ch.encode("utf-8"))
        c2b[i + 1] = acc
    return [(c2b[min(s, len(text))], c2b[min(e, len(text))]) for s, e in char_offsets]


def _bspan_to_hf_tok_span(byte_offsets: list[tuple[int, int]], bspan: tuple[int, int] | None) -> tuple[int, int]:
    """Map UTF-8 byte span [bs, be) to HF token indices (skipping special tokens with (0, 0) offset)."""
    if not bspan:
        return 0, 0
    bs, be = bspan
    s_tok = e_tok = None
    for i, (ts, te) in enumerate(byte_offsets):
        if ts == 0 and te == 0:
            continue
        if te > bs and ts < be:
            if s_tok is None:
                s_tok = i
            e_tok = i
    return (0, 0) if (s_tok is None or e_tok is None) else (s_tok, e_tok)


def encode_hf_example(body: str, label: dict, hf_tok, bank_vocab: list[str], max_len: int = 256) -> dict:
    text = body[:600]
    enc = hf_tok(text, truncation=True, max_length=max_len, return_offsets_mapping=True)
    input_ids = enc["input_ids"]
    byte_offsets = _char_to_byte_offsets(text, enc["offset_mapping"])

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
        if bank_code in bank_vocab:
            bank_id = bank_vocab.index(bank_code)
        elif "OTHER" in bank_vocab:
            bank_id = bank_vocab.index("OTHER")
        else:
            bank_id = 0
        amt_span = _bspan_to_hf_tok_span(byte_offsets, _find_byte_span_amount(text, label.get("amount")))
        l4_span = _bspan_to_hf_tok_span(byte_offsets, _find_byte_span_last4(text, label.get("last4")))
        mer_span = _bspan_to_hf_tok_span(byte_offsets, _find_byte_span_merchant(text, label.get("merchant")))
        bnk_span = _bspan_to_hf_tok_span(byte_offsets, _find_byte_span_bank(text, bank_code if bank_code != "NONE" else None))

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


class HFExtractor(nn.Module):
    """Pretrained Hugging Face encoder + identical 1-pass PocketExtractor classification & span heads."""

    def __init__(self, model_name: str, bank_vocab: list[str], dropout: float = 0.1):
        super().__init__()
        from transformers import AutoModel, BertModel

        self.model_name = model_name
        self.bank_vocab = list(bank_vocab)
        try:
            self.encoder = AutoModel.from_pretrained(model_name)
        except ValueError:
            self.encoder = BertModel.from_pretrained(model_name)
        D = self.encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.kind_head = nn.Linear(D, len(KINDS))
        self.dir_head = nn.Linear(D, len(DIRECTIONS))
        self.bank_head = nn.Linear(D, len(self.bank_vocab))
        self.span_head = nn.Linear(D, 8)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                targets: dict[str, torch.Tensor] | None = None, label_smoothing: float = 0.0) -> dict:
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        vm = attention_mask.unsqueeze(-1).type_as(h)
        mean_pool = (h * vm).sum(dim=1) / vm.sum(dim=1).clamp(min=1.0)
        seq_repr = self.drop(0.5 * (h[:, 0, :] + mean_pool))

        kind_logits = self.kind_head(seq_repr)
        dir_logits = self.dir_head(seq_repr)
        bank_logits = self.bank_head(seq_repr)
        span_logits = self.span_head(self.drop(h))
        span_logits = span_logits.masked_fill(~attention_mask.bool().unsqueeze(-1), -1e4)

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
            for sk, ek, si, ei in [
                ("amount_s", "amount_e", 0, 1),
                ("last4_s", "last4_e", 2, 3),
                ("merchant_s", "merchant_e", 4, 5),
                ("bank_s", "bank_e", 6, 7),
            ]:
                loss = loss + 0.5 * (
                    F.cross_entropy(span_logits[:, :, si], targets[sk])
                    + F.cross_entropy(span_logits[:, :, ei], targets[ek])
                )
            out["loss"] = loss
        return out

    @torch.no_grad()
    def predict_batch(self, bodies: list[str], hf_tok, max_len: int = 256) -> list[dict]:
        device = next(self.parameters()).device
        texts = [b[:600] for b in bodies]
        enc = hf_tok(texts, truncation=True, max_length=max_len, padding=True, return_offsets_mapping=True, return_tensors="pt")
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)
        out = self.forward(input_ids, attn_mask)
        k_log = out["kind_logits"].cpu()
        d_log = out["dir_logits"].cpu()
        b_log = out["bank_logits"].cpu()
        s_log = out["span_logits"].cpu()
        lens = attn_mask.sum(dim=1).cpu().tolist()
        off_all = enc["offset_mapping"].tolist()

        preds = []
        for i, text in enumerate(texts):
            L = int(lens[i])
            byte_offsets = _char_to_byte_offsets(text, [(a, b) for a, b in off_all[i][:L]])
            body_bytes = text.encode("utf-8", errors="replace")
            kind = KINDS[int(k_log[i].argmax().item())]
            if kind == "DROP":
                preds.append({"kind": "DROP"})
                continue
            direction = DIRECTIONS[int(d_log[i].argmax().item())]
            bank = self.bank_vocab[int(b_log[i].argmax().item())]
            sp = s_log[i]

            def _extract(si: int, ei: int, max_w: int = 64) -> str | None:
                s, e = _best_span(sp[:, si], sp[:, ei], L, max_width=max_w)
                if s == 0 or s >= len(byte_offsets) or e >= len(byte_offsets):
                    return None
                b0, b1 = byte_offsets[s][0], byte_offsets[e][1]
                if b1 <= b0:
                    return None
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
            if isinstance(merchant, str) and merchant:
                merchant = snap(merchant, text)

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
            preds.append(res)
        return preds


def _collate(batch: list[dict], pad_id: int, device: str):
    L = max(len(x["input_ids"]) for x in batch)
    ids = torch.tensor([x["input_ids"] + [pad_id] * (L - len(x["input_ids"])) for x in batch], dtype=torch.long, device=device)
    mask = torch.tensor([[1] * len(x["input_ids"]) + [0] * (L - len(x["input_ids"])) for x in batch], dtype=torch.long, device=device)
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
    return ids, mask, targets


def _bucket_batches(data: list[dict], bs: int, shuffle: bool = True) -> list[list[dict]]:
    if shuffle:
        keyed = [(len(x["input_ids"]) + random.randint(0, 16), random.random(), x) for x in data]
        keyed.sort(key=lambda t: (t[0], t[1]))
        ordered = [t[2] for t in keyed]
    else:
        ordered = sorted(data, key=lambda x: len(x["input_ids"]))
    batches = [ordered[i:i + bs] for i in range(0, len(ordered), bs)]
    if shuffle:
        random.shuffle(batches)
    return batches


def _git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT).decode().strip()
    except Exception:
        return "unknown"


@torch.no_grad()
def eval_split(model: HFExtractor, hf_tok, set_path: Path, run_name: str, device: str, use_bf16: bool,
               bs: int = 64, cpu_bench_n: int = 30, log_result: bool = True, max_len: int = 256) -> dict:
    model.eval()
    rows = [json.loads(l) for l in open(set_path, encoding="utf-8") if l.strip()]
    preds = []
    prompt_lens = []
    with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
        for i in range(0, len(rows), bs):
            chunk = rows[i:i + bs]
            bodies = [r["body"] for r in chunk]
            preds.extend(model.predict_batch(bodies, hf_tok, max_len=max_len))
            for b in bodies:
                prompt_lens.append(len(hf_tok.encode(b[:600], truncation=True, max_length=max_len)))

    pairs, hits = [], []
    ok_fields = {f: 0 for f in TRAINED}
    drops = fp = 0
    for r, got in zip(rows, preds):
        pairs.append((r["body"], r["label"], got))
        w, g = norm(r["label"]), norm(got)
        bad = [f for f in TRAINED if w[f] != g[f]]
        for f in TRAINED:
            ok_fields[f] += f not in bad
        hits.append(int(not bad))
        drops += int(w["kind"] == "DROP")
        fp += int(w["kind"] == "DROP" and g["kind"] != "DROP")

    exact = score(pairs, TRAINED, show=0)
    ci_lo, ci_hi = bootstrap_ci(hits)

    cpu_lat = None
    if cpu_bench_n > 0:
        cpu_m = model.to("cpu").eval()
        cpu_lat = []
        for r in rows[:min(cpu_bench_n, len(rows))]:
            t0 = time.perf_counter()
            cpu_m.predict_batch([r["body"]], hf_tok, max_len=max_len)
            cpu_lat.append((time.perf_counter() - t0) * 1000.0)
        model.to(device)

    tot_p = sum(p.numel() for p in model.parameters())
    emb_p = sum(p.numel() for n, p in model.named_parameters() if "embeddings" in n)
    mean_p = max(1, int(round(statistics.mean(prompt_lens)))) if prompt_lens else 64
    flops = 2 * (tot_p - emb_p) * mean_p
    rec = {
        "name": run_name,
        "arch": f"hf:{model.model_name}",
        "task_head": "extractor",
        "tokenizer": "wordpiece",
        "vocab_size": hf_tok.vocab_size,
        "set": set_path.name,
        "n": len(rows),
        "exact": round(exact, 4),
        "exact_ci95": [ci_lo, ci_hi],
        "kind": round(ok_fields["kind"] / len(rows), 4),
        "fields": {f: round(ok_fields[f] / len(rows), 4) for f in TRAINED},
        "drop_fp": fp,
        "drop_total": drops,
        "total_params": tot_p,
        "active_params": tot_p,
        "embedding_params": emb_p,
        "est_fp16_mb": round(tot_p * 2 / (1024 ** 2), 2),
        "est_int4_mb": round(tot_p * 0.55 / (1024 ** 2), 2),
        "est_1p58_mb": round(tot_p * 0.25 / (1024 ** 2), 2),
        "flops_per_sms": flops,
        "linear_flops": flops,
        "attn_flops": 0,
        "mean_prompt_tokens": mean_p,
        "mean_gen_tokens": 0,
        "cpu_ms_mean": round(statistics.mean(cpu_lat), 2) if cpu_lat else None,
        "cpu_ms_p50": pct(cpu_lat, 0.5) if cpu_lat else None,
        "cpu_ms_p90": pct(cpu_lat, 0.9) if cpu_lat else None,
        "gpu_ms_p50": None,
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
        "eval_loops": 1,
        "loop_cd_alpha": 0.0,
        "device": device,
        "git_commit": _git_rev(),
    }
    print(f"[{run_name}] {set_path.name}: exact={exact*100:.2f}% ci=[{ci_lo*100:.1f},{ci_hi*100:.1f}] "
          f"kind={rec['kind']*100:.1f}% fp={fp}/{drops} cpu_p50={rec['cpu_ms_p50']}ms")
    if log_result:
        RESULTS_JSONL.parent.mkdir(parents=True, exist_ok=True)
        with open(RESULTS_JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        render_leaderboard()
    return rec


def main():
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", default="google/electra-small-discriminator",
                    help="HF pretrained encoder (e.g. prajjwal1/bert-tiny, google/electra-small-discriminator)")
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--val", type=Path, required=True)
    ap.add_argument("--eval-sets", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--bank-aug-prob", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpu-bench", type=int, default=30)
    ap.add_argument("--no-log", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16 = device == "cuda" and not use_bf16
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    train_rows = [json.loads(l) for l in open(args.train, encoding="utf-8") if l.strip()]
    val_rows = [json.loads(l) for l in open(args.val, encoding="utf-8") if l.strip()]

    bank_vocab = list(DEFAULT_BANKS)
    seen = set(bank_vocab)
    for r in train_rows:
        bk = (r["label"].get("bank") or "").upper().replace("BANK", "").strip()
        bk = bk.split()[0] if bk else ""
        if bk and bk not in seen:
            bank_vocab.insert(-1, bk)
            seen.add(bk)

    try:
        hf_tok = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    except Exception:
        # Legacy BERT checkpoints (e.g., prajjwal1/bert-tiny) share standard bert-base-uncased 30,522 WordPiece vocab
        hf_tok = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased", use_fast=True)
    model = HFExtractor(args.model_name, bank_vocab, dropout=args.dropout).to(device)
    tot_p = sum(p.numel() for p in model.parameters())
    print(f"HF Baseline {args.model_name} total={tot_p/1e6:.2f}M vocab={hf_tok.vocab_size} device={device} "
          f"train={len(train_rows)} val={len(val_rows)} bank_aug={args.bank_aug_prob}")

    base_train = [encode_hf_example(r["body"], r["label"], hf_tok, bank_vocab) for r in train_rows]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = max(1, (len(base_train) + args.bs - 1) // args.bs)
    total_steps = args.epochs * steps_per_epoch

    step = 0
    best_exact = -1.0
    best_state = None
    t0 = time.time()

    for ep in range(args.epochs):
        model.train()
        if args.bank_aug_prob > 0.0:
            aug_rnd = random.Random(args.seed * 10007 + ep * 97 + 13)
            ep_data = []
            for base_item, raw_row in zip(base_train, train_rows):
                aug_row = augment_bank_row(raw_row, aug_rnd, prob=args.bank_aug_prob)
                if aug_row is raw_row:
                    ep_data.append(base_item)
                else:
                    ep_data.append(encode_hf_example(aug_row["body"], aug_row["label"], hf_tok, bank_vocab))
        else:
            ep_data = base_train

        ep_loss, nb = 0.0, 0
        for batch in _bucket_batches(ep_data, args.bs, shuffle=True):
            scale = cosine_warmup_scale(step, total_steps, 0.08, 0.05)
            for pg in opt.param_groups:
                pg["lr"] = args.lr * scale
            opt.zero_grad()
            with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=(use_bf16 or use_fp16)):
                ids, mask, targets = _collate(batch, hf_tok.pad_token_id or 0, device)
                loss = model(ids, mask, targets=targets, label_smoothing=args.label_smoothing)["loss"]
            if use_fp16:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            ep_loss += float(loss.item())
            nb += 1
            step += 1

        # Exact-match selection on val_rows
        model.eval()
        ex_hits = drops = fp = 0
        with torch.no_grad(), torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=(use_bf16 or use_fp16)):
            for i in range(0, len(val_rows), 64):
                chunk = val_rows[i:i + 64]
                preds = model.predict_batch([r["body"] for r in chunk], hf_tok)
                for r, got in zip(chunk, preds):
                    w, g = norm(r["label"]), norm(got)
                    ex_hits += int(all(w[f] == g[f] for f in TRAINED))
                    drops += int(w["kind"] == "DROP")
                    fp += int(w["kind"] == "DROP" and g["kind"] != "DROP")
        vex = ex_hits / max(1, len(val_rows))
        star = ""
        if vex > best_exact:
            best_exact = vex
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            star = " *"
        print(f"epoch {ep+1:2d} | train_loss {ep_loss/max(1,nb):.4f} | val_exact {vex*100:.2f}% (fp {fp}/{drops}){star} | {time.time()-t0:.1f}s", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out / "model.pt")
    (args.out / "hf_meta.json").write_text(json.dumps({
        "model_name": args.model_name, "bank_vocab": bank_vocab, "best_val_exact": round(best_exact, 4),
        "bank_aug_prob": args.bank_aug_prob, "seed": args.seed,
    }, indent=2) + "\n", encoding="utf-8")

    for i, sp in enumerate(args.eval_sets):
        eval_split(
            model, hf_tok, sp, f"{args.name}_{sp.stem}", device, use_bf16,
            cpu_bench_n=args.cpu_bench if i == 0 else 0, log_result=not args.no_log,
        )


if __name__ == "__main__":
    main()
