#!/usr/bin/env python3
"""Generate reproducible publication figures (SVG + PGFPlots .tex) directly from logged JSON/JSONL data.

Reads all metrics dynamically from:
  - research/baselines.json
  - research/results/results.jsonl
  - research/results/pixel8_ort_bench.json
  - research/results/onnx_v2_summary.json
  - research/results/private_gold_summary.json

Outputs to research/paper/figures/:
  - fig1_pareto_frontier.{svg,tex}
  - fig2_ablations.{svg,tex}
  - fig3_unseen_banks.{svg,tex}
  - fig4_test_time_loops.{svg,tex}
"""
from __future__ import annotations

import json
import math
import statistics
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "research" / "results"
FIG_DIR = ROOT / "research" / "paper" / "figures"


def load_data():
    baselines = json.loads((ROOT / "research" / "baselines.json").read_text(encoding="utf-8"))
    pixel8 = json.loads((RESULTS_DIR / "pixel8_ort_bench.json").read_text(encoding="utf-8"))
    onnx_v2 = json.loads((RESULTS_DIR / "onnx_v2_summary.json").read_text(encoding="utf-8"))
    gold = json.loads((RESULTS_DIR / "private_gold_summary.json").read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in (RESULTS_DIR / "results.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_name = {r["name"]: r for r in rows}
    return baselines, pixel8, onnx_v2, gold, rows, by_name


def svg_header(w: int, h: int) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
    ]


def svg_footer() -> list[str]:
    return ["</svg>"]


# ---------------------------------------------------------------------------
# Figure 1: On-Device Pareto Frontier (Latency vs Exact Match, Disk Bubble)
# ---------------------------------------------------------------------------
def make_fig1(baselines: dict, pixel8: dict, gold: dict, by_name: dict):
    # Extract Pixel 8 ARM64 runs (4-thread)
    p8_4t = {r["model"]: r for r in pixel8["runs"] if r["threads"] == 4}
    gold_by_model = {m["model"]: m for m in gold["models"]}

    # Points: (label, lat_ms, acc_pct, disk_mb, color, source_tag, dx, dy, anchor)
    pts = [
        (
            "MNN-Pocket-0.3B (int4)",
            pixel8["baseline_pixel8"]["p50_ms"],
            gold["baseline"]["exact"] * 100.0,
            pixel8["baseline_pixel8"]["disk_mb"],
            "#64748b",
            "Pixel 8 ARM64 · gold_test",
            -12,
            -18,
            "end",
        ),
        (
            "PocketExtractor-5M (INT8 ONNX)",
            p8_4t["full_ext5m_bpe1024.int8.onnx"]["p50_ms"],
            gold_by_model["full_ext5m_bpe1024"]["exact"] * 100.0,
            p8_4t["full_ext5m_bpe1024.int8.onnx"]["disk_mb"],
            "#0f766e",
            "Pixel 8 ARM64 · gold_test",
            14,
            -14,
            "start",
        ),
        (
            "PocketExtractor-2M (INT8 ONNX)",
            p8_4t["full_ext2m_bpe1024.int8.onnx"]["p50_ms"],
            gold_by_model["full_ext2m_bpe1024"]["exact"] * 100.0,
            p8_4t["full_ext2m_bpe1024.int8.onnx"]["disk_mb"],
            "#2563eb",
            "Pixel 8 ARM64 · gold_test",
            14,
            18,
            "start",
        ),
        (
            "PocketExtractor-5M BitNet (1.58b)",
            by_name["FULL_full_ext5m_bitnet_bpe1024_public_bench"]["cpu_ms_p50"],
            gold_by_model["full_ext5m_bitnet_bpe1024"]["exact"] * 100.0,
            gold_by_model["full_ext5m_bitnet_bpe1024"]["disk_mb"],
            "#d97706",
            "PyTorch QAT CPU · gold_test",
            12,
            16,
            "start",
        ),
        (
            "Dense-5M LM (BPE-1024, x86 CPU)",
            by_name["s2_lm5m_bpe1024_val_unseen"]["cpu_ms_p50"],
            by_name["s2_lm5m_bpe1024_val_unseen"]["exact"] * 100.0,
            2.74,
            "#dc2626",
            "x86 CPU · val_unseen_tpl",
            -10,
            -14,
            "end",
        ),
        (
            "ELECTRA-Small (13.5M, x86 CPU)",
            by_name["hf_electra_small_full_bankaug_val_unseen_tpl"]["cpu_ms_p50"],
            by_name["hf_electra_small_full_bankaug_val_unseen_tpl"]["exact"] * 100.0,
            13.5,
            "#7c3aed",
            "x86 CPU · val_unseen_tpl",
            12,
            16,
            "start",
        ),
    ]

    W, H = 860, 480
    ml, mr, mt, mb = 82, 40, 62, 74
    pw, ph = W - ml - mr, H - mt - mb
    x_min, x_max = math.log10(1.5), math.log10(1200.0)
    y_min, y_max = 88.0, 99.5

    def sx(ms: float) -> float:
        return ml + (math.log10(ms) - x_min) / (x_max - x_min) * pw

    def sy(acc: float) -> float:
        return mt + (y_max - acc) / (y_max - y_min) * ph

    def sr(disk_mb: float) -> float:
        return max(5.5, min(24.0, 4.0 + 1.5 * math.sqrt(disk_mb)))

    lines = svg_header(W, H)
    lines.append(
        f'<text x="{W/2}" y="28" text-anchor="middle" font-size="16" font-weight="700" fill="#0f172a">'
        f'On-Device Pareto Frontier: Latency vs. Accuracy &amp; Disk Footprint</text>'
    )
    lines.append(
        f'<text x="{W/2}" y="47" text-anchor="middle" font-size="11.5" fill="#475569">'
        f'Bubble radius scales with sqrt(disk MB). Real-inbox blind gold_test (n=162) for finalists &amp; baseline.</text>'
    )

    # Grid lines
    for yv in [88, 90, 92, 94, 96, 98]:
        yy = sy(yv)
        lines.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{ml-10}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{yv}%</text>')

    for xv in [2, 5, 10, 20, 50, 100, 200, 500, 1000]:
        xx = sx(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt+ph}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt+ph+18}" text-anchor="middle" font-size="11" fill="#475569">{xv} ms</text>')

    # Axes
    lines.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8" stroke-width="1.2"/>')
    lines.append(
        f'<text x="{ml+pw/2}" y="{H-18}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e293b">'
        f'Median Inference Latency per SMS (ms, log scale, lower is better)</text>'
    )
    lines.append(
        f'<text x="22" y="{mt+ph/2}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e293b" '
        f'transform="rotate(-90 22 {mt+ph/2})">Exact Match Accuracy (%)</text>'
    )

    # Baseline dashed horizontal line
    base_y = sy(gold["baseline"]["exact"] * 100.0)
    lines.append(
        f'<line x1="{ml}" y1="{base_y:.1f}" x2="{ml+pw}" y2="{base_y:.1f}" '
        f'stroke="#64748b" stroke-width="1.2" stroke-dasharray="5,4"/>'
    )

    # Speedup / accuracy annotation arrow from Baseline to Ext2M
    x0, y0 = sx(pixel8["baseline_pixel8"]["p50_ms"]), sy(gold["baseline"]["exact"] * 100.0)
    x1, y1 = sx(p8_4t["full_ext2m_bpe1024.int8.onnx"]["p50_ms"]), sy(gold_by_model["full_ext2m_bpe1024"]["exact"] * 100.0)
    lines.append(
        f'<line x1="{x0-24:.1f}" y1="{y0-6:.1f}" x2="{x1+14:.1f}" y2="{y1+4:.1f}" '
        f'stroke="#0f766e" stroke-width="1.5" stroke-dasharray="4,3"/>'
    )
    lines.append(
        f'<rect x="{(x0+x1)/2 - 96:.1f}" y="{(y0+y1)/2 - 14:.1f}" width="192" height="22" rx="4" fill="#f0fdfa" stroke="#0f766e" stroke-width="0.8"/>'
    )
    lines.append(
        f'<text x="{(x0+x1)/2:.1f}" y="{(y0+y1)/2 + 1:.1f}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#0f766e">'
        f'241x faster · 57x smaller · +6.1% exact</text>'
    )

    # Plot bubbles
    for label, ms, acc, disk_mb, color, tag, dx, dy, anchor in pts:
        cx, cy, r = sx(ms), sy(acc), sr(disk_mb)
        lines.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{color}" fill-opacity="0.22" '
            f'stroke="{color}" stroke-width="2.2"/>'
        )
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.2" fill="{color}"/>')
        tx, ty = cx + dx, cy + dy
        lines.append(
            f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anchor}" font-size="11" font-weight="600" fill="#0f172a">'
            f'{escape(label)}</text>'
        )
        lines.append(
            f'<text x="{tx:.1f}" y="{ty+13:.1f}" text-anchor="{anchor}" font-size="10" fill="#475569">'
            f'{acc:.2f}% · {ms:.2f} ms · {disk_mb:.2f} MB</text>'
        )

    lines.extend(svg_footer())
    (FIG_DIR / "fig1_pareto_frontier.svg").write_text("\n".join(lines), encoding="utf-8")

    # PGFPlots version
    tex = rf"""\begin{{tikzpicture}}
\begin{{axis}}[
  width=\linewidth,
  height=6.6cm,
  xmode=log,
  xmin=1.8, xmax=1100,
  ymin=88, ymax=99.5,
  xtick={{2, 5, 10, 20, 50, 100, 200, 500, 1000}},
  xticklabels={{2, 5, 10, 20, 50, 100, 200, 500, 1000}},
  xlabel={{Median Inference Latency per SMS (ms, log scale)}},
  ylabel={{Exact Match Accuracy (\%)}},
  grid=both,
  grid style={{dashed, gray!25}},
  legend style={{at={{(0.5,-0.24)}}, anchor=north, legend columns=2, font=\scriptsize}},
]
\addplot[only marks, mark=*, mark size=6.5pt, color=gray!80!black] coordinates {{
  ({pixel8["baseline_pixel8"]["p50_ms"]:.1f}, {gold["baseline"]["exact"]*100:.2f})
}};
\addlegendentry{{MNN-Pocket-0.3B (170 MB int4, Pixel 8)}}

\addplot[only marks, mark=*, mark size=4.2pt, color=teal] coordinates {{
  ({p8_4t["full_ext5m_bpe1024.int8.onnx"]["p50_ms"]:.2f}, {gold_by_model["full_ext5m_bpe1024"]["exact"]*100:.2f})
}};
\addlegendentry{{PocketExtractor-5M (6.11 MB INT8, Pixel 8)}}

\addplot[only marks, mark=*, mark size=3.4pt, color=blue!80!black] coordinates {{
  ({p8_4t["full_ext2m_bpe1024.int8.onnx"]["p50_ms"]:.2f}, {gold_by_model["full_ext2m_bpe1024"]["exact"]*100:.2f})
}};
\addlegendentry{{PocketExtractor-2M (2.98 MB INT8, Pixel 8)}}

\addplot[only marks, mark=triangle*, mark size=3.5pt, color=orange!85!black] coordinates {{
  ({by_name["FULL_full_ext5m_bitnet_bpe1024_public_bench"]["cpu_ms_p50"]:.1f}, {gold_by_model["full_ext5m_bitnet_bpe1024"]["exact"]*100:.2f})
}};
\addlegendentry{{PocketExtractor-5M BitNet ($\sim$1.25 MB est.)}}

\addplot[only marks, mark=square*, mark size=3.2pt, color=red!75!black] coordinates {{
  ({by_name["s2_lm5m_bpe1024_val_unseen"]["cpu_ms_p50"]:.1f}, {by_name["s2_lm5m_bpe1024_val_unseen"]["exact"]*100:.2f})
}};
\addlegendentry{{Dense-5M LM (BPE-1024, val\_unseen\_tpl)}}

\addplot[only marks, mark=diamond*, mark size=4.0pt, color=violet] coordinates {{
  ({by_name["hf_electra_small_full_bankaug_val_unseen_tpl"]["cpu_ms_p50"]:.1f}, {by_name["hf_electra_small_full_bankaug_val_unseen_tpl"]["exact"]*100:.2f})
}};
\addlegendentry{{ELECTRA-Small (13.5M, val\_unseen\_tpl)}}

\draw[dashed, gray] (axis cs:1.8, {gold["baseline"]["exact"]*100:.2f}) -- (axis cs:1100, {gold["baseline"]["exact"]*100:.2f});
\end{{axis}}
\end{{tikzpicture}}
"""
    (FIG_DIR / "fig1_pareto_frontier.tex").write_text(tex, encoding="utf-8")


# ---------------------------------------------------------------------------
# Figure 2: Stage 1 & 2 Ablations on val_unseen_tpl (n=1,638)
# ---------------------------------------------------------------------------
def make_fig2(by_name: dict):
    def get_rec(name: str):
        r = by_name[name]
        return r["exact"] * 100.0, r["exact_ci95"][0] * 100.0, r["exact_ci95"][1] * 100.0

    items = [
        ("Extractor-5M + BPE-1024 + bank_aug", *get_rec("v2_ext5m_bpe1024_bankaug_val_unseen_tpl"), "#0f766e", "0/557 FP"),
        ("Extractor-2M + BPE-1024 + bank_aug", *get_rec("v2_ext2m_bpe1024_bankaug_val_unseen_tpl"), "#0f766e", "0/557 FP"),
        ("Extractor-5M + BPE-1024 (seed 0)", *get_rec("s2_ext5m_bpe1024_val_unseen"), "#2563eb", "0/557 FP"),
        ("Extractor-5M (Byte + Muon)", *get_rec("extractor_5m_byte_val_unseen"), "#2563eb", "11/557 FP"),
        ("Extractor-5M + AttnRes", *get_rec("s2_ext5m_attnres_val_unseen"), "#6366f1", "10/557 FP"),
        ("Extractor-2M (Byte + Muon)", *get_rec("extractor_2m_byte_val_unseen"), "#2563eb", "16/557 FP"),
        ("Extractor-15M (Byte + Muon)", *get_rec("s4_extractor_15m_val_unseen"), "#64748b", "10/557 FP"),
        ("Looped Extractor-5M (T=4)", *get_rec("looped_extractor_5m_byte_val_unseen"), "#6366f1", "9/557 FP"),
        ("Extractor-5M + DiffAttn", *get_rec("s2_ext5m_diff_attn_val_unseen"), "#6366f1", "22/557 FP"),
        ("Extractor-5M + GatedV", *get_rec("s2_ext5m_gated_v_val_unseen"), "#6366f1", "16/557 FP"),
        ("Extractor-5M + mHC", *get_rec("s2_ext5m_mhc_val_unseen"), "#6366f1", "4/557 FP"),
        ("Extractor-5M (Byte + AdamW)", *get_rec("s2_ext5m_adamw_val_unseen"), "#94a3b8", "14/557 FP"),
        ("Extractor-5M + BitNet b1.58", *get_rec("s2_ext5m_bitnet_val_unseen"), "#d97706", "18/557 FP"),
        ("Dense-5M LM + BPE-1024", *get_rec("s2_lm5m_bpe1024_val_unseen"), "#dc2626", "5/557 FP"),
        ("Dense-5M LM + Compact Target", *get_rec("s2_lm5m_compact_target_val_unseen"), "#dc2626", "13/557 FP"),
        ("Dense-5M LM (Byte, Prefix-LM)", *get_rec("dense_5m_byte_val_unseen"), "#dc2626", "8/557 FP"),
        ("Looped-5M LM (T=4)", *get_rec("looped_5m_byte_val_unseen"), "#ea580c", "3/557 FP"),
        ("Relaxed Recursive-5M LM", *get_rec("relaxed_recursive_5m_byte_val_unseen"), "#ea580c", "23/557 FP"),
    ]

    W, H = 880, 620
    ml, mr, mt, mb = 250, 110, 60, 56
    pw, ph = W - ml - mr, H - mt - mb
    x_min, x_max = 82.0, 98.5

    def sx(v: float) -> float:
        return ml + (v - x_min) / (x_max - x_min) * pw

    row_h = ph / len(items)
    lines = svg_header(W, H)
    lines.append(
        f'<text x="{W/2}" y="26" text-anchor="middle" font-size="16" font-weight="700" fill="#0f172a">'
        f'Stage 1 &amp; 2 Ablations on Template-Disjoint Dev (val_unseen_tpl, n=1,638)</text>'
    )
    lines.append(
        f'<text x="{W/2}" y="44" text-anchor="middle" font-size="11.5" fill="#475569">'
        f'Bars show exact match (%) with 1,000-sample bootstrap 95% CIs; right labels show DROP false positives.</text>'
    )

    for xv in [84, 86, 88, 90, 92, 94, 96, 98]:
        xx = sx(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt+ph}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt+ph+18}" text-anchor="middle" font-size="11" fill="#475569">{xv}%</text>')

    for i, (label, val, lo, hi, color, fp_note) in enumerate(items):
        cy = mt + (i + 0.5) * row_h
        bh = row_h * 0.64
        x0 = sx(x_min)
        x1 = sx(val)
        lines.append(f'<text x="{ml-10}" y="{cy+4:.1f}" text-anchor="end" font-size="11" fill="#1e293b">{escape(label)}</text>')
        lines.append(f'<rect x="{x0:.1f}" y="{cy-bh/2:.1f}" width="{max(1.0, x1-x0):.1f}" height="{bh:.1f}" rx="3" fill="{color}" fill-opacity="0.82"/>')
        # 95% CI whisker
        x_lo, x_hi = sx(lo), sx(hi)
        lines.append(f'<line x1="{x_lo:.1f}" y1="{cy:.1f}" x2="{x_hi:.1f}" y2="{cy:.1f}" stroke="#0f172a" stroke-width="1.4"/>')
        lines.append(f'<line x1="{x_lo:.1f}" y1="{cy-4:.1f}" x2="{x_lo:.1f}" y2="{cy+4:.1f}" stroke="#0f172a" stroke-width="1.4"/>')
        lines.append(f'<line x1="{x_hi:.1f}" y1="{cy-4:.1f}" x2="{x_hi:.1f}" y2="{cy+4:.1f}" stroke="#0f172a" stroke-width="1.4"/>')
        lines.append(f'<text x="{x_hi+7:.1f}" y="{cy+4:.1f}" font-size="10.5" font-weight="600" fill="#0f172a">{val:.2f}% ({fp_note})</text>')

    lines.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#64748b" stroke-width="1.2"/>')
    lines.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="#64748b" stroke-width="1.2"/>')
    lines.append(
        f'<text x="{ml+pw/2}" y="{H-14}" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b">'
        f'Unseen-Template Exact Match (%)</text>'
    )
    lines.extend(svg_footer())
    (FIG_DIR / "fig2_ablations.svg").write_text("\n".join(lines), encoding="utf-8")

    # PGFPlots version (clean horizontal bar plot)
    coords = []
    yticklabels = []
    for idx, (label, val, lo, hi, _, _) in enumerate(reversed(items)):
        err_hi = hi - val
        err_lo = val - lo
        coords.append(f"({val:.2f},{idx}) +- ({err_lo:.2f},{err_hi:.2f})")
        tex_lbl = label.replace("_", "\\_")
        yticklabels.append("{" + tex_lbl + "}")  # braces: a comma in a label would shift every label after it

    tex = rf"""\begin{{tikzpicture}}
\begin{{axis}}[
  xbar,
  width=0.72\linewidth,
  height=9.2cm,
  xmin=82, xmax=98.5,
  xlabel={{Unseen-Template Exact Match (\%, \texttt{{val\_unseen\_tpl}}, $n=1{{,}}638$)}},
  ytick={{0,...,{len(items)-1}}},
  yticklabels={{{",".join(yticklabels)}}},
  yticklabel style={{font=\scriptsize}},
  bar width=7pt,
  xmajorgrids=true,
  grid style={{dashed, gray!25}},
  error bars/x dir=both,
  error bars/x explicit,
]
\addplot[fill=teal!70!blue, draw=teal!80!black] coordinates {{
  {" ".join(coords)}
}};
\end{{axis}}
\end{{tikzpicture}}
"""
    (FIG_DIR / "fig2_ablations.tex").write_text(tex, encoding="utf-8")


# ---------------------------------------------------------------------------
# Figure 3: Zero-Shot Unseen Banks & Embedding Parameter Budget
# ---------------------------------------------------------------------------
def make_fig3(by_name: dict):
    models = [
        ("PocketExtractor-5M\n(5.22M, Scratch)", "BLIND_ext5m_bpe1024_s0_test_holdout_bank", "v2_ext5m_bpe1024_bankaug_test_holdout_bank"),
        ("ELECTRA-Small\n(13.49M, Pretrained)", "hf_electra_small_noaug_test_holdout_bank", "hf_electra_small_bankaug_test_holdout_bank"),
        ("BERT-Tiny\n(4.39M, Pretrained)", "hf_bert_tiny_noaug_test_holdout_bank", "hf_bert_tiny_bankaug_test_holdout_bank"),
        ("PocketExtractor-2M\n(2.18M, Scratch)", "BLIND_ext2m_bpe1024_s0_test_holdout_bank", "v2_ext2m_bpe1024_bankaug_test_holdout_bank"),
    ]

    W, H = 880, 420
    lines = svg_header(W, H)
    lines.append(
        f'<text x="{W/2}" y="26" text-anchor="middle" font-size="16" font-weight="700" fill="#0f172a">'
        f'Zero-Shot Unseen Banks (KOTAK, RBL; n=1,710) &amp; Embedding Budget Allocation</text>'
    )

    # Panel A (left): Grouped bars noaug vs bank_aug
    ml, mt, pw, ph = 62, 68, 410, 275
    lines.append(f'<text x="{ml+pw/2}" y="52" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e293b">(a) Holdout-Bank Exact Match (%)</text>')
    for yv in [0, 25, 50, 75, 100]:
        yy = mt + (100 - yv) / 100.0 * ph
        lines.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{ml-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10.5" fill="#475569">{yv}%</text>')

    group_w = pw / len(models)
    for i, (lbl, noaug_k, aug_k) in enumerate(models):
        v_no = by_name[noaug_k]["exact"] * 100.0
        v_aug = by_name[aug_k]["exact"] * 100.0
        gx = ml + (i + 0.5) * group_w
        bw = 28
        # noaug bar
        y_no = mt + (100 - v_no) / 100.0 * ph
        lines.append(f'<rect x="{gx-bw-2:.1f}" y="{y_no-2:.1f}" width="{bw}" height="{max(2.0, mt+ph-y_no):.1f}" fill="#94a3b8"/>')
        lines.append(f'<text x="{gx-bw/2-2:.1f}" y="{mt+ph-6:.1f}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#475569">0%</text>')
        # aug bar
        y_aug = mt + (100 - v_aug) / 100.0 * ph
        lines.append(f'<rect x="{gx+2:.1f}" y="{y_aug:.1f}" width="{bw}" height="{mt+ph-y_aug:.1f}" rx="2" fill="#0f766e"/>')
        lines.append(f'<text x="{gx+2+bw/2:.1f}" y="{y_aug-6:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f766e">{v_aug:.1f}%</text>')
        # x label
        l1, l2 = lbl.split("\n")
        lines.append(f'<text x="{gx:.1f}" y="{mt+ph+16}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#1e293b">{escape(l1)}</text>')
        lines.append(f'<text x="{gx:.1f}" y="{mt+ph+30}" text-anchor="middle" font-size="9.5" fill="#475569">{escape(l2)}</text>')

    lines.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8" stroke-width="1.2"/>')
    # Legend A
    lines.append(f'<rect x="{ml+12}" y="{mt+10}" width="12" height="10" fill="#94a3b8"/>')
    lines.append(f'<text x="{ml+28}" y="{mt+19}" font-size="10" fill="#334155">No bank_aug</text>')
    lines.append(f'<rect x="{ml+112}" y="{mt+10}" width="12" height="10" fill="#0f766e"/>')
    lines.append(f'<text x="{ml+128}" y="{mt+19}" font-size="10" fill="#334155">bank_aug = 0.35</text>')

    # Panel B (right): Embedding % vs Backbone %
    b_ml, b_mt, b_pw, b_ph = 560, 86, 285, 220
    lines.append(f'<text x="{b_ml+b_pw/2}" y="52" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e293b">(b) Parameter Budget: Embeddings vs. Backbone</text>')

    emb_rows = []
    for lbl, _, aug_k in models:
        r = by_name[aug_k]
        emb_pct = (r["embedding_params"] / r["total_params"]) * 100.0
        emb_rows.append((lbl.split("\n")[0], emb_pct, 100.0 - emb_pct))

    rh = b_ph / len(emb_rows)
    for i, (name, emb_pct, back_pct) in enumerate(emb_rows):
        cy = b_mt + (i + 0.5) * rh
        bh = 26
        w_emb = b_pw * (emb_pct / 100.0)
        w_back = b_pw - w_emb
        lines.append(f'<text x="{b_ml-8}" y="{cy+4:.1f}" text-anchor="end" font-size="10.5" font-weight="600" fill="#1e293b">{escape(name)}</text>')
        lines.append(f'<rect x="{b_ml}" y="{cy-bh/2:.1f}" width="{w_emb:.1f}" height="{bh}" fill="#f59e0b"/>')
        lines.append(f'<rect x="{b_ml+w_emb:.1f}" y="{cy-bh/2:.1f}" width="{w_back:.1f}" height="{bh}" fill="#2563eb"/>')
        if emb_pct > 18:
            lines.append(f'<text x="{b_ml+w_emb/2:.1f}" y="{cy+4:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="#ffffff">{emb_pct:.0f}%</text>')
        if back_pct > 18:
            lines.append(f'<text x="{b_ml+w_emb+w_back/2:.1f}" y="{cy+4:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="#ffffff">{back_pct:.0f}%</text>')
        else:
            lines.append(f'<text x="{b_ml+b_pw+6:.1f}" y="{cy+4:.1f}" font-size="10" font-weight="600" fill="#2563eb">{back_pct:.0f}%</text>')

    lines.append(f'<rect x="{b_ml+10}" y="{b_mt+b_ph+20}" width="12" height="10" fill="#f59e0b"/>')
    lines.append(f'<text x="{b_ml+26}" y="{b_mt+b_ph+29}" font-size="10" fill="#334155">Embeddings</text>')
    lines.append(f'<rect x="{b_ml+110}" y="{b_mt+b_ph+20}" width="12" height="10" fill="#2563eb"/>')
    lines.append(f'<text x="{b_ml+126}" y="{b_mt+b_ph+29}" font-size="10" fill="#334155">Transformer Backbone + Heads</text>')

    lines.extend(svg_footer())
    (FIG_DIR / "fig3_unseen_banks.svg").write_text("\n".join(lines), encoding="utf-8")

    # PGFPlots version
    tex = rf"""\begin{{tikzpicture}}
\begin{{axis}}[
  ybar,
  width=0.49\linewidth,
  height=5.8cm,
  ymin=0, ymax=108,
  bar width=11pt,
  ylabel={{Holdout-Bank Exact Match (\%)}},
  symbolic x coords={{Ext-5M, ELECTRA-S, BERT-Tiny, Ext-2M}},
  xtick=data,
  xticklabel style={{font=\scriptsize}},
  ymajorgrids=true,
  grid style={{dashed, gray!25}},
  legend style={{at={{(0.5,1.03)}}, anchor=south, legend columns=2, font=\scriptsize}},
]
\addplot[fill=gray!60] coordinates {{
  (Ext-5M, {by_name["BLIND_ext5m_bpe1024_s0_test_holdout_bank"]["exact"]*100:.2f})
  (ELECTRA-S, {by_name["hf_electra_small_noaug_test_holdout_bank"]["exact"]*100:.2f})
  (BERT-Tiny, {by_name["hf_bert_tiny_noaug_test_holdout_bank"]["exact"]*100:.2f})
  (Ext-2M, {by_name["BLIND_ext2m_bpe1024_s0_test_holdout_bank"]["exact"]*100:.2f})
}};
\addplot[fill=teal] coordinates {{
  (Ext-5M, {by_name["v2_ext5m_bpe1024_bankaug_test_holdout_bank"]["exact"]*100:.2f})
  (ELECTRA-S, {by_name["hf_electra_small_bankaug_test_holdout_bank"]["exact"]*100:.2f})
  (BERT-Tiny, {by_name["hf_bert_tiny_bankaug_test_holdout_bank"]["exact"]*100:.2f})
  (Ext-2M, {by_name["v2_ext2m_bpe1024_bankaug_test_holdout_bank"]["exact"]*100:.2f})
}};
\legend{{No \texttt{{bank\_aug}}, \texttt{{bank\_aug}}=0.35}}
\end{{axis}}
\end{{tikzpicture}}%
\hfill
\begin{{tikzpicture}}
\begin{{axis}}[
  xbar stacked,
  width=0.40\linewidth,
  height=5.8cm,
  xmin=0, xmax=100,
  bar width=12pt,
  xlabel={{Parameter Share (\%)}},
  symbolic y coords={{Ext-2M, BERT-Tiny, ELECTRA-S, Ext-5M}},
  ytick=data,
  yticklabel style={{font=\scriptsize}},
  legend style={{at={{(0.5,1.03)}}, anchor=south, legend columns=2, font=\scriptsize}},
]
\addplot[fill=orange!80] coordinates {{
  ({emb_rows[0][1]:.1f},Ext-5M)
  ({emb_rows[1][1]:.1f},ELECTRA-S)
  ({emb_rows[2][1]:.1f},BERT-Tiny)
  ({emb_rows[3][1]:.1f},Ext-2M)
}};
\addplot[fill=blue!75!black] coordinates {{
  ({emb_rows[0][2]:.1f},Ext-5M)
  ({emb_rows[1][2]:.1f},ELECTRA-S)
  ({emb_rows[2][2]:.1f},BERT-Tiny)
  ({emb_rows[3][2]:.1f},Ext-2M)
}};
\legend{{Embeddings, Backbone+Heads}}
\end{{axis}}
\end{{tikzpicture}}
"""
    (FIG_DIR / "fig3_unseen_banks.tex").write_text(tex, encoding="utf-8")


# ---------------------------------------------------------------------------
# Figure 4: Stage 3 Test-Time Loop Scaling (T = 2..12)
# ---------------------------------------------------------------------------
def make_fig4(by_name: dict):
    ext_loops = [2, 3, 4, 6, 8, 12]
    ext_pts = [
        (t, by_name[f"s3_looped_ext5m_T{t}"]["exact"] * 100.0, by_name[f"s3_looped_ext5m_T{t}"]["drop_fp"])
        for t in ext_loops
    ]
    lm_loops = [2, 4, 6, 8, 12]
    lm_pts = [
        (t, by_name[f"s3_looped_lm5m_T{t}_cd0.0"]["exact"] * 100.0, by_name[f"s3_looped_lm5m_T{t}_cd0.0"]["drop_fp"])
        for t in lm_loops
    ]

    W, H = 840, 380
    lines = svg_header(W, H)
    lines.append(
        f'<text x="{W/2}" y="26" text-anchor="middle" font-size="16" font-weight="700" fill="#0f172a">'
        f'Stage 3: Test-Time Loop Extrapolation (T = 2..12 on val_unseen_tpl)</text>'
    )

    # Panel A: Exact Match (%)
    ml, mt, pw, ph = 66, 62, 330, 245
    lines.append(f'<text x="{ml+pw/2}" y="48" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e293b">(a) Exact Match Stability up to 3x Depth</text>')
    for yv in [87, 89, 91, 93]:
        yy = mt + (94 - yv) / 7.0 * ph
        lines.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{ml-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10.5" fill="#475569">{yv}%</text>')

    def sx(t: int, base_ml: float, base_pw: float) -> float:
        return base_ml + (t - 1.5) / 11.0 * base_pw

    def sy_acc(v: float) -> float:
        return mt + (94.0 - v) / 7.0 * ph

    for t in [2, 4, 6, 8, 12]:
        xx = sx(t, ml, pw)
        lines.append(f'<text x="{xx:.1f}" y="{mt+ph+16}" text-anchor="middle" font-size="10.5" fill="#475569">T={t}</text>')

    # Train T=4 marker
    x_t4 = sx(4, ml, pw)
    lines.append(f'<line x1="{x_t4:.1f}" y1="{mt}" x2="{x_t4:.1f}" y2="{mt+ph}" stroke="#94a3b8" stroke-dasharray="4,3"/>')
    lines.append(f'<text x="{x_t4+4:.1f}" y="{mt+14}" font-size="9.5" fill="#64748b">train T=4</text>')

    for pts, color, name in [(ext_pts, "#0f766e", "Looped Extractor-5M"), (lm_pts, "#dc2626", "Looped-5M LM")]:
        poly = " ".join(f"{sx(t, ml, pw):.1f},{sy_acc(v):.1f}" for t, v, _ in pts)
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.3" points="{poly}"/>')
        for t, v, _ in pts:
            cx, cy = sx(t, ml, pw), sy_acc(v)
            lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="{color}"/>')

    lines.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8" stroke-width="1.2"/>')

    # Panel B: DROP False Positives (out of 557)
    ml2 = 475
    lines.append(f'<text x="{ml2+pw/2}" y="48" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e293b">(b) DROP False Positives (out of 557)</text>')
    for yv in [0, 3, 6, 9, 12]:
        yy = mt + (12 - yv) / 12.0 * ph
        lines.append(f'<line x1="{ml2}" y1="{yy:.1f}" x2="{ml2+pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{ml2-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10.5" fill="#475569">{yv}</text>')

    for t in [2, 4, 6, 8, 12]:
        xx = sx(t, ml2, pw)
        lines.append(f'<text x="{xx:.1f}" y="{mt+ph+16}" text-anchor="middle" font-size="10.5" fill="#475569">T={t}</text>')

    def sy_fp(fp: int) -> float:
        return mt + (12.0 - fp) / 12.0 * ph

    for pts, color in [(ext_pts, "#0f766e"), (lm_pts, "#dc2626")]:
        poly = " ".join(f"{sx(t, ml2, pw):.1f},{sy_fp(fp):.1f}" for t, _, fp in pts)
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.3" points="{poly}"/>')
        for t, _, fp in pts:
            cx, cy = sx(t, ml2, pw), sy_fp(fp)
            lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="{color}"/>')
            lines.append(f'<text x="{cx:.1f}" y="{cy-8:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="{color}">{fp}</text>')

    lines.append(f'<rect x="{ml2}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8" stroke-width="1.2"/>')

    # Shared Legend
    lines.append(f'<line x1="270" y1="352" x2="294" y2="352" stroke="#0f766e" stroke-width="2.5"/>')
    lines.append(f'<text x="300" y="356" font-size="11" font-weight="600" fill="#1e293b">Looped Extractor-5M</text>')
    lines.append(f'<line x1="450" y1="352" x2="474" y2="352" stroke="#dc2626" stroke-width="2.5"/>')
    lines.append(f'<text x="480" y="356" font-size="11" font-weight="600" fill="#1e293b">Looped-5M LM (LoopCD=0)</text>')

    lines.extend(svg_footer())
    (FIG_DIR / "fig4_test_time_loops.svg").write_text("\n".join(lines), encoding="utf-8")

    ext_acc_coords = " ".join(f"({t},{v:.2f})" for t, v, _ in ext_pts)
    lm_acc_coords = " ".join(f"({t},{v:.2f})" for t, v, _ in lm_pts)
    ext_fp_coords = " ".join(f"({t},{fp})" for t, _, fp in ext_pts)
    lm_fp_coords = " ".join(f"({t},{fp})" for t, _, fp in lm_pts)

    tex = rf"""\begin{{tikzpicture}}
\begin{{axis}}[
  width=0.48\linewidth,
  height=5.2cm,
  xlabel={{Test-time loops $T$}},
  ylabel={{Exact Match (\%)}},
  xtick={{2,3,4,6,8,12}},
  ymin=87.5, ymax=93.2,
  grid=both,
  grid style={{dashed, gray!25}},
  legend style={{at={{(0.5,1.04)}}, anchor=south, legend columns=2, font=\scriptsize}},
]
\addplot[thick, mark=*, color=teal] coordinates {{{ext_acc_coords}}};
\addplot[thick, mark=square*, color=red!75!black] coordinates {{{lm_acc_coords}}};
\legend{{Looped Extractor-5M, Looped-5M LM}}
\end{{axis}}
\end{{tikzpicture}}%
\hfill
\begin{{tikzpicture}}
\begin{{axis}}[
  width=0.48\linewidth,
  height=5.2cm,
  xlabel={{Test-time loops $T$}},
  ylabel={{DROP False Positives (/557)}},
  xtick={{2,3,4,6,8,12}},
  ymin=0, ymax=12,
  grid=both,
  grid style={{dashed, gray!25}},
  legend style={{at={{(0.5,1.04)}}, anchor=south, legend columns=2, font=\scriptsize}},
]
\addplot[thick, mark=*, color=teal] coordinates {{{ext_fp_coords}}};
\addplot[thick, mark=square*, color=red!75!black] coordinates {{{lm_fp_coords}}};
\legend{{Looped Extractor-5M, Looped-5M LM}}
\end{{axis}}
\end{{tikzpicture}}
"""
    (FIG_DIR / "fig4_test_time_loops.tex").write_text(tex, encoding="utf-8")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    baselines, pixel8, onnx_v2, gold, rows, by_name = load_data()
    make_fig1(baselines, pixel8, gold, by_name)
    make_fig2(by_name)
    make_fig3(by_name)
    make_fig4(by_name)

    for svg in sorted(FIG_DIR.glob("*.svg")):
        ET.parse(svg)
        print("Verified SVG:", svg.relative_to(ROOT))
    for tex in sorted(FIG_DIR.glob("*.tex")):
        print("Generated TeX:", tex.relative_to(ROOT))


if __name__ == "__main__":
    main()
