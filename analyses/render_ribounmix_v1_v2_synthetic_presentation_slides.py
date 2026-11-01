#!/usr/bin/env python3
"""Generate interactive HTML presentation slides: RiboUnmix v1 -> v2 & Synthetic Data Evolution."""

import json
import math
import os
import numpy as np

PROFILE_JSON = "analyses/artifacts/presentation_slide_profiles.json"
OUT_HTML = "Docs/RiboUnmix_v1_to_v2_Synthetic_Data_Presentation_Slides.html"


def pcc(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a0 = a - a.mean()
    b0 = b - b.mean()
    denom = np.linalg.norm(a0) * np.linalg.norm(b0)
    return float(np.dot(a0, b0) / denom) if denom > 0 else 0.0


def svg_line_path(xs, ys, x0, x1, y0, y1, vmin, vmax):
    pts = []
    n = len(xs)
    if n == 0:
        return ""
    xmin, xmax = float(xs[0]), float(xs[-1]) if n > 1 else float(xs[0]) + 1.0
    span_x = max(xmax - xmin, 1e-9)
    span_y = max(vmax - vmin, 1e-9)
    for x, y in zip(xs, ys):
        px = x0 + (float(x) - xmin) / span_x * (x1 - x0)
        yc = min(max(float(y), vmin), vmax)
        py = y1 - (yc - vmin) / span_y * (y1 - y0)
        pts.append(f"{px:.1f},{py:.1f}")
    return "M " + " L ".join(pts)


def svg_area_path(xs, ys, x0, x1, y0, y1, vmin, vmax):
    line = svg_line_path(xs, ys, x0, x1, y0, y1, vmin, vmax)
    if not line:
        return ""
    return f"{line} L {x1:.1f},{y1:.1f} L {x0:.1f},{y1:.1f} Z"


def build_svg_old_profiles(t_data):
    """Build 3-tier SVG for Slide 3: Old Synthetic_data K_t, q_t^(1,2), and 10 sparse bias rules."""
    K = np.asarray(t_data["old_K"], dtype=np.float64)
    q1 = np.asarray(t_data["old_replicate_1_mean_psite_occupancy"], dtype=np.float64)
    q2 = np.asarray(t_data["old_replicate_2_mean_psite_occupancy"], dtype=np.float64)
    q1 = q1 / q1.mean()
    q2 = q2 / q2.mean()
    qbar = 0.5 * (q1 + q2)
    qbar = qbar / qbar.mean()
    n = len(K)
    xs = np.arange(1, n + 1)

    r_kq = pcc(K, qbar)
    r_q12 = pcc(q1, q2)

    biases = t_data["old_biases"]
    rules_3p = ["3prime_aa", "3prime_cc", "3prime_gg", "3prime_uu"]
    rules_5p = ["5prime_aa", "5prime_cc", "5prime_gg", "5prime_uu"]
    rules_comp = ["gc_fraction_gt_0p7", "au_fraction_gt_0p7"]
    all_rules = rules_3p + rules_5p + rules_comp

    b_mat = np.stack([np.asarray(biases[r], dtype=np.float64) for r in all_rules], axis=0)
    # Noiseless biased profiles mu_{t,d} = qbar * b_d / mean(qbar * b_d)
    mu_mat = np.array([(qbar * b) / np.mean(qbar * b) for b in b_mat])
    med_prof = np.median(mu_mat, axis=0)
    med_prof = med_prof / med_prof.mean()
    geom_prof = np.exp(np.mean(np.log(mu_mat), axis=0))
    geom_prof = geom_prof / geom_prof.mean()
    arith_prof = np.mean(mu_mat, axis=0)
    arith_prof = arith_prof / arith_prof.mean()

    r_med = pcc(med_prof, K)
    r_geom = pcc(geom_prof, K)
    r_arith = pcc(arith_prof, K)

    W, H = 1040, 470
    x0, x1 = 62, 1018

    # Panel A: y in [28, 148]
    ya0, ya1 = 28, 148
    ymax_a = 2.8
    p_K = svg_line_path(xs, K, x0, x1, ya0, ya1, 0.0, ymax_a)
    p_q1 = svg_line_path(xs, q1, x0, x1, ya0, ya1, 0.0, ymax_a)
    p_q2 = svg_line_path(xs, q2, x0, x1, ya0, ya1, 0.0, ymax_a)

    # Panel B: y in [186, 306] (10 bias rules b_{t,d,i} in [1.0, 7.5])
    yb0, yb1 = 186, 306
    ymax_b = 7.5
    colors_b = [
        "#38bdf8", "#0ea5e9", "#0284c7", "#0369a1",
        "#f472b6", "#ec4899", "#db2777", "#be185d",
        "#f59e0b", "#ef4444"
    ]
    bias_paths = []
    for idx, rname in enumerate(all_rules):
        bp = svg_line_path(xs, biases[rname], x0, x1, yb0, yb1, 0.8, ymax_b)
        bias_paths.append(f'<path d="{bp}" fill="none" stroke="{colors_b[idx]}" stroke-width="1.35" opacity="0.88"/>')

    # Panel C: y in [344, 444] (Biased envelope vs Positionwise Median vs Geometric H_t vs K_t)
    yc0, yc1 = 344, 444
    ymax_c = 3.2
    p_c_K = svg_line_path(xs, K, x0, x1, yc0, yc1, 0.0, ymax_c)
    p_c_med = svg_line_path(xs, med_prof, x0, x1, yc0, yc1, 0.0, ymax_c)
    p_c_geom = svg_line_path(xs, geom_prof, x0, x1, yc0, yc1, 0.0, ymax_c)
    p_c_lib = svg_line_path(xs, mu_mat[1], x0, x1, yc0, yc1, 0.0, ymax_c)  # 3prime_cc

    ticks_x = []
    for c in range(0, n + 1, 20):
        if c == 0:
            c = 1
        px = x0 + (c - 1) / max(n - 1, 1) * (x1 - x0)
        ticks_x.append(f'<line x1="{px:.1f}" y1="{yc1}" x2="{px:.1f}" y2="{yc1+5}" stroke="#64748b" stroke-width="1"/>')
        ticks_x.append(f'<text x="{px:.1f}" y="{yc1+18}" fill="#94a3b8" font-size="10" text-anchor="middle">codon {c}</text>')

    return rf"""
    <svg viewBox="0 0 {W} {H}" class="slide-svg">
      <rect x="0" y="0" width="{W}" height="{H}" rx="10" fill="#0b1120" stroke="#1e293b"/>
      <!-- Panel A -->
      <rect x="{x0}" y="{ya0}" width="{x1-x0}" height="{ya1-ya0}" fill="#0f172a" stroke="#1e293b"/>
      <text x="{x0+8}" y="{ya0-8}" fill="#e2e8f0" font-size="12" font-weight="700">
        A. Old Kinetic Target K_t vs. Legacy Dilute TASEP Replicas q_t^(1), q_t^(2) on ENST00000672186.1 (186 codons) — PCC(K_t, q̄_t) = {r_kq:.4f}, PCC(q^(1), q^(2)) = {r_q12:.4f}
      </text>
      <text x="{x0-8}" y="{ya0+10}" fill="#64748b" font-size="10" text-anchor="end">2.8</text>
      <text x="{x0-8}" y="{(ya0+ya1)/2+4:.0f}" fill="#64748b" font-size="10" text-anchor="end">1.4</text>
      <text x="{x0-8}" y="{ya1}" fill="#64748b" font-size="10" text-anchor="end">0.0</text>
      <line x1="{x0}" y1="{ya1 - (1.0/ymax_a)*(ya1-ya0):.1f}" x2="{x1}" y2="{ya1 - (1.0/ymax_a)*(ya1-ya0):.1f}" stroke="#334155" stroke-dasharray="4,4"/>
      <path d="{p_q1}" fill="none" stroke="#38bdf8" stroke-width="1.3" opacity="0.8"/>
      <path d="{p_q2}" fill="none" stroke="#a855f7" stroke-width="1.3" opacity="0.8"/>
      <path d="{p_K}" fill="none" stroke="#facc15" stroke-width="2.1"/>
      <g transform="translate({x1-390}, {ya0+14})" font-size="10.5" fill="#cbd5e1">
        <line x1="0" y1="-4" x2="18" y2="-4" stroke="#facc15" stroke-width="2.4"/><text x="23" y="0">K_t (13 local rules)</text>
        <line x1="135" y1="-4" x2="153" y2="-4" stroke="#38bdf8" stroke-width="1.8"/><text x="158" y="0">q_t^(1) (rep 1)</text>
        <line x1="255" y1="-4" x2="273" y2="-4" stroke="#a855f7" stroke-width="1.8"/><text x="278" y="0">q_t^(2) (rep 2, I=20.61s)</text>
      </g>

      <!-- Panel B -->
      <rect x="{x0}" y="{yb0}" width="{x1-x0}" height="{yb1-yb0}" fill="#0f172a" stroke="#1e293b"/>
      <text x="{x0+8}" y="{yb0-8}" fill="#e2e8f0" font-size="12" font-weight="700">
        B. 10 Old Multiplicative Bias Rules b_{{t,d,i}} = 1 + added_bias_{{t,d,i}} ∈ [2.8, 7.4] — 93.61% of Codon Sites Stay Untouched at b = 1.00!
      </text>
      <text x="{x0-8}" y="{yb0+10}" fill="#64748b" font-size="10" text-anchor="end">7.5×</text>
      <text x="{x0-8}" y="{(yb0+yb1)/2+4:.0f}" fill="#64748b" font-size="10" text-anchor="end">4.0×</text>
      <text x="{x0-8}" y="{yb1-3}" fill="#10b981" font-size="10" font-weight="700" text-anchor="end">1.0×</text>
      {''.join(bias_paths)}
      <g transform="translate({x1-430}, {yb0+14})" font-size="10.5" fill="#cbd5e1">
        <line x1="0" y1="-4" x2="16" y2="-4" stroke="#0ea5e9" stroke-width="2"/><text x="20" y="0">3' AA/CC/GG/UU (3.0–6.0×)</text>
        <line x1="175" y1="-4" x2="191" y2="-4" stroke="#ec4899" stroke-width="2"/><text x="195" y="0">5' AA/CC/GG/UU (3.2–5.8×)</text>
        <line x1="348" y1="-4" x2="364" y2="-4" stroke="#ef4444" stroke-width="2"/><text x="368" y="0">GC/AU (5.2–7.2×)</text>
      </g>

      <!-- Panel C -->
      <rect x="{x0}" y="{yc0}" width="{x1-x0}" height="{yc1-yc0}" fill="#0f172a" stroke="#1e293b"/>
      <text x="{x0+8}" y="{yc0-8}" fill="#e2e8f0" font-size="12" font-weight="700">
        C. Consequence of 93.61% Sparsity: Positionwise Median Collapses onto K_t (PCC = {r_med:.4f}), While Geometric Mean H_t Retains 1/N Spike Residue (PCC = {r_geom:.4f})
      </text>
      <text x="{x0-8}" y="{yc0+10}" fill="#64748b" font-size="10" text-anchor="end">3.2</text>
      <text x="{x0-8}" y="{yc1}" fill="#64748b" font-size="10" text-anchor="end">0.0</text>
      <path d="{p_c_lib}" fill="none" stroke="#475569" stroke-width="1.1" stroke-dasharray="2,2"/>
      <path d="{p_c_geom}" fill="none" stroke="#fb7185" stroke-width="1.6"/>
      <path d="{p_c_K}" fill="none" stroke="#facc15" stroke-width="2.2"/>
      <path d="{p_c_med}" fill="none" stroke="#34d399" stroke-width="1.6" stroke-dasharray="5,3"/>
      <g transform="translate({x1-520}, {yc0+14})" font-size="10.5" fill="#cbd5e1">
        <line x1="0" y1="-4" x2="16" y2="-4" stroke="#facc15" stroke-width="2.4"/><text x="20" y="0">True K_t</text>
        <line x1="82" y1="-4" x2="98" y2="-4" stroke="#34d399" stroke-width="2" stroke-dasharray="4,2"/><text x="102" y="0">Positionwise Median ({r_med:.4f})</text>
        <line x1="270" y1="-4" x2="286" y2="-4" stroke="#fb7185" stroke-width="2"/><text x="290" y="0">Geometric Ref H_t ({r_geom:.4f})</text>
        <line x1="435" y1="-4" x2="451" y2="-4" stroke="#64748b" stroke-width="1.5" stroke-dasharray="2,2"/><text x="455" y="0">Single Lib</text>
      </g>
      {''.join(ticks_x)}
    </svg>
    """


def build_svg_v1_dilution():
    """Build SVG for Slide 7: RiboUnmix v1 N=1..10 passive 1-1/N dilution curve & biased-site residual."""
    W, H = 980, 290
    # Left plot: N=1..10 dilution curve
    lx0, lx1, ly0, ly1 = 58, 465, 34, 245
    ns = [1, 2, 3, 5, 7, 10]
    pcc_v1 = [0.6590, 0.8065, 0.8698, 0.9355, 0.9557, 0.9714]
    pcc_H = [0.6400, 0.7950, 0.8620, 0.9310, 0.9520, 0.9693]
    pcc_med = [0.6400, 0.7950, 0.9965, 0.9988, 0.9991, 0.9992]

    p_v1 = svg_line_path(ns, pcc_v1, lx0, lx1, ly0, ly1, 0.60, 1.01)
    p_H = svg_line_path(ns, pcc_H, lx0, lx1, ly0, ly1, 0.60, 1.01)
    p_med = svg_line_path(ns, pcc_med, lx0, lx1, ly0, ly1, 0.60, 1.01)

    dots = []
    for n_val, y_v1, y_h in zip(ns, pcc_v1, pcc_H):
        px = lx0 + (n_val - 1) / 9.0 * (lx1 - lx0)
        py_v1 = ly1 - (y_v1 - 0.60) / 0.41 * (ly1 - ly0)
        py_h = ly1 - (y_h - 0.60) / 0.41 * (ly1 - ly0)
        dots.append(f'<circle cx="{px:.1f}" cy="{py_v1:.1f}" r="4" fill="#38bdf8"/>')
        dots.append(f'<circle cx="{px:.1f}" cy="{py_h:.1f}" r="3.5" fill="#fb7185"/>')
        dots.append(f'<text x="{px:.1f}" y="{ly1+16}" fill="#94a3b8" font-size="10" text-anchor="middle">N={n_val}</text>')
        dots.append(f'<text x="{px:.1f}" y="{py_v1-8:.1f}" fill="#38bdf8" font-size="9.5" font-weight="700" text-anchor="middle">{y_v1:.3f}</text>')

    # Right plot: Biased vs Unbiased Site Recovery & Depth Insensitivity
    rx0, rx1, ry0, ry1 = 545, 950, 34, 245
    bars = [
        ("Unbiased Codons (93.6%)", 0.9718, "#10b981"),
        ("Biased Codons: 3p4 (N=4)", 0.4918, "#f43f5e"),
        ("Biased Codons: all_ten (N=10)", 0.6634, "#fb7185"),
        ("Depth C=0.25 (all_ten)", 0.9685, "#38bdf8"),
        ("Depth C=2.0 (all_ten)", 0.9714, "#0ea5e9"),
        ("Depth C=20.0 (all_ten)", 0.9679, "#0284c7"),
    ]
    bar_svg = []
    bh = 22
    gap = 11
    for i, (label, val, col) in enumerate(bars):
        by = ry0 + 10 + i * (bh + gap)
        bw = val * (rx1 - rx0 - 165)
        bar_svg.append(f'<text x="{rx0}" y="{by+15}" fill="#cbd5e1" font-size="10.5">{label}</text>')
        bar_svg.append(f'<rect x="{rx0+165}" y="{by}" width="{bw:.1f}" height="{bh}" rx="4" fill="{col}" opacity="0.88"/>')
        bar_svg.append(f'<text x="{rx0+171+bw:.1f}" y="{by+15}" fill="#f8fafc" font-size="10.5" font-weight="700">{val:.4f}</text>')

    return rf"""
    <svg viewBox="0 0 {W} {H}" class="slide-svg">
      <rect x="0" y="0" width="{W}" height="{H}" rx="10" fill="#0b1120" stroke="#1e293b"/>
      <!-- Left subplot -->
      <rect x="{lx0}" y="{ly0}" width="{lx1-lx0}" height="{ly1-ly0}" fill="#0f172a" stroke="#1e293b"/>
      <text x="{lx0}" y="{ly0-10}" fill="#e2e8f0" font-size="12" font-weight="700">
        A. RiboUnmix v1 Follows the Passive 1 − 1/N Geometric Dilution Curve H_t^(N)
      </text>
      <text x="{lx0-8}" y="{ly0+8}" fill="#64748b" font-size="10" text-anchor="end">1.00</text>
      <text x="{lx0-8}" y="{(ly0+ly1)/2:.0f}" fill="#64748b" font-size="10" text-anchor="end">0.80</text>
      <text x="{lx0-8}" y="{ly1}" fill="#64748b" font-size="10" text-anchor="end">0.60</text>
      <path d="{p_med}" fill="none" stroke="#34d399" stroke-width="1.8" stroke-dasharray="5,3"/>
      <path d="{p_H}" fill="none" stroke="#fb7185" stroke-width="2.0" stroke-dasharray="3,3"/>
      <path d="{p_v1}" fill="none" stroke="#38bdf8" stroke-width="2.5"/>
      {''.join(dots)}
      <g transform="translate({lx0+14}, {ly1-48})" font-size="10" fill="#cbd5e1">
        <line x1="0" y1="-3" x2="16" y2="-3" stroke="#38bdf8" stroke-width="2.5"/><text x="22" y="0">RiboUnmix v1 PCC(L_t, K_t)</text>
        <line x1="0" y1="12" x2="16" y2="12" stroke="#fb7185" stroke-width="2" stroke-dasharray="3,3"/><text x="22" y="15">Noiseless Geometric Target H_t^(N)</text>
        <line x1="0" y1="27" x2="16" y2="27" stroke="#34d399" stroke-width="1.8" stroke-dasharray="5,3"/><text x="22" y="30">Positionwise Median Baseline (0.9992 at N=10)</text>
      </g>

      <!-- Right subplot -->
      <text x="{rx0}" y="{ry0-10}" fill="#e2e8f0" font-size="12" font-weight="700">
        B. Biased-Site Collapse (49.2%–66.3%) &amp; Complete Depth Insensitivity (80× Range)
      </text>
      {''.join(bar_svg)}
    </svg>
    """
