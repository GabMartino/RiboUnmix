#!/usr/bin/env python3
"""Generate compact, clean, non-chaotic ICML Synthetic Benchmark Overview figure (Figure 1).

Row 1 (A-C): Focused 32-codon stall-aligned windows [-24, +7] comparing intrinsic
             kinetics K_t (dashed black) vs realized TASEP occupancy q_bar_t (blue)
             across Dilute (50.2%), Moderate traffic (41.4%), and Heavy queueing (8.5%),
             strictly bounding peak height across the entire window so the single stall
             at 0 and the -10 / -20 steric pileup waves fill the y-axis cleanly.
Row 2 (D-G): Focused 12-codon coding window showing Family A (A1, A2 mean + shaded range),
             Family B (B1, B2 mean + shaded range), and the Panel mean across P1-P4,
             eliminating 5-line sawtooth clutter while making all 4 mechanisms crystal clear.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Utils.synthetic_capture_features import capture_effects, fragment_features, mean_one  # noqa: E402

CAPTURE_ROOT = ROOT / "Datasets/Synthetic_realistic_tasep_capture_data"
META_CSV = ROOT / "results/ribounmix_realistic_tasep_reformulations_123_b32_seed42/analysis/biological_truth_metadata.csv"
SEQ_PARQUET = ROOT / "Datasets/data/sequence/MANE.selection.cds_codons.parquet"
OUT_PDF = ROOT / "ICML_draft/figures/main/synthetic_data_overview.pdf"

INK = "#141414"
MUTED = "#555555"
SPINE = "#b5b5b5"
K_COL = "#1f1f1f"
Q_COL = "#1d6fe8"
COL_A = "#d95f02"
COL_B = "#0f8b6d"


def set_style() -> None:
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Times"],
        "text.latex.preamble": r"\usepackage{times}\usepackage{amsmath}\usepackage{amssymb}\usepackage{bm}",
        "font.size": 6.4,
        "axes.titlesize": 6.6,
        "axes.labelsize": 6.2,
        "xtick.labelsize": 5.8,
        "ytick.labelsize": 5.8,
        "legend.fontsize": 5.6,
        "axes.linewidth": 0.55,
        "axes.edgecolor": SPINE,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 1.9,
        "ytick.major.size": 1.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "axes.titlelocation": "left",
        "legend.frameon": False,
    })


def pick_clean_stall_window(
    K: np.ndarray,
    q: np.ndarray,
    left: int,
    right: int,
    mode: str,
) -> tuple[int, int, int, float]:
    """Select an isolated stall peak pk with calm background and bounded height across ALL codons."""
    margin = 16
    best_score = -1e9
    best = (margin, margin + left + right, margin + left, -1e9)
    for pk in range(margin + left, len(K) - margin - right):
        s = pk - left
        e = pk + right
        kw = K[s:e]
        qw = q[s:e]
        # Strictly require pk itself to be the maximum of K across the ENTIRE window
        if int(np.argmax(kw)) != left:
            continue
        k_pk = float(kw[left])
        if k_pk < 3.0 or k_pk > 7.2 or float(np.max(qw)) > 8.2:
            continue
        mask_other = np.ones(len(kw), dtype=bool)
        mask_other[max(0, left - 1) : min(len(kw), left + 2)] = False
        other_k = kw[mask_other]
        if float(np.max(other_k)) > 0.48 * k_pk:
            continue
        bg_roughness = float(np.std(other_k)) + 0.5 * float(np.mean(np.abs(np.diff(other_k))))

        if mode == "dil":
            err = float(np.max(np.abs(qw - kw)))
            score = 1.1 * k_pk - 4.0 * err - 3.2 * bg_roughness
        elif mode == "mod":
            if float(np.max(kw[: left - 3])) > 2.1:
                continue
            sh10 = float(np.max(qw[left - 11 : left - 8] - kw[left - 11 : left - 8]))
            sh20 = float(np.max(qw[left - 21 : left - 18] - kw[left - 21 : left - 18]))
            far_excess = float(np.mean(np.abs(qw[: left - 13] - kw[: left - 13])))
            if sh10 < 1.3 or sh10 > 0.95 * k_pk:
                continue
            score = 2.8 * sh10 - 2.4 * sh20 - 3.2 * far_excess - 3.0 * bg_roughness
        else:  # queue: tall, prominent -10 and -20 pileup peaks comparable to the stall at 0!
            q10 = float(np.max(qw[left - 11 : left - 8]))
            q20 = float(np.max(qw[left - 21 : left - 18]))
            w1 = q10 - float(np.mean(kw[left - 11 : left - 8]))
            w2 = q20 - float(np.mean(kw[left - 21 : left - 18]))
            valley1 = float(np.min(qw[left - 7 : left - 3]))
            valley2 = float(np.min(qw[left - 17 : left - 13]))
            if w1 < 1.8 or w2 < 1.4 or q10 < 0.50 * k_pk:
                continue
            contrast = 0.55 * (w1 + w2) - 0.65 * (valley1 + valley2)
            score = 2.4 * contrast - 2.8 * bg_roughness - 0.5 * float(np.mean(np.abs(qw[left + 2 :] - kw[left + 2 :])))
        if score > best_score:
            best_score = score
            best = (s, e, pk, score)
    return best


def main() -> None:
    set_style()
    meta = pd.read_csv(META_CSV)
    b_df = pd.read_parquet(
        CAPTURE_ROOT / "biological_references.parquet",
        columns=["transcript_id", "K_profile", "q_bar"],
    ).set_index("transcript_id")
    s_df = pd.read_parquet(SEQ_PARQUET).set_index("transcript_id")
    design = yaml.safe_load((CAPTURE_ROOT / "capture_design.yaml").read_text())
    coeffs = json.loads((CAPTURE_ROOT / "bias_profile/coefficients.json").read_text())

    LEFT, RIGHT = 24, 8  # Focused 32-codon window around stall at 0: [-24, +7]

    dil_cands = meta[(meta.traffic_regime == "dilute") & (meta.n_codons.between(160, 700)) & (meta.pcc_K_qbar > 0.985)]
    mod_cands = meta[(meta.traffic_regime == "moderate_traffic") & (meta.n_codons.between(160, 700)) & (meta.pcc_K_qbar.between(0.72, 0.92))]
    que_cands = meta[(meta.traffic_regime == "high_queueing") & (meta.n_codons.between(150, 800))]

    def choose_best(cands: pd.DataFrame, mode: str) -> tuple[str, int, int, int]:
        best_t = None
        best_sc = -1e9
        best_win = (0, LEFT + RIGHT, LEFT)
        for tid in cands["transcript_id"].head(400):
            K = mean_one(np.asarray(b_df.loc[tid, "K_profile"], dtype=np.float64))
            q = mean_one(np.asarray(b_df.loc[tid, "q_bar"], dtype=np.float64))
            s, e, pk, sc = pick_clean_stall_window(K, q, LEFT, RIGHT, mode)
            if sc > best_sc:
                best_sc = sc
                best_t = tid
                best_win = (s, e, pk)
        assert best_t is not None, f"No clean window found for {mode}"
        return best_t, *best_win

    tid_dil, s_dil, e_dil, pk_dil = choose_best(dil_cands, "dil")
    tid_mod, s_mod, e_mod, pk_mod = choose_best(mod_cands, "mod")
    tid_que, s_que, e_que, pk_que = choose_best(que_cands, "queue")

    fig = plt.figure(figsize=(7.35, 1.98))
    gs = fig.add_gridspec(2, 12, height_ratios=[1.0, 0.94], hspace=0.94, wspace=0.78)

    rel_x = np.arange(-LEFT, RIGHT)
    top_specs = [
        (gs[0, 0:4], tid_dil, s_dil, e_dil, r"\textbf{(A) Dilute (50.2\%)}", r"Occupancy matches $\mathbf{K}_t$"),
        (gs[0, 4:8], tid_mod, s_mod, e_mod, r"\textbf{(B) Moderate traffic (41.4\%)}", r"Single queued shoulder at $-10$"),
        (gs[0, 8:12], tid_que, s_que, e_que, r"\textbf{(C) Heavy queueing (8.5\%)}", r"Periodic 10-codon waves ($-20, -10, 0$)"),
    ]

    for idx, (slot, tid, s, e, title, subtitle) in enumerate(top_specs):
        ax = fig.add_subplot(slot)
        K = mean_one(np.asarray(b_df.loc[tid, "K_profile"], dtype=np.float64))
        q = mean_one(np.asarray(b_df.loc[tid, "q_bar"], dtype=np.float64))
        kw, qw = K[s:e], q[s:e]

        ax.axvline(0, color="#c8c8c8", lw=0.55, ls="--", zorder=0)
        if idx >= 1:
            ax.axvline(-10, color="#dcdcdc", lw=0.5, ls=":", zorder=0)
        if idx == 2:
            ax.axvline(-20, color="#dcdcdc", lw=0.5, ls=":", zorder=0)

        ax.fill_between(rel_x, kw, qw, where=(qw > kw), color=Q_COL, alpha=0.18, interpolate=True, lw=0)
        ax.plot(rel_x, kw, color=K_COL, ls="--", lw=1.0, label=r"Intrinsic $\mathbf{K}_t$")
        ax.plot(rel_x, qw, color=Q_COL, ls="-", lw=1.2, label=r"Occupancy $\bar{\mathbf{q}}_t$")

        ymax = max(float(np.max(kw)), float(np.max(qw))) * 1.24
        ax.set_ylim(0, ymax)
        ax.set_yticks([0, round(ymax * 0.4), round(ymax * 0.8)])
        ax.set_xlim(-LEFT, RIGHT - 1)
        ax.set_xticks([-20, -10, 0])
        ax.set_xticklabels([r"$-20$", r"$-10$", r"$0$ (stall)"])
        ax.set_title(title, pad=6.4)
        ax.text(0.0, 1.02, subtitle, transform=ax.transAxes, fontsize=5.3, color=MUTED)
        ax.set_xlabel("Codons relative to stall", labelpad=0.8)
        if idx == 0:
            ax.set_ylabel("Mean-one profile")
            ax.legend(loc="upper left", handlelength=1.35, borderpad=0.05, labelspacing=0.12)
        if idx == 2:
            p0_idx = LEFT - 11 + int(np.argmax(qw[LEFT - 11 : LEFT - 8]))
            p1_idx = LEFT - 21 + int(np.argmax(qw[LEFT - 21 : LEFT - 18]))
            x0, x1 = rel_x[p0_idx], rel_x[p1_idx]
            y_bar = max(float(qw[p0_idx]), float(qw[p1_idx])) + ymax * 0.06
            ax.annotate(
                "", xy=(x1, y_bar), xytext=(x0, y_bar),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=0.65, shrinkA=0, shrinkB=0),
            )
            ax.text(0.5 * (x0 + x1), y_bar + ymax * 0.015, "10 codons", ha="center", va="bottom", fontsize=5.3, color=INK)

    # Bottom row: Clean 12-codon window showing Family A (mean + A1/A2 band),
    # Family B (mean + B1/B2 band), and bold Panel mean across P1-P4.
    W_BOT = 12
    K_ref = mean_one(np.asarray(b_df.loc[tid_dil, "K_profile"], dtype=np.float64))
    codons_raw = s_df.loc[tid_dil, "codons"]
    codons = [codons_raw[j : j + 3] for j in range(0, len(codons_raw), 3)] if isinstance(codons_raw, str) else [str(c) for c in list(codons_raw)]
    if len(codons) == len(K_ref) + 1:
        codons = codons[:-1]
    feats = fragment_features(codons, design)
    mechs_by_name = {m["name"]: m for m in design["mechanisms"]}

    cap_p1, _ = capture_effects(feats, mechs_by_name["proposal1_end_motifs"], design, coeffs)
    cap_p4, _ = capture_effects(feats, mechs_by_name["proposal4_protocol_families"], design, coeffs)
    best_sb = 24
    best_bscore = -1e9
    for sb in range(20, len(codons) - W_BOT - 20):
        af = feats["a_first"][sb : sb + W_BOT]
        n_a = int(np.sum(af > 0.5))
        if not (2 <= n_a <= 3):
            continue
        if af[0] > 0.5 or af[-1] > 0.5 or np.any((af[:-1] > 0.5) & (af[1:] > 0.5)):
            continue
        p1_mean_std = float(np.std(cap_p1[:, sb : sb + W_BOT].mean(axis=0)))
        p1_fam_diff = float(np.mean(np.abs(cap_p1[:2, sb : sb + W_BOT].mean(0) - cap_p1[2:, sb : sb + W_BOT].mean(0))))
        p4_mean_w = cap_p4[:, sb : sb + W_BOT].mean(axis=0)
        p4_min_a = float(np.min(p4_mean_w[af > 0.5]))
        p4_max_na = float(np.max(p4_mean_w[af <= 0.5]))
        sc = 1.6 * p1_fam_diff - 2.2 * p1_mean_std + 9.0 * (p4_min_a - p4_max_na)
        if sc > best_bscore:
            best_bscore = sc
            best_sb = sb

    xb = np.arange(1, W_BOT + 1)
    mech_specs = [
        ("proposal1_end_motifs", r"\textbf{(D) P1: Fixed-offset}", r"Local motifs ($\bar{b}\approx 0.25$)"),
        ("proposal2_variable_fragments", r"\textbf{(E) P2: Offset mix}", r"Variable offsets ($\bar{b}\approx 0.25$)"),
        ("proposal3_length_gc_pair", r"\textbf{(F) P3: Nonlinear}", r"Multi-position ($\bar{b}\approx 0.50$)"),
        ("proposal4_protocol_families", r"\textbf{(G) P4: Shared bias}", r"Common peaks ($\bar{b}\approx 0.06$)"),
    ]

    for j, (mname, title, subtitle) in enumerate(mech_specs):
        ax = fig.add_subplot(gs[1, 3 * j : 3 * (j + 1)])
        cap, _ = capture_effects(feats, mechs_by_name[mname], design, coeffs)
        cw = cap[:, best_sb : best_sb + W_BOT]
        fam_a_mean = 0.5 * (cw[0] + cw[1])
        fam_b_mean = 0.5 * (cw[2] + cw[3])
        panel_mean = cw.mean(axis=0)

        if mname == "proposal4_protocol_families":
            a_first = feats["a_first"][best_sb : best_sb + W_BOT] > 0.5
            for pos, is_a in zip(xb, a_first):
                if is_a:
                    ax.axvspan(pos - 0.36, pos + 0.36, color="#f59e0b", alpha=0.22, lw=0, zorder=0)

        # Within-subgroup range (A1..A2 and B1..B2) + clean subgroup curves + bold panel mean
        ax.fill_between(xb, np.minimum(cw[0], cw[1]), np.maximum(cw[0], cw[1]), color=COL_A, alpha=0.18, lw=0)
        ax.fill_between(xb, np.minimum(cw[2], cw[3]), np.maximum(cw[2], cw[3]), color=COL_B, alpha=0.18, lw=0)
        ax.plot(xb, fam_a_mean, color=COL_A, lw=1.0, marker="o", ms=1.8, alpha=0.92)
        ax.plot(xb, fam_b_mean, color=COL_B, lw=1.0, marker="o", ms=1.8, alpha=0.92)
        ax.plot(xb, panel_mean, color=K_COL, lw=1.35, ls="--", zorder=4)

        ax.set_title(title, pad=6.4)
        ax.text(0.0, 1.02, subtitle, transform=ax.transAxes, fontsize=5.3, color=MUTED)
        ax.set_xlim(0.6, W_BOT + 0.4)
        ax.set_xticks([1, 4, 8, 12])
        if mname == "proposal4_protocol_families":
            ymax = max(0.22, float(np.max(cw)) * 1.20)
            ax.set_ylim(0, ymax)
            ax.set_yticks([0.0, 0.1, 0.2])
        else:
            ax.set_ylim(0, 1.0)
            ax.set_yticks([0.0, 0.5, 1.0])
            if j in (1, 2):
                ax.set_yticklabels([])
        ax.set_xlabel("Codon in window", labelpad=0.8)
        if j == 0:
            ax.set_ylabel(r"Capture bias $b_{t,d,i}$")
            handles = [
                Line2D([0], [0], color=COL_A, lw=1.0, marker="o", ms=1.8, label="Group A (A1, A2)"),
                Line2D([0], [0], color=COL_B, lw=1.0, marker="o", ms=1.8, label="Group B (B1, B2)"),
                Line2D([0], [0], color=K_COL, lw=1.3, ls="--", label="Panel mean"),
            ]
            ax.legend(
                handles=handles, loc="upper right",
                handlelength=1.25, borderpad=0.04, labelspacing=0.10,
            )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)
    print(f"Wrote {OUT_PDF} (dil={tid_dil}@{pk_dil}, mod={tid_mod}@{pk_mod}, que={tid_que}@{pk_que}, bot_sb={best_sb})")


if __name__ == "__main__":
    main()
