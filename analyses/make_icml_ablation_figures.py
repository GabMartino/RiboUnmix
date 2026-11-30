#!/usr/bin/env python3
"""Generate publication-grade Appendix G figures replacing the dense ablation table
and fixing layout/label collisions in the gene-driver and multi-metric plots:
  1. ICML_draft/figures/appendix/synthetic/ablations_panels.pdf (2x2 multi-axis ablation plot)
  2. ICML_draft/figures/appendix/synthetic/gene_drivers_and_metrics.pdf (clean collision-free 3-panel plot)
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR = ROOT / "ICML_draft/data"
FIG_DIR = ROOT / "ICML_draft/figures/appendix/synthetic"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8.0,
        "axes.titlesize": 8.4,
        "axes.labelsize": 7.9,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.1,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def make_ablation_figure() -> None:
    adf = pd.read_csv(DATA_DIR / "ablations_comprehensive_mean_ci.csv")

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.85), gridspec_kw={"hspace": 0.44, "wspace": 0.34})
    axA, axB, axC, axD = axes.flat

    def get_pt(col: str, arm: str) -> tuple[float, float] | None:
        sub = adf[(adf["column"] == col) & (adf["arm"] == arm)]
        if len(sub) == 0:
            return None
        m = float(sub["mean_pcc_K"].iloc[0])
        c = float(sub["ci_half_K"].iloc[0])
        if not np.isfinite(m):
            return None
        return m, c

    # Panel A: Gauge exponent tau sweep
    tau_x = [0, 1, 2, 3, 4, 5]
    tau_labels = [r"$\to 0$", "0.5", "1", "2", "3", "5"]
    tau_eq_arms = [
        "predicted_gamma_equal_tau_geom",
        "predicted_gamma_equal_tau0p5",
        "predicted_gamma_equal_tau1",
        "predicted_gamma_equal",
        "predicted_gamma_equal_tau3",
        "predicted_gamma_equal_tau5",
    ]
    tau_qc_arms = [
        "predicted_gamma_score_tau_geom",
        "predicted_gamma_score_tau0p5",
        "predicted_gamma_score_tau1",
        "predicted_gamma_score",
        "predicted_gamma_score_tau3",
        "predicted_gamma_score_tau5",
    ]
    series_A = [
        ("bal_all16_2", tau_qc_arms, "All-16 $E{=}2$ (QC)", "#0f766e", "D", "-"),
        ("bal_all16_2", tau_eq_arms, "All-16 $E{=}2$ (eq.)", "#14b8a6", "d", ":"),
        ("mix_p14_1", tau_eq_arms, "Mix P1-P4 (eq.)", "#d97706", "^", "-"),
        ("bal_p14_025", tau_eq_arms, "P1-P4 $E{=}0.25$ (eq.)", "#2563eb", "o", "-"),
        ("bal_p14_20", tau_eq_arms, "P1-P4 $E{=}20$ (eq.)", "#60a5fa", "s", "--"),
        ("mix_p14_1", tau_qc_arms, "Mix P1-P4 (QC)", "#dc2626", "v", "--"),
    ]
    for col, arms, lab, color, mk, ls in series_A:
        xs, ys, es = [], [], []
        for xi, arm in zip(tau_x, arms):
            pt = get_pt(col, arm)
            if pt is not None:
                xs.append(xi)
                ys.append(pt[0])
                es.append(pt[1])
        axA.errorbar(xs, ys, yerr=es, color=color, marker=mk, ls=ls, lw=1.3, ms=3.7, capsize=1.9, label=lab)
    axA.axvline(3, color="#334155", ls="--", lw=0.85, alpha=0.7)
    axA.text(3.10, 0.816, "Canon.", fontsize=6.2, color="#334155")
    axA.set_xticks(tau_x)
    axA.set_xticklabels(tau_labels)
    axA.set_xlabel(r"Conservation gauge exponent $\tau$")
    axA.set_ylabel(r"Mean $\mathrm{PCC}(\mathbf{L}_t,\mathbf{K}_t)$")
    axA.set_title(r"A. Power-mean gauge exponent $\tau$", fontweight="bold", pad=6)
    axA.set_ylim(0.642, 0.828)
    axA.grid(color="#e5e7eb", lw=0.45)
    axA.legend(loc="lower center", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=5.6, columnspacing=0.6, handlelength=1.4)

    # Panel B: 25x NB2 dispersion misspecification alpha + learned alpha
    alp_x = [0, 1, 2, 3, 4, 5]
    alp_labels = ["0.02", "0.05", "0.10*", "0.25", "0.50", "Learned"]
    alp_eq_arms = [
        "predicted_gamma_equal_alpha0p02",
        "predicted_gamma_equal_alpha0p05",
        "predicted_gamma_equal",
        "predicted_gamma_equal_alpha0p25",
        "predicted_gamma_equal_alpha0p50",
        "predicted_gamma_equal_learned_alpha",
    ]
    alp_qc_arms = [
        "predicted_gamma_score_alpha0p02",
        "predicted_gamma_score_alpha0p05",
        "predicted_gamma_score",
        "predicted_gamma_score_alpha0p25",
        "predicted_gamma_score_alpha0p50",
        "predicted_gamma_score_learned_alpha",
    ]
    series_B = [
        ("bal_all16_025", alp_qc_arms, "All-16 $E{=}0.25$ (QC)", "#0f766e", "D", "-"),
        ("bal_all16_20", alp_qc_arms, "All-16 $E{=}20$ (QC)", "#14b8a6", "d", "--"),
        ("mix_p14_3", alp_eq_arms, "Mix 2/1/1 (eq.)", "#d97706", "^", "-"),
        ("bal_p14_025", alp_eq_arms, "P1-P4 $E{=}0.25$ (eq.)", "#2563eb", "o", "-"),
        ("bal_p14_20", alp_eq_arms, "P1-P4 $E{=}20$ (eq.)", "#60a5fa", "s", "--"),
        ("mix_p14_1", alp_qc_arms, "Mix 1/2/1 (QC)", "#dc2626", "v", "--"),
    ]
    for col, arms, lab, color, mk, ls in series_B:
        xs, ys, es = [], [], []
        for xi, arm in zip(alp_x, arms):
            pt = get_pt(col, arm)
            if pt is not None:
                xs.append(xi)
                ys.append(pt[0])
                es.append(pt[1])
        axB.errorbar(xs, ys, yerr=es, color=color, marker=mk, ls=ls, lw=1.3, ms=3.7, capsize=1.9, label=lab)
    axB.axvline(2, color="#334155", ls="--", lw=0.85, alpha=0.7)
    axB.set_xticks(alp_x)
    axB.set_xticklabels(alp_labels)
    axB.set_xlabel(r"NB2 dispersion $\alpha$ (*true $=0.10$)")
    axB.set_ylabel(r"Mean $\mathrm{PCC}(\mathbf{L}_t,\mathbf{K}_t)$")
    axB.set_title(r"B. $25\times$ dispersion misspecification", fontweight="bold", pad=6)
    axB.set_ylim(0.665, 0.828)
    axB.grid(color="#e5e7eb", lw=0.45)
    axB.legend(loc="lower center", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=5.6, columnspacing=0.6, handlelength=1.4)

    # Panel C: Scale parameterization, auxiliary PCC loss, & equal vs QC pi
    cfg_rows = [
        ("Canon. $S_{t,d}$ (eq.)", "predicted_gamma_equal"),
        ("Obs. $S^{(r)}_{t,d}$ (eq.)", "normalized_gamma_equal"),
        ("Profiled NB (eq.)", "profiled_gamma_equal"),
        ("NB2+PCC (eq.)", "predicted_gamma_equal_composite_pcc"),
        ("Canon. $S_{t,d}$ (QC)", "predicted_gamma_score"),
        ("NB2+PCC (QC)", "predicted_gamma_score_composite_pcc"),
        ("Uncorrected ($\\gamma=1$)", "predicted_unity"),
    ]
    y_pos = np.arange(len(cfg_rows))[::-1]
    regimes_C = [
        ("bal_p14_20", "Bal. P1-P4 ($E{=}20$)", "#2563eb", "o", +0.20),
        ("bal_all16_025", "Bal. All-16 ($E{=}0.25$)", "#0f766e", "D", +0.07),
        ("mix_p14_1", "Mix P1-P4 (1/2/1)", "#d97706", "^", -0.07),
        ("mix_p14_2", "Mix P1-P4 (1/1/2)", "#dc2626", "v", -0.20),
    ]
    for col, lab, color, mk, dy in regimes_C:
        xs, ys, es = [], [], []
        for yi, (_, arm) in zip(y_pos, cfg_rows):
            pt = get_pt(col, arm)
            if pt is not None:
                xs.append(pt[0])
                ys.append(yi + dy)
                es.append(pt[1])
        axC.errorbar(xs, ys, xerr=es, fmt=mk, color=color, ms=4.0, elinewidth=1.1, capsize=1.8, label=lab)
    axC.axhline(2.5, color="#cbd5e1", ls=":", lw=0.8)
    axC.axhline(0.5, color="#cbd5e1", ls=":", lw=0.8)
    axC.set_yticks(y_pos)
    axC.set_yticklabels([r[0] for r in cfg_rows], fontsize=6.5)
    axC.set_xlabel(r"Mean $\mathrm{PCC}(\mathbf{L}_t,\mathbf{K}_t)$")
    axC.set_title(r"C. Scale heads, aux. loss, and $\pi$ weights", fontweight="bold", pad=6)
    axC.set_xlim(0.665, 0.832)
    axC.grid(axis="x", color="#e5e7eb", lw=0.45)
    axC.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, fontsize=5.7)

    # Panel D: Shape-only NB2 mean-gradient rescaling (beta-DNSO)
    beta_x = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    beta_eq_fix = [
        "predicted_gamma_equal",
        "predicted_gamma_equal_beta0p2",
        "predicted_gamma_equal_beta0p4",
        "predicted_gamma_equal_beta0p6",
        "predicted_gamma_equal_beta0p8",
        "predicted_gamma_equal_beta1p0",
    ]
    beta_eq_lrn = [
        "predicted_gamma_equal_learned_alpha",
        "predicted_gamma_equal_learned_alpha_beta0p2",
        "predicted_gamma_equal_learned_alpha_beta0p4",
        "predicted_gamma_equal_learned_alpha_beta0p6",
        "predicted_gamma_equal_learned_alpha_beta0p8",
        "predicted_gamma_equal_learned_alpha_beta1p0",
    ]
    beta_qc_fix = [
        "predicted_gamma_score",
        "predicted_gamma_score_beta0p2",
        "predicted_gamma_score_beta0p4",
        "predicted_gamma_score_beta0p6",
        "predicted_gamma_score_beta0p8",
        "predicted_gamma_score_beta1p0",
    ]
    beta_qc_lrn = [
        "predicted_gamma_score_learned_alpha",
        "predicted_gamma_score_learned_alpha_beta0p2",
        "predicted_gamma_score_learned_alpha_beta0p4",
        "predicted_gamma_score_learned_alpha_beta0p6",
        "predicted_gamma_score_learned_alpha_beta0p8",
        "predicted_gamma_score_learned_alpha_beta1p0",
    ]
    series_D = [
        ("bal_all16_2", beta_qc_fix, "All-16 $E{=}2$ (fix $\\alpha$)", "#0f766e", "D", "-"),
        ("bal_all16_2", beta_qc_lrn, "All-16 $E{=}2$ (lrn $\\alpha$)", "#14b8a6", "d", "--"),
        ("mix_p14_1", beta_eq_fix, "Mix 1/2/1 (fix $\\alpha$)", "#d97706", "^", "-"),
        ("mix_p14_1", beta_eq_lrn, "Mix 1/2/1 (lrn $\\alpha$)", "#f59e0b", "v", "--"),
        ("bal_p14_20", beta_eq_fix, "P1-P4 $E{=}20$ (fix $\\alpha$)", "#2563eb", "o", "-"),
        ("bal_p14_20", beta_eq_lrn, "P1-P4 $E{=}20$ (lrn $\\alpha$)", "#60a5fa", "s", "--"),
    ]
    for col, arms, lab, color, mk, ls in series_D:
        xs, ys, es = [], [], []
        for xi, arm in zip(beta_x, arms):
            pt = get_pt(col, arm)
            if pt is not None:
                xs.append(xi)
                ys.append(pt[0])
                es.append(pt[1])
        axD.errorbar(xs, ys, yerr=es, color=color, marker=mk, ls=ls, lw=1.3, ms=3.7, capsize=1.9, label=lab)
    axD.axvline(0.0, color="#334155", ls="--", lw=0.85, alpha=0.7)
    axD.set_xticks(beta_x)
    axD.set_xlabel(r"NB2 gradient rescaling $\beta$ (canonical $\beta=0$)")
    axD.set_ylabel(r"Mean $\mathrm{PCC}(\mathbf{L}_t,\mathbf{K}_t)$")
    axD.set_title(r"D. Shape-only NB2 rescaling ($\beta$-DNSO)", fontweight="bold", pad=6)
    axD.set_xlim(-0.08, 1.08)
    axD.set_ylim(0.718, 0.820)
    axD.grid(color="#e5e7eb", lw=0.45)
    axD.legend(loc="lower center", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=5.5, columnspacing=0.6, handlelength=1.4)

    out_pdf = FIG_DIR / "ablations_panels.pdf"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_pdf}")


def make_gene_drivers_and_metrics_figure() -> None:
    """Clean, collision-free 3-panel figure replacing buggy gamma_unity_and_genes.pdf + metric_matrix.pdf."""
    bins_df = pd.read_csv(DATA_DIR / "gene_driver_bins.csv")
    cells_df = pd.read_csv(DATA_DIR / "main_cells.csv")

    fig = plt.figure(figsize=(7.6, 5.25))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.02, 1.15], hspace=0.52)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], wspace=0.28)

    axA = fig.add_subplot(top_gs[0])
    axB = fig.add_subplot(top_gs[1])
    axC = fig.add_subplot(outer[1])

    depth_styles = [
        (0.25, "$E=0.25$", "#60a5fa", "o"),
        (2.0, "$E=2$", "#2563eb", "s"),
        (20.0, "$E=20$", "#1e3a8a", "D"),
    ]
    sub_all16 = bins_df[(bins_df["panel"] == "all_sixteen") & (bins_df["ref"] == "pool_equal")]
    features = sub_all16["feature"].unique().tolist()
    d_traffic = [f for f in features if "traffic" in str(f).lower()][0]
    d_resid = [f for f in features if "resid" in str(f).lower() or "epist" in str(f).lower()][0]

    for ax, drv, title, xlabel, leg_loc, show_ylabel in [
        (axA, d_traffic, "A. Queueing favors sequence unmixing", r"Traffic distortion quintile, $1-\mathrm{PCC}(\mathbf{K}_t,\bar{\mathbf{q}}_t)$", "upper left", True),
        (axB, d_resid, "B. Unpredictable residuals favor counts", r"Sequence-unpredictable residual SD quintile", "upper right", False),
    ]:
        sub_d = sub_all16[sub_all16["feature"] == drv]
        for dep, dlab, col, mk in depth_styles:
            sd = sub_d[np.isclose(sub_d["depth"], dep)].sort_values("quintile")
            if len(sd) == 0:
                continue
            ax.plot(sd["quintile"].to_numpy(), sd["med_diff"].to_numpy(), color=col, marker=mk, lw=1.6, ms=4.2, label=dlab)
        ax.axhline(0.0, color="#64748b", ls="--", lw=0.85)
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_xlabel(xlabel)
        if show_ylabel:
            ax.set_ylabel("Median $\\Delta\\mathrm{PCC}(\\mathbf{K}_t)$\n(RiboUnmix $-$ avg)")
        ax.set_title(title, fontweight="bold", pad=6)
        if not show_ylabel:
            ax.set_ylim(-0.15, 0.29)
        ax.grid(color="#e5e7eb", lw=0.45)
        ax.legend(loc=leg_loc, frameon=True, facecolor="white", framealpha=0.92)

    # Panel C: Multi-metric consistency heatmap
    bal = cells_df[(cells_df["design"] == "balanced") & (cells_df["arm"] == "predicted_gamma_equal")].copy()
    panel_map = [
        ("proposal1_end_motifs", "P1"),
        ("proposal2_variable_fragments", "P2"),
        ("proposal3_length_gc_pair", "P3"),
        ("proposal4_protocol_families", "P4"),
        ("all_sixteen", "All-16"),
    ]
    depths_ord = [0.25, 2.0, 20.0]
    metric_specs = [
        ("dK_pool_med_diff", "dK_pool_lo", "dK_pool_hi", r"PCC with $\mathbf{K}_t$"),
        ("d_spearman_L_K_med_diff", "d_spearman_L_K_lo", "d_spearman_L_K_hi", r"Spearman with $\mathbf{K}_t$"),
        ("d_rmse_L_K_med_diff", "d_rmse_L_K_lo", "d_rmse_L_K_hi", r"RMSE to $\mathbf{K}_t$ (flipped)"),
        ("d_local_peak_recall_L_K_med_diff", "d_local_peak_recall_L_K_lo", "d_local_peak_recall_L_K_hi", r"Peak recall vs $\mathbf{K}_t$"),
        ("dq_pool_med_diff", "dq_pool_lo", "dq_pool_hi", r"PCC with $\bar{\mathbf{q}}_t$"),
    ]
    n_rows = len(metric_specs)
    n_cols = len(depths_ord) * len(panel_map)
    mat = np.zeros((n_rows, n_cols))
    ns_mask = np.zeros((n_rows, n_cols), dtype=bool)
    col_labels = []
    for di, dep in enumerate(depths_ord):
        for pi, (pfull, pshort) in enumerate(panel_map):
            col_labels.append(pshort)
            sub = bal[(bal["panel"] == pfull) & (np.isclose(bal["depth"], dep))]
            if len(sub):
                row0 = sub.iloc[0]
                for ri, (ckey, clo, chi, _) in enumerate(metric_specs):
                    mat[ri, di * 5 + pi] = float(row0[ckey])
                    lo_v, hi_v = float(row0[clo]), float(row0[chi])
                    ns_mask[ri, di * 5 + pi] = (lo_v <= 0.0 <= hi_v)

    cmat = np.zeros_like(mat)
    for ri in range(n_rows):
        mx = max(float(np.max(np.abs(mat[ri]))), 1e-6)
        cmat[ri] = mat[ri] / mx

    axC.imshow(cmat, cmap="RdBu", vmin=-1.05, vmax=1.05, aspect="auto")
    for ri in range(n_rows):
        for ci in range(n_cols):
            v = mat[ri, ci]
            is_ns = ns_mask[ri, ci]
            txt_col = "white" if abs(cmat[ri, ci]) > 0.62 else ("#64748b" if is_ns else "#0f172a")
            v_str = "0.00" if abs(v) < 0.005 else f"{v:+.2f}"
            lbl = f"({v_str})" if is_ns else v_str
            axC.text(ci, ri, lbl, ha="center", va="center", fontsize=6.1, color=txt_col)

    axC.axvline(4.5, color="white", lw=3.0)
    axC.axvline(9.5, color="white", lw=3.0)
    axC.set_xticks(range(n_cols))
    axC.set_xticklabels(col_labels, fontsize=6.7)
    axC.set_yticks(range(n_rows))
    axC.set_yticklabels([m[3] for m in metric_specs], fontsize=6.9)
    for di, dtxt in enumerate(["$E = 0.25$", "$E = 2$", "$E = 20$"]):
        axC.text(di * 5 + 2.0, -0.72, dtxt, ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    axC.set_title("C. Multi-metric consistency across balanced cells (RiboUnmix minus average; parentheses = 95% CI spans 0)", fontweight="bold", pad=16)
    for sp in axC.spines.values():
        sp.set_visible(False)
    axC.tick_params(length=0)

    out_pdf = FIG_DIR / "gene_drivers_and_metrics.pdf"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_pdf}")


if __name__ == "__main__":
    make_ablation_figure()
    make_gene_drivers_and_metrics_figure()
