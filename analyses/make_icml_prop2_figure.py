#!/usr/bin/env python3
"""Generate compact single-column Figure 4 (`ICML_draft/figures/main/prop2_variance_validation.pdf`):
Tests Proposition 2 quantitatively across all 45 synthetic benchmark cells (15 balanced,
15 mixed-depth, 15 replicate-imbalance): plots predicted dataset-bias variance reduction
sum_d (omega_d^2 - pi'_d^2) v_hat_d (using strictly training yields omega_d and validation v_hat_d)
against test-set PCC gain over matched gamma=1 controls for both Step 1 (r = 0.95) and Step 2 (r = 0.96).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analyses import analyze_ribounmix_recovery_vs_baselines as rb  # noqa: E402

POST_DIR = ROOT / "Docs/assets/ribounmix_scope_ab_postprocessing"
OUT_CSV = ROOT / "ICML_draft/data/prop2_variance_validation.csv"
OUT_PDF = ROOT / "ICML_draft/figures/main/prop2_variance_validation.pdf"

DES_MAP = {
    "balanced": ("nb_fixed", "fixed", "Balanced depth (15)", "#64748b", "o"),
    "imbalance": ("replica_imbalance", "imb", "Replicate imb. (15)", "#d97706", "^"),
    "mixed": ("mixed_depth", "mix", r"$80\times$ mixed depth (15)", "#2563eb", "D"),
}


def build_45_cell_table() -> pd.DataFrame:
    vw = pd.read_parquet(POST_DIR / "validation_inverse_variance_weights.parquet")
    pqs = {
        "balanced": POST_DIR / "per_transcript_icml_main_arms.parquet",
        "mixed": POST_DIR / "per_transcript_icml_main_arms_mixed.parquet",
        "imbalance": POST_DIR / "per_transcript_icml_main_arms_imbalance.parquet",
    }
    pcc_map: dict[tuple[str, str, float, str, str], float] = {}
    for des, p in pqs.items():
        df = pd.read_parquet(p, columns=["panel", "depth", "arm", "readout", "pcc_L_K"])
        for (pan, dep, arm, ro), g in df.groupby(["panel", "depth", "arm", "readout"]):
            pcc_map[(des, str(pan), float(dep), str(arm), str(ro))] = float(g["pcc_L_K"].mean())

    rows = []
    for des, (camp_rb, camp_vw, _, _, _) in DES_MAP.items():
        q = pd.read_csv(rb.RESULTS / rb.CAMPAIGNS[camp_rb] / "quality_scores.tsv", sep="\t")
        man = json.loads((rb.RESULTS / rb.CAMPAIGNS[camp_rb] / "experiment_manifest.json").read_text())
        arm_main = "predicted_gamma_score" if des == "imbalance" else "predicted_gamma_equal"
        for t in man["tasks"]:
            if t["arm"] != arm_main:
                continue
            pan = str(t["panel"])
            dep = float(t["depth"])
            dsets = list(t["datasets"])
            sub_q = q[np.isclose(q["exposure"], dep)]
            yields = sub_q.set_index("dataset")["depth"].reindex(dsets).to_numpy(dtype=np.float64)
            omega = yields / yields.sum()
            neff_y = float(1.0 / np.sum(omega ** 2))

            sub_v = vw[(vw["campaign"] == camp_vw) & (vw["task_id"] == t["task_id"])].set_index("dataset").reindex(dsets)
            vhat = sub_v["v_hat_val"].to_numpy(dtype=np.float64)
            pip = sub_v["pi_prime_val"].to_numpy(dtype=np.float64)
            pip = pip / pip.sum()
            neff_pip = float(1.0 / np.sum(pip ** 2))

            var_red = float(np.sum((omega ** 2 - pip ** 2) * vhat))
            d_s1 = pcc_map[(des, pan, dep, arm_main, "A7_canonical_L_tilde")] - pcc_map[(des, pan, dep, "predicted_unity", "A1_native_L_bio")]
            d_post = pcc_map[(des, pan, dep, arm_main, "B10_canonical_nb2_map")] - pcc_map[(des, pan, dep, "predicted_unity", "B10_canonical_nb2_map")]
            rows.append(
                dict(
                    design=des,
                    panel=pan,
                    depth=dep,
                    neff_yield=neff_y,
                    neff_pi_prime=neff_pip,
                    pred_var_reduction=var_red,
                    delta_pcc_step1=d_s1,
                    delta_pcc_step2=d_post,
                )
            )
    df_out = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(OUT_CSV, index=False)
    return df_out


def main() -> None:
    df = build_45_cell_table()

    plt.rcParams.update(
        {
            "text.usetex": True,
            "font.family": "serif",
            "font.serif": ["Times"],
            "text.latex.preamble": r"\usepackage{times}\usepackage{amsmath}\usepackage{amssymb}\usepackage{bm}",
            "font.size": 6.5,
            "axes.titlesize": 6.8,
            "axes.labelsize": 6.5,
            "xtick.labelsize": 5.9,
            "ytick.labelsize": 5.9,
            "legend.fontsize": 5.6,
            "axes.linewidth": 0.55,
            "axes.edgecolor": "#b5b5b5",
            "axes.labelcolor": "#141414",
            "xtick.color": "#444444",
            "ytick.color": "#444444",
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 1.9,
            "ytick.major.size": 1.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(3.34, 1.55), sharey=True)
    panels = [
        ("delta_pcc_step1", r"\textbf{A.} Step 1 ($\bm{L}'_t - \gamma{=}1$)"),
        ("delta_pcc_step2", r"\textbf{B.} Step 2 (+post $-\;\gamma{=}1$+post)"),
    ]

    x_all = df["pred_var_reduction"].to_numpy(dtype=np.float64)
    x_line = np.linspace(0.0, float(x_all.max()) * 1.04, 100)

    for ax, (ycol, title) in zip(axes, panels):
        y_all = df[ycol].to_numpy(dtype=np.float64)
        r_val, _ = pearsonr(x_all, y_all)
        slope, intercept = np.polyfit(x_all, y_all, 1)

        ax.axhline(0.0, color="#cbd5e1", lw=0.65, zorder=1)
        ax.plot(x_line, slope * x_line + intercept, color="#0f172a", ls="--", lw=0.85, zorder=2)

        for des, (_, _, dlabel, col, mk) in DES_MAP.items():
            sub = df[df["design"] == des]
            sz = 18.0 if des == "mixed" else 14.0
            ax.scatter(
                sub["pred_var_reduction"],
                sub[ycol],
                s=sz,
                color=col,
                marker=mk,
                alpha=0.88,
                edgecolors="white",
                linewidths=0.35,
                label=dlabel,
                zorder=3,
            )

        ax.text(
            0.05,
            0.88,
            rf"$r = {r_val:.2f}$",
            transform=ax.transAxes,
            fontsize=6.4,
            color="#0f172a",
        )
        ax.set_title(title, pad=3, loc="left")
        ax.set_xlabel(r"Pred.\ $\Delta\mathrm{Var} = \sum_d(\omega_d^2-\pi_d^{\prime 2})\hat v_d$")
        ax.set_xticks([0.0, 0.05, 0.10, 0.15, 0.20])
        ax.set_xticklabels(["0", ".05", ".10", ".15", ".20"])
        ax.set_xlim(-0.008, float(x_all.max()) * 1.07)
        ax.set_ylim(-0.025, 0.172)
        ax.grid(color="#e5e7eb", linewidth=0.45, zorder=0)

    axes[0].set_ylabel(r"Test $\Delta\mathrm{PCC}(\bm{K}_t)$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.50, 1.02),
        ncol=3,
        frameon=False,
        handletextpad=0.18,
        columnspacing=0.65,
        markerscale=1.0,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.86), w_pad=0.80)
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Wrote {OUT_PDF} and {OUT_CSV}")


if __name__ == "__main__":
    main()
