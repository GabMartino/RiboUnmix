#!/usr/bin/env python3
"""Generate compact single-column Figure 3 (`ICML_draft/figures/main/traffic_regime_crossover.pdf`):
Contrasts recovery of intrinsic profile K_t (Panel A) vs. realized occupancy q_bar_t (Panel B)
across dilute (N=966), moderate-traffic (N=783), and heavy-queueing (N=171) test transcripts
at deep sequencing depth (All-16, E=20) with analytical 95% CIs (mean +/- 1.96 SE), overlaid
with exact noiseless count (q_bar_t) and sequence-predictable oracle ceilings.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analyses.evaluate_scope_a_and_b_postprocessing import CAMPAIGNS, load_truth  # noqa: E402

CSV_PATH = ROOT / "ICML_draft/data/recovery_regimes.csv"
BIO_PQ = ROOT / "Datasets/Synthetic_realistic_tasep_capture_data/biological_references.parquet"
OUT_PDF = ROOT / "ICML_draft/figures/main/traffic_regime_crossover.pdf"

SERIES = [
    ("avg", "average", "#6b7280", "s", "--", 0.00),
    ("unity", r"$\gamma{=}1$", "#d97706", "^", ":", -0.05),
    ("ru_s1", r"RiboUnmix (Step 1, $\bm{L}'_t$)", "#2563eb", "o", "-", 0.05),
    ("ru_eq_post", r"RiboUnmix+post (Step 2)", "#059669", "D", "-", 0.00),
]

REGIME_ORDER = [
    ("dilute", "Dilute\n(966)"),
    ("moderate_traffic", "Moderate\n(783)"),
    ("high_queueing", "Heavy\n(171)"),
]


def compute_oracle_ceilings() -> dict[tuple[str, str], float]:
    truth = load_truth(CAMPAIGNS["fixed"])
    tset = set(truth.keys())
    by_reg: dict[tuple[str, str], list[float]] = {}
    for batch in pq.ParquetFile(BIO_PQ).iter_batches(
        batch_size=512,
        columns=["transcript_id", "K_profile", "q_bar", "traffic_regime", "epistatic_log_residual"],
    ):
        for r in batch.to_pylist():
            t = str(r["transcript_id"])
            if t not in tset:
                continue
            m = truth[t]["mask"]
            K = np.asarray(r["K_profile"], dtype=np.float64)[m]
            q = np.asarray(r["q_bar"], dtype=np.float64)[m]
            epi = np.asarray(r["epistatic_log_residual"], dtype=np.float64)[m]
            K_seq = np.exp(np.log(np.maximum(K, 1e-12)) - epi)
            K_seq = K_seq / K_seq.mean()
            reg = str(r["traffic_regime"])
            for key, a, b in [
                ("qbar_vs_K", q, K),
                ("seq_vs_K", K_seq, K),
                ("seq_vs_q", K_seq, q),
            ]:
                aa, bb = a - a.mean(), b - b.mean()
                val = float((aa @ bb) / (np.linalg.norm(aa) * np.linalg.norm(bb)))
                by_reg.setdefault((key, reg), []).append(val)
    return {k: float(np.mean(v)) for k, v in by_reg.items()}


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    sub = df[(df["panel"] == "All-16") & (df["depth"] == 20.0)]
    ceilings = compute_oracle_ceilings()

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

    fig, axes = plt.subplots(1, 2, figsize=(3.34, 1.80), sharey=True)
    xs = np.arange(len(REGIME_ORDER), dtype=float)
    xlabels = [lab for _, lab in REGIME_ORDER]

    panels = [
        ("pcc_L_K", r"\textbf{A.} Intrinsic profile $\bm{K}_t$"),
        ("pcc_L_qhat", r"\textbf{B.} Realized occupancy $\bar{\bm{q}}_t$"),
    ]

    for ax_i, (ax, (target, title)) in enumerate(zip(axes, panels)):
        if ax_i == 0:
            y_qceil = np.array([ceilings[("qbar_vs_K", r)] for r, _ in REGIME_ORDER])
            y_sceil = np.array([ceilings[("seq_vs_K", r)] for r, _ in REGIME_ORDER])
            ax.plot(
                xs,
                y_qceil,
                color="#9ca3af",
                ls=(0, (1.2, 1.2)),
                lw=0.95,
                label=r"Noiseless $\bar{\bm{q}}_t$ ceiling",
                zorder=1,
            )
            ax.plot(
                xs,
                y_sceil,
                color="#334155",
                ls=(0, (3.0, 1.5)),
                lw=0.95,
                label="Sequence oracle",
                zorder=1,
            )
        else:
            y_sceil_q = np.array([ceilings[("seq_vs_q", r)] for r, _ in REGIME_ORDER])
            ax.plot(
                xs,
                y_sceil_q,
                color="#334155",
                ls=(0, (3.0, 1.5)),
                lw=0.95,
                label="Sequence oracle",
                zorder=1,
            )

        tsub = sub[sub["target"] == target].set_index(["method", "regime"])
        for mkey, mlabel, color, marker, ls, dx in SERIES:
            ys = np.array([float(tsub.loc[(mkey, r), "mean_pcc"]) for r, _ in REGIME_ORDER])
            es = np.array([float(tsub.loc[(mkey, r), "ci_half"]) for r, _ in REGIME_ORDER])
            lw = 1.25 if mkey.startswith("ru_") else 1.0
            ax.errorbar(
                xs + dx,
                ys,
                yerr=es,
                label=mlabel,
                color=color,
                marker=marker,
                markersize=3.1,
                linestyle=ls,
                linewidth=lw,
                capsize=1.8,
                capthick=0.75,
                elinewidth=0.75,
                zorder=3,
            )
        ax.set_title(title, pad=4, loc="left")
        ax.set_xticks(xs)
        ax.set_xticklabels(xlabels)
        ax.set_xlim(-0.28, 2.28)
        ax.set_ylim(0.55, 0.98)
        ax.grid(axis="y", color="#e5e7eb", linewidth=0.5, zorder=0)

    axes[0].set_ylabel(r"Mean per-transcript PCC ($E{=}20$)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.50, 1.02),
        ncol=3,
        frameon=False,
        handlelength=1.45,
        columnspacing=0.60,
        handletextpad=0.32,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.83), w_pad=0.62)
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
