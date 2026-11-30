#!/usr/bin/env python3
"""Generate publication-grade Appendix E figure illustrating the power-mean gauge exponent tau:
  ICML_draft/figures/appendix/synthetic/tau_gauge_toy_example.pdf
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from scipy.stats import skew

from Utils.synthetic_capture_features import capture_effects, fragment_features

OUT_PDF = ROOT / "ICML_draft/figures/appendix/synthetic/tau_gauge_toy_example.pdf"
CAP_ROOT = ROOT / "Datasets/Synthetic_realistic_tasep_capture_data"
BASE_FIXED = ROOT / "results/ribounmix_realistic_tasep_reformulations_123_b32_seed42"
ABL_CSV = ROOT / "ICML_draft/data/ablations_comprehensive_mean_ci.csv"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8.0,
        "axes.titlesize": 8.4,
        "axes.labelsize": 7.9,
        "xtick.labelsize": 7.1,
        "ytick.labelsize": 7.1,
        "legend.fontsize": 6.4,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def off_val(col):
    if hasattr(col, "combine_chunks"):
        col = col.combine_chunks()
    return col.offsets.to_numpy(zero_copy_only=False), col.values.to_numpy(zero_copy_only=False)


def mean_one(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / max(float(v.mean()), 1e-12)


def pcc(a: np.ndarray, b: np.ndarray) -> float:
    aa = a - a.mean()
    bb = b - b.mean()
    d = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    return float(np.clip((aa @ bb) / d, -1.0, 1.0)) if d > 1e-18 else 0.0


def power_mean_axis0(bt: np.ndarray, tau: float) -> np.ndarray:
    if abs(tau) < 1e-9:
        return np.exp(np.mean(np.log(np.maximum(bt, 1e-12)), axis=0))
    return (np.mean(np.maximum(bt, 1e-12) ** tau, axis=0)) ** (1.0 / tau)


def main() -> None:
    cap_design = yaml.safe_load((CAP_ROOT / "capture_design.yaml").read_text())
    cap_coeffs = json.loads((CAP_ROOT / "bias_profile/coefficients.json").read_text())

    tbl = pq.read_table(BASE_FIXED / "evaluation_truth.parquet", columns=["transcript_id", "K", "q_bar", "profile_mask"])
    tids = tbl.column("transcript_id").to_pylist()
    ko, kv = off_val(tbl.column("K"))
    qo, qv = off_val(tbl.column("q_bar"))
    mo, mv = off_val(tbl.column("profile_mask"))
    kv = np.asarray(kv, dtype=np.float64)
    qv = np.asarray(qv, dtype=np.float64)
    mv = np.asarray(mv, dtype=bool)
    truth = {
        t: {
            "mask": mv[mo[i] : mo[i + 1]],
            "K": kv[ko[i] : ko[i + 1]][mv[mo[i] : mo[i + 1]]],
            "q_bar": qv[qo[i] : qo[i + 1]][mv[mo[i] : mo[i + 1]]],
        }
        for i, t in enumerate(tids)
    }
    sub_tids = sorted(truth.keys())[::6][:300]
    sub_set = set(sub_tids)

    seq_tbl = pq.read_table(BASE_FIXED / "sequences.parquet", columns=["transcript_id", "codons"])
    codons_map = {}
    for t, cs in zip(seq_tbl.column("transcript_id").to_pylist(), seq_tbl.column("codons").to_pylist()):
        if t in sub_set:
            codons_map[t] = [str(c).upper().replace("U", "T") for c in cs]
    feats_map = {t: fragment_features(codons_map[t], cap_design) for t in sub_tids}
    mechs = {m["name"]: m for m in cap_design["mechanisms"]}

    b_by_mech: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {mn: {} for mn in mechs}
    for mn, mech in mechs.items():
        for t in sub_tids:
            B, _ = capture_effects(feats_map[t], mech, cap_design, cap_coeffs)
            m_int = feats_map[t]["complete_fragment_mask"]
            b_by_mech[mn][t] = (B[:, truth[t]["mask"]], m_int[truth[t]["mask"]])

    lbt_p1, lbt_p4, bt_p1 = [], [], []
    for t in sub_tids:
        for mn, acc_l, acc_b in [("proposal1_end_motifs", lbt_p1, bt_p1), ("proposal4_protocol_families", lbt_p4, None)]:
            B, m_int = b_by_mech[mn][t]
            lB = np.log(np.maximum(B, 1e-12))
            lbt = lB - lB.mean(axis=1, keepdims=True)
            acc_l.append(lbt[:, m_int].ravel())
            if acc_b is not None:
                acc_b.append(np.exp(lbt[:, m_int]).ravel())
    lbt_p1_arr = np.concatenate(lbt_p1)
    lbt_p4_arr = np.concatenate(lbt_p4)
    bt_p1_arr = np.concatenate(bt_p1)

    taus_fine = np.array([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0])
    panel_specs = [
        ("proposal1_end_motifs", "P1 (end motifs)", "#2563eb", "-"),
        ("proposal2_variable_fragments", "P2 (var. digests)", "#0d9488", "--"),
        ("proposal3_length_gc_pair", "P3 (len./GC/pair)", "#16a34a", "-."),
        ("proposal4_protocol_families", "P4 (shared bias)", "#dc2626", "-"),
        ("all_sixteen", "All-16 (equal $\\pi$)", "#7c3aed", ":"),
    ]
    var_logG: dict[str, list[float]] = {p[0]: [] for p in panel_specs}
    pcc_HK: dict[str, list[float]] = {p[0]: [] for p in panel_specs}

    for pname, _, _, _ in panel_specs:
        bt_list = []
        for t in sub_tids:
            if pname == "all_sixteen":
                B = np.concatenate([b_by_mech[mn][t][0] for mn in mechs], axis=0)
            else:
                B, _ = b_by_mech[pname][t]
            lB = np.log(np.maximum(B, 1e-12))
            bt_list.append(np.exp(lB - lB.mean(axis=1, keepdims=True)))
        for tau in taus_fine:
            v_list, r_list = [], []
            for idx, t in enumerate(sub_tids):
                G = power_mean_axis0(bt_list[idx], float(tau))
                H = mean_one(truth[t]["q_bar"] * G)
                v_list.append(float(np.var(np.log(np.maximum(G, 1e-12)))))
                r_list.append(pcc(H, mean_one(truth[t]["K"])))
            var_logG[pname].append(float(np.mean(v_list)))
            pcc_HK[pname].append(float(np.mean(r_list)))

    adf = pd.read_csv(ABL_CSV)
    tau_arms = [
        (0.0, "predicted_gamma_equal_tau_geom"),
        (0.5, "predicted_gamma_equal_tau0p5"),
        (1.0, "predicted_gamma_equal_tau1"),
        (2.0, "predicted_gamma_equal"),
        (3.0, "predicted_gamma_equal_tau3"),
        (5.0, "predicted_gamma_equal_tau5"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.7, 5.65), gridspec_kw={"hspace": 0.44, "wspace": 0.35})
    axA, axB, axC, axD = axes.flat

    # --- Panel A: Left-skewed log(b_tilde) vs right-skewed b_tilde ---
    bins_log = np.linspace(-3.0, 1.8, 55)
    axA.hist(lbt_p1_arr, bins=bins_log, density=True, alpha=0.48, color="#2563eb", label=f"P1 $\\log\\tilde b$ (skew {skew(lbt_p1_arr):+.2f})")
    axA.hist(lbt_p4_arr, bins=bins_log, density=True, alpha=0.38, color="#dc2626", label=f"P4 $\\log\\tilde b$ (skew {skew(lbt_p4_arr):+.2f})")
    axA.axvline(0.0, color="#334155", ls="--", lw=0.9)
    axA.annotate(
        "Heavy dropout tail\n($b_{t,d,i}\\ll 1$)",
        xy=(-1.60, 0.08),
        xytext=(-2.95, 0.15),
        fontsize=6.3,
        color="#1e3a8a",
        arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=0.8),
    )
    axA.annotate(
        "Hard ceiling\n($b_{t,d,i}\\leq 1$)",
        xy=(1.02, 0.14),
        xytext=(0.76, 0.44),
        fontsize=6.4,
        color="#7f1d1d",
        arrowprops=dict(arrowstyle="->", color="#7f1d1d", lw=0.8),
    )
    axA.set_xlabel(r"Log-centred capture $\log\tilde b_{t,d,i}$")
    axA.set_ylabel("Density")
    axA.set_title("A. Physical capture is left-skewed in log space", fontweight="bold", pad=6)
    axA.set_xlim(-3.0, 1.85)
    axA.set_ylim(0.0, 0.74)
    axA.grid(axis="y", color="#e5e7eb", lw=0.45)
    axA.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)

    # Clean inset in middle-left open space below legend, well above dropout annotation
    axA_in = axA.inset_axes([0.04, 0.46, 0.32, 0.21])
    axA_in.hist(np.clip(bt_p1_arr, 0, 3.5), bins=28, density=True, color="#0d9488", alpha=0.70)
    axA_in.set_title(f"Linear $\\tilde b$ (skew {skew(bt_p1_arr):+.2f})", fontsize=5.8, pad=1.5)
    axA_in.set_xticks([0, 1, 2, 3])
    axA_in.set_yticks([])
    axA_in.tick_params(labelsize=5.6)

    # --- Panel B: 10-codon toy window around a 4x pause peak ---
    xs = np.arange(1, 11)
    K_10 = mean_one(np.array([1.0, 1.0, 1.0, 1.2, 1.8, 4.0, 1.6, 1.1, 1.0, 1.0]))
    b_toy = np.full((4, 10), 0.30)
    b_toy[0, 5] = 0.03
    b_toy[1, 5] = 0.06
    b_toy[2, 2] = 0.85
    lB_toy = np.log(b_toy)
    bt_toy = np.exp(lB_toy - lB_toy.mean(axis=1, keepdims=True))

    for d_i in range(4):
        obs_d = mean_one(K_10 * b_toy[d_i])
        axB.plot(xs, obs_d, color="#94a3b8", lw=0.75, ls=":", alpha=0.55, label="Individual datasets" if d_i == 0 else None)

    axB.plot(xs, K_10, color="#0f172a", lw=2.0, label=r"True $\mathbf{K}_t$", zorder=5)
    tau_styles = [
        (0.0, "#dc2626", "--", r"$\tau\to 0$ (geom)"),
        (1.0, "#d97706", "-.", r"$\tau=1$ (arith)"),
        (2.0, "#0f766e", "-", r"$\tau=2$ (canon.)"),
        (5.0, "#7c3aed", ":", r"$\tau=5$ (near-max)"),
    ]
    for tau_v, col, ls, lab in tau_styles:
        G_t = power_mean_axis0(bt_toy, tau_v)
        H_t = mean_one(K_10 * G_t)
        r_v = pcc(H_t, K_10)
        axB.plot(xs, H_t, color=col, lw=1.55 if tau_v == 2.0 else 1.25, ls=ls, label=f"{lab} ($r={r_v:.2f}$)", zorder=4)

    axB.annotate(
        "Dropouts crush\n$\\tau\\to 0$ peak",
        xy=(6.05, 1.21),
        xytext=(7.35, 1.38),
        fontsize=6.3,
        color="#991b1b",
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=0.8),
    )
    axB.annotate(
        "Spurious spike\nlifted by $\\tau=5$",
        xy=(3.0, 1.22),
        xytext=(1.05, 1.92),
        fontsize=6.3,
        color="#5b21b6",
        arrowprops=dict(arrowstyle="->", color="#5b21b6", lw=0.8),
    )
    axB.set_xlabel("Codon position $i$ around biological stall peak")
    axB.set_ylabel("Mean-one consensus density")
    axB.set_title("B. 10-codon toy peak (2 dropouts + 1 spike)", fontweight="bold", pad=6)
    axB.set_xticks(xs)
    axB.set_ylim(0.32, 3.65)
    axB.grid(axis="y", color="#e5e7eb", lw=0.45)
    axB.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=5.8, columnspacing=0.8, handlelength=1.5)

    # --- Panel C: Exact noiseless Var(log G_t(tau)) across P1-P4 and All-16 ---
    for pname, plab, col, ls in panel_specs:
        axC.plot(taus_fine, var_logG[pname], color=col, ls=ls, lw=1.4, marker="o", ms=2.8, label=plab)
    axC.axvspan(1.0, 2.2, color="#ccfbf1", alpha=0.55, zorder=0)
    axC.axvline(2.0, color="#0f766e", ls="--", lw=1.0)
    axC.text(2.18, 0.188, r"Canonical $\tau=2$", fontsize=6.5, color="#0f766e", fontweight="bold")
    axC.set_xlabel(r"Power-mean gauge exponent $\tau$")
    axC.set_ylabel(r"Residual bias $\mathrm{Var}(\log \mathbf{G}_t(\tau))$")
    axC.set_title(r"C. Bias variance minimizes at $\tau\in[1,2]$", fontweight="bold", pad=6)
    axC.set_xlim(-2.2, 8.3)
    axC.set_ylim(0.0, 0.38)
    axC.grid(color="#e5e7eb", lw=0.45)
    axC.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.2)

    # --- Panel D: Noiseless PCC(H(tau), K) vs Trained RiboUnmix tau-ablation ---
    p14_noiseless = np.mean([pcc_HK[p] for p in ["proposal1_end_motifs", "proposal2_variable_fragments", "proposal3_length_gc_pair", "proposal4_protocol_families"]], axis=0)
    axD.plot(taus_fine[taus_fine >= 0], p14_noiseless[taus_fine >= 0], color="#475569", ls="--", lw=1.35, marker="s", ms=3.0, label="Noiseless P1-P4 ceiling")
    axD.plot(taus_fine[taus_fine >= 0], np.asarray(pcc_HK["all_sixteen"])[taus_fine >= 0], color="#7c3aed", ls=":", lw=1.35, marker="^", ms=3.0, label="Noiseless All-16 ceiling")

    emp_specs = [
        ("bal_p14_20", "Bal. P1-P4 ($E=20$)", "#2563eb", "o"),
        ("bal_all16_2", "Bal. All-16 ($E=2$)", "#0f766e", "D"),
        ("mix_p14_2", "Mix P1-P4 (1/1/2)", "#d97706", "v"),
    ]
    for col_key, elab, ecol, mk in emp_specs:
        xs_e, ys_e, ci_e = [], [], []
        for tv, arm in tau_arms:
            sub = adf[(adf["column"] == col_key) & (adf["arm"] == arm)]
            if len(sub):
                xs_e.append(tv)
                ys_e.append(float(sub["mean_pcc_K"].iloc[0]))
                ci_e.append(float(sub["ci_half_K"].iloc[0]))
        axD.errorbar(xs_e, ys_e, yerr=ci_e, color=ecol, lw=1.4, marker=mk, ms=4.0, capsize=2.2, label=elab)

    axD.axvline(2.0, color="#0f766e", ls="--", lw=0.9, alpha=0.8)
    axD.set_xlabel(r"Power-mean gauge exponent $\tau$")
    axD.set_ylabel(r"Mean $\mathrm{PCC}(\cdot,\mathbf{K}_t)$")
    axD.set_title("D. Noiseless ceiling vs. trained RiboUnmix (95% CI)", fontweight="bold", pad=6)
    axD.set_xlim(-0.3, 5.4)
    axD.set_ylim(0.676, 0.826)
    axD.grid(color="#e5e7eb", lw=0.45)
    axD.legend(loc="lower center", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=5.7, columnspacing=0.8)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
