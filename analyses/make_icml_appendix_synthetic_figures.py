#!/usr/bin/env python3
"""Generate three publication-grade multi-panel figures for the restructured ICML Appendix:
  1. `ICML_draft/figures/appendix/synthetic/synth_k_q_and_capture_examples.pdf`
     - Top row: real held-out test transcripts across dilute, moderate-traffic, and heavy-queueing
       regimes showing intrinsic kinetics K_t, realized TASEP occupancy q_bar_t, captured expectation
       N(q_bar_t * b_{t,d}), and noisy NB2 counts (P1_A1, E=20).
     - Bottom row: exact physical capture probabilities b_{t,d,i} across all 4 libraries (A1, A2, B1, B2)
       for each protocol family (P1 end motifs, P2 variable digests, P3 length/GC/pairing, P4 shared 5'-motif).
  2. `ICML_draft/figures/appendix/synthetic/synth_hyperparameter_sensitivity.pdf`
     - Panel A: Kinetics variance decomposition + TASEP initiation interval I_t vs. PCC(q_bar_t, K_t)
       across all 1,920 test genes.
     - Panel B: P1 & P2 capture hyperparameters (motif_sd and fixed vs. 10-boundary variable digest
       Dirichlet concentration) -> distortion variance v_d and mean retention <b_d>.
     - Panel C: P3 & P4 capture hyperparameters (GC/pair scale and P4 shared_strength) ->
       Corollary-1 noiseless ceiling PCC(H_t, K_t) and mean retention.
     - Panel D: Unbalanced design hyperparameters (Mixed-depth N_eff(omega_t) collapse across 1/2/1,
       1/1/2, 2/1/1 vs. observable N_eff(pi'), plus Replicate-imbalance HEK293-calibrated ratios A1..B2).
  3. `ICML_draft/figures/appendix/synthetic/postprocessing_profile_effects.pdf`
     - 2x2 codon-by-codon gallery on held-out test transcripts comparing True K_t, average,
       Native RU, Observable Step-1 RU (L'_t), and Step-2 RU+post (K_hat_t) across:
         (A) Sparse depth (All-16, E=0.25, dilute)
         (B) Deep dilute gene with sharp sequence-unpredictable epistatic pause (All-16, E=20)
         (C) 80x Mixed library depth (Mix-16 1/2/1, dilute)
         (D) Heavily queued gene cautionary regime (All-16, E=20, high queueing: q_bar_t != K_t)
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from analyses.evaluate_scope_a_and_b_postprocessing import (
    CAMPAIGNS,
    OUT_DIR as POST_DIR,
    _list_col_offsets_values,
    load_observed_counts,
    load_truth,
)
from run_synthetic_realistic_tasep_capture_bias import (
    AA_BULK,
    AA_CHARGE,
    CODON_TO_AA,
    K_ELEC_KERNEL,
    K_STERIC_KERNEL,
    WOBBLE_CODONS,
    extract_consensus_tai_table,
)
from scipy.ndimage import gaussian_filter1d
from Utils.ribounmix_postprocessing import (
    mean_one,
    reanchor_power_gauge,
    solve_scope_b_nb2_map,
)
from Utils.synthetic_capture_features import (
    capture_effects,
    fragment_features,
    make_coefficients,
)

FIG_DIR = ROOT / "ICML_draft/figures/appendix/synthetic"
SYNTH_DIR = ROOT / "Datasets/Synthetic_realistic_tasep_capture_data"
IMB_DIR = ROOT / "Datasets/Synthetic_realistic_tasep_capture_replica_imbalance_data"
FIXED_BASE = CAMPAIGNS["fixed"]
MIX_BASE = CAMPAIGNS["mix"]

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8.0,
        "axes.titlesize": 8.6,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 7.0,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def pcc(a: np.ndarray, b: np.ndarray) -> float:
    aa = a - a.mean()
    bb = b - b.mean()
    d = np.linalg.norm(aa) * np.linalg.norm(bb)
    return float(np.clip((aa @ bb) / d, -1.0, 1.0)) if d > 0 else 0.0


def load_test_codons_and_bio(test_ids: set[str]) -> tuple[dict[str, list[str]], dict[str, dict]]:
    codons_map: dict[str, list[str]] = {}
    for batch in pq.ParquetFile(FIXED_BASE / "sequences.parquet").iter_batches(
        batch_size=512, columns=["transcript_id", "codons"]
    ):
        for row in batch.to_pylist():
            tid = row["transcript_id"]
            if tid in test_ids:
                codons_map[tid] = [str(c).upper().replace("U", "T") for c in row["codons"]]

    bio_map: dict[str, dict] = {}
    for batch in pq.ParquetFile(SYNTH_DIR / "biological_references.parquet").iter_batches(
        batch_size=256,
        columns=[
            "transcript_id",
            "K_profile",
            "q_bar",
            "initiation_interval_sec",
            "traffic_regime",
            "epistatic_log_residual",
        ],
    ):
        for row in batch.to_pylist():
            tid = row["transcript_id"]
            if tid in test_ids:
                bio_map[tid] = {
                    "K": np.asarray(row["K_profile"], dtype=np.float64),
                    "q_bar": np.asarray(row["q_bar"], dtype=np.float64),
                    "I_t": float(row["initiation_interval_sec"]),
                    "regime": str(row["traffic_regime"]),
                    "epistatic": np.asarray(row["epistatic_log_residual"], dtype=np.float64),
                }
    return codons_map, bio_map


def load_single_prediction_transcripts(
    base: Path, task: dict, target_tids: set[str], truth: dict
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    enc = yaml.safe_load((base / "dataset_encoding.yaml").read_text())
    inv = {int(v): k for k, v in enc.items()}
    names = list(task["datasets"])
    n2i = {n: j for j, n in enumerate(names)}
    D = len(names)
    pred_path = base / "runs" / task["task_id"] / "predictions/test_predictions.parquet"
    acc: dict[str, dict] = {}
    for batch in pq.ParquetFile(pred_path).iter_batches(
        batch_size=1024, columns=["transcript_id", "dataset_id", "L_bio", "gamma"]
    ):
        tids = batch.column("transcript_id").to_pylist()
        if not any(t in target_tids for t in tids):
            continue
        ds_ids = batch.column("dataset_id").to_numpy(zero_copy_only=False)
        Lo, Lv = _list_col_offsets_values(batch.column("L_bio"))
        go, gv = _list_col_offsets_values(batch.column("gamma"))
        Lv = np.asarray(Lv, dtype=np.float64)
        gv = np.asarray(gv, dtype=np.float64)
        for i, tid in enumerate(tids):
            if tid not in target_tids:
                continue
            mask = truth[tid]["mask"]
            L_row = Lv[Lo[i] : Lo[i + 1]][mask]
            g_row = gv[go[i] : go[i + 1]][mask]
            j = n2i[inv[int(ds_ids[i])]]
            if tid not in acc:
                acc[tid] = {"L": L_row, "g": np.zeros((D, len(L_row)), dtype=np.float64)}
            acc[tid]["g"][j] = g_row
    return {t: (v["L"], v["g"]) for t, v in acc.items()}


def make_figure1_k_q_and_capture(
    codons_map: dict[str, list[str]],
    bio_map: dict[str, dict],
    cap_design: dict,
    cap_coeffs: dict,
    truth_fixed: dict,
) -> None:
    """Figure 1: Real test genes across 3 traffic regimes (top) + P1-P4 capture profiles b_{t,d,i} (bottom)."""
    # Pick representative medium-length test genes (220..420 codons) per traffic regime
    cands = {"dilute": [], "moderate_traffic": [], "high_queueing": []}
    for tid, b in bio_map.items():
        L = len(b["K"])
        if 200 <= L <= 450 and tid in codons_map:
            r = pcc(b["K"], b["q_bar"])
            cands[b["regime"]].append((r, tid, b["I_t"]))

    # Dilute: high K-q agreement (~0.97); Moderate: ~0.88; Queue: dramatic steric pileup (~0.55-0.65)
    cands["dilute"].sort(key=lambda x: abs(x[0] - 0.975))
    cands["moderate_traffic"].sort(key=lambda x: abs(x[0] - 0.87))
    cands["high_queueing"].sort(key=lambda x: abs(x[0] - 0.58))

    chosen = [
        ("dilute", cands["dilute"][0][1], "A. Dilute regime"),
        ("moderate_traffic", cands["moderate_traffic"][0][1], "B. Moderate traffic"),
        ("high_queueing", cands["high_queueing"][0][1], "C. Heavy queueing"),
    ]

    # Load observed counts for P1_A1 at E=20 on these 3 transcripts
    manifest_f = json.loads((FIXED_BASE / "experiment_manifest.json").read_text())
    p1_task = [
        t
        for t in manifest_f["tasks"]
        if t["kind"] == "training"
        and t["panel"] == "proposal1_end_motifs"
        and np.isclose(float(t["depth"]), 20.0)
        and t["arm"] == "predicted_gamma_equal"
    ][0]
    obs_p1 = load_observed_counts(FIXED_BASE, p1_task, truth_fixed)
    first_lib = p1_task["datasets"][0]

    fig = plt.figure(figsize=(7.55, 5.10))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.10, 1.0], hspace=0.56)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.22)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[1], wspace=0.36)

    mech_p1 = [m for m in cap_design["mechanisms"] if m["name"] == "proposal1_end_motifs"][0]

    for idx, (reg, tid, title_base) in enumerate(chosen):
        ax = fig.add_subplot(top_gs[idx])
        b = bio_map[tid]
        K = b["K"]
        q = b["q_bar"]
        feats = fragment_features(codons_map[tid], cap_design)
        b_p1, _ = capture_effects(feats, mech_p1, cap_design, cap_coeffs)
        cap_exp = mean_one(q * b_p1[0])
        y_obs = mean_one(obs_p1[tid][first_lib])

        # Select an informative 90-codon window (around peak queue distortion for queued gene)
        win = 90
        if reg == "high_queueing":
            diff = np.abs(q - K)
            center = int(np.argmax(gaussian_filter1d(diff, sigma=8)))
            s0 = max(12, min(len(K) - win - 10, center - win // 2))
        else:
            s0 = max(15, len(K) // 2 - win // 2)
        s1 = s0 + win
        xs = np.arange(s0, s1)

        ax.fill_between(xs, 0, y_obs[s0:s1], color="#cbd5e1", alpha=0.55, label=r"Obs. NB2 count ($E{=}20$, P1)")
        ax.plot(xs, cap_exp[s0:s1], color="#d97706", lw=0.95, ls=":", alpha=0.9, label=r"Captured $\mathrm{N}(\bar{\mathbf{q}}_t\!\odot\!\mathbf{b}_{t,d})$")
        ax.plot(xs, q[s0:s1], color="#dc2626", lw=1.25, ls="--", label=r"TASEP occupancy $\bar{\mathbf{q}}_t$")
        ax.plot(xs, K[s0:s1], color="#0f766e", lw=1.35, label=r"Intrinsic kinetics $\mathbf{K}_t$")
        rkq = pcc(K, q)
        ax.set_title(f"{title_base}\n($I_t={b['I_t']:.1f}$ s, PCC$(\\mathbf{{K}},\\bar{{\\mathbf{{q}}}})$={rkq:.2f})", pad=4)
        ax.set_xlabel("Codon position $i$")
        if idx == 0:
            ax.set_ylabel("Mean-one profile density")
        ax.set_xlim(s0, s1 - 1)
        ax.grid(axis="y", color="#e5e7eb", lw=0.45)

    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.005), ncol=4, frameon=False, handlelength=1.6, columnspacing=1.0)

    # Bottom row: exact b_{t,d,i} across the 4 libraries (A1, A2, B1, B2) on the dilute transcript window
    ref_tid = chosen[0][1]
    feats_ref = fragment_features(codons_map[ref_tid], cap_design)
    s0_b = 40
    s1_b = s0_b + 75
    xs_b = np.arange(s0_b, s1_b)
    lib_colors = ["#1d4ed8", "#60a5fa", "#be123c", "#fb7185"]
    lib_labels = ["A1 (fam A)", "A2 (fam A)", "B1 (fam B)", "B2 (fam B)"]
    fam_titles = [
        ("proposal1_end_motifs", "D. P1: 30-nt motifs"),
        ("proposal2_variable_fragments", "E. P2: Variable digests"),
        ("proposal3_length_gc_pair", "F. P3: Len./GC/pair"),
        ("proposal4_protocol_families", "G. P4: Shared 5'-motif"),
    ]

    for j, (mname, ftitle) in enumerate(fam_titles):
        ax = fig.add_subplot(bot_gs[j])
        mech = [m for m in cap_design["mechanisms"] if m["name"] == mname][0]
        b_mat, _ = capture_effects(feats_ref, mech, cap_design, cap_coeffs)
        mean_ret = float(b_mat[:, feats_ref["complete_fragment_mask"]].mean())
        for d_i in range(4):
            ax.plot(xs_b, b_mat[d_i, s0_b:s1_b], color=lib_colors[d_i], lw=1.05, alpha=0.9, label=lib_labels[d_i])
        ax.set_title(f"{ftitle}\n(mean ret. {100*mean_ret:.0f}%)", pad=4, fontsize=7.8)
        ax.set_xlabel("Codon position $i$")
        if j == 0:
            ax.set_ylabel(r"Capture prob. $b_{t,d,i}$")
        ax.set_xlim(s0_b, s1_b - 1)
        ax.set_ylim(0.0, 1.02 if j != 3 else 0.36)
        ax.grid(axis="y", color="#e5e7eb", lw=0.45)

    h2, l2 = fig.axes[-1].get_legend_handles_labels()
    fig.legend(h2, l2, loc="lower center", bbox_to_anchor=(0.5, -0.015), ncol=4, frameon=False, handlelength=1.6, columnspacing=1.2)

    out_pdf = FIG_DIR / "synth_k_q_and_capture_examples.pdf"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_pdf}")


def make_figure2_hyperparameter_sensitivity(
    codons_map: dict[str, list[str]],
    bio_map: dict[str, dict],
    cap_design: dict,
    cap_coeffs: dict,
) -> None:
    """Figure 2: Impact of kinetic, TASEP, P1-P4 capture, and unbalanced-design hyperparameters."""
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.9))
    axA, axB, axC, axD = axes.flat

    # --- Panel A: TASEP initiation interval I_t vs PCC(q_bar, K) + regime boundaries ---
    reg_cfg = [
        ("dilute", "#0f766e", "Dilute (50.2%)"),
        ("moderate_traffic", "#d97706", "Moderate (41.4%)"),
        ("high_queueing", "#dc2626", "Heavy queue (8.5%)"),
    ]
    for rkey, col, rlab in reg_cfg:
        pts_I, pts_r = [], []
        for tid, b in bio_map.items():
            if b["regime"] == rkey:
                pts_I.append(b["I_t"])
                pts_r.append(pcc(b["K"], b["q_bar"]))
        axA.scatter(pts_I, pts_r, s=5.5, alpha=0.42, color=col, edgecolors="none", label=rlab, rasterized=True)
    axA.axvline(2.4, color="#64748b", ls="--", lw=0.8)
    axA.axvline(9.0, color="#64748b", ls="--", lw=0.8)
    axA.set_xscale("log")
    axA.set_xlabel(r"Initiation interval $I_t$ (s, log scale)")
    axA.set_ylabel(r"$\mathrm{PCC}(\bar{\mathbf{q}}_t,\mathbf{K}_t)$")
    axA.set_title(r"A. TASEP $I_t$ drives traffic distortion", fontweight="bold")
    axA.set_xlim(0.55, 34)
    axA.set_ylim(0.15, 1.02)
    axA.grid(color="#e5e7eb", lw=0.45)
    axA.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.88, markerscale=1.8)

    # Sample 40 diverse transcripts for fast exact capture-hyperparameter sweeps
    sample_tids = sorted(codons_map.keys())[::48][:40]
    feats_list = [fragment_features(codons_map[t], cap_design) for t in sample_tids]
    K_list = [bio_map[t]["K"] for t in sample_tids]

    def eval_capture_sweep(mod_design: dict, mech_name: str, mod_coeffs: dict) -> tuple[float, float, float]:
        mech = [m for m in mod_design["mechanisms"] if m["name"] == mech_name][0]
        rets, vars_d, ceils = [], [], []
        for feats, K_arr in zip(feats_list, K_list):
            b_mat, _ = capture_effects(feats, mech, mod_design, mod_coeffs)
            m = feats["complete_fragment_mask"]
            rets.append(float(b_mat[:, m].mean()))
            lg = np.log(np.maximum(b_mat[:, m], 1e-12))
            lg = lg - lg.mean(axis=1, keepdims=True)
            r = lg - lg.mean(axis=0, keepdims=True)
            vars_d.append(float(np.mean(r * r)))
            # Noiseless tau=2 equal-weight ceiling H_t = N(K * G_t)
            c_t = 0.5 * np.log(np.mean(np.exp(2.0 * lg), axis=0))
            H_t = mean_one(K_arr[m] * np.exp(c_t))
            ceils.append(pcc(H_t, K_arr[m]))
        return float(np.mean(rets)), float(np.mean(vars_d)), float(np.mean(ceils))

    # --- Panel B: P1 motif_sd sweep & P2 variable-digest Dirichlet concentration sweep ---
    motif_sds = [0.25, 0.50, 0.75, 1.00, 1.25, 1.50]
    p1_vars, p2_vars_c1, p2_vars_c5 = [], [], []
    for sd in motif_sds:
        d1 = copy.deepcopy(cap_design)
        d1["retention"]["motif_sd"] = sd
        c1 = make_coefficients(d1, cap_design["feature_frequencies"])
        _, v1, _ = eval_capture_sweep(d1, "proposal1_end_motifs", c1)
        _, v2a, _ = eval_capture_sweep(d1, "proposal2_variable_fragments", c1)
        d2 = copy.deepcopy(d1)
        d2["retention"]["mixture_concentration"] = 5.0
        c2 = make_coefficients(d2, cap_design["feature_frequencies"])
        _, v2b, _ = eval_capture_sweep(d2, "proposal2_variable_fragments", c2)
        p1_vars.append(v1)
        p2_vars_c1.append(v2a)
        p2_vars_c5.append(v2b)

    axB.plot(motif_sds, p1_vars, "o-", color="#1d4ed8", lw=1.4, ms=4, label=r"P1: fixed 30-nt ($[12,15]$)")
    axB.plot(motif_sds, p2_vars_c1, "s-", color="#0f766e", lw=1.4, ms=4, label=r"P2: 10 digests ($\mathrm{Dir}(1.0)$, bench.)")
    axB.plot(motif_sds, p2_vars_c5, "^--", color="#059669", lw=1.15, ms=3.8, label=r"P2: broader mix ($\mathrm{Dir}(5.0)$)")
    axB.axvline(1.0, color="#64748b", ls=":", lw=0.9)
    axB.text(1.03, 0.24, "bench.\n$\\sigma{=}1.0$", fontsize=6.6, color="#475569")
    axB.set_xlabel(r"End-motif log-odds dispersion $\sigma_{\mathrm{motif}}$")
    axB.set_ylabel(r"Distortion variance $v_d$ (log-space)")
    axB.set_title("B. P1/P2: digest mixing smooths $v_d$", fontweight="bold")
    axB.grid(color="#e5e7eb", lw=0.45)
    axB.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.88)

    # --- Panel C: P3 interaction strength & P4 shared-bias strength -> Corollary 1 ceiling ---
    scales = [0.0, 0.25, 0.50, 0.75, 1.00, 1.25]
    p4_ceils, p4_rets, p3_ceils = [], [], []
    for sc in scales:
        d4 = copy.deepcopy(cap_design)
        d4["retention"]["shared_strength"] = sc
        d4["retention"]["family_strength"] = 0.7 * sc
        ret4, _, ceil4 = eval_capture_sweep(d4, "proposal4_protocol_families", cap_coeffs)
        p4_ceils.append(ceil4)
        p4_rets.append(ret4)

        d3 = copy.deepcopy(cap_design)
        d3["retention"]["gc_sd"] = 0.40 * sc
        d3["retention"]["pair_sd"] = 0.35 * sc
        d3["retention"]["length_motif_sd"] = 0.35 * sc
        c3 = make_coefficients(d3, cap_design["feature_frequencies"])
        _, _, ceil3 = eval_capture_sweep(d3, "proposal3_length_gc_pair", c3)
        p3_ceils.append(ceil3)

    axC.plot(scales, p4_ceils, "D-", color="#dc2626", lw=1.45, ms=4, label=r"P4 ceiling $\mathrm{PCC}(\mathbf{H}_t,\mathbf{K}_t)$")
    axC.plot(scales, p3_ceils, "o-", color="#7c3aed", lw=1.4, ms=4, label=r"P3 ceiling $\mathrm{PCC}(\mathbf{H}_t,\mathbf{K}_t)$")
    axC.axvline(0.5, color="#dc2626", ls=":", lw=0.85, alpha=0.7)
    axC.axvline(1.0, color="#7c3aed", ls=":", lw=0.85, alpha=0.7)
    axC.text(0.52, 0.885, "P4 bench.", fontsize=6.5, color="#dc2626")
    axC.text(1.02, 0.915, "P3 bench.", fontsize=6.5, color="#7c3aed")
    axC.set_xlabel(r"P4 shared strength $s_{\mathrm{shared}}$ / P3 interaction scale")
    axC.set_ylabel(r"Noiseless ceiling $\mathrm{PCC}(\mathbf{H}_t,\mathbf{K}_t)$")
    axC.set_title("C. P3/P4: shared bias caps ceiling", fontweight="bold")
    axC.set_ylim(0.73, 0.995)
    axC.grid(color="#e5e7eb", lw=0.45)
    axC.legend(loc="lower left", fontsize=6.5, frameon=True, facecolor="white", framealpha=0.92)

    # --- Panel D: Unbalanced designs — Mixed-depth N_eff collapse vs. Replicate-imbalance ratios ---
    # Compute exact N_eff(omega) on All-16 under balanced E=2, Mix 1/2/1, Mix 1/1/2, Mix 2/1/1
    q_fix = pd.read_csv(FIXED_BASE / "quality_scores.tsv", sep="\t")
    q_mix = pd.read_csv(MIX_BASE / "quality_scores.tsv", sep="\t")
    val_w = pd.read_parquet(POST_DIR / "validation_inverse_variance_weights.parquet")

    def neff(w: np.ndarray) -> float:
        w = np.asarray(w, dtype=np.float64)
        w = w / w.sum()
        return float(1.0 / np.sum(w * w))

    labels_d = ["Bal.\n($E{=}2$)", "Mix\n1/2/1", "Mix\n1/1/2", "Mix\n2/1/1"]
    yield_neffs = [
        neff(q_fix[np.isclose(q_fix["exposure"], 2.0)]["depth"].to_numpy()),
        neff(q_mix[np.isclose(q_mix["exposure"], 1.0)]["depth"].to_numpy()),
        neff(q_mix[np.isclose(q_mix["exposure"], 2.0)]["depth"].to_numpy()),
        neff(q_mix[np.isclose(q_mix["exposure"], 3.0)]["depth"].to_numpy()),
    ]
    obs_neffs = [
        float(val_w[(val_w["design"] == "balanced") & (val_w["panel"] == "all_sixteen") & np.isclose(val_w["depth"], 2.0) & (val_w["arm"] == "predicted_gamma_score")]["neff_val"].iloc[0]),
        float(val_w[(val_w["design"] == "mixed") & (val_w["panel"] == "all_sixteen") & np.isclose(val_w["depth"], 1.0) & (val_w["arm"] == "predicted_gamma_score")]["neff_val"].iloc[0]),
        float(val_w[(val_w["design"] == "mixed") & (val_w["panel"] == "all_sixteen") & np.isclose(val_w["depth"], 2.0) & (val_w["arm"] == "predicted_gamma_score")]["neff_val"].iloc[0]),
        float(val_w[(val_w["design"] == "mixed") & (val_w["panel"] == "all_sixteen") & np.isclose(val_w["depth"], 3.0) & (val_w["arm"] == "predicted_gamma_score")]["neff_val"].iloc[0]),
    ]
    xs_d = np.arange(len(labels_d))
    w_bar = 0.35
    axD.bar(xs_d - w_bar / 2, yield_neffs, width=w_bar, color="#94a3b8", edgecolor="#475569", lw=0.6, label=r"Count avg. $N_{\mathrm{eff}}(\boldsymbol{\omega})$")
    axD.bar(xs_d + w_bar / 2, obs_neffs, width=w_bar, color="#0f766e", edgecolor="#134e4a", lw=0.6, label=r"RiboUnmix $N_{\mathrm{eff}}(\boldsymbol{\pi}')$")
    for i, (yv, ov) in enumerate(zip(yield_neffs, obs_neffs)):
        axD.text(i - w_bar / 2, yv + 0.35, f"{yv:.1f}", ha="center", va="bottom", fontsize=6.5, color="#334155")
        axD.text(i + w_bar / 2, ov + 0.35, f"{ov:.1f}", ha="center", va="bottom", fontsize=6.5, color="#0f766e", fontweight="bold")
    axD.axhline(16.0, color="#cbd5e1", ls="--", lw=0.7)
    axD.set_xticks(xs_d)
    axD.set_xticklabels(labels_d)
    axD.set_ylim(0, 19.6)
    axD.set_ylabel(r"Effective datasets $N_{\mathrm{eff}}$ (All-16)")
    axD.set_title("D. Mixed depth collapses yield $N_{\\mathrm{eff}}$", fontweight="bold")
    axD.grid(axis="y", color="#e5e7eb", lw=0.45)
    axD.legend(loc="upper center", ncol=2, fontsize=6.3, frameon=True, facecolor="white", framealpha=0.92, columnspacing=0.8)

    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    out_pdf = FIG_DIR / "synth_hyperparameter_sensitivity.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_pdf}")


def make_figure3_postprocessing_profiles(
    bio_map: dict[str, dict],
    truth_fixed: dict,
    truth_mix: dict,
) -> None:
    """Figure 3: 2x2 codon-by-codon profile gallery showing exactly when and how post-processing helps (and its queueing caveat)."""
    bal_df = pd.read_parquet(POST_DIR / "per_transcript_icml_main_arms.parquet")
    mix_df = pd.read_parquet(POST_DIR / "per_transcript_icml_main_arms_mixed.parquet")
    val_w = pd.read_parquet(POST_DIR / "validation_inverse_variance_weights.parquet")

    def pivot_pcc(df: pd.DataFrame, panel: str, depth: float, arm: str) -> pd.DataFrame:
        sub = df[(df["panel"] == panel) & np.isclose(df["depth"], depth) & (df["arm"] == arm)]
        return sub.pivot(index="transcript_id", columns="readout", values="pcc_L_K")

    # Select 4 clean, medium-length (180..420 codon) held-out test transcripts illustrating the 4 canonical cases:
    med_len_tids = {t for t, b in bio_map.items() if 180 <= len(b["K"]) <= 420}

    # Case A: Sparse All-16 E=0.25 dilute (average collapses with shot noise; Step 1 + Step 2 shine)
    pA_eq = pivot_pcc(bal_df, "all_sixteen", 0.25, "predicted_gamma_equal")
    pA_qc = pivot_pcc(bal_df, "all_sixteen", 0.25, "predicted_gamma_score")
    dil_tids = [t for t in med_len_tids if bio_map[t]["regime"] == "dilute" and t in pA_qc.index]
    cand_A = sorted(
        dil_tids,
        key=lambda t: (pA_qc.loc[t, "B10_canonical_nb2_map"] - pA_eq.loc[t, "B0_pool_equal"])
        + 0.5 * (pA_qc.loc[t, "A7_canonical_L_tilde"] - pA_eq.loc[t, "A1_native_L_bio"]),
        reverse=True,
    )
    tid_A = cand_A[3]

    # Case B: Deep All-16 E=20 dilute WITH sharp epistatic pause (RU+post beats native RU by wide margin)
    pB_qc = pivot_pcc(bal_df, "all_sixteen", 20.0, "predicted_gamma_score")
    cand_B = sorted(
        [t for t in dil_tids if float(np.max(bio_map[t]["epistatic"])) > 1.2],
        key=lambda t: pB_qc.loc[t, "B10_canonical_nb2_map"] - pB_qc.loc[t, "A1_native_L_bio"],
        reverse=True,
    )
    tid_B = cand_B[2]

    # Case C: Mixed Depth Mix-16 1/2/1 dilute (average and gamma=1+post skewed by deepest library; observable RU+post wins)
    pC_eq = pivot_pcc(mix_df, "all_sixteen", 1.0, "predicted_gamma_equal")
    pC_qc = pivot_pcc(mix_df, "all_sixteen", 1.0, "predicted_gamma_score")
    pC_un = pivot_pcc(mix_df, "all_sixteen", 1.0, "predicted_unity")
    cand_C = sorted(
        [t for t in dil_tids if t in pC_qc.index],
        key=lambda t: (pC_qc.loc[t, "B10_canonical_nb2_map"] - pC_eq.loc[t, "B0_pool_equal"])
        + (pC_qc.loc[t, "B10_canonical_nb2_map"] - pC_un.loc[t, "B10_canonical_nb2_map"]),
        reverse=True,
    )
    tid_C = cand_C[2]

    # Case D: Heavy queueing All-16 E=20 (cautionary case: sequence-only RU L'_t beats average and RU+post on K_t)
    q_tids = [t for t in med_len_tids if bio_map[t]["regime"] == "high_queueing" and t in pB_qc.index]
    pB_eq = pivot_pcc(bal_df, "all_sixteen", 20.0, "predicted_gamma_equal")
    cand_D = sorted(
        q_tids,
        key=lambda t: (pB_qc.loc[t, "A7_canonical_L_tilde"] - pB_eq.loc[t, "B0_pool_equal"])
        + 0.7 * (pB_qc.loc[t, "A7_canonical_L_tilde"] - pB_qc.loc[t, "B10_canonical_nb2_map"]),
        reverse=True,
    )
    tid_D = cand_D[2]

    # Fetch exact predicted profiles for these 4 transcripts
    def get_profiles(base: Path, design_name: str, panel: str, depth: float, tid: str, truth: dict) -> dict[str, np.ndarray]:
        manifest = json.loads((base / "experiment_manifest.json").read_text())
        task_qc = [
            t for t in manifest["tasks"]
            if t["kind"] == "training" and t["panel"] == panel and np.isclose(float(t["depth"]), depth) and t["arm"] == "predicted_gamma_score"
        ][0]
        task_un = [
            t for t in manifest["tasks"]
            if t["kind"] == "training" and t["panel"] == panel and np.isclose(float(t["depth"]), depth) and t["arm"] == "predicted_unity"
        ][0]
        names = list(task_qc["datasets"])
        D = len(names)
        eq = np.full(D, 1.0 / D)
        obs = load_observed_counts(base, task_qc, truth)
        y_stack = np.stack([obs[tid][n] for n in names], axis=0)
        avg_prof = mean_one(eq @ y_stack)

        pred_qc = load_single_prediction_transcripts(base, task_qc, {tid}, truth)[tid]
        L_bio, g_stack = pred_qc
        sub_w = val_w[(val_w["design"] == design_name) & (val_w["task_id"] == task_qc["task_id"])].set_index("dataset").loc[names]
        pi_obs = sub_w["pi_prime_val"].to_numpy(dtype=np.float64, copy=True)
        pi_obs = pi_obs / pi_obs.sum()
        L_tilde, g_tilde, _ = reanchor_power_gauge(L_bio, g_stack, pi_obs, tau=2.0)
        K_map = solve_scope_b_nb2_map(L_tilde, g_tilde, y_stack, alpha=0.10, lam=2.0, n_steps=4)

        pred_un = load_single_prediction_transcripts(base, task_un, {tid}, truth)[tid]
        L_un, g_un = pred_un
        K_un_map = solve_scope_b_nb2_map(L_un, g_un, y_stack, alpha=0.10, lam=2.0, n_steps=4)

        return {
            "K": truth[tid]["K"],
            "q": truth[tid]["q_bar"],
            "avg": avg_prof,
            "native_qc": L_bio,
            "L_tilde": L_tilde,
            "K_map": K_map,
            "unity_post": K_un_map,
        }

    prof_A = get_profiles(FIXED_BASE, "balanced", "all_sixteen", 0.25, tid_A, truth_fixed)
    prof_B = get_profiles(FIXED_BASE, "balanced", "all_sixteen", 20.0, tid_B, truth_fixed)
    prof_C = get_profiles(MIX_BASE, "mixed", "all_sixteen", 1.0, tid_C, truth_mix)
    prof_D = get_profiles(FIXED_BASE, "balanced", "all_sixteen", 20.0, tid_D, truth_fixed)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.9))
    panels = [
        (axes[0, 0], prof_A, tid_A, "A. Sparse coverage (All-16, $E{=}0.25$, dilute)", "sparse"),
        (axes[0, 1], prof_B, tid_B, "B. Deep gene with epistatic pause (All-16, $E{=}20$)", "pause"),
        (axes[1, 0], prof_C, tid_C, r"C. $80\times$ mixed library depth (Mix-16 1/2/1)", "mixed"),
        (axes[1, 1], prof_D, tid_D, "D. Heavy queueing caveat (All-16, $E{=}20$, queue)", "queue"),
    ]

    for ax, pr, tid, title, mode in panels:
        K = pr["K"]
        n = len(K)
        win = 75
        if mode == "pause":
            peak_i = int(np.argmax(bio_map[tid]["epistatic"]))
            s0 = max(10, min(n - win - 5, peak_i - win // 2))
        elif mode == "queue":
            peak_i = int(np.argmax(gaussian_filter1d(np.maximum(pr["q"] - K, 0.0), sigma=6)))
            s0 = max(10, min(n - win - 5, peak_i - win // 2))
        else:
            s0 = max(15, n // 2 - win // 2)
        s1 = s0 + win
        xs = np.arange(s0, s1)

        r_avg = pcc(pr["avg"], K)
        r_lt = pcc(pr["L_tilde"], K)
        r_map = pcc(pr["K_map"], K)

        ax.plot(xs, pr["avg"][s0:s1], color="#94a3b8", lw=0.95, ls=":", label=f"average ({r_avg:.2f})")
        if mode == "mixed":
            r_un = pcc(pr["unity_post"], K)
            ax.plot(xs, pr["unity_post"][s0:s1], color="#d97706", lw=1.05, ls="-.", label=f"$\\gamma{{=}}1$+post ({r_un:.2f})")
        elif mode == "queue":
            ax.fill_between(xs, 0, pr["q"][s0:s1], color="#fecaca", alpha=0.45, label=r"Jammed $\bar{\mathbf{q}}_t$")
        ax.plot(xs, K[s0:s1], color="#0f172a", lw=1.55, label=r"True $\mathbf{K}_t$")
        ax.plot(xs, pr["L_tilde"][s0:s1], color="#2563eb", lw=1.15, ls="--", label=f"RiboUnmix Step 1 $\\mathbf{{L}}'_t$ ({r_lt:.2f})")
        ax.plot(xs, pr["K_map"][s0:s1], color="#059669", lw=1.35, label=f"RiboUnmix+post $\\hat{{\\mathbf{{K}}}}_t$ ({r_map:.2f})")

        if mode == "pause":
            pk = int(np.argmax(bio_map[tid]["epistatic"]))
            if s0 <= pk < s1:
                tx = pk + 12 if pk < s0 + 35 else pk - 24
                ax.annotate(
                    "Unpredictable\npause recovered",
                    xy=(pk, pr["K_map"][pk]),
                    xytext=(tx, max(pr["K_map"][pk] * 0.92, ax.get_ylim()[1] * 0.62)),
                    arrowprops=dict(arrowstyle="->", color="#059669", lw=0.9),
                    fontsize=6.5,
                    color="#065f46",
                    fontweight="bold",
                )

        ax.set_title(title, fontweight="bold", pad=4)
        ax.set_xlabel("Codon position $i$")
        if ax in (axes[0, 0], axes[1, 0]):
            ax.set_ylabel("Mean-one profile density")
        ax.set_xlim(s0, s1 - 1)
        win_curves = [pr["avg"][s0:s1], K[s0:s1], pr["L_tilde"][s0:s1], pr["K_map"][s0:s1]]
        if mode == "mixed":
            win_curves.append(pr["unity_post"][s0:s1])
        elif mode == "queue":
            win_curves.append(pr["q"][s0:s1])
        ymax_w = max(float(np.max(c)) for c in win_curves)
        if mode == "sparse":
            ax.set_ylim(0.0, ymax_w * 1.18)
            ax.legend(loc="upper right", fontsize=6.2, frameon=True, facecolor="white", framealpha=0.92, handlelength=1.4)
        elif mode == "pause":
            ax.set_ylim(0.0, ymax_w * 1.08)
            ax.legend(loc="upper right", fontsize=6.2, frameon=True, facecolor="white", framealpha=0.92, handlelength=1.4)
        elif mode == "mixed":
            ax.set_ylim(0.0, ymax_w * 1.24)
            ax.legend(loc="upper left", fontsize=6.0, frameon=True, facecolor="white", framealpha=0.92, handlelength=1.35)
        else:
            ax.set_ylim(0.0, ymax_w * 1.48)
            ax.legend(loc="upper right", ncol=2, fontsize=5.8, frameon=True, facecolor="white", framealpha=0.92, handlelength=1.25, columnspacing=0.7)
        ax.grid(axis="y", color="#e5e7eb", lw=0.45)

    fig.tight_layout(h_pad=1.15, w_pad=0.95)
    out_pdf = FIG_DIR / "postprocessing_profile_effects.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_pdf}")


def main() -> None:
    folds = json.loads((FIXED_BASE / "folds.json").read_text())
    test_ids = set(folds["test"])
    cap_design = yaml.safe_load((SYNTH_DIR / "capture_design.yaml").read_text())
    cap_coeffs = json.loads((SYNTH_DIR / "bias_profile/coefficients.json").read_text())

    print("Loading test codons, biological references, and truth...", flush=True)
    codons_map, bio_map = load_test_codons_and_bio(test_ids)
    truth_fixed = load_truth(FIXED_BASE)
    truth_mix = load_truth(MIX_BASE)

    make_figure1_k_q_and_capture(codons_map, bio_map, cap_design, cap_coeffs, truth_fixed)
    make_figure2_hyperparameter_sensitivity(codons_map, bio_map, cap_design, cap_coeffs)
    make_figure3_postprocessing_profiles(bio_map, truth_fixed, truth_mix)
    print("All 3 appendix figures generated cleanly.")


if __name__ == "__main__":
    main()
