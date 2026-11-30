#!/usr/bin/env python3
r"""Comprehensive analyzer for the ICML HEK293 Real-Data Campaign (`R1a`, `R1b`, `R2`, `R3`, `R4`).

Evaluates all completed tasks in `results_hek293_icml/` and produces:
  - R1a: 4-panel Lab/GSE/PubMed/Reanalysis-disjoint sequence-profile convergence
  - R1b: Deliberate protocol-clash & mixed-depth (`clash_polyA_mnase_skewed` vs `clash_ligase_truseq_clean`) convergence
  - R2:  Blind validation distortion-variance (`v_hat_d`, `pi'_d`) vs external riboWaltz/STAR QC audit,
         2D Classical MDS `log_gamma` geometry overlaid with audited Ribo-seq library kits & platforms,
         and post-hoc Step-1 gauge alignment between `ru_equal` and `ru_qc`
  - R3:  Sparse-to-deep real-count binomial thinning recovery on held-out test transcripts
         (both cross-protocol `clash_polyA_mnase_skewed -> clean multi-study reference` and
         within-study `Rep 1 thinned -> Rep 2 untouched` across clean multi-replicate datasets)
  - R4:  Biological stalling validation on held-out test transcripts at evolutionarily conserved
         human stalling sites (same-codon-demeaned enrichment, matched same-codon AUROC, top-10% recall)
         and canonical `PP`/`PPG` + poly-basic exit-tunnel slowing motifs.

All tables follow the ICML manuscript standard: `Mean +- 95% CI`, `\underline{\mathbf{...}}` for best,
and `\mathbf{...}` for methods whose 95% CI overlaps the best.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata, spearmanr
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Models.Competitors.common import extract_canonical_footprint_features, load_sequence_tables
from Utils.hek293_icml_baselines import (
    HEKChorosFit,
    HEKCodonComBatFit,
    compute_hek293_count_averages,
    predict_hek293_choros_for_gene,
    predict_hek293_codon_combat_for_gene,
)
from Utils.ribounmix_postprocessing import (
    mean_one,
    reanchor_power_gauge,
    solve_scope_b_nb2_map,
)

METHOD_LABELS: dict[str, str] = {
    "average": "Count average",
    "average_shape": "Shape average",
    "weighted_average": "QC-weighted average",
    "choros_epa_seq": "Choros (seq E/P/A)",
    "choros_avg": "Choros (debiased avg)",
    "choros_eb": "Choros + EB",
    "codon_combat_seq": "Codon-BatchGLM (seq)",
    "codon_combat_avg": "Codon-BatchGLM (avg)",
    "codon_combat_eb": "Codon-BatchGLM + EB",
    "unity__L": r"$\bm{\gamma}\equiv 1$ (shared only)",
    "ru_equal__L": r"RiboUnmix ($\bm{\pi}$ equal)",
    "ru_equal__L_prime": r"RiboUnmix ($\mathbf{L}'_t$, Step 1)",
    "ru_qc__L": r"RiboUnmix ($\bm{\pi}$ QC)",
    "ru_qc__L_prime": r"RiboUnmix ($\mathbf{L}'_t$ from $\bm{\pi}$ QC)",
    "ru_post": "RiboUnmix + post (Step 2)",
    "unity_post": r"$\bm{\gamma}\equiv 1$ + post",
}


INTERIOR_TRIM_CODONS = 5


def _interior_slice(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    if arr.size > 2 * INTERIOR_TRIM_CODONS + 5:
        return mean_one(arr[INTERIOR_TRIM_CODONS : arr.size - INTERIOR_TRIM_CODONS])
    return mean_one(arr)


def _profile_pcc(a: np.ndarray, b: np.ndarray) -> float:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    xa = xa - xa.mean()
    xb = xb - xb.mean()
    denom = float(np.linalg.norm(xa) * np.linalg.norm(xb))
    if denom <= 1e-20:
        return float("nan")
    return float(np.clip((xa @ xb) / denom, -1.0, 1.0))


def _profile_rmse(a: np.ndarray, b: np.ndarray) -> float:
    xa = mean_one(a)
    xb = mean_one(b)
    return float(np.sqrt(np.mean((xa - xb) ** 2)))


def _top10_jaccard(a: np.ndarray, b: np.ndarray) -> float:
    k = max(1, int(math.ceil(0.10 * len(a))))
    sa = set(np.argsort(-np.asarray(a, dtype=np.float64), kind="stable")[:k].tolist())
    sb = set(np.argsort(-np.asarray(b, dtype=np.float64), kind="stable")[:k].tolist())
    union = len(sa | sb)
    return float(len(sa & sb)) / float(max(union, 1))


def _mean_ci95(values: Sequence[float] | np.ndarray) -> tuple[float, float, int]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return float("nan"), float("nan"), 0
    mean = float(arr.mean())
    if n == 1:
        return mean, 0.0, 1
    se = float(arr.std(ddof=1)) / math.sqrt(float(n))
    return mean, 1.96 * se, n


def _format_ci_table_column(
    rows: list[dict[str, Any]],
    mean_key: str,
    ci_key: str,
    *,
    higher_is_better: bool = True,
    decimals: int = 3,
) -> list[str]:
    valid = [
        (i, float(r[mean_key]), float(r[ci_key]))
        for i, r in enumerate(rows)
        if np.isfinite(r.get(mean_key, np.nan)) and np.isfinite(r.get(ci_key, np.nan))
    ]
    if not valid:
        return ["--" for _ in rows]
    best_idx, best_m, best_ci = (
        max(valid, key=lambda x: x[1]) if higher_is_better else min(valid, key=lambda x: x[1])
    )
    out: list[str] = []
    for i, r in enumerate(rows):
        m = float(r.get(mean_key, np.nan))
        c = float(r.get(ci_key, np.nan))
        if not (np.isfinite(m) and np.isfinite(c)):
            out.append("--")
            continue
        txt = f"{m:.{decimals}f} \\pm {c:.{decimals}f}"
        if i == best_idx:
            out.append(f"$\\underline{{\\mathbf{{{txt}}}}}$")
        else:
            overlaps = (m + c >= best_m - best_ci) if higher_is_better else (m - c <= best_m + best_ci)
            out.append(f"$\\mathbf{{{txt}}}$" if overlaps else f"${txt}$")
    return out


def _binary_auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    p = np.asarray(pos_scores, dtype=np.float64)
    n = np.asarray(neg_scores, dtype=np.float64)
    p = p[np.isfinite(p)]
    n = n[np.isfinite(n)]
    if p.size == 0 or n.size == 0:
        return float("nan")
    all_v = np.concatenate([p, n])
    ranks = rankdata(all_v, method="average")
    r_pos = float(ranks[: p.size].sum())
    u = r_pos - p.size * (p.size + 1) / 2.0
    return float(u / float(p.size * n.size))


def _classical_mds_2d(dist_mat: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    d = np.asarray(dist_mat, dtype=np.float64)
    n = d.shape[0]
    h = np.eye(n) - np.ones((n, n)) / float(n)
    gram = -0.5 * (h @ (d * d) @ h)
    eigvals, eigvecs = np.linalg.eigh(gram)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    pos = np.maximum(eigvals, 0.0)
    tot = max(float(pos.sum()), 1e-12)
    k = min(2, n)
    coords = np.zeros((n, 2), dtype=np.float64)
    coords[:, :k] = eigvecs[:, :k] * np.sqrt(pos[:k])[None, :]
    for j in range(k):
        if coords[np.argmax(np.abs(coords[:, j])), j] < 0:
            coords[:, j] *= -1.0
    full_d = squareform(d, checks=False)
    proj_d = pdist(coords)
    stress = float(np.linalg.norm(proj_d - full_d) / max(float(np.linalg.norm(full_d)), 1e-12)) if full_d.size else 0.0
    sp = float(spearmanr(full_d, proj_d).statistic) if full_d.size > 2 else 1.0
    return coords, {
        "axis1_fraction": float(pos[0] / tot) if n >= 1 else 0.0,
        "axis2_fraction": float(pos[1] / tot) if n >= 2 else 0.0,
        "fraction_2d": float(pos[:2].sum() / tot),
        "stress": stress,
        "distance_spearman": sp,
    }


def _safe_load_npz(path: Path) -> dict[str, np.ndarray] | None:
    """Load an `.npz` archive into memory, returning None if missing or truncated mid-sync."""
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    except Exception as exc:
        print(f"[HEK293 Analyze Warn] Skipping incomplete/corrupted npz {path}: {exc}", flush=True)
        return None


def _is_valid_completed_arm(arm_dir: Path, design: dict[str, Any]) -> bool:
    """Check that `done.json` exists and, for neural arms, matches active `design['neural']`."""
    if not (arm_dir / "done.json").is_file():
        return False
    if arm_dir.name != "tier1_competitors":
        from run_hek293_icml_real import neural_run_matches_design

        if not neural_run_matches_design(arm_dir, design):
            return False
    return True


def _load_panel_predictions(
    output_root: Path, suite: str, panel: str, design: dict[str, Any]
) -> dict[str, dict[str, np.ndarray]]:
    """Load all completed test-set profile predictions `{readout_name: {tid: array}}` for one `(suite, panel)`."""
    base = output_root / "runs" / suite / panel
    if not base.is_dir():
        return {}
    preds: dict[str, dict[str, np.ndarray]] = {}
    for arm_dir in sorted(base.iterdir()):
        if not _is_valid_completed_arm(arm_dir, design) or not (arm_dir / "test_predictions.npz").is_file():
            continue
        z = _safe_load_npz(arm_dir / "test_predictions.npz")
        if z is None:
            continue
        meta = json.loads((arm_dir / "readouts.json").read_text(encoding="utf-8"))
        tids = [str(x) for x in z["transcript_ids"].tolist()]
        offsets = z["offsets"]
        for rname in meta["readouts"]:
            flat = z[f"pred__{rname}"]
            preds[rname] = {
                tid: flat[int(offsets[i]):int(offsets[i + 1])].astype(np.float64)
                for i, tid in enumerate(tids)
            }
    return preds


def _analyze_cross_panel_suite(
    design: dict[str, Any],
    manifest_df: pd.DataFrame,
    output_root: Path,
    suite: str,
    panel_names: list[str],
    test_ids: list[str],
) -> pd.DataFrame:
    panel_preds = {p: _load_panel_predictions(output_root, suite, p, design) for p in panel_names}
    available_panels = [p for p in panel_names if panel_preds[p]]
    if len(available_panels) < 2:
        return pd.DataFrame()

    # Populate count-fused `unity_post` (and `ru_post` when `ru_equal` is complete) per panel
    post_cfg = design["postprocessing"]
    alpha = float(post_cfg["alpha"])
    lam = float(post_cfg["lam"])
    n_steps = int(post_cfg["n_steps"])
    tau = float(post_cfg["tau"])
    ds_map = manifest_df.set_index("dataset")["parquet_rel_path"].to_dict()
    tr = INTERIOR_TRIM_CODONS
    tids_set = set(test_ids)

    for pname in available_panels:
        pbase = output_root / "runs" / suite / pname
        un_p = pbase / "unity/test_predictions.npz"
        ru_p = pbase / "ru_equal/test_predictions.npz"
        un_z_map = _safe_load_npz(un_p) if _is_valid_completed_arm(pbase / "unity", design) else None
        ru_z_map = _safe_load_npz(ru_p) if _is_valid_completed_arm(pbase / "ru_equal", design) else None
        has_un = un_z_map is not None
        has_ru = ru_z_map is not None
        if not (has_un or has_ru):
            continue
        ref_npz = ru_z_map if has_ru else un_z_map
        assert ref_npz is not None
        dsets = [str(x) for x in ref_npz["datasets"].tolist()]
        p_tids = [str(x) for x in ref_npz["transcript_ids"].tolist()]
        offs = ref_npz["offsets"]
        lens = {p_tids[i]: int(offs[i + 1] - offs[i]) for i in range(len(p_tids))}

        counts_by_tid = {t: np.zeros((len(dsets), lens[t]), dtype=np.float64) for t in p_tids if t in tids_set}
        for d_i, dname in enumerate(dsets):
            df = pd.read_parquet(ROOT / ds_map[dname], columns=["id", "weight", "ribo"])
            df["id"] = df["id"].astype(str)
            df = df[df["id"].isin(counts_by_tid) & (pd.to_numeric(df["weight"], errors="coerce") > 0.0)]
            for tid, rcell in zip(df["id"], df["ribo"], strict=False):
                arr = np.asarray(rcell, dtype=np.float64)
                if arr.size == lens[tid]:
                    counts_by_tid[tid][d_i] = np.maximum(arr, 0.0)

        if has_un and un_z_map is not None:
            uz = un_z_map
            up_dict: dict[str, np.ndarray] = {}
            for i, tid in enumerate(p_tids):
                if tid not in counts_by_tid or lens[tid] <= 2 * tr + 5:
                    continue
                sl = slice(int(offs[i]), int(offs[i + 1]))
                L_un = _interior_slice(uz["pred__unity__L"][sl])
                y_int = counts_by_tid[tid][:, tr : lens[tid] - tr]
                pad = np.ones(lens[tid], dtype=np.float64)
                pad[tr : lens[tid] - tr] = solve_scope_b_nb2_map(
                    L_un, np.ones_like(y_int), y_int, alpha=alpha, lam=lam, n_steps=n_steps
                )
                up_dict[tid] = pad
            panel_preds[pname]["unity_post"] = up_dict

        if has_ru and ru_z_map is not None:
            rz = ru_z_map
            if "log_gamma_f16" in rz:
                pip = rz["pi_prime"]
                rp_dict: dict[str, np.ndarray] = {}
                for i, tid in enumerate(p_tids):
                    if tid not in counts_by_tid or lens[tid] <= 2 * tr + 5:
                        continue
                    sl = slice(int(offs[i]), int(offs[i + 1]))
                    L_ru = _interior_slice(rz["pred__ru_equal__L"][sl])
                    g_ru = np.exp(rz["log_gamma_f16"][:, sl][:, tr : lens[tid] - tr].astype(np.float64))
                    L_p, g_p, _ = reanchor_power_gauge(L_ru, g_ru, pip, tau=tau)
                    y_int = counts_by_tid[tid][:, tr : lens[tid] - tr]
                    pad = np.ones(lens[tid], dtype=np.float64)
                    pad[tr : lens[tid] - tr] = solve_scope_b_nb2_map(
                        L_p, g_p, y_int, alpha=alpha, lam=lam, n_steps=n_steps
                    )
                    rp_dict[tid] = pad
                panel_preds[pname]["ru_post"] = rp_dict

    common_methods = sorted(set.intersection(*(set(panel_preds[p].keys()) for p in available_panels)))
    ordered_methods = [m for m in METHOD_LABELS if m in common_methods]

    pairs = list(itertools.combinations(available_panels, 2))
    rows: list[dict[str, Any]] = []
    for m in ordered_methods:
        gene_pccs: list[float] = []
        gene_rmses: list[float] = []
        gene_jacc: list[float] = []
        for tid in test_ids:
            p_vals, r_vals, j_vals = [], [], []
            for pa, pb in pairs:
                va = panel_preds[pa][m].get(tid)
                vb = panel_preds[pb][m].get(tid)
                if va is None or vb is None or len(va) <= 2 * INTERIOR_TRIM_CODONS + 5:
                    continue
                ia = _interior_slice(va)
                ib = _interior_slice(vb)
                p_vals.append(_profile_pcc(ia, ib))
                r_vals.append(_profile_rmse(ia, ib))
                j_vals.append(_top10_jaccard(ia, ib))
            if p_vals and np.any(np.isfinite(p_vals)):
                gene_pccs.append(float(np.nanmean(p_vals)))
                gene_rmses.append(float(np.nanmean(r_vals)))
                gene_jacc.append(float(np.nanmean(j_vals)))
        m_pcc, ci_pcc, n_g = _mean_ci95(gene_pccs)
        m_rmse, ci_rmse, _ = _mean_ci95(gene_rmses)
        m_jac, ci_jac, _ = _mean_ci95(gene_jacc)
        rows.append({
            "suite": suite,
            "method": m,
            "label": METHOD_LABELS.get(m, m),
            "n_panels": len(available_panels),
            "n_pairs": len(pairs),
            "n_test_genes": n_g,
            "mean_pcc": m_pcc,
            "ci95_pcc": ci_pcc,
            "mean_rmse": m_rmse,
            "ci95_rmse": ci_rmse,
            "mean_top10_jaccard": m_jac,
            "ci95_top10_jaccard": ci_jac,
        })
    return pd.DataFrame(rows)


def _analyze_r2_blind_audit(
    design: dict[str, Any],
    output_root: Path,
    manifest_df: pd.DataFrame,
    test_ids: list[str],
    analysis_dir: Path,
    fig_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Experiment R2: validation `v_hat_d`/`pi'_d` vs riboWaltz QC, 2D gamma MDS, and gauge alignment."""
    # 1. Gauge alignment between ru_equal and ru_qc across all completed panels
    gauge_rows: list[dict[str, Any]] = []
    for suite_dir in sorted((output_root / "runs").iterdir()) if (output_root / "runs").is_dir() else []:
        for panel_dir in sorted(suite_dir.iterdir()):
            preds = _load_panel_predictions(output_root, suite_dir.name, panel_dir.name, design)
            if {"ru_equal__L", "ru_qc__L", "ru_equal__L_prime", "ru_qc__L_prime"} <= set(preds.keys()):
                native_pccs = [
                    _profile_pcc(_interior_slice(preds["ru_equal__L"][t]), _interior_slice(preds["ru_qc__L"][t]))
                    for t in test_ids
                    if len(preds["ru_equal__L"][t]) > 2 * INTERIOR_TRIM_CODONS + 5
                ]
                step1_pccs = [
                    _profile_pcc(_interior_slice(preds["ru_equal__L_prime"][t]), _interior_slice(preds["ru_qc__L_prime"][t]))
                    for t in test_ids
                    if len(preds["ru_equal__L_prime"][t]) > 2 * INTERIOR_TRIM_CODONS + 5
                ]
                mn_nat, ci_nat, n_g = _mean_ci95(native_pccs)
                mn_s1, ci_s1, _ = _mean_ci95(step1_pccs)
                paired_gains = np.asarray(step1_pccs, dtype=np.float64) - np.asarray(native_pccs, dtype=np.float64)
                mn_gain, ci_gain, _ = _mean_ci95(paired_gains)
                gauge_rows.append({
                    "suite": suite_dir.name,
                    "panel": panel_dir.name,
                    "n_test_genes": n_g,
                    "native_pcc_eq_vs_qc": mn_nat,
                    "ci95_native_pcc": ci_nat,
                    "step1_pcc_eq_vs_qc": mn_s1,
                    "ci95_step1_pcc": ci_s1,
                    "gain_step1_minus_native": mn_gain,
                    "ci95_gain_step1_minus_native": ci_gain,
                })
    gauge_df = pd.DataFrame(gauge_rows)
    if not gauge_df.empty:
        gauge_df.to_csv(analysis_dir / "r2_gauge_alignment_summary.csv", index=False)

    # 2. Validation distortion variance v_hat_d & 2D gamma MDS (prefer `all114/ru_equal`, fallback to R1a union)
    meta_idx = manifest_df.set_index("dataset")
    qc_rank_cols = [
        "quality_rank",
        "quality_rank_score",
        "rank_periodicity",
        "rank_cds_enrichment",
        "rank_depth",
        "rank_transcript_support",
        "rank_rpf_length_center",
        "rank_rpf_length_spread",
        "rank_star_unique_mapping",
        "rank_star_total_mapping",
        "rank_rtrna_contamination",
        "rank_replicate_agreement",
    ]

    all114_ru_dir = output_root / "runs/r2_r4_all114/all114/ru_equal"
    all114_geom = all114_ru_dir / "gamma_geometry_summary.npz"
    vhat_records: list[dict[str, Any]] = []
    if _is_valid_completed_arm(all114_ru_dir, design) and all114_geom.is_file():
        gz = np.load(all114_geom, allow_pickle=False)
        dnames = [str(x) for x in gz["datasets"].tolist()]
        v_hat = gz["v_hat"]
        pi_p = gz["pi_prime"]
        coords, mds_diag = _classical_mds_2d(gz["test_rms_distance"])
        for i, d in enumerate(dnames):
            mr = meta_idx.loc[d]
            rec = {
                "source_model": "all114_ru_equal",
                "dataset": d,
                "v_hat_val": float(v_hat[i]),
                "pi_prime_val": float(pi_p[i]),
                "mds_coord_1": float(coords[i, 0]),
                "mds_coord_2": float(coords[i, 1]),
                "gse": str(mr["gse"]),
                "strict_source_cluster": str(mr["strict_source_cluster"]),
                "riboseq_library_kit": str(mr["riboseq_library_kit"]),
                "chemistry_class": str(mr["chemistry_class"]),
                "nuclease": str(mr["nuclease"]),
                "sequencing_platform": str(mr["sequencing_platform"]),
            }
            for col in qc_rank_cols:
                rec[col] = float(mr[col])
            vhat_records.append(rec)
        (analysis_dir / "r2_mds_diagnostics.json").write_text(json.dumps(mds_diag, indent=2) + "\n")
    else:
        cand_dirs = sorted((output_root / "runs/r1a_four_panel").glob("panel_*/ru_equal"))
        if not cand_dirs:
            cand_dirs = sorted((output_root / "runs/r1b_protocol_clash").glob("*/ru_equal"))
        for pdir in cand_dirs:
            gp = pdir / "gamma_geometry_summary.npz"
            if not _is_valid_completed_arm(pdir, design) or not gp.is_file():
                continue
            gz = np.load(gp, allow_pickle=False)
            dnames = [str(x) for x in gz["datasets"].tolist()]
            v_hat = gz["v_hat"]
            pi_p = gz["pi_prime"]
            coords, _ = _classical_mds_2d(gz["test_rms_distance"])
            for i, d in enumerate(dnames):
                mr = meta_idx.loc[d]
                rec = {
                    "source_model": f"{pdir.parent.name}_ru_equal",
                    "dataset": d,
                    "v_hat_val": float(v_hat[i]),
                    "pi_prime_val": float(pi_p[i]),
                    "mds_coord_1": float(coords[i, 0]),
                    "mds_coord_2": float(coords[i, 1]),
                    "gse": str(mr["gse"]),
                    "strict_source_cluster": str(mr["strict_source_cluster"]),
                    "riboseq_library_kit": str(mr["riboseq_library_kit"]),
                    "chemistry_class": str(mr["chemistry_class"]),
                    "nuclease": str(mr["nuclease"]),
                    "sequencing_platform": str(mr["sequencing_platform"]),
                }
                for col in qc_rank_cols:
                    rec[col] = float(mr[col])
                vhat_records.append(rec)

    vhat_df = pd.DataFrame(vhat_records)
    corr_rows: list[dict[str, Any]] = []
    if not vhat_df.empty:
        vhat_df.to_csv(analysis_dir / "r2_dataset_vhat_and_geometry.csv", index=False)
        for col in qc_rank_cols:
            res = spearmanr(vhat_df["v_hat_val"], vhat_df[col])
            corr_rows.append({
                "qc_metric": col,
                "n_datasets": len(vhat_df),
                "spearman_rho_with_vhat": float(res.statistic),
                "p_value": float(res.pvalue),
            })
        pd.DataFrame(corr_rows).to_csv(analysis_dir / "r2_qc_variance_audit.csv", index=False)

        # Plot R2 figure: Panel A (2D MDS colored by chemistry/kit) & Panel B (v_hat vs global QC rank)
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), constrained_layout=True)
        kit_palette = {
            "TruSeq Ribo Profile": "#0072B2",
            "NEXTflex small RNA": "#D55E00",
            "SMARTer smRNA-Seq": "#009E73",
            "D-Plex Small RNA": "#E69F00",
            "NEBNext Small RNA": "#56B4E9",
            "TruSeq Small RNA": "#CC79A7",
            "QIAseq miRNA": "#882255",
            "GenSeq Ribo Profile": "#332288",
            "NEBNext Ultra Directional": "#44AA99",
            "Not reported / unclear": "#ADB5BD",
        }
        for kit_name, color in kit_palette.items():
            sub = vhat_df[vhat_df["riboseq_library_kit"] == kit_name]
            if not sub.empty:
                axes[0].scatter(
                    sub["mds_coord_1"],
                    sub["mds_coord_2"],
                    s=46,
                    color=color,
                    edgecolors="white",
                    linewidths=0.5,
                    label=f"{kit_name} (n={len(sub)})",
                    alpha=0.9,
                )
        axes[0].set_title(r"A. Blind $\log\gamma_{t,d}$ Geometry Colored by Audited Kit")
        axes[0].set_xlabel("Principal Coordinate 1")
        axes[0].set_ylabel("Principal Coordinate 2")
        axes[0].grid(alpha=0.25)
        axes[0].legend(fontsize=7.5, loc="best", frameon=True)

        axes[1].scatter(
            vhat_df["quality_rank"],
            vhat_df["v_hat_val"],
            c="#1D4ED8",
            s=42,
            alpha=0.8,
            edgecolors="white",
            linewidths=0.5,
        )
        rho_global = spearmanr(vhat_df["quality_rank"], vhat_df["v_hat_val"]).statistic
        axes[1].set_title(f"B. Validation Distortion $\\hat{{v}}_d$ vs. riboWaltz/STAR Rank ($\\rho={rho_global:.2f}$)")
        axes[1].set_xlabel("External 10-Component QC Rank (1 = cleanest)")
        axes[1].set_ylabel(r"Validation Sequence Distortion Variance $\hat{v}_d$")
        axes[1].grid(alpha=0.25)
        for ext in ("pdf", "png"):
            fig.savefig(fig_dir / f"r2_gamma_metadata_and_qc_audit.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    return pd.DataFrame(corr_rows), gauge_df


def _analyze_r3_binomial_thinning(
    design: dict[str, Any],
    output_root: Path,
    manifest_df: pd.DataFrame,
    test_ids: list[str],
    analysis_dir: Path,
    fig_dir: Path,
) -> pd.DataFrame:
    """Experiment R3: Sparse-to-deep real-count binomial thinning recovery on held-out test genes.

    Evaluates Cross-Protocol Sparse-to-Clean Reference Recovery:
      Source panel: `r1b_protocol_clash / clash_polyA_mnase_skewed` (heterogeneous SMARTer, D-Plex,
      poly(A), MNase, RNase A+T studies), binomial-thinned on `test_ids` at p in {0.02, 0.05, 0.10, 0.25, 1.0}.
      Target reference: Untouched full-depth multi-study clean consensus across independent `NEXTflex 4N`
      and `TruSeq Ribo Profile` multi-replicate studies in `clash_ligase_truseq_clean` (0% lab/GSE/reanalysis overlap!).
    """
    src_base = output_root / "runs/r1b_protocol_clash/clash_polyA_mnase_skewed"
    ru_npz_p = src_base / "ru_equal/test_predictions.npz"
    un_npz_p = src_base / "unity/test_predictions.npz"
    comp_dir = src_base / "tier1_competitors"
    if not (comp_dir / "done.json").is_file():
        return pd.DataFrame()

    comp_z = _safe_load_npz(comp_dir / "test_predictions.npz")
    if comp_z is None:
        return pd.DataFrame()
    ch_fit = HEKChorosFit.load_npz(comp_dir / "choros_glm_params.npz")
    cb_fit = HEKCodonComBatFit.load_npz(comp_dir / "codon_combat_glm_params.npz")

    ru_z = _safe_load_npz(ru_npz_p) if _is_valid_completed_arm(src_base / "ru_equal", design) else None
    if ru_z is not None and "log_gamma_f16" not in ru_z:
        ru_z = None
    un_z = _safe_load_npz(un_npz_p) if _is_valid_completed_arm(src_base / "unity", design) else None

    ref_z = ru_z if ru_z is not None else comp_z
    src_datasets = [str(x) for x in ref_z["datasets"].tolist()]
    tids_ord = [str(x) for x in ref_z["transcript_ids"].tolist()]
    offsets = ref_z["offsets"]
    pi_prime = ru_z["pi_prime"] if ru_z is not None else None
    qc_w = comp_z["train_qc_weights"]

    # Load raw integer-like RPF counts for `src_datasets` AND clean reference datasets on `tids_ord`
    ds_map = manifest_df.set_index("dataset")["parquet_rel_path"].to_dict()
    clean_refs = [
        d for d in design["r3_thinning"]["clean_reference_datasets"]
        if d in ds_map and d not in set(src_datasets)
    ]
    # Double-check gillen_2021 / wilczynska_2019 reanalysis safety
    cluster_map = manifest_df.set_index("dataset")["strict_source_cluster"].to_dict()
    src_clusters = {cluster_map[d] for d in src_datasets}
    for cr in clean_refs:
        if cluster_map[cr] in src_clusters:
            raise AssertionError(f"R3 leakage check failed: {cr} shares cluster with source panel!")

    tables = load_sequence_tables(ROOT / str(design["paths"]["encodings_dir"]))
    seq_tbl = pq.read_table(
        ROOT / str(design["paths"]["sequences_parquet"]),
        columns=["transcript_id", "codons"],
    )
    feats_by_tid: dict[str, dict[str, np.ndarray]] = {}
    len_by_tid: dict[str, int] = {}
    tids_set = set(tids_ord)
    for tid_raw, cod_raw in zip(seq_tbl.column("transcript_id").to_pylist(), seq_tbl.column("codons").to_pylist(), strict=True):
        tid = str(tid_raw)
        if tid in tids_set:
            codons = [str(c).upper().replace("U", "T") for c in cod_raw]
            len_by_tid[tid] = len(codons)
            feats_by_tid[tid] = extract_canonical_footprint_features(codons, tables)

    D_src = len(src_datasets)
    src_counts_by_tid = {tid: np.zeros((D_src, len_by_tid[tid]), dtype=np.float64) for tid in tids_ord}
    for d_i, dname in enumerate(src_datasets):
        df = pd.read_parquet(ROOT / ds_map[dname], columns=["id", "weight", "ribo_cds_replicas"])
        df["id"] = df["id"].astype(str)
        df = df[df["id"].isin(tids_set) & (pd.to_numeric(df["weight"], errors="coerce") > 0.0)]
        for tid, rep_cell in zip(df["id"], df["ribo_cds_replicas"], strict=False):
            reps = [np.asarray(r, dtype=np.float64) for r in rep_cell]
            if reps and reps[0].size == len_by_tid[tid]:
                # Sum integer counts across replicas so binomial thinning operates on exact integer counts!
                src_counts_by_tid[tid][d_i] = np.maximum(np.rint(np.sum(reps, axis=0)), 0.0)

    # Clean multi-study reference target shape on held-out test transcripts (interior elongation CDS [5:-5])
    tr = INTERIOR_TRIM_CODONS
    ref_shapes_by_tid: dict[str, list[np.ndarray]] = {tid: [] for tid in tids_ord}
    for cr in clean_refs:
        df = pd.read_parquet(ROOT / ds_map[cr], columns=["id", "weight", "ribo"])
        df["id"] = df["id"].astype(str)
        df = df[df["id"].isin(tids_set) & (pd.to_numeric(df["weight"], errors="coerce") > 0.0)]
        for tid, ribo_cell in zip(df["id"], df["ribo"], strict=False):
            c = np.asarray(ribo_cell, dtype=np.float64)
            if c.size == len_by_tid[tid] and c.size > 2 * tr + 5 and float(c[tr : c.size - tr].sum()) >= 20.0:
                ref_shapes_by_tid[tid].append(mean_one(c[tr : c.size - tr]))

    eval_tids = [tid for tid in tids_ord if len(ref_shapes_by_tid[tid]) >= 2]
    if not eval_tids:
        eval_tids = [tid for tid in tids_ord if len(ref_shapes_by_tid[tid]) >= 1]
    target_by_tid = {tid: mean_one(np.mean(ref_shapes_by_tid[tid], axis=0)) for tid in eval_tids}
    idx_by_tid = {tid: i for i, tid in enumerate(tids_ord)}

    post_cfg = design["postprocessing"]
    alpha = float(post_cfg["alpha"])
    lam = float(post_cfg["lam"])
    n_steps = int(post_cfg["n_steps"])
    tau = float(post_cfg["tau"])
    fractions = [float(f) for f in design["r3_thinning"]["fractions"]]
    rng = np.random.default_rng(int(design["r3_thinning"]["thinning_seed"]))

    base_r3_methods = [
        "average",
        "weighted_average",
        "average_shape",
        "codon_combat_seq",
        "codon_combat_avg",
        "codon_combat_eb",
        "choros_epa_seq",
        "choros_avg",
        "choros_eb",
    ]
    if un_z is not None:
        base_r3_methods.extend(["unity__L", "unity_post"])
    if ru_z is not None:
        base_r3_methods.extend(["ru_equal__L_prime", "ru_post"])
    r3_methods = tuple(base_r3_methods)
    rows: list[dict[str, Any]] = []
    for p_frac in fractions:
        by_m_pccs: dict[str, list[float]] = {m: [] for m in r3_methods}
        by_m_rmses: dict[str, list[float]] = {m: [] for m in r3_methods}
        for tid in eval_tids:
            i = idx_by_tid[tid]
            L_full = len_by_tid[tid]
            sl = slice(int(offsets[i]), int(offsets[i + 1]))
            y_full = src_counts_by_tid[tid].astype(np.int64)
            y_thin_full = (
                y_full.astype(np.float64)
                if p_frac >= 0.999999
                else rng.binomial(y_full, p_frac).astype(np.float64)
            )
            y_thin_int = y_thin_full[:, tr : L_full - tr]
            tgt = target_by_tid[tid]

            avgs = compute_hek293_count_averages(y_thin_int, qc_w)
            ch_p = predict_hek293_choros_for_gene(feats_by_tid[tid], ch_fit, qc_w, y_dl=y_thin_full)
            cb_p = predict_hek293_codon_combat_for_gene(feats_by_tid[tid], cb_fit, qc_w, y_dl=y_thin_full)

            preds_here: dict[str, np.ndarray] = {
                "average": avgs["average"],
                "weighted_average": avgs["weighted_average"],
                "average_shape": avgs["average_shape"],
                "codon_combat_seq": _interior_slice(cb_p["codon_combat_seq"]),
                "codon_combat_avg": _interior_slice(cb_p["codon_combat_avg"]),
                "codon_combat_eb": _interior_slice(cb_p["codon_combat_eb"]),
                "choros_epa_seq": _interior_slice(ch_p["choros_epa_seq"]),
                "choros_avg": _interior_slice(ch_p["choros_avg"]),
                "choros_eb": _interior_slice(ch_p["choros_eb"]),
            }
            if un_z is not None:
                L_un = _interior_slice(un_z["pred__unity__L"][sl])
                preds_here["unity__L"] = L_un
                g_ones = np.ones_like(y_thin_int)
                preds_here["unity_post"] = solve_scope_b_nb2_map(
                    L_un, g_ones, y_thin_int, alpha=alpha, lam=lam, n_steps=n_steps
                )
            if ru_z is not None and pi_prime is not None:
                L_ru = _interior_slice(ru_z["pred__ru_equal__L"][sl])
                g_ru = np.exp(ru_z["log_gamma_f16"][:, sl][:, tr : L_full - tr].astype(np.float64))
                L_p, g_p, _ = reanchor_power_gauge(L_ru, g_ru, pi_prime, tau=tau)
                preds_here["ru_equal__L_prime"] = L_p
                preds_here["ru_post"] = solve_scope_b_nb2_map(
                    L_p, g_p, y_thin_int, alpha=alpha, lam=lam, n_steps=n_steps
                )
            for m, pred_vec in preds_here.items():
                by_m_pccs[m].append(_profile_pcc(pred_vec, tgt))
                by_m_rmses[m].append(_profile_rmse(pred_vec, tgt))

        for m in r3_methods:
            mp, cip, n_g = _mean_ci95(by_m_pccs[m])
            mr, cir, _ = _mean_ci95(by_m_rmses[m])
            rows.append({
                "thinning_p": p_frac,
                "method": m,
                "label": METHOD_LABELS.get(m, m),
                "n_test_genes": n_g,
                "mean_pcc": mp,
                "ci95_pcc": cip,
                "mean_rmse": mr,
                "ci95_rmse": cir,
            })

    r3_df = pd.DataFrame(rows)
    if not r3_df.empty:
        r3_df.to_csv(analysis_dir / "r3_thinning_recovery_summary.csv", index=False)
        fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
        plot_Order = [
            ("ru_post", "#0072B2", "-o"),
            ("ru_equal__L_prime", "#56B4E9", "--s"),
            ("unity_post", "#009E73", "-^"),
            ("choros_eb", "#D55E00", "-d"),
            ("codon_combat_eb", "#CC79A7", "-v"),
            ("average", "#6C757D", ":x"),
        ]
        for m_key, col, style in plot_Order:
            sub = r3_df[r3_df["method"] == m_key].sort_values("thinning_p")
            if sub.empty:
                continue
            ax.errorbar(
                sub["thinning_p"],
                sub["mean_pcc"],
                yerr=sub["ci95_pcc"],
                fmt=style,
                color=col,
                linewidth=1.8,
                markersize=5.5,
                capsize=3,
                label=METHOD_LABELS.get(m_key, m_key).replace("\\bm{\\gamma}\\equiv 1", "gamma=1").replace("\\mathbf{L}'_t", "L'_t"),
            )
        ax.set_xscale("log")
        ax.set_xlabel("Binomial Count Retention Fraction $p$ (log scale)")
        ax.set_ylabel("Test PCC vs. Clean Independent Reference (Mean $\\pm$ 95% CI)")
        ax.set_title("R3: Cross-Protocol Sparse-to-Deep Recovery on Held-Out Test Genes")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="best")
        for ext in ("pdf", "png"):
            fig.savefig(fig_dir / f"r3_thinning_recovery_curves.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)
    return r3_df


def _analyze_r4_biological_stalling(
    design: dict[str, Any],
    output_root: Path,
    test_ids: list[str],
    analysis_dir: Path,
    fig_dir: Path,
) -> pd.DataFrame:
    """Experiment R4: Evolutionarily conserved human stalling sites & canonical PP/poly-basic motifs."""
    # Prefer full 114-dataset compendium (`r2_r4_all114 / all114`), fallback to `r1a_four_panel / panel_01`
    preds = _load_panel_predictions(output_root, "r2_r4_all114", "all114", design)
    source_tag = "all114"
    if not preds:
        preds = _load_panel_predictions(output_root, "r1a_four_panel", "panel_01", design)
        source_tag = "r1a_panel_01"
    if not preds:
        preds = _load_panel_predictions(output_root, "r1b_protocol_clash", "clash_ligase_truseq_clean", design)
        source_tag = "r1b_clash_clean"
    if not preds:
        return pd.DataFrame()

    tables = load_sequence_tables(ROOT / str(design["paths"]["encodings_dir"]))
    codon2aa = yaml.safe_load((ROOT / str(design["paths"]["encodings_dir"]) / "codon2aa.yaml").read_text())
    codon2aa = {str(k).upper().replace("U", "T"): str(v) for k, v in codon2aa.items()}

    seq_tbl = pq.read_table(
        ROOT / str(design["paths"]["sequences_parquet"]),
        columns=["transcript_id", "codons", "conserved_stalling_sites"],
    )
    tids_set = set(test_ids)
    seq_info: dict[str, dict[str, Any]] = {}
    for tid_raw, cod_raw, css_raw in zip(
        seq_tbl.column("transcript_id").to_pylist(),
        seq_tbl.column("codons").to_pylist(),
        seq_tbl.column("conserved_stalling_sites").to_pylist(),
        strict=True,
    ):
        tid = str(tid_raw)
        if tid not in tids_set:
            continue
        codons = [str(c).upper().replace("U", "T") for c in cod_raw]
        L = len(codons)
        cids = np.fromiter((tables.codon_to_id[c] for c in codons), dtype=np.int64, count=L)
        aas = [codon2aa[c] for c in codons]
        css_idx = sorted({
            int(p) for p in (css_raw or [])
            if p is not None and 5 <= int(p) < L - 5
        })
        pp_idx = [
            i for i in range(6, L - 5)
            if aas[i] == "P" and aas[i - 1] == "P"
        ]
        polybasic_idx = [
            i for i in range(10, L - 5)
            if sum(1 for a in aas[i - 8 : i - 1] if a in {"K", "R"}) >= 4
        ]
        seq_info[tid] = {
            "L": L,
            "codon_ids": cids,
            "css_idx": css_idx,
            "pp_idx": pp_idx,
            "polybasic_idx": polybasic_idx,
        }

    eval_methods = [
        m for m in (
            "average",
            "weighted_average",
            "average_shape",
            "choros_epa_seq",
            "choros_avg",
            "choros_eb",
            "codon_combat_seq",
            "codon_combat_avg",
            "codon_combat_eb",
            "unity__L",
            "ru_equal__L",
            "ru_equal__L_prime",
            "ru_qc__L",
        )
        if m in preds
    ]

    rows: list[dict[str, Any]] = []
    metagene_curves: dict[str, np.ndarray] = {}
    window = 15

    for m in eval_methods:
        mpreds = preds[m]
        css_raw_vals: list[float] = []
        css_demeaned_vals: list[float] = []
        css_top10_hits: list[float] = []
        same_codon_aurocs: list[float] = []
        pp_vals: list[float] = []
        pb_vals: list[float] = []
        meta_wins: list[np.ndarray] = []

        for tid, info in seq_info.items():
            vec = mpreds.get(tid)
            if vec is None:
                continue
            L = info["L"]
            if L <= 2 * INTERIOR_TRIM_CODONS + 5:
                continue
            v = np.asarray(vec, dtype=np.float64).copy()
            int_mean = float(np.mean(v[INTERIOR_TRIM_CODONS : L - INTERIOR_TRIM_CODONS]))
            v = v / max(int_mean, 1e-12)
            cids = info["codon_ids"]

            k10 = max(1, int(math.ceil(0.10 * (L - 2 * INTERIOR_TRIM_CODONS))))
            int_order = np.argsort(-v[INTERIOR_TRIM_CODONS : L - INTERIOR_TRIM_CODONS], kind="stable")[:k10]
            top10_set = set((int_order + INTERIOR_TRIM_CODONS).tolist())
            css_set = set(info["css_idx"])

            for p in info["css_idx"]:
                c_here = int(cids[p])
                css_raw_vals.append(float(v[p]))
                css_top10_hits.append(1.0 if p in top10_set else 0.0)
                if p - window >= 0 and p + window + 1 <= L:
                    meta_wins.append(v[p - window : p + window + 1])
                # Strictly within-transcript same-codon comparison (eliminates gene-level normalization artifacts;
                # any non-contextual 64-codon table gets exact Delta = 0.000 and AUROC = 0.500!)
                same_c_neg = [
                    float(v[j])
                    for j in range(5, L - 5)
                    if j not in css_set and int(cids[j]) == c_here
                ]
                if same_c_neg:
                    neg_arr = np.asarray(same_c_neg, dtype=np.float64)
                    css_demeaned_vals.append(float(v[p] - neg_arr.mean()))
                    same_codon_aurocs.append(_binary_auroc(np.asarray([float(v[p])]), neg_arr))

            for p in info["pp_idx"]:
                pp_vals.append(float(v[p]))
            for p in info["polybasic_idx"]:
                pb_vals.append(float(v[p]))

        m_raw, ci_raw, n_css = _mean_ci95(css_raw_vals)
        m_dem, ci_dem, _ = _mean_ci95(css_demeaned_vals)
        m_rec, ci_rec, _ = _mean_ci95(css_top10_hits)
        m_auc, ci_auc, n_cod = _mean_ci95(same_codon_aurocs)
        m_pp, ci_pp, _ = _mean_ci95(pp_vals)
        m_pb, ci_pb, _ = _mean_ci95(pb_vals)

        if meta_wins:
            metagene_curves[m] = np.mean(np.stack(meta_wins, axis=0), axis=0)

        rows.append({
            "source_cohort": source_tag,
            "method": m,
            "label": METHOD_LABELS.get(m, m),
            "n_css_sites": n_css,
            "n_matched_codons": n_cod,
            "css_mean_occupancy": m_raw,
            "ci95_css_occupancy": ci_raw,
            "css_same_codon_excess": m_dem,
            "ci95_css_excess": ci_dem,
            "css_same_codon_auroc": m_auc,
            "ci95_css_auroc": ci_auc,
            "css_top10_recall": m_rec,
            "ci95_css_top10_recall": ci_rec,
            "pp_motif_occupancy": m_pp,
            "ci95_pp_occupancy": ci_pp,
            "polybasic_occupancy": m_pb,
            "ci95_polybasic_occupancy": ci_pb,
        })

    r4_df = pd.DataFrame(rows)
    if not r4_df.empty:
        r4_df.to_csv(analysis_dir / "r4_conserved_stalling_summary.csv", index=False)
        if metagene_curves:
            fig, ax = plt.subplots(figsize=(7.2, 4.5), constrained_layout=True)
            xs = np.arange(-window, window + 1)
            for m_key, col, ls in (
                ("ru_equal__L_prime", "#0072B2", "-"),
                ("unity__L", "#009E73", "--"),
                ("codon_combat_seq", "#CC79A7", "-."),
                ("choros_epa_seq", "#D55E00", ":"),
                ("average", "#6C757D", "--"),
            ):
                if m_key in metagene_curves:
                    ax.plot(xs, metagene_curves[m_key], color=col, linestyle=ls, linewidth=2.0, label=m_key)
            ax.axvline(0, color="#111827", linestyle=":", alpha=0.6)
            ax.axhline(1.0, color="#9CA3AF", linestyle="--", alpha=0.5)
            ax.set_xlabel("Codon Offset Relative to Conserved Human Stalling Site")
            ax.set_ylabel("Mean Normalized Ribosome Occupancy")
            ax.set_title(f"R4: Metagene Occupancy at Conserved Stalling Sites ({source_tag})")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8, loc="best")
            for ext in ("pdf", "png"):
                fig.savefig(fig_dir / f"r4_conserved_stalling_metagene.{ext}", dpi=300, bbox_inches="tight")
            plt.close(fig)
    return r4_df


def _write_latex_tables(
    r1a_df: pd.DataFrame,
    r1b_df: pd.DataFrame,
    r3_df: pd.DataFrame,
    r4_df: pd.DataFrame,
    tables_dir: Path,
) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)

    # 1. R1a + R1b Cross-Panel & Protocol-Clash LaTeX Table
    for tag, df in (("r1a_four_panel", r1a_df), ("r1b_protocol_clash", r1b_df)):
        if df.empty:
            continue
        recs = df.to_dict(orient="records")
        c_pcc = _format_ci_table_column(recs, "mean_pcc", "ci95_pcc", higher_is_better=True)
        c_rmse = _format_ci_table_column(recs, "mean_rmse", "ci95_rmse", higher_is_better=False)
        c_jac = _format_ci_table_column(recs, "mean_top10_jaccard", "ci95_top10_jaccard", higher_is_better=True)
        lines = [
            "\\begin{tabular}{lccc}",
            "\\toprule",
            "Method & Cross-Panel PCC ($\\uparrow$) & Profile RMSE ($\\downarrow$) & Top-10\\% Peak Jaccard ($\\uparrow$) \\\\",
            "\\midrule",
        ]
        for r, s1, s2, s3 in zip(recs, c_pcc, c_rmse, c_jac, strict=True):
            lines.append(f"{r['label']} & {s1} & {s2} & {s3} \\\\")
        lines.extend(["\\bottomrule", "\\end{tabular}", ""])
        (tables_dir / f"{tag}.tex").write_text("\n".join(lines), encoding="utf-8")

    # 2. R3 Binomial Thinning LaTeX Table
    if not r3_df.empty:
        fracs = sorted(r3_df["thinning_p"].unique())
        methods = list(dict.fromkeys(r3_df["method"].tolist()))
        col_formatted: dict[float, list[str]] = {}
        for f in fracs:
            sub_map = r3_df[np.isclose(r3_df["thinning_p"], f)].set_index("method").to_dict(orient="index")
            f_recs = [sub_map.get(m, {"mean_pcc": np.nan, "ci95_pcc": np.nan}) for m in methods]
            col_formatted[f] = _format_ci_table_column(f_recs, "mean_pcc", "ci95_pcc", higher_is_better=True)
        header_f = " & ".join(f"$p = {f:.2f}$" for f in fracs)
        lines = [
            f"\\begin{{tabular}}{{l{'c' * len(fracs)}}}",
            "\\toprule",
            f"Method & {header_f} \\\\",
            "\\midrule",
        ]
        for m_idx, m in enumerate(methods):
            lbl = METHOD_LABELS.get(m, m)
            cells = " & ".join(col_formatted[f][m_idx] for f in fracs)
            lines.append(f"{lbl} & {cells} \\\\")
        lines.extend(["\\bottomrule", "\\end{tabular}", ""])
        (tables_dir / "r3_sparse_to_deep_thinning.tex").write_text("\n".join(lines), encoding="utf-8")

    # 3. R4 Conserved Stalling & Motifs LaTeX Table
    if not r4_df.empty:
        recs = r4_df.to_dict(orient="records")
        c_exc = _format_ci_table_column(recs, "css_same_codon_excess", "ci95_css_excess", higher_is_better=True)
        c_auc = _format_ci_table_column(recs, "css_same_codon_auroc", "ci95_css_auroc", higher_is_better=True)
        c_rec = _format_ci_table_column(recs, "css_top10_recall", "ci95_css_top10_recall", higher_is_better=True)
        c_pp = _format_ci_table_column(recs, "pp_motif_occupancy", "ci95_pp_occupancy", higher_is_better=True)
        lines = [
            "\\begin{tabular}{lcccc}",
            "\\toprule",
            "Method & Conserved Stall $\\Delta$ ($\\uparrow$) & Same-Codon AUROC ($\\uparrow$) & Stall Top-10\\% Recall ($\\uparrow$) & Pro-Pro Occupancy ($\\uparrow$) \\\\",
            "\\midrule",
        ]
        for r, s1, s2, s3, s4 in zip(recs, c_exc, c_auc, c_rec, c_pp, strict=True):
            lines.append(f"{r['label']} & {s1} & {s2} & {s3} & {s4} \\\\")
        lines.extend(["\\bottomrule", "\\end{tabular}", ""])
        (tables_dir / "r4_conserved_stalling_motifs.tex").write_text("\n".join(lines), encoding="utf-8")


def analyze_hek293_campaign(design: dict[str, Any], output_root: Path) -> dict[str, Any]:
    manifest = json.loads((output_root / "experiment_manifest.json").read_text(encoding="utf-8"))
    split_payload = json.loads((output_root / "prepared" / "split.json").read_text(encoding="utf-8"))
    manifest_df = pd.read_csv(output_root / "prepared" / "hek293_114_audited_manifest.tsv", sep="\t")
    test_ids = [str(x) for x in split_payload["common_test_ids"]]

    analysis_dir = output_root / "analysis"
    tables_dir = analysis_dir / "tables"
    fig_dir = analysis_dir / "figures"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    suites = manifest["suites"]
    r1a_df = _analyze_cross_panel_suite(
        design, manifest_df, output_root, "r1a_four_panel", list(suites["r1a_four_panel"].keys()), test_ids
    )
    if not r1a_df.empty:
        r1a_df.to_csv(analysis_dir / "r1a_cross_panel_summary.csv", index=False)

    r1b_df = _analyze_cross_panel_suite(
        design, manifest_df, output_root, "r1b_protocol_clash", list(suites["r1b_protocol_clash"].keys()), test_ids
    )
    if not r1b_df.empty:
        r1b_df.to_csv(analysis_dir / "r1b_protocol_clash_summary.csv", index=False)

    r2_corr_df, r2_gauge_df = _analyze_r2_blind_audit(
        design, output_root, manifest_df, test_ids, analysis_dir, fig_dir
    )
    r3_df = _analyze_r3_binomial_thinning(
        design, output_root, manifest_df, test_ids, analysis_dir, fig_dir
    )
    r4_df = _analyze_r4_biological_stalling(
        design, output_root, test_ids, analysis_dir, fig_dir
    )
    _write_latex_tables(r1a_df, r1b_df, r3_df, r4_df, tables_dir)

    report = {
        "r1a_rows": len(r1a_df),
        "r1b_rows": len(r1b_df),
        "r2_qc_correlations": len(r2_corr_df),
        "r2_gauge_panels": len(r2_gauge_df),
        "r3_rows": len(r3_df),
        "r4_rows": len(r4_df),
        "analysis_dir": str(analysis_dir),
    }
    (analysis_dir / "analysis_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[HEK293 Analyze] Wrote R1a/R1b/R2/R3/R4 CSVs, LaTeX tables & figures to {analysis_dir}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, default=ROOT / "config/experiment_designs/hek293_icml_real.yaml")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results_hek293_icml")
    args = parser.parse_args()
    design = yaml.safe_load(args.design.read_text(encoding="utf-8"))
    analyze_hek293_campaign(design, args.output_root.resolve())


if __name__ == "__main__":
    main()
