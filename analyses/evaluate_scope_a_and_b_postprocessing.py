#!/usr/bin/env python3
"""Evaluate zero-retraining post-processing under both Project Scopes (Scope A & Scope B)
across all 45 experimental cells (Balanced, Imbalanced-Replica, and Mixed-Depth).

Implements and benchmarks the Canonical Two-Readout Standard (`Utils.ribounmix_postprocessing`)
alongside legacy Scope A / Scope B readouts and raw count-pooling baselines:

Canonical Standard (Zero Retraining, Zero Ground Truth, Zero Test-Count Leakage in Scope A):
  - A7_canonical_L_tilde (Scope A): Exposure-normalized protocol-yield gauge re-anchoring
    tilde{L}_t = N(L_{bio,t} * (sum_d omega_hat_d * gamma_hat_{t,d}^2)^{1/2}), where
    omega_hat_d proportional to M_bar_d^{train} / E_d from training-only QC (`quality_scores.tsv`).
  - B10_canonical_nb2_map (Scope B): Empirical-Bayes NB2-MAP unmixing K_hat_t^{MAP} around
    (tilde{L}_t, tilde{gamma}_{t,d}) with observed library scale S_{t,d} = mean_i(Y_bar_{t,d,i}),
    uniform library likelihood multiplicity w_d = 1/D, alpha = 0.10, and prior precision lam = 2.0.

Legacy / Diagnostic Readouts & Baselines:
  - A1_native_L_bio: Native biological head L_{bio,t} in training gauge pi_d
  - A2_tau1_recentered: L_{bio,t} converted to linear pi_d gauge
  - A3_shape_equal, A4_shape_score, A5_raw_equal, A6_raw_score
  - B0_pool_equal, B0_pool_score: Raw multi-library count pooling
  - B1_unmix_raw_equal: Linear debiasing in training gauge (Y_bar / gamma_hat)
  - B1_canonical_unmix_raw_equal: Linear debiasing in yield gauge (Y_bar / gamma_tilde)
  - B8_nb2_map_lam2: Legacy NB2-MAP around A6_raw_score in training gauge pi_d
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.signal import find_peaks
import yaml

from Utils.ribounmix_postprocessing import (
    compute_exposure_normalized_yield_weights,
    mean_one,
    reanchor_power_gauge,
    solve_scope_b_nb2_map,
)
from Utils.ribounmix_source_counts import iter_selected_source_triplets

OUT_DIR = ROOT / "Docs/assets/ribounmix_scope_ab_postprocessing"

CAMPAIGNS = {
    "fixed": ROOT / "results/ribounmix_realistic_tasep_reformulations_123_nb_only_b32_seed42",
    "learned": ROOT / "results/ribounmix_realistic_tasep_reformulations_123_nb_only_learned_alpha_b32_seed42",
    "dnso": ROOT / "results/ribounmix_realistic_tasep_reformulations_123_nb_only_learned_alpha_beta_sweep_dnso_b32_seed42",
    "imb": ROOT / "results/ribounmix_realistic_tasep_replica_imbalance_quality_b32_seed42",
    "mix": ROOT / "results/ribounmix_realistic_tasep_mixed_depth_quality_b32_seed42",
}

# Primary Scope A/B table arms compute the full diagnostic suite; secondary arms compute
# native L_bio + the Canonical Two-Readout Standard + pooling baselines across all 45 cells.
FULL_SUITE_ARMS: dict[str, set[str]] = {
    "dnso": {"predicted_gamma_score_beta0p4"},
    "fixed": {"predicted_gamma_score"},
    "imb": {"predicted_gamma_score_beta0p4"},
    "mix": {"predicted_gamma_score_beta0p4", "predicted_gamma_equal", "normalized_gamma_equal"},
}

EVAL_ARMS: dict[str, list[str]] = {
    "dnso": [
        "predicted_gamma_score_beta0p1",
        "predicted_gamma_score_beta0p4",
        "predicted_gamma_score_beta0p8",
    ],
    "learned": [
        "predicted_gamma_score",
        "predicted_gamma_score_tau3",
        "predicted_gamma_equal",
        "normalized_gamma_equal",
    ],
    "fixed": [
        "predicted_gamma_score",
    ],
    "imb": [
        "predicted_gamma_score_beta0p4",
        "predicted_gamma_score_offset_beta0p4",
        "predicted_gamma_score",
        "normalized_gamma_score",
        "normalized_gamma_score_beta0p4",
        "normalized_gamma_equal_beta0p4",
    ],
    "mix": [
        "predicted_gamma_score_beta0p4",
        "predicted_gamma_equal",
        "normalized_gamma_equal",
        "normalized_gamma_score",
        "normalized_gamma_score_beta0p4",
    ],
}


def _prepare_target_cache(target: np.ndarray) -> dict[str, object]:
    y = mean_one(target)
    ay = y - y.mean()
    norm_y = float(np.linalg.norm(ay))
    yp = find_peaks(y, height=np.quantile(y, 0.9))[0]
    n10 = max(1, int(np.ceil(len(y) * 0.1)))
    ty_set = set(np.argsort(-y, kind="stable")[:n10].tolist())
    return {
        "y": y,
        "ay": ay,
        "norm_y": norm_y,
        "yp": yp,
        "n10": n10,
        "ty_set": ty_set,
    }


def compute_metrics_cached(pred: np.ndarray, tcache: dict[str, object]) -> dict[str, float]:
    x = mean_one(pred)
    y = tcache["y"]
    ax = x - x.mean()
    denom = float(np.linalg.norm(ax)) * tcache["norm_y"]
    pcc = float(np.clip(ax @ tcache["ay"] / denom, -1.0, 1.0)) if denom > 0.0 else np.nan
    rmse = float(np.sqrt(np.mean((x - y) ** 2)))
    xp = find_peaks(x, height=np.quantile(x, 0.9))[0]
    yp = tcache["yp"]
    hit = sum(bool(np.any(np.abs(xp - i) <= 2)) for i in yp)
    peak_rec = hit / len(yp) if len(yp) else np.nan
    n10 = tcache["n10"]
    tx = np.argsort(-x, kind="stable")[:n10]
    top10 = len(set(tx.tolist()) & tcache["ty_set"]) / n10
    return {
        "pcc": pcc,
        "rmse": rmse,
        "peak_rec": peak_rec,
        "top10_rec": top10,
        "peaks_hit": hit,
        "peaks_true": len(yp),
        "peaks_pred": len(xp),
    }


def _list_col_offsets_values(col):
    if hasattr(col, "combine_chunks"):
        col = col.combine_chunks()
    return col.offsets.to_numpy(zero_copy_only=False), col.values.to_numpy(zero_copy_only=False)


def load_truth(base: Path) -> dict[str, dict]:
    table = pq.read_table(
        base / "evaluation_truth.parquet",
        columns=["transcript_id", "gene_id", "K", "q_bar", "profile_mask"],
    )
    tids = table.column("transcript_id").to_pylist()
    gids = table.column("gene_id").to_pylist()
    k_off, k_val = _list_col_offsets_values(table.column("K"))
    q_off, q_val = _list_col_offsets_values(table.column("q_bar"))
    m_off, m_val = _list_col_offsets_values(table.column("profile_mask"))
    k_val = np.asarray(k_val, dtype=np.float64)
    q_val = np.asarray(q_val, dtype=np.float64)
    m_val = np.asarray(m_val, dtype=bool)
    out = {}
    for i, tid in enumerate(tids):
        mask = m_val[m_off[i]:m_off[i + 1]]
        K = k_val[k_off[i]:k_off[i + 1]][mask]
        q_bar = q_val[q_off[i]:q_off[i + 1]][mask]
        out[tid] = {
            "gene_id": gids[i],
            "mask": mask,
            "K": K,
            "q_bar": q_bar,
            "K_cache": _prepare_target_cache(K),
            "q_cache": _prepare_target_cache(q_bar),
            "length": len(mask),
        }
    return out


_OBS_CACHE: dict[str, dict[str, np.ndarray]] = {}
_TRUTH_CACHE: dict[str, dict[str, dict]] = {}
_QDF_CACHE: dict[str, pd.DataFrame] = {}


def resolve_local_count_parquet(raw_path: str | Path) -> Path:
    raw_p = Path(raw_path)
    if raw_p.exists():
        return raw_p
    candidate = ROOT / "Datasets" / raw_p.parents[1].name / raw_p.parent.name / raw_p.name
    if candidate.exists():
        return candidate
    fallback = ROOT / "Datasets/Synthetic_realistic_tasep_capture_data" / raw_p.parent.name / raw_p.name
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"Could not resolve local count parquet for {raw_p}")


def load_observed_counts(base: Path, task: dict, truth: dict[str, dict]) -> dict[str, dict[str, np.ndarray]]:
    """Return observed replica-mean count profile Y_bar_{d,t}[mask] per (tid, dataset_name)."""
    cfg = yaml.safe_load((base / "runs" / task["task_id"] / "config.yaml").read_text())
    source_paths = cfg["dataset_config"]["dataset_path"]
    ids = set(truth.keys())
    lengths = {tid: info["length"] for tid, info in truth.items()}
    obs = {tid: {} for tid in ids}
    for dname in task["datasets"]:
        local_p = resolve_local_count_parquet(source_paths[dname])
        cache_key = str(local_p)
        if cache_key not in _OBS_CACHE:
            by_tid = {}
            for tid, _a, _b, mean_val in iter_selected_source_triplets(local_p, ids, lengths):
                mask = truth[tid]["mask"]
                by_tid[tid] = np.asarray(mean_val, dtype=np.float64)[mask]
            _OBS_CACHE[cache_key] = by_tid
        by_tid = _OBS_CACHE[cache_key]
        for tid in ids:
            obs[tid][dname] = by_tid[tid]
    return obs


def solve_legacy_nb2_map_shape(
    prior_shape: np.ndarray,
    gamma_stack: np.ndarray,
    y_bar_stack: np.ndarray,
    weights: np.ndarray,
    alpha: float = 0.10,
    lam: float = 2.0,
    n_steps: int = 4,
) -> np.ndarray:
    """Legacy Scope B NB2-MAP solver (retained strictly for before/after comparison)."""
    return solve_scope_b_nb2_map(
        prior_shape=prior_shape,
        gamma_stack=gamma_stack,
        y_obs=y_bar_stack,
        weights=weights,
        alpha=alpha,
        lam=lam,
        n_steps=n_steps,
    )


def evaluate_task_worker(tag: str, base_str: str, task: dict, full_suite: bool) -> pd.DataFrame:
    base = Path(base_str)
    if base_str not in _TRUTH_CACHE:
        _TRUTH_CACHE[base_str] = load_truth(base)
    if base_str not in _QDF_CACHE:
        _QDF_CACHE[base_str] = pd.read_csv(base / "quality_scores.tsv", sep="\t")
    truth = _TRUTH_CACHE[base_str]
    qdf = _QDF_CACHE[base_str]

    pred_path = base / "runs" / task["task_id"] / "predictions/test_predictions.parquet"
    encoding = yaml.safe_load((base / "dataset_encoding.yaml").read_text())
    inverse = {int(v): k for k, v in encoding.items()}
    names = list(task["datasets"])
    name_to_idx = {n: j for j, n in enumerate(names)}
    D = len(names)
    pi = np.asarray([task["reference_weights"][n] for n in names], dtype=np.float64)
    eq = np.full(D, 1.0 / D, dtype=np.float64)

    # Exposure-normalized protocol capture yield weights from training-only QC:
    omega_yield = compute_exposure_normalized_yield_weights(qdf, names, float(task["depth"]))
    obs_by_tid = load_observed_counts(base, task, truth)

    acc_by_tid = {}
    for batch in pq.ParquetFile(pred_path).iter_batches(
        batch_size=512,
        columns=["transcript_id", "dataset_id", "L_bio", "log_shape", "gamma", "amplitude", "profile_mask"],
    ):
        tids = batch.column("transcript_id").to_pylist()
        ds_ids = batch.column("dataset_id").to_numpy(zero_copy_only=False)
        amps = batch.column("amplitude").to_numpy(zero_copy_only=False)
        L_off, L_val = _list_col_offsets_values(batch.column("L_bio"))
        ls_off, ls_val = _list_col_offsets_values(batch.column("log_shape"))
        g_off, g_val = _list_col_offsets_values(batch.column("gamma"))
        m_off, m_val = _list_col_offsets_values(batch.column("profile_mask"))

        L_val = np.asarray(L_val, dtype=np.float64)
        ls_val = np.asarray(ls_val, dtype=np.float64)
        g_val = np.asarray(g_val, dtype=np.float64)
        m_val = np.asarray(m_val, dtype=bool)

        for i, tid in enumerate(tids):
            mask = truth[tid]["mask"]
            L_row = L_val[L_off[i]:L_off[i + 1]][mask]
            P_row = np.exp(ls_val[ls_off[i]:ls_off[i + 1]][mask])
            g_row = g_val[g_off[i]:g_off[i + 1]][mask]
            amp = float(amps[i])
            dname = inverse[int(ds_ids[i])]
            j = name_to_idx[dname]

            if tid not in acc_by_tid:
                L_len = len(L_row)
                acc_by_tid[tid] = {
                    "L_bio": L_row,
                    "P": np.zeros((D, L_len), dtype=np.float64),
                    "gamma": np.zeros((D, L_len), dtype=np.float64),
                    "amp": np.zeros(D, dtype=np.float64),
                    "seen": 0,
                }
            entry = acc_by_tid[tid]
            entry["P"][j] = P_row
            entry["gamma"][j] = g_row
            entry["amp"][j] = amp
            entry["seen"] += 1

    rows = []
    first_tid = True
    for tid, entry in acc_by_tid.items():
        assert entry["seen"] == D
        t_info = truth[tid]
        k_cache = t_info["K_cache"]
        q_cache = t_info["q_cache"]
        L_bio = entry["L_bio"]
        P_stack = entry["P"]
        gamma_stack = entry["gamma"]
        amp_vec = entry["amp"]
        y_stack = np.stack([obs_by_tid[tid][n] for n in names], axis=0)

        # Canonical Scope A & Scope B (verify gauge identity on first transcript of every task)
        L_tilde, gamma_tilde, _ = reanchor_power_gauge(
            L_bio,
            gamma_stack,
            omega_yield,
            tau=2.0,
            verify=first_tid,
        )
        first_tid = False

        K_map_canonical = solve_scope_b_nb2_map(
            L_tilde,
            gamma_tilde,
            y_stack,
            weights=None,
            alpha=0.10,
            lam=2.0,
            n_steps=4,
        )

        readouts: dict[str, np.ndarray] = {
            "A1_native_L_bio": L_bio,
            "A7_canonical_L_tilde": L_tilde,
            "B10_canonical_nb2_map": K_map_canonical,
            "B0_pool_equal": mean_one(eq @ y_stack),
            "B0_pool_score": mean_one(pi @ y_stack),
        }

        if full_suite:
            mu_stack = amp_vec[:, None] * P_stack
            y_debiased_legacy = y_stack / np.maximum(gamma_stack, 1e-6)
            y_debiased_canon = y_stack / np.maximum(gamma_tilde, 1e-6)
            seq_prior_legacy = mean_one(pi @ mu_stack)
            readouts.update({
                "A2_tau1_recentered": mean_one(L_bio * (pi @ gamma_stack)),
                "A3_shape_equal": mean_one(eq @ P_stack),
                "A4_shape_score": mean_one(pi @ P_stack),
                "A5_raw_equal": mean_one(eq @ mu_stack),
                "A6_raw_score": seq_prior_legacy,
                "B1_unmix_raw_equal": mean_one(eq @ y_debiased_legacy),
                "B1_canonical_unmix_raw_equal": mean_one(eq @ y_debiased_canon),
                "B2_unmix_raw_score": mean_one(pi @ y_debiased_legacy),
                "B8_nb2_map_lam2": solve_legacy_nb2_map_shape(
                    seq_prior_legacy, gamma_stack, y_stack, pi, alpha=0.10, lam=2.0
                ),
            })

        for rname, profile in readouts.items():
            mk = compute_metrics_cached(profile, k_cache)
            mq = compute_metrics_cached(profile, q_cache)
            rows.append({
                "campaign": tag,
                "panel": task["panel"],
                "depth": float(task["depth"]),
                "arm": task["arm"],
                "readout": rname,
                "transcript_id": tid,
                "gene_id": t_info["gene_id"],
                "pcc_L_K": mk["pcc"],
                "rmse_L_K": mk["rmse"],
                "peak_rec_L_K": mk["peak_rec"],
                "top10_rec_L_K": mk["top10_rec"],
                "peaks_hit_L_K": mk["peaks_hit"],
                "peaks_true_L_K": mk["peaks_true"],
                "peaks_pred_L_K": mk["peaks_pred"],
                "pcc_L_qhat": mq["pcc"],
                "peak_rec_L_qhat": mq["peak_rec"],
            })

    return pd.DataFrame(rows)


def main():
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(
        ROOT / "results/ribounmix_realistic_tasep_reformulations_123_b32_seed42/analysis/biological_truth_metadata.csv"
    )[["transcript_id", "traffic_regime"]]

    jobs: list[tuple[str, str, dict, bool]] = []
    for tag, arm_list in EVAL_ARMS.items():
        base = CAMPAIGNS[tag]
        tasks = json.loads((base / "experiment_manifest.json").read_text())["tasks"]
        arm_set = set(arm_list)
        full_set = FULL_SUITE_ARMS.get(tag, set())
        for task in tasks:
            if task["kind"] != "training" or task["arm"] not in arm_set:
                continue
            jobs.append((tag, str(base), task, task["arm"] in full_set))

    n_workers = min(8, os.cpu_count() or 4)
    print(f"Submitting {len(jobs)} post-processing jobs across {n_workers} workers...", flush=True)

    all_dfs: list[pd.DataFrame] = []
    done = 0
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        fut_to_meta = {
            pool.submit(evaluate_task_worker, tag, base_str, task, full_suite): (tag, task["panel"], task["depth"], task["arm"])
            for tag, base_str, task, full_suite in jobs
        }
        for fut in as_completed(fut_to_meta):
            tag, panel, depth, arm = fut_to_meta[fut]
            df = fut.result()
            all_dfs.append(df)
            done += 1
            if done % 15 == 0 or done == len(jobs):
                print(
                    f"[{done:3d}/{len(jobs)}] [{tag:7s}] {panel:28s} depth={depth:<5} arm={arm} ({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

    full = pd.concat(all_dfs, ignore_index=True).merge(meta, on="transcript_id", how="left")
    full.sort_values(["campaign", "panel", "depth", "arm", "readout", "transcript_id"], inplace=True)
    full.to_parquet(OUT_DIR / "per_transcript_scope_ab_readouts.parquet", index=False)

    agg = (
        full.groupby(["campaign", "panel", "depth", "arm", "readout"], as_index=False)
        .agg(
            pcc_L_K=("pcc_L_K", "median"),
            peak_rec_L_K=("peak_rec_L_K", "median"),
            top10_rec_L_K=("top10_rec_L_K", "median"),
            rmse_L_K=("rmse_L_K", "median"),
            pcc_L_qhat=("pcc_L_qhat", "median"),
            peaks_hit_total=("peaks_hit_L_K", "sum"),
            peaks_true_total=("peaks_true_L_K", "sum"),
            peaks_pred_total=("peaks_pred_L_K", "sum"),
        )
    )
    agg.to_csv(OUT_DIR / "summary_scope_ab_readouts.csv", index=False)

    strat = (
        full[full["panel"] == "all_sixteen"]
        .groupby(["campaign", "depth", "arm", "traffic_regime", "readout"], as_index=False)
        .agg(
            n_genes=("transcript_id", "count"),
            pcc_L_K=("pcc_L_K", "median"),
            peak_rec_L_K=("peak_rec_L_K", "median"),
            pcc_L_qhat=("pcc_L_qhat", "median"),
            peaks_hit_total=("peaks_hit_L_K", "sum"),
        )
    )
    strat.to_csv(OUT_DIR / "stratified_traffic_regime_all_sixteen.csv", index=False)
    print(f"Completed all {len(jobs)} Scope A & Scope B evaluations in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
