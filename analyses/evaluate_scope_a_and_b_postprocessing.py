#!/usr/bin/env python3
"""Evaluate zero-retraining post-processing under both Project Scopes (Scope A & Scope B).

Scope A (Pure Sequence-to-Shape on Unseen Genes — ZERO test counts used):
  - native_L_bio: Raw shared biological profile head L_{bio,t,i}(seq_t) (in tau=2 gauge)
  - tau1_recentered: L_{bio,t,i} converted from tau=2 RMS gauge to tau=1 linear gauge via predicted gamma_hat(seq_t)
  - shape_equal: mean_one(1/D sum_d P_{d,t,i}(seq_t))
  - shape_score: mean_one(sum_d pi_d P_{d,t,i}(seq_t))
  - raw_equal: mean_one(1/D sum_d A_hat_{d,t}(seq_t) P_{d,t,i}(seq_t))
  - raw_score: mean_one(sum_d pi_d A_hat_{d,t}(seq_t) P_{d,t,i}(seq_t))

Scope B (Shape Unmixing When Noisy Ribo-seq Profiles Y_t Are Available — Same Input as pool_equal):
  - pool_equal: mean_one(1/D sum_d Y_bar_{d,t,i})
  - pool_score: mean_one(sum_d pi_d Y_bar_{d,t,i})
  - unmix_raw_equal: mean_one(1/D sum_d Y_bar_{d,t,i} / gamma_hat_{d,t,i})
  - unmix_raw_score: mean_one(sum_d pi_d Y_bar_{d,t,i} / gamma_hat_{d,t,i})
  - unmix_shape_score: mean_one(sum_d pi_d mean_one(Y_bar_{d,t,i} / gamma_hat_{d,t,i}))
  - blend_L_unmix_50: 0.5 * raw_score(seq_t) + 0.5 * unmix_raw_score(Y_t, seq_t)
  - blend_L_pool_50: 0.5 * raw_score(seq_t) + 0.5 * pool_equal(Y_t)
  - nb2_map_unmix: Regularized NB2 MAP shape reconstruction H_t(z) = mean_one(L_{bio,t} exp(z_t))
    using v1-style observed mean count S_{d,t} = mean(Y_bar_{d,t}) and prior penalty lambda * ||z_t||^2.
"""
from __future__ import annotations

import json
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

from Utils.ribounmix_v2_source_counts import iter_selected_source_triplets

OUT_DIR = ROOT / "Docs/assets/ribounmix_v2_scope_ab_postprocessing"

CAMPAIGNS = {
    "fixed": ROOT / "results/ribounmix_v2_realistic_tasep_reformulations_123_nb_only_b32_seed42",
    "learned": ROOT / "results/ribounmix_v2_realistic_tasep_reformulations_123_nb_only_learned_alpha_b32_seed42",
    "dnso": ROOT / "results/ribounmix_v2_realistic_tasep_reformulations_123_nb_only_learned_alpha_beta_sweep_dnso_b32_seed42",
}


def mean_one(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m = x.mean()
    return x / m if m > 0 else np.ones_like(x)


def compute_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    x = mean_one(pred)
    y = mean_one(target)
    ax, ay = x - x.mean(), y - y.mean()
    denom = np.linalg.norm(ax) * np.linalg.norm(ay)
    pcc = float(np.clip(ax @ ay / denom, -1.0, 1.0)) if denom > 0 else np.nan
    rmse = float(np.sqrt(np.mean((x - y) ** 2)))
    xp = find_peaks(x, height=np.quantile(x, 0.9))[0]
    yp = find_peaks(y, height=np.quantile(y, 0.9))[0]
    hit = sum(bool(np.any(np.abs(xp - i) <= 2)) for i in yp)
    peak_rec = hit / len(yp) if len(yp) else np.nan
    n10 = max(1, int(np.ceil(len(y) * 0.1)))
    tx = np.argsort(-x, kind="stable")[:n10]
    ty = np.argsort(-y, kind="stable")[:n10]
    top10 = len(set(tx) & set(ty)) / n10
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
        out[tid] = {"gene_id": gids[i], "mask": mask, "K": K, "q_bar": q_bar, "length": len(mask)}
    return out


_OBS_CACHE: dict[tuple[float, str], dict[str, np.ndarray]] = {}


def load_observed_counts(base: Path, task: dict, truth: dict[str, dict]) -> dict[str, dict[str, np.ndarray]]:
    """Return observed replica-mean count profile Y_bar_{d,t}[mask] per (tid, dataset_name)."""
    cfg = yaml.safe_load((base / "runs" / task["task_id"] / "config.yaml").read_text())
    source_paths = cfg["dataset_config"]["dataset_path"]
    ids = set(truth.keys())
    lengths = {tid: info["length"] for tid, info in truth.items()}
    depth = float(task["depth"])
    obs = {tid: {} for tid in ids}
    for dname in task["datasets"]:
        key = (depth, dname)
        if key not in _OBS_CACHE:
            raw_p = Path(source_paths[dname])
            local_p = ROOT / "Datasets/Synthetic_realistic_tasep_capture_data" / raw_p.parent.name / raw_p.name
            by_tid = {}
            for tid, _a, _b, mean_val in iter_selected_source_triplets(local_p, ids, lengths):
                mask = truth[tid]["mask"]
                by_tid[tid] = np.asarray(mean_val, dtype=np.float64)[mask]
            _OBS_CACHE[key] = by_tid
        by_tid = _OBS_CACHE[key]
        for tid in ids:
            obs[tid][dname] = by_tid[tid]
    return obs


def solve_nb2_map_shape(
    prior_shape: np.ndarray,
    gamma_stack: np.ndarray,
    y_bar_stack: np.ndarray,
    weights: np.ndarray,
    alpha: float = 0.10,
    lam: float = 2.0,
    n_steps: int = 4,
) -> np.ndarray:
    """Fast closed-form diagonal-Newton MAP solver for H_t(z) = mean_one(prior_shape * exp(z)).

    Uses RiboUnmix v1's amplitude principle: each library's scale is fixed to its observed
    average count S_{d,t} = mean(Y_bar_{d,t}), so we never predict RNA-seq expression counts.
    Minimizes:
      sum_d w_d * (1/L) sum_i ell_NB2(Y_bar_{d,t,i}; mu_{d,t,i}(z), alpha) + (lam / 2L) sum_i z_i^2
    where mu_{d,t,i}(z) = S_{d,t} * mean_one(prior_shape * gamma_{d,t} * exp(z))_i.
    """
    prior = mean_one(prior_shape)
    D, L = gamma_stack.shape
    S_d = y_bar_stack.mean(axis=1, keepdims=True)  # (D, 1) v1-style ground-truth average count per library
    w_d = (weights / weights.sum())[:, None]       # (D, 1)
    z = np.zeros(L, dtype=np.float64)

    for _ in range(n_steps):
        ez = np.exp(np.clip(z, -8.0, 8.0))
        ug = prior[None, :] * gamma_stack * ez[None, :]  # (D, L)
        ug_mean = np.maximum(ug.mean(axis=1, keepdims=True), 1e-12)
        P_d = ug / ug_mean                               # (D, L) mean-one composite shape per library
        mu_d = S_d * P_d                                 # (D, L)
        denom = 1.0 + alpha * mu_d
        raw_score = (mu_d - y_bar_stack) / denom         # (D, L)
        # Simplex tangent projection: g_{d,i} = raw_score_{d,i} - P_{d,i} * sum_j raw_score_{d,j} / L
        proj_score = raw_score - P_d * raw_score.mean(axis=1, keepdims=True)
        grad = (w_d * proj_score).sum(axis=0) + lam * z
        # Diagonal Fisher curvature + prior curvature lam
        fisher = (w_d * (mu_d / denom)).sum(axis=0) + lam
        step = np.clip(grad / np.maximum(fisher, 1e-6), -1.5, 1.5)
        z = z - step
        z = z - z.mean()

    return mean_one(prior * np.exp(np.clip(z, -8.0, 8.0)))


def evaluate_task(
    tag: str,
    base: Path,
    task: dict,
    truth: dict[str, dict],
    include_scope_b: bool = True,
) -> pd.DataFrame:
    pred_path = base / "runs" / task["task_id"] / "predictions/test_predictions.parquet"
    encoding = yaml.safe_load((base / "dataset_encoding.yaml").read_text())
    inverse = {int(v): k for k, v in encoding.items()}
    names = list(task["datasets"])
    name_to_idx = {n: j for j, n in enumerate(names)}
    D = len(names)
    pi = np.asarray([task["reference_weights"][n] for n in names], dtype=np.float64)
    eq = np.full(D, 1.0 / D, dtype=np.float64)

    obs_by_tid = load_observed_counts(base, task, truth) if include_scope_b else None

    # Accumulate all D libraries per transcript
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
    for tid, entry in acc_by_tid.items():
        assert entry["seen"] == D
        t_info = truth[tid]
        K = t_info["K"]
        q_bar = t_info["q_bar"]
        L_bio = entry["L_bio"]
        P_stack = entry["P"]          # (D, L)
        gamma_stack = entry["gamma"]  # (D, L)
        amp_vec = entry["amp"]        # (D,)
        mu_stack = amp_vec[:, None] * P_stack

        # --- SCOPE A: 100% Sequence-Only Readouts (Zero Test Counts Used!) ---
        readouts = {
            "A1_native_L_bio": L_bio,
            "A2_tau1_recentered": mean_one(L_bio * (pi @ gamma_stack)),
            "A3_shape_equal": mean_one(eq @ P_stack),
            "A4_shape_score": mean_one(pi @ P_stack),
            "A5_raw_equal": mean_one(eq @ mu_stack),
            "A6_raw_score": mean_one(pi @ mu_stack),
        }

        # --- SCOPE B: Multi-Library Shape Unmixing (Uses Observed Counts Y_bar_{d,t} on Test Gene) ---
        if include_scope_b and obs_by_tid is not None:
            y_stack = np.stack([obs_by_tid[tid][n] for n in names], axis=0)  # (D, L)
            y_debiased = y_stack / np.maximum(gamma_stack, 1e-6)
            y_debiased_shape = np.stack([mean_one(row) for row in y_debiased], axis=0)

            pool_eq = mean_one(eq @ y_stack)
            pool_sc = mean_one(pi @ y_stack)
            unmix_raw_eq = mean_one(eq @ y_debiased)
            unmix_raw_sc = mean_one(pi @ y_debiased)
            unmix_shape_sc = mean_one(pi @ y_debiased_shape)

            seq_prior = readouts["A6_raw_score"]
            readouts.update({
                "B0_pool_equal": pool_eq,
                "B0_pool_score": pool_sc,
                "B1_unmix_raw_equal": unmix_raw_eq,
                "B2_unmix_raw_score": unmix_raw_sc,
                "B3_unmix_shape_score": unmix_shape_sc,
                "B4_blend_seq_unmix_25": mean_one(0.75 * seq_prior + 0.25 * unmix_raw_sc),
                "B5_blend_seq_unmix_50": mean_one(0.50 * seq_prior + 0.50 * unmix_raw_sc),
                "B6_blend_seq_unmix_75": mean_one(0.25 * seq_prior + 0.75 * unmix_raw_sc),
                "B7_blend_L_pool_50": mean_one(0.50 * L_bio + 0.50 * pool_eq),
                "B8_nb2_map_lam2": solve_nb2_map_shape(seq_prior, gamma_stack, y_stack, pi, alpha=0.10, lam=2.0),
                "B9_nb2_map_lam0p5": solve_nb2_map_shape(seq_prior, gamma_stack, y_stack, pi, alpha=0.10, lam=0.5),
            })

        for rname, profile in readouts.items():
            mk = compute_metrics(profile, K)
            mq = compute_metrics(profile, q_bar)
            rows.append({
                "campaign": tag,
                "panel": task["panel"],
                "depth": task["depth"],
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
        ROOT / "results/ribounmix_v2_realistic_tasep_reformulations_123_b32_seed42/analysis/biological_truth_metadata.csv"
    )[["transcript_id", "traffic_regime"]]

    all_dfs = []
    # 1. Evaluate all 5 panels at depth=20 for Fixed alpha=0.10 and DNSO beta=0.4 (Scope A + Scope B)
    # Plus depth=0.25 and depth=2.0 on all_sixteen to show cross-depth behavior!
    for tag, arm_name in [("fixed", "predicted_gamma_score"), ("dnso", "predicted_gamma_score_beta0p4")]:
        base = CAMPAIGNS[tag]
        truth = load_truth(base)
        tasks = json.loads((base / "experiment_manifest.json").read_text())["tasks"]
        for task in tasks:
            if task["kind"] != "training" or task["arm"] != arm_name:
                continue
            if task["depth"] == 20 or (task["panel"] == "all_sixteen" and task["depth"] in (0.25, 2.0)):
                t_start = time.monotonic()
                df = evaluate_task(tag, base, task, truth, include_scope_b=True)
                all_dfs.append(df)
                print(
                    f"[{tag}] panel={task['panel']:12s} depth={task['depth']:<5} "
                    f"done in {time.monotonic() - t_start:.1f}s",
                    flush=True,
                )

    full = pd.concat(all_dfs, ignore_index=True).merge(meta, on="transcript_id", how="left")
    full.to_parquet(OUT_DIR / "per_transcript_scope_ab_readouts.parquet", index=False)

    # Summary medians + total peaks hit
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

    # Stratified by traffic regime on all_sixteen across depths
    strat = (
        full[full["panel"] == "all_sixteen"]
        .groupby(["campaign", "depth", "traffic_regime", "readout"], as_index=False)
        .agg(
            n_genes=("transcript_id", "count"),
            pcc_L_K=("pcc_L_K", "median"),
            peak_rec_L_K=("peak_rec_L_K", "median"),
            pcc_L_qhat=("pcc_L_qhat", "median"),
            peaks_hit_total=("peaks_hit_L_K", "sum"),
        )
    )
    strat.to_csv(OUT_DIR / "stratified_traffic_regime_all_sixteen.csv", index=False)
    print(f"Completed all Scope A & Scope B evaluations in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
