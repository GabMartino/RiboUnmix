#!/usr/bin/env python3
"""Evaluate ICML main-arm readouts across balanced, mixed-depth, and replicate-imbalance designs (no retraining).

Evaluates:
  balanced   NB-only fixed-alpha campaign: predicted_gamma_equal, predicted_gamma_score, predicted_unity
  mixed      mixed-depth campaign:         predicted_gamma_equal, predicted_gamma_score, predicted_unity
  imbalance  replicate-imbalance campaign: predicted_gamma_score, predicted_unity

For every test transcript and task, computes:
  * A1_native_L_bio          native shared profile L_t under the trained gauge pi (sequence only)
  * A1_equal_gauge           L_t projected onto equal weights pi_d = 1/D (exact tau=2 gauge change)
  * A7_canonical_L_tilde     L_t re-weighted post hoc via purely observable validation inverse-variance
                             weights pi'_d = v_hat_d^{-1} / sum_e v_hat_e^{-1} (sequence only, zero E_d)
  * B10_canonical_nb2_map    post-processed profile: observable inverse-variance gauge re-weighting + NB2-MAP fusion
  * A7_oracle_yield_L_tilde  [DIAGNOSTIC AUDIT] old simulator-exposure oracle gauge weights M_bar_d / E_d
  * B10_oracle_yield_nb2_map [DIAGNOSTIC AUDIT] old simulator-exposure oracle + NB2-MAP fusion
  * B0_pool_equal            arithmetic average of counts across panel datasets (pi_d = 1/D)
  * B0_pool_score            QC-score weighted average of counts (continuous QC score s_d / sum_e s_e)
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from analyses.evaluate_scope_a_and_b_postprocessing import (
    CAMPAIGNS,
    OUT_DIR,
    _QDF_CACHE,
    _TRUTH_CACHE,
    _list_col_offsets_values,
    compute_metrics_cached,
    load_observed_counts,
    load_truth,
)
from Utils.ribounmix_postprocessing import (
    compute_exposure_normalized_yield_weights,
    compute_observable_inverse_variance_weights,
    mean_one,
    reanchor_power_gauge,
    solve_scope_b_nb2_map,
)
from Utils.ribounmix_quality import add_continuous_quality_scores

DESIGNS = {
    "balanced": ("fixed", ("predicted_gamma_equal", "predicted_gamma_score", "predicted_unity")),
    "mixed": ("mix", ("predicted_gamma_equal", "predicted_gamma_score", "predicted_unity")),
    "imbalance": ("imb", ("predicted_gamma_score", "predicted_unity")),
}

VAL_WEIGHTS_PATH = OUT_DIR / "validation_inverse_variance_weights.parquet"
_VAL_WEIGHTS_CACHE: pd.DataFrame | None = None


def output_path(design: str) -> Path:
    return OUT_DIR / (
        "per_transcript_icml_main_arms.parquet"
        if design == "balanced"
        else f"per_transcript_icml_main_arms_{design}.parquet"
    )


def _load_validation_pi_prime(tag: str, task_id: str, names: list[str], is_unity: bool) -> tuple[np.ndarray, np.ndarray]:
    D = len(names)
    if is_unity:
        return np.full(D, 1.0 / D, dtype=np.float64), np.zeros(D, dtype=np.float64)
    global _VAL_WEIGHTS_CACHE
    if _VAL_WEIGHTS_CACHE is None:
        if not VAL_WEIGHTS_PATH.is_file():
            raise FileNotFoundError(
                f"Missing {VAL_WEIGHTS_PATH}; run analyses/precompute_validation_inverse_variance_weights.py first."
            )
        _VAL_WEIGHTS_CACHE = pd.read_parquet(VAL_WEIGHTS_PATH)
    sub = _VAL_WEIGHTS_CACHE[
        (_VAL_WEIGHTS_CACHE["campaign"] == tag) & (_VAL_WEIGHTS_CACHE["task_id"] == task_id)
    ].set_index("dataset").loc[names]
    pi_val = sub["pi_prime_val"].to_numpy(dtype=np.float64)
    v_val = sub["v_hat_val"].to_numpy(dtype=np.float64)
    return pi_val / pi_val.sum(), v_val


def evaluate_icml_task_worker(tag: str, base_str: str, task: dict) -> tuple[pd.DataFrame, dict]:
    base = Path(base_str)
    if base_str not in _TRUTH_CACHE:
        _TRUTH_CACHE[base_str] = load_truth(base)
    if base_str not in _QDF_CACHE:
        qraw = pd.read_csv(base / "quality_scores.tsv", sep="\t")
        if "quality_score_01" not in qraw.columns:
            qraw = add_continuous_quality_scores(qraw)
        _QDF_CACHE[base_str] = qraw
    truth = _TRUTH_CACHE[base_str]
    qdf = _QDF_CACHE[base_str]

    pred_path = base / "runs" / task["task_id"] / "predictions/test_predictions.parquet"
    encoding = yaml.safe_load((base / "dataset_encoding.yaml").read_text())
    inverse = {int(v): k for k, v in encoding.items()}
    names = list(task["datasets"])
    name_to_idx = {n: j for j, n in enumerate(names)}
    D = len(names)
    eq = np.full(D, 1.0 / D, dtype=np.float64)
    is_unity = task["arm"].endswith("_unity")

    # Continuous QC-score weights pi_d = s_d / sum_e s_e (for weighted-average baseline)
    sub_q = qdf[np.isclose(qdf["exposure"].to_numpy(float), float(task["depth"]))].set_index("dataset").loc[names]
    scores = sub_q["quality_score_01"].to_numpy(dtype=np.float64)
    pi_qc = scores / scores.sum()

    # Canonical purely observable validation-sequence inverse-variance weights (zero E_d, zero test genes)
    pi_obs, v_val = _load_validation_pi_prime(tag, task["task_id"], names, is_unity)

    # Old simulator-exposure oracle diagnostic weights M_bar_d / E_d (for side-by-side audit report only)
    pi_oracle = compute_exposure_normalized_yield_weights(qdf, names, float(task["depth"]))

    obs_by_tid = load_observed_counts(base, task, truth)

    acc_by_tid: dict[str, dict] = {}
    for batch in pq.ParquetFile(pred_path).iter_batches(
        batch_size=512,
        columns=["transcript_id", "dataset_id", "L_bio", "gamma", "profile_mask"],
    ):
        tids = batch.column("transcript_id").to_pylist()
        ds_ids = batch.column("dataset_id").to_numpy(zero_copy_only=False)
        L_off, L_val = _list_col_offsets_values(batch.column("L_bio"))
        g_off, g_val = _list_col_offsets_values(batch.column("gamma"))
        L_val = np.asarray(L_val, dtype=np.float64)
        g_val = np.asarray(g_val, dtype=np.float64)

        for i, tid in enumerate(tids):
            mask = truth[tid]["mask"]
            L_row = L_val[L_off[i] : L_off[i + 1]][mask]
            g_row = g_val[g_off[i] : g_off[i + 1]][mask]
            j = name_to_idx[inverse[int(ds_ids[i])]]
            if tid not in acc_by_tid:
                acc_by_tid[tid] = {
                    "L_bio": L_row,
                    "gamma": np.zeros((D, len(L_row)), dtype=np.float64),
                    "seen": 0,
                }
            entry = acc_by_tid[tid]
            entry["gamma"][j] = g_row
            entry["seen"] += 1

    # Also measure sequence-only test-set v_hat strictly as a split-stability diagnostic
    pi_testseq, v_testseq = compute_observable_inverse_variance_weights(
        [entry["gamma"] for entry in acc_by_tid.values()], return_variances=True
    )
    weight_diag = {
        "campaign": tag,
        "panel": task["panel"],
        "depth": float(task["depth"]),
        "arm": task["arm"],
        "neff_obs_val": float(1.0 / np.sum(pi_obs**2)),
        "neff_oracle": float(1.0 / np.sum(pi_oracle**2)),
        "max_abs_diff_val_vs_testseq_pi": float(np.max(np.abs(pi_obs - pi_testseq))),
        "corr_val_vs_testseq_v": (
            float(np.corrcoef(v_val, v_testseq)[0, 1]) if not is_unity and np.std(v_val) > 1e-12 else 1.0
        ),
    }

    rows = []
    first_tid = True
    compute_pools = task["arm"] in ("predicted_gamma_equal", "predicted_gamma_score")
    for tid, entry in acc_by_tid.items():
        assert entry["seen"] == D
        t_info = truth[tid]
        k_cache = t_info["K_cache"]
        q_cache = t_info["q_cache"]
        L_bio = entry["L_bio"]
        gamma_stack = entry["gamma"]
        y_stack = np.stack([obs_by_tid[tid][n] for n in names], axis=0)

        L_tilde, gamma_tilde, _ = reanchor_power_gauge(
            L_bio, gamma_stack, pi_obs, tau=2.0, verify=first_tid
        )
        L_eq_gauge, _, _ = (
            (L_bio, gamma_stack, None)
            if is_unity or task["arm"] == "predicted_gamma_equal"
            else reanchor_power_gauge(L_bio, gamma_stack, eq, tau=2.0, verify=False)
        )
        first_tid = False

        K_map = solve_scope_b_nb2_map(
            L_tilde, gamma_tilde, y_stack, weights=None, alpha=0.10, lam=2.0, n_steps=4
        )

        readouts: dict[str, np.ndarray] = {
            "A1_native_L_bio": L_bio,
            "A7_canonical_L_tilde": L_tilde,
            "B10_canonical_nb2_map": K_map,
        }
        if not is_unity:
            L_oracle, gamma_oracle, _ = reanchor_power_gauge(
                L_bio, gamma_stack, pi_oracle, tau=2.0, verify=False
            )
            K_oracle = solve_scope_b_nb2_map(
                L_oracle, gamma_oracle, y_stack, weights=None, alpha=0.10, lam=2.0, n_steps=4
            )
            readouts["A7_oracle_yield_L_tilde"] = L_oracle
            readouts["B10_oracle_yield_nb2_map"] = K_oracle

        if task["arm"] == "predicted_gamma_score" and tag == "imb":
            readouts["A1_equal_gauge"] = L_eq_gauge
        if compute_pools:
            readouts["B0_pool_equal"] = mean_one(eq @ y_stack)
            readouts["B0_pool_score"] = mean_one(pi_qc @ y_stack)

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
    return pd.DataFrame(rows), weight_diag


def run(design: str, meta: pd.DataFrame) -> list[dict]:
    t0 = time.monotonic()
    tag, arms = DESIGNS[design]
    base = CAMPAIGNS[tag]
    tasks = json.loads((base / "experiment_manifest.json").read_text())["tasks"]
    jobs = [t for t in tasks if t["kind"] == "training" and t["arm"] in arms]
    expected = 15 * len(arms)
    assert len(jobs) == expected, (design, len(jobs), expected)
    frames = []
    diags = []
    n_workers = min(12, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = {pool.submit(evaluate_icml_task_worker, tag, str(base), t): t for t in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            t = futs[fut]
            df_part, wdiag = fut.result()
            frames.append(df_part)
            diags.append(wdiag)
            print(
                f"[{design}] [{i:2d}/{len(jobs)}] {t['panel']:28s} depth={t['depth']:<5} {t['arm']} "
                f"({time.monotonic() - t0:.0f}s)",
                flush=True,
            )
    full = pd.concat(frames, ignore_index=True).merge(meta, on="transcript_id", how="left")
    full.sort_values(["panel", "depth", "arm", "readout", "transcript_id"], inplace=True)
    out = output_path(design)
    out.parent.mkdir(parents=True, exist_ok=True)
    full.to_parquet(out, index=False)
    print(f"Wrote {out} ({len(full):,} rows) in {time.monotonic() - t0:.0f}s", flush=True)
    return diags


def main() -> None:
    designs = sys.argv[1:] or list(DESIGNS)
    meta = pd.read_csv(
        ROOT / "results/ribounmix_realistic_tasep_reformulations_123_b32_seed42/analysis/biological_truth_metadata.csv"
    )[["transcript_id", "traffic_regime"]]
    all_diags: list[dict] = []
    for design in designs:
        all_diags.extend(run(design, meta))
    if all_diags:
        diag_df = pd.DataFrame(all_diags).sort_values(["campaign", "panel", "depth", "arm"])
        diag_out = OUT_DIR / "observable_weight_split_stability.csv"
        diag_df.to_csv(diag_out, index=False, float_format="%.6f")
        print(f"Wrote {diag_out}")


if __name__ == "__main__":
    main()
