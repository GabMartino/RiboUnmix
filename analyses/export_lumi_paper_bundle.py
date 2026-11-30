#!/usr/bin/env python3
"""LUMI-side multi-process analyzer and compact paper-bundle exporter.

Designed to run directly on LUMI (CPU node, e.g. 32--56 cores, zero GPU needed)
over raw multi-hundred-GB campaign roots (`icml_ablations_*`, main/multi-seed
RiboUnmix campaigns, and `results_competitors`), compressing >400 GB of
checkpoints and codon-level predictions into a lightweight (<40 MB) folder and
`.tar.gz` archive containing EVERY precomputed CSV, JSON, and compact per-gene
parquet needed to build all ICML paper tables, figures, and HTML reports locally
on a laptop without ever transferring raw prediction parquets.

Outputs inside `<output-dir>/`:
  - `bundle_manifest.json`            : inventory, completion matrix, missing tasks, byte stats
  - `cell_summary_all_metrics.csv`    : mean, SD, SE, 95% CI, median, IQR per (camp, panel, depth, arm, readout, regime)
  - `cell_summary_all_metrics.json`   : structured JSON twin of cell_summary_all_metrics.csv
  - `grouped_ablations_mean_ci.csv`   : multi-panel per-gene mean +/- 95% CI (Bal/Mix/Imb x P1--P4 & All-16)
  - `grouped_ablations_mean_ci.json`  : structured JSON twin for easy programmatic lookup
  - `paired_bootstrap_comparisons.csv`: 1,000-resample paired per-gene bootstrap CIs vs. anchor arms
  - `per_gene_metrics.parquet`        : compact zstd float32 per-gene metrics (omitted if `--no-per-gene-parquet`)
  - `competitors/`                    : precomputed Tier 1 & Tier 2 CSVs if `--competitors-dir` exists
  - `latex_tables/ablations.tex`      : ready-to-paste LaTeX ablation table
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.signal import find_peaks
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Utils.ribounmix_postprocessing import (
    compute_observable_inverse_variance_weights,
    mean_one,
    reanchor_power_gauge,
    solve_scope_b_nb2_map,
)
from Utils.ribounmix_source_counts import iter_selected_source_triplets

FOUR_LIB_PANELS = [
    "proposal1_end_motifs",
    "proposal2_variable_fragments",
    "proposal3_length_gc_pair",
    "proposal4_protocol_families",
]
Z_95 = 1.96
DEFAULT_POSTPROC_ARMS = {
    "predicted_gamma_equal",
    "predicted_gamma_score",
    "predicted_unity",
}

_WORKER_CTX: dict[str, dict[str, Any]] = {}


def _list_col_offsets_values(col) -> tuple[np.ndarray, np.ndarray]:
    if hasattr(col, "combine_chunks"):
        col = col.combine_chunks()
    return col.offsets.to_numpy(zero_copy_only=False), col.values.to_numpy(zero_copy_only=False)


def _prepare_target_cache(vec: np.ndarray) -> dict[str, Any]:
    y = mean_one(vec)
    ay = y - y.mean()
    norm_y = float(np.linalg.norm(ay))
    yp = find_peaks(y, height=np.quantile(y, 0.9))[0]
    n10 = max(1, int(np.ceil(len(y) * 0.1)))
    ty_set = set(np.argsort(-y, kind="stable")[:n10].tolist())
    return {"y": y, "ay": ay, "norm_y": norm_y, "yp": yp, "n10": n10, "ty_set": ty_set}


def _score_profile(pred: np.ndarray, tcache: dict[str, Any], *, full_metrics: bool = True) -> dict[str, float]:
    x = mean_one(pred)
    y = tcache["y"]
    ax = x - x.mean()
    denom = float(np.linalg.norm(ax)) * tcache["norm_y"]
    pcc = float(np.clip((ax @ tcache["ay"]) / denom, -1.0, 1.0)) if denom > 1e-24 else np.nan
    rmse = float(np.sqrt(np.mean((x - y) ** 2)))
    if not full_metrics:
        return {"pcc": pcc, "rmse": rmse, "peak_rec": np.nan, "top10_rec": np.nan}
    xp = find_peaks(x, height=np.quantile(x, 0.9))[0]
    yp = tcache["yp"]
    hit = sum(bool(np.any(np.abs(xp - i) <= 2)) for i in yp)
    peak_rec = hit / len(yp) if len(yp) else np.nan
    n10 = tcache["n10"]
    tx = np.argsort(-x, kind="stable")[:n10]
    top10 = len(set(tx.tolist()) & tcache["ty_set"]) / n10
    return {"pcc": pcc, "rmse": rmse, "peak_rec": peak_rec, "top10_rec": top10}


def _resolve_local_path(raw_path: str, campaign_root: Path) -> Path:
    p = Path(raw_path)
    if p.is_file():
        return p
    marker = "Datasets/"
    if marker in raw_path:
        cand = ROOT / raw_path[raw_path.index(marker):]
        if cand.is_file():
            return cand
    cand2 = campaign_root / p.name
    if cand2.is_file():
        return cand2
    raise FileNotFoundError(f"Cannot locate source count parquet {raw_path!r}")


def _load_worker_truth(campaign_root: Path, capture_root: Path | None) -> dict[str, dict[str, Any]]:
    tbl = pq.read_table(
        campaign_root / "evaluation_truth.parquet",
        columns=["transcript_id", "gene_id", "K", "q_bar", "profile_mask"],
    )
    tids = tbl.column("transcript_id").to_pylist()
    gids = tbl.column("gene_id").to_pylist()
    k_off, k_val = _list_col_offsets_values(tbl.column("K"))
    q_off, q_val = _list_col_offsets_values(tbl.column("q_bar"))
    m_off, m_val = _list_col_offsets_values(tbl.column("profile_mask"))
    k_val = np.asarray(k_val, dtype=np.float64)
    q_val = np.asarray(q_val, dtype=np.float64)
    m_val = np.asarray(m_val, dtype=bool)

    regime_map: dict[str, str] = {}
    cand_bio = [
        (capture_root / "biological_references.parquet") if capture_root else None,
        ROOT / "Datasets/Synthetic_realistic_tasep_capture_data/biological_references.parquet",
        ROOT / "Datasets/Synthetic_realistic_tasep_capture_replica_imbalance_data/biological_references.parquet",
    ]
    for bp in cand_bio:
        if bp is not None and bp.is_file():
            bt = pq.read_table(bp, columns=["transcript_id", "traffic_regime"])
            regime_map = dict(zip(bt.column("transcript_id").to_pylist(), bt.column("traffic_regime").to_pylist(), strict=True))
            break

    out: dict[str, dict[str, Any]] = {}
    for i, tid in enumerate(tids):
        mask = m_val[m_off[i]:m_off[i + 1]]
        K = k_val[k_off[i]:k_off[i + 1]][mask]
        q_bar = q_val[q_off[i]:q_off[i + 1]][mask]
        out[tid] = {
            "gene_id": gids[i],
            "length": int(len(mask)),
            "mask": mask,
            "K_cache": _prepare_target_cache(K),
            "q_cache": _prepare_target_cache(q_bar),
            "traffic_regime": regime_map.get(tid, "unknown"),
        }
    return out


def _eval_task_worker(payload: tuple[str, str, str | None, dict[str, Any], bool, bool, float, float]) -> list[dict[str, Any]]:
    camp, root_str, cap_str, task, do_postproc, full_metrics, map_alpha, map_lam = payload
    c_root = Path(root_str)
    cap_root = Path(cap_str) if cap_str else None
    if root_str not in _WORKER_CTX:
        _WORKER_CTX[root_str] = {"truth": _load_worker_truth(c_root, cap_root)}
    truth = _WORKER_CTX[root_str]["truth"]

    tid_order = sorted(truth.keys())
    tid_set = set(tid_order)
    lengths = {t: truth[t]["length"] for t in tid_order}

    task_id = str(task["task_id"])
    arm = str(task["arm"])
    panel = str(task["panel"])
    depth = float(task["depth"])
    datasets = list(task["datasets"])
    D = len(datasets)
    run_dir = c_root / "runs" / task_id

    rows: list[dict[str, Any]] = []

    def _append_row(readout_name: str, tid: str, pred_1d: np.ndarray) -> None:
        ti = truth[tid]
        mk = _score_profile(pred_1d, ti["K_cache"], full_metrics=full_metrics)
        mq = _score_profile(pred_1d, ti["q_cache"], full_metrics=full_metrics)
        rows.append({
            "campaign": camp,
            "task_id": task_id,
            "panel": panel,
            "depth": depth,
            "arm": arm,
            "readout": readout_name,
            "transcript_id": tid,
            "traffic_regime": ti["traffic_regime"],
            "pcc_L_K": np.float32(mk["pcc"]),
            "rmse_L_K": np.float32(mk["rmse"]),
            "peak_rec_L_K": np.float32(mk["peak_rec"]),
            "top10_rec_L_K": np.float32(mk["top10_rec"]),
            "pcc_L_qhat": np.float32(mq["pcc"]),
            "rmse_L_qhat": np.float32(mq["rmse"]),
            "peak_rec_L_qhat": np.float32(mq["peak_rec"]),
        })

    if arm in ("pool_equal", "pool_score"):
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        src_paths = cfg["dataset_config"]["dataset_path"]
        ref_w = task.get("reference_weights") or {d: 1.0 / D for d in datasets}
        w_sum = sum(float(ref_w[d]) for d in datasets)
        acc = {t: np.zeros(int(truth[t]["mask"].sum()), dtype=np.float64) for t in tid_order}
        for dname in datasets:
            wd = float(ref_w[dname]) / w_sum
            lp = _resolve_local_path(src_paths[dname], c_root)
            for t, _r1, _r2, mean_val in iter_selected_source_triplets(lp, tid_set, lengths):
                acc[t] += wd * np.asarray(mean_val, dtype=np.float64)[truth[t]["mask"]]
        for t in tid_order:
            _append_row(arm, t, acc[t])
        return rows

    pred_pq = run_dir / "predictions/test_predictions.parquet"
    pf = pq.ParquetFile(pred_pq)
    schema_cols = set(pf.schema_arrow.names)
    dset_col = "dataset_id" if "dataset_id" in schema_cols else ("dataset" if "dataset" in schema_cols else None)

    if not do_postproc or "gamma" not in schema_cols or dset_col is None:
        seen: set[str] = set()
        for batch in pf.iter_batches(batch_size=2048, columns=["transcript_id", "L_bio"]):
            btids = batch.column("transcript_id").to_pylist()
            Lo, Lv = _list_col_offsets_values(batch.column("L_bio"))
            for i, t in enumerate(btids):
                if t in seen or t not in truth:
                    continue
                seen.add(t)
                L_vec = np.asarray(Lv[Lo[i]:Lo[i + 1]], dtype=np.float64)[truth[t]["mask"]]
                _append_row("native_L_bio", t, L_vec)
            if len(seen) == len(tid_order):
                break
        return rows

    # Post-processing mode: load (L_bio, gamma[D, L]) for all 1,920 test transcripts + raw source counts
    if dset_col == "dataset_id":
        enc = yaml.safe_load((c_root / "dataset_encoding.yaml").read_text())
        key_to_idx: dict[Any, int] = {int(enc[d]): j for j, d in enumerate(datasets)}
    else:
        key_to_idx = {d: j for j, d in enumerate(datasets)}

    L_by_tid: dict[str, np.ndarray] = {}
    G_by_tid: dict[str, np.ndarray] = {
        t: np.ones((D, int(truth[t]["mask"].sum())), dtype=np.float64) for t in tid_order
    }
    for batch in pf.iter_batches(batch_size=2048, columns=["transcript_id", dset_col, "L_bio", "gamma"]):
        btids = batch.column("transcript_id").to_pylist()
        bdvals = batch.column(dset_col).to_pylist()
        Lo, Lv = _list_col_offsets_values(batch.column("L_bio"))
        Go, Gv = _list_col_offsets_values(batch.column("gamma"))
        for i, (t, dval) in enumerate(zip(btids, bdvals, strict=True)):
            dk = int(dval) if dset_col == "dataset_id" else str(dval)
            if t not in truth or dk not in key_to_idx:
                continue
            mask = truth[t]["mask"]
            if t not in L_by_tid:
                L_by_tid[t] = np.asarray(Lv[Lo[i]:Lo[i + 1]], dtype=np.float64)[mask]
            G_by_tid[t][key_to_idx[dk]] = np.asarray(Gv[Go[i]:Go[i + 1]], dtype=np.float64)[mask]

    # Step 1 (Scope A): purely observable Proposition-2 inverse-variance weights pi'_d (zero E_d, zero counts)
    pi_prime = compute_observable_inverse_variance_weights([G_by_tid[t] for t in tid_order])

    # Load observed test replicate-mean counts for Step 2 (Scope B NB2-MAP)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    src_paths = cfg["dataset_config"]["dataset_path"]
    Y_by_tid: dict[str, np.ndarray] = {
        t: np.zeros((D, int(truth[t]["mask"].sum())), dtype=np.float64) for t in tid_order
    }
    for j, dname in enumerate(datasets):
        lp = _resolve_local_path(src_paths[dname], c_root)
        for t, _r1, _r2, mean_val in iter_selected_source_triplets(lp, tid_set, lengths):
            Y_by_tid[t][j] = np.asarray(mean_val, dtype=np.float64)[truth[t]["mask"]]

    tau_val = float(cfg.get("model", {}).get("v2", {}).get("reference_power_tau", 2.0))
    if cfg.get("model", {}).get("v2", {}).get("reference_gauge") == "geometric":
        tau_val = 1.0

    for t in tid_order:
        L_nat = L_by_tid[t]
        G_stack = G_by_tid[t]
        _append_row("native_L_bio", t, L_nat)

        L_prime, G_prime, _ = reanchor_power_gauge(L_nat, G_stack, pi_prime, tau=tau_val)
        _append_row("obs_invvar_L_prime", t, L_prime)

        K_map = solve_scope_b_nb2_map(
            L_prime,
            G_prime,
            Y_by_tid[t],
            weights=None,
            alpha=map_alpha,
            lam=map_lam,
            n_steps=4,
        )
        _append_row("obs_nb2_map", t, K_map)

    return rows


def _discover_campaigns(scratch_root: Path | None, explicit_specs: list[str]) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    if explicit_specs:
        for spec in explicit_specs:
            if "=" in spec:
                name, path_s = spec.split("=", 1)
                p = Path(path_s).expanduser().resolve()
            else:
                p = Path(spec).expanduser().resolve()
                name = p.name
            if (p / "experiment_manifest.json").is_file():
                found.append((name, p))
            else:
                print(f"[Export Warn] Skipping {spec}: no experiment_manifest.json at {p}", flush=True)
        return found

    bases = [scratch_root.expanduser().resolve()] if scratch_root else [ROOT / "results"]
    known_names = [
        ("balanced", "icml_ablations_balanced_full_b32_seed42"),
        ("mixed", "icml_ablations_mixed_depth_full_b32_seed42"),
        ("imbalance", "icml_ablations_replica_imbalance_full_b32_seed42"),
    ]
    seen_paths: set[Path] = set()
    for b in bases:
        for alias, dirname in known_names:
            cand = b / dirname
            if (cand / "experiment_manifest.json").is_file() and cand.resolve() not in seen_paths:
                found.append((alias, cand.resolve()))
                seen_paths.add(cand.resolve())
        # Also auto-pick any additional icml_ablations_* or icml_coherent_* campaigns in scratch_root
        if b.is_dir():
            for child in sorted(b.iterdir()):
                if not child.is_dir() or child.resolve() in seen_paths:
                    continue
                if child.name.startswith(("icml_ablations_", "icml_coherent_")) and (child / "experiment_manifest.json").is_file():
                    found.append((child.name, child.resolve()))
                    seen_paths.add(child.resolve())
    return found


def _summarize_cell_metrics(df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = ["pcc_L_K", "rmse_L_K", "peak_rec_L_K", "top10_rec_L_K", "pcc_L_qhat", "rmse_L_qhat", "peak_rec_L_qhat"]
    key_cols = ["campaign", "panel", "depth", "arm", "readout"]

    frames: list[pd.DataFrame] = []
    for regime_mode, gcols in [("all", key_cols), ("by_regime", [*key_cols, "traffic_regime"])]:
        grouped = df.groupby(gcols, sort=False)
        rows: list[dict[str, Any]] = []
        for keys, grp in grouped:
            if not isinstance(keys, tuple):
                keys = (keys,)
            rec = dict(zip(gcols, keys, strict=True))
            if regime_mode == "all":
                rec["traffic_regime"] = "all"
            rec["n_genes"] = int(len(grp))
            for m in metric_cols:
                vals = grp[m].to_numpy(dtype=np.float64)
                vals = vals[np.isfinite(vals)]
                if len(vals) == 0:
                    rec[f"mean_{m}"] = np.nan
                    rec[f"ci95_{m}"] = np.nan
                    rec[f"median_{m}"] = np.nan
                    rec[f"iqr_{m}"] = np.nan
                else:
                    rec[f"mean_{m}"] = float(np.mean(vals))
                    rec[f"ci95_{m}"] = float(Z_95 * np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
                    q25, q50, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
                    rec[f"median_{m}"] = float(q50)
                    rec[f"iqr_{m}"] = float(q75 - q25)
            rows.append(rec)
        frames.append(pd.DataFrame(rows))
    return pd.concat(frames, ignore_index=True).sort_values(
        ["campaign", "panel", "depth", "traffic_regime", "arm", "readout"]
    )


def _compute_grouped_ablations_mean_ci(df: pd.DataFrame) -> pd.DataFrame:
    """Compute multi-panel gene-averaged mean +/- 95% CI across P1--P4 and All-16."""
    sub = df[df["readout"].isin(["native_L_bio", "obs_invvar_L_prime", "obs_nb2_map", "pool_equal", "pool_score"])]
    tids = sorted(sub["transcript_id"].unique())
    tid_to_i = {t: i for i, t in enumerate(tids)}
    n_g = len(tids)

    g_idx = sub["transcript_id"].map(tid_to_i).to_numpy(dtype=np.int32)
    kv = sub["pcc_L_K"].to_numpy(dtype=np.float64)
    qv = sub["pcc_L_qhat"].to_numpy(dtype=np.float64)

    vec_map: dict[tuple[str, str, float, str, str], tuple[np.ndarray, np.ndarray]] = {}
    for key, idxs in sub.groupby(["campaign", "panel", "depth", "arm", "readout"], sort=False).indices.items():
        if len(idxs) != n_g:
            continue
        ak = np.empty(n_g, dtype=np.float64)
        aq = np.empty(n_g, dtype=np.float64)
        gi = g_idx[idxs]
        ak[gi] = kv[idxs]
        aq[gi] = qv[idxs]
        if np.isnan(ak).any():
            continue
        vec_map[(str(key[0]), str(key[1]), float(key[2]), str(key[3]), str(key[4]))] = (ak, aq)

    combos = sorted({(k[0], k[2], k[3], k[4]) for k in vec_map})
    rows: list[dict[str, Any]] = []
    for camp, depth, arm, readout in combos:
        for grp_name, plist in [("P1-P4", FOUR_LIB_PANELS), ("All-16", ["all_sixteen"])]:
            if not all((camp, p, depth, arm, readout) in vec_map for p in plist):
                continue
            gk = np.mean(np.stack([vec_map[(camp, p, depth, arm, readout)][0] for p in plist], axis=0), axis=0)
            gq = np.mean(np.stack([vec_map[(camp, p, depth, arm, readout)][1] for p in plist], axis=0), axis=0)
            mk = float(np.mean(gk))
            ck = float(Z_95 * np.std(gk, ddof=1) / np.sqrt(n_g))
            mq = float(np.mean(gq))
            cq = float(Z_95 * np.std(gq, ddof=1) / np.sqrt(n_g))
            rows.append({
                "campaign": camp,
                "panel_group": grp_name,
                "depth": depth,
                "arm": arm,
                "readout": readout,
                "n_genes": n_g,
                "mean_pcc_K": mk,
                "ci95_K": ck,
                "median_pcc_K": float(np.median(gk)),
                "mean_pcc_qhat": mq,
                "ci95_qhat": cq,
                "median_pcc_qhat": float(np.median(gq)),
            })
    return pd.DataFrame(rows).sort_values(["campaign", "panel_group", "depth", "readout", "arm"])


def _compute_paired_bootstrap(df: pd.DataFrame, n_boot: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Paired per-gene bootstrap CIs against anchor arms (`predicted_gamma_equal`, `predicted_unity`, `pool_equal`)."""
    rng = np.random.default_rng(seed)
    tids = sorted(df["transcript_id"].unique())
    n_g = len(tids)
    if n_g == 0:
        return pd.DataFrame()
    tid_to_i = {t: i for i, t in enumerate(tids)}
    boot_idx = rng.integers(0, n_g, size=(int(n_boot), n_g))

    g_idx = df["transcript_id"].map(tid_to_i).to_numpy(dtype=np.int32)
    kv = df["pcc_L_K"].to_numpy(dtype=np.float64)
    qv = df["pcc_L_qhat"].to_numpy(dtype=np.float64)

    vecs: dict[tuple[str, str, float, str, str], tuple[np.ndarray, np.ndarray]] = {}
    for key, idxs in df.groupby(["campaign", "panel", "depth", "arm", "readout"], sort=False).indices.items():
        if len(idxs) != n_g:
            continue
        ak = np.empty(n_g, dtype=np.float64)
        aq = np.empty(n_g, dtype=np.float64)
        gi = g_idx[idxs]
        ak[gi] = kv[idxs]
        aq[gi] = qv[idxs]
        vecs[(str(key[0]), str(key[1]), float(key[2]), str(key[3]), str(key[4]))] = (ak, aq)

    cells = sorted({(k[0], k[1], k[2]) for k in vecs})
    rows: list[dict[str, Any]] = []
    anchors = [
        ("predicted_gamma_equal", "native_L_bio"),
        ("predicted_gamma_score", "native_L_bio"),
        ("predicted_unity", "native_L_bio"),
        ("pool_equal", "pool_equal"),
    ]
    for camp, panel, depth in cells:
        cell_keys = [k for k in vecs if k[0] == camp and k[1] == panel and k[2] == depth]
        for ref_arm, ref_rd in anchors:
            ref_k = (camp, panel, depth, ref_arm, ref_rd)
            if ref_k not in vecs:
                continue
            ref_v = vecs[ref_k]
            for ck in cell_keys:
                if ck == ref_k:
                    continue
                cand_v = vecs[ck]
                for m_idx, m_name in ((0, "pcc_L_K"), (1, "pcc_L_qhat")):
                    diff = cand_v[m_idx] - ref_v[m_idx]
                    mean_d = float(np.nanmean(diff))
                    se95 = float(Z_95 * np.nanstd(diff, ddof=1) / np.sqrt(n_g))
                    med_d = float(np.nanmedian(diff))
                    b_meds = np.nanmedian(diff[boot_idx], axis=1)
                    ci_lo, ci_hi = float(np.percentile(b_meds, 2.5)), float(np.percentile(b_meds, 97.5))
                    verdict = "better" if ci_lo > 0.0 else ("worse" if ci_hi < 0.0 else "tie")
                    rows.append({
                        "campaign": camp,
                        "panel": panel,
                        "depth": depth,
                        "arm": ck[3],
                        "readout": ck[4],
                        "ref_arm": ref_arm,
                        "ref_readout": ref_rd,
                        "metric": m_name,
                        "mean_diff": mean_d,
                        "mean_ci95": se95,
                        "median_diff": med_d,
                        "median_ci95_lo": ci_lo,
                        "median_ci95_hi": ci_hi,
                        "verdict": verdict,
                    })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch-root", type=Path, default=None, help="Directory containing campaign folders (e.g. /pfs/lustrep1/scratch/project_465003516/$USER or results/)")
    parser.add_argument("--campaign", action="append", default=[], help="Explicit campaign spec `alias=/path/to/campaign_root` (repeatable)")
    parser.add_argument("--competitors-dir", type=Path, default=ROOT / "results_competitors", help="Optional results_competitors directory to analyze & bundle")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "lumi_paper_export", help="Destination folder for compact CSV/JSON/parquet bundle")
    parser.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 8))
    parser.add_argument("--with-postprocessing", action="store_true", help="Also compute Step 1 observable inverse-variance L' and Step 2 NB2-MAP on anchor arms")
    parser.add_argument("--postproc-arms", type=str, default="", help="Comma-separated arms for post-processing (default: predicted_gamma_equal,predicted_gamma_score,predicted_unity; use ALL for every arm)")
    parser.add_argument("--fast-pcc-only", action="store_true", help="Skip peak_rec and top10_rec for ultra-fast PCC/RMSE-only sweep")
    parser.add_argument("--skip-bootstrap", action="store_true", help="Skip 1,000-resample paired bootstrap CSV")
    parser.add_argument("--no-per-gene-parquet", action="store_true", help="Omit per_gene_metrics.parquet (export CSV + JSON only, <5 MB)")
    parser.add_argument("--tarball", action="store_true", help="Also create <output-dir>.tar.gz for single-file scp to laptop")
    args = parser.parse_args()

    t_start = time.perf_counter()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_pq = out_dir / "per_gene_metrics.parquet"

    campaigns = _discover_campaigns(args.scratch_root, args.campaign)
    if not campaigns:
        print("[Export] No RiboUnmix campaigns found; checking competitors only...", flush=True)

    postproc_set: set[str] | None = None
    if args.with_postprocessing:
        if args.postproc_arms.strip().upper() == "ALL":
            postproc_set = None  # means every non-pool arm
        elif args.postproc_arms.strip():
            postproc_set = {x.strip() for x in args.postproc_arms.split(",") if x.strip()}
        else:
            postproc_set = set(DEFAULT_POSTPROC_ARMS)

    if cache_pq.is_file():
        cached_df = pd.read_parquet(cache_pq)
        cached_keys = set(zip(cached_df["campaign"], cached_df["task_id"], cached_df["readout"]))
    else:
        cached_df = pd.DataFrame()
        cached_keys = set()

    todo: list[tuple[str, str, str | None, dict[str, Any], bool, bool, float, float]] = []
    inventory: dict[str, Any] = {}

    for camp_name, c_root in campaigns:
        manifest = json.loads((c_root / "experiment_manifest.json").read_text())
        cap_raw = manifest.get("design", {}).get("inputs", {}).get("capture_root")
        cap_path = str((ROOT / cap_raw).resolve()) if cap_raw and (ROOT / cap_raw).is_dir() else None
        tasks = manifest["tasks"]

        n_complete = 0
        missing_ids: list[str] = []
        for task in tasks:
            tid = str(task["task_id"])
            arm = str(task["arm"])
            rdir = c_root / "runs" / tid
            es_p = rdir / "execution_status.json"
            is_done = es_p.is_file() and json.loads(es_p.read_text()).get("status") == "complete"
            is_pool = arm in ("pool_equal", "pool_score")
            has_pred = is_pool or (rdir / "predictions/test_predictions.parquet").is_file()
            if not (is_done and has_pred):
                missing_ids.append(tid)
                continue
            n_complete += 1

            do_pp = bool(args.with_postprocessing and not is_pool and (postproc_set is None or arm in postproc_set))
            needed_readouts = [arm] if is_pool else (["native_L_bio", "obs_invvar_L_prime", "obs_nb2_map"] if do_pp else ["native_L_bio"])
            if all((camp_name, tid, rd) in cached_keys for rd in needed_readouts):
                continue
            todo.append((camp_name, str(c_root), cap_path, task, do_pp, not args.fast_pcc_only, 0.10, 2.0))

        inventory[camp_name] = {
            "source_root": str(c_root),
            "total_tasks": len(tasks),
            "completed_tasks": n_complete,
            "missing_tasks_count": len(missing_ids),
            "missing_task_ids_sample": missing_ids[:25],
        }
        print(f"[Export Inventory] {camp_name}: {n_complete}/{len(tasks)} completed ({len(missing_ids)} pending)", flush=True)

    if todo:
        n_w = max(1, min(int(args.workers), len(todo)))
        print(f"[Export Score] Scoring {len(todo)} tasks across {n_w} CPU workers...", flush=True)
        t_sc = time.perf_counter()
        new_rows: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=n_w) as ex:
            for done_i, chunk in enumerate(ex.map(_eval_task_worker, todo, chunksize=1), 1):
                new_rows.extend(chunk)
                if done_i % 50 == 0 or done_i == len(todo):
                    print(f"  ... scored {done_i}/{len(todo)} tasks ({time.perf_counter() - t_sc:.1f}s)", flush=True)
        new_df = pd.DataFrame(new_rows)
        if len(cached_df):
            # Drop superseded (campaign, task_id, readout) rows cleanly
            new_keys = set(zip(new_df["campaign"], new_df["task_id"], new_df["readout"]))
            keep_mask = [
                (c, t, r) not in new_keys
                for c, t, r in zip(cached_df["campaign"], cached_df["task_id"], cached_df["readout"], strict=True)
            ]
            full_df = pd.concat([cached_df.loc[keep_mask], new_df], ignore_index=True)
        else:
            full_df = new_df
    else:
        full_df = cached_df

    if len(full_df):
        if not args.no_per_gene_parquet:
            full_df.to_parquet(cache_pq, index=False, compression="zstd")
            print(f"[Export Write] {cache_pq} ({cache_pq.stat().st_size / 1e6:.2f} MB)", flush=True)

        cell_df = _summarize_cell_metrics(full_df)
        cell_df.to_csv(out_dir / "cell_summary_all_metrics.csv", index=False, float_format="%.6g")
        (out_dir / "cell_summary_all_metrics.json").write_text(
            json.dumps(cell_df.replace({np.nan: None}).to_dict(orient="records"), indent=2)
        )

        grp_df = _compute_grouped_ablations_mean_ci(full_df)
        grp_df.to_csv(out_dir / "grouped_ablations_mean_ci.csv", index=False, float_format="%.6g")
        (out_dir / "grouped_ablations_mean_ci.json").write_text(
            json.dumps(grp_df.replace({np.nan: None}).to_dict(orient="records"), indent=2)
        )

        if not args.skip_bootstrap:
            print("[Export Bootstrap] Computing 1,000-resample paired per-gene bootstrap comparisons...", flush=True)
            boot_df = _compute_paired_bootstrap(full_df, n_boot=1000, seed=42)
            boot_df.to_csv(out_dir / "paired_bootstrap_comparisons.csv", index=False, float_format="%.6g")

    # Bundle external competitors if present
    comp_dir = args.competitors_dir.expanduser().resolve() if args.competitors_dir else None
    comp_bundled: list[str] = []
    if comp_dir and (comp_dir / "analysis").is_dir():
        comp_out = out_dir / "competitors"
        comp_out.mkdir(parents=True, exist_ok=True)
        for csv_f in sorted((comp_dir / "analysis").glob("*.csv")):
            shutil.copy2(csv_f, comp_out / csv_f.name)
            comp_bundled.append(csv_f.name)
        print(f"[Export Competitors] Bundled {len(comp_bundled)} CSVs from {comp_dir / 'analysis'}", flush=True)

    # Record manifest with exact file sizes
    exported_files = {
        str(p.relative_to(out_dir)): p.stat().st_size
        for p in sorted(out_dir.rglob("*"))
        if p.is_file()
    }
    total_mb = sum(exported_files.values()) / 1e6
    manifest_out = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "total_bundle_mb": round(total_mb, 3),
        "with_postprocessing": bool(args.with_postprocessing),
        "campaigns": inventory,
        "competitors_csvs": comp_bundled,
        "files_bytes": exported_files,
    }
    (out_dir / "bundle_manifest.json").write_text(json.dumps(manifest_out, indent=2))
    print(f"[Export Done] Bundle ready at {out_dir} (total size: {total_mb:.2f} MB in {manifest_out['elapsed_sec']}s)", flush=True)

    if args.tarball:
        tar_path = out_dir.with_suffix(".tar.gz")
        with tarfile.open(tar_path, "w:gz") as tf:
            tf.add(out_dir, arcname=out_dir.name)
        print(
            f"[Export Tarball] Created {tar_path} ({tar_path.stat().st_size / 1e6:.2f} MB).\n"
            f"  Copy to laptop: scp lumi:{tar_path} ./",
            flush=True,
        )


if __name__ == "__main__":
    main()
