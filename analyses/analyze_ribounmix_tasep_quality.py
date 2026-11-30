#!/usr/bin/env python3
"""Evaluate frozen score-reference v2 fits against pooling, qhat and K.

Truth is evaluator-only. Report raw-count and shape-balanced arithmetic
pooling; no method gets an oracle choice of reference weights. Confidence
intervals resample genes, not codons, libraries, or optimizer seeds.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import html
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.signal import find_peaks
from scipy.stats import rankdata
import yaml

from analyses.analyze_ribounmix import paired_gene_interval
from run_synthetic_capture_bias import depth_name
from Utils.ribounmix_source_counts import iter_selected_source_triplets
from Utils.synthetic_capture_features import capture_effects, fragment_features


def mean_one(values: np.ndarray) -> np.ndarray:
    """Zero profiles remain zero; they are never silently dropped from cohorts."""
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 1 or not np.isfinite(v).all() or np.any(v < 0):
        raise ValueError("Expected finite nonnegative positional profile")
    return v / v.mean() if v.mean() > 0 else v.copy()


def correlation(x: np.ndarray, y: np.ndarray) -> float:
    a, b = x - x.mean(), y - y.mean()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(a @ b / norm, -1, 1)) if norm > 0 else np.nan


def profile_metrics(prediction: np.ndarray, target: np.ndarray, *, peak_tolerance: int = 2) -> dict[str, float]:
    """Macro per-transcript metrics with explicit, reproducible peak definitions.

    Top-10% site recall selects exactly ceil(n/10) positions, with stable
    coordinate tie breaking. It is not local-maximum recall. Local peaks are
    interior maxima above target/prediction's respective 90th percentile;
    a target peak is recovered within +/-2 codons. Undefined metrics stay NaN.
    """
    x, y = mean_one(prediction), mean_one(target)
    if x.shape != y.shape or len(x) == 0:
        raise ValueError("Metric domain mismatch or empty positions")
    n = max(1, int(np.ceil(len(y) * 0.1)))
    top_y = np.argsort(-y, kind="stable")[:n]
    top_x = np.argsort(-x, kind="stable")[:n]
    true_peaks = find_peaks(y, height=np.quantile(y, 0.9))[0]
    predicted_peaks = find_peaks(x, height=np.quantile(x, 0.9))[0]
    recall = float(np.mean([bool(np.any(abs(predicted_peaks - i) <= peak_tolerance)) for i in true_peaks])) if len(true_peaks) else np.nan
    return {"pcc": correlation(x, y), "spearman": correlation(rankdata(x), rankdata(y)),
            "rmse": float(np.sqrt(np.mean((x - y) ** 2))),
            "top10_site_recall": len(set(top_y) & set(top_x)) / n if np.std(x) > 0 and np.std(y) > 0 else np.nan,
            "local_peak_recall": recall, "prediction_zero": float(x.sum() == 0)}


def _list_col_offsets_values(col) -> tuple[np.ndarray, np.ndarray]:
    if hasattr(col, "combine_chunks"):
        col = col.combine_chunks()
    offsets = col.offsets.to_numpy(zero_copy_only=False)
    values = col.values.to_numpy(zero_copy_only=False)
    return offsets, values


def _load_truth(root: Path) -> dict[str, dict]:
    table = pq.read_table(
        root / "evaluation_truth.parquet",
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
        K = k_val[k_off[i]:k_off[i + 1]]
        q_bar = q_val[q_off[i]:q_off[i + 1]]
        out[tid] = {
            "transcript_id": tid,
            "gene_id": gids[i],
            "K": K,
            "q_bar": q_bar,
            "profile_mask": mask,
            "K_masked": K[mask],
            "q_bar_masked": q_bar[mask],
        }
    return out


def metric_row(task: dict, tid: str, truth: dict, prediction: np.ndarray, *, arm: str | None = None) -> dict:
    mask = np.asarray(truth["profile_mask"], dtype=bool)
    pred_masked = np.asarray(prediction, dtype=np.float64)[mask]
    row = {"task_id": task["task_id"], "panel": task["panel"], "depth": task["depth"],
           "arm": arm or task["arm"], "transcript_id": tid, "gene_id": truth["gene_id"]}
    k_masked = truth.get("K_masked")
    if k_masked is None:
        k_masked = np.asarray(truth["K"], dtype=np.float64)[mask]
    q_masked = truth.get("q_bar_masked")
    if q_masked is None:
        q_masked = np.asarray(truth["q_bar"], dtype=np.float64)[mask]
    for reference, target_masked in (("K", k_masked), ("qhat", q_masked)):
        values = profile_metrics(pred_masked, target_masked)
        row.update({f"{key}_L_{reference}": value for key, value in values.items()})
    return row


def pooling_metrics(root: Path, task: dict) -> pd.DataFrame:
    """Average replicas, then libraries; never mix incoming depth conditions.

    The main arm pools raw saved count means. The auxiliary shape-balanced arm
    normalizes each library's replica mean first. These normalizations are
    evaluation of shape, not post-capture normalization of generated counts.
    """
    truth = _load_truth(root)
    ids = set(truth)
    raw_sum = {tid: np.zeros(len(r["K"])) for tid, r in truth.items()}
    shape_sum = {tid: np.zeros(len(r["K"])) for tid, r in truth.items()}
    count_format = task.get("count_storage", "prepared_pairs")
    if count_format not in {"source_triplets", "prepared_pairs"}:
        raise ValueError(f"Unknown pooled count format: {count_format}")
    source_paths = None
    if count_format == "source_triplets":
        config = yaml.safe_load((root / "runs" / task["task_id"] / "config.yaml").read_text())
        if config.get("v2_data", {}).get("count_format") != count_format:
            raise ValueError("Pooling task count format differs from its config")
        source_paths = config["dataset_config"]["dataset_path"]
        if set(source_paths) != set(task["datasets"]):
            raise ValueError("Pooling source paths do not match the frozen panel")
    for name in task["datasets"]:
        seen = set()
        if count_format == "source_triplets":
            lengths = {tid: len(row["K"]) for tid, row in truth.items()}
            values = ((tid, mean) for tid, _, _, mean in
                      iter_selected_source_triplets(source_paths[name], ids, lengths))
        else:
            path = root / "data" / depth_name(task["depth"]) / f"{name}.parquet"
            values = ((row["id"], np.asarray(row["ribo"], dtype=np.float32))
                      for batch in pq.ParquetFile(path).iter_batches(batch_size=128, columns=["id", "ribo"])
                      for row in batch.to_pylist() if row["id"] in ids)
        for tid, value in values:
            if tid in seen:
                raise ValueError("Duplicate pooled observation")
            seen.add(tid)
            value = np.asarray(value, float)
            mask = np.asarray(truth[tid]["profile_mask"], bool)
            w = task["reference_weights"][name]
            raw_sum[tid] += w * value
            scale = value[mask].mean()
            shape_sum[tid] += w * (value / scale if scale > 0 else np.zeros_like(value))
        if seen != ids:
            raise ValueError("Pooling cohort differs from test split")
    rows = []
    for tid in sorted(ids):
        rows.append(metric_row(task, tid, truth[tid], raw_sum[tid]))
        rows.append(metric_row(task, tid, truth[tid], shape_sum[tid], arm=task["arm"] + "_shape_balanced"))
    return pd.DataFrame(rows)


def neural_metrics(root: Path, task: dict, encoding: dict, truth: dict, capture_by_tid: dict) -> pd.DataFrame:
    """Stream Arrow batches as zero-copy NumPy slices without buffering 30k boxed row dicts."""
    pred_path = Path(task["root"]) / "predictions/test_predictions.parquet"
    inverse = {int(v): k for k, v in encoding.items()}
    names = list(task["datasets"])
    name_to_idx = {n: j for j, n in enumerate(names)}
    n_libs = len(names)
    pi = np.asarray([task["reference_weights"][n] for n in names], dtype=np.float64)
    task_cfg_path = root / "runs" / task["task_id"] / "config.yaml"
    task_cfg = yaml.safe_load(task_cfg_path.read_text()) if task_cfg_path.exists() else {}
    v2_cfg = task_cfg.get("model", {}).get("v2", {})
    reference_gauge = str(v2_cfg.get("reference_gauge", "geometric"))
    reference_power_tau = float(v2_cfg.get("reference_power_tau", 1.0))
    offset_mode = str(v2_cfg.get("replica_exposure_offset", "none")).lower()
    amp_mode = str(v2_cfg.get("amplitude_mode", "predicted")).lower()
    offset_table = task_cfg.get("v2_data", {}).get("replica_log_offsets_by_dataset_id") or {}
    use_cfg_offsets = offset_mode in {"auto", "training_qc"} and amp_mode == "predicted" and bool(offset_table)

    L_by_tid: dict[str, np.ndarray] = {}
    expected_g_by_tid: dict[str, np.ndarray] = {}
    H_masked_by_tid: dict[str, np.ndarray] = {}
    seen_libs_by_tid: dict[str, set[int]] = defaultdict(set)
    errors_by_tid: dict[str, list[float]] = defaultdict(list)
    total_errors_by_tid: dict[str, list[float]] = defaultdict(list)
    nb_by_tid: dict[str, list[float]] = defaultdict(list)
    tid_order: list[str] = []

    for batch in pq.ParquetFile(pred_path).iter_batches(batch_size=512):
        form_list = batch.column("formulation").to_pylist()
        if any(f != "relative_only_v2_20261010" for f in form_list):
            raise ValueError("Do not mix retired and relative-only v2 predictions")
        tids = batch.column("transcript_id").to_pylist()
        ds_ids = batch.column("dataset_id").to_numpy(zero_copy_only=False)
        pred_tots = batch.column("predicted_total").to_numpy(zero_copy_only=False)
        has_pred_rep_tots = "predicted_replica_totals" in batch.schema.names
        if has_pred_rep_tots:
            prt_off, prt_val = _list_col_offsets_values(batch.column("predicted_replica_totals"))
        nb_crs = batch.column("nb_crossreplica").to_numpy(zero_copy_only=False)
        L_off, L_val = _list_col_offsets_values(batch.column("L_bio"))
        g_off, g_val = _list_col_offsets_values(batch.column("gamma"))
        m_off, m_val = _list_col_offsets_values(batch.column("profile_mask"))
        ot_off, ot_val = _list_col_offsets_values(batch.column("observed_totals"))

        for i, tid in enumerate(tids):
            if tid not in truth:
                raise ValueError("Neural and pooling test cohorts differ")
            t_info = truth[tid]
            mask = np.asarray(t_info["profile_mask"], dtype=bool)
            m_row = np.asarray(m_val[m_off[i]:m_off[i + 1]], dtype=bool)
            L_row = np.asarray(L_val[L_off[i]:L_off[i + 1]], dtype=np.float64)
            if m_row.shape != mask.shape or not np.array_equal(m_row, mask):
                raise ValueError("Coordinate or library-invariance mismatch")

            ds_name = inverse.get(int(ds_ids[i]))
            j = name_to_idx.get(ds_name) if ds_name is not None else None
            if j is None or j in seen_libs_by_tid[tid]:
                raise ValueError("Missing/duplicate neural library prediction")

            if tid not in L_by_tid:
                tid_order.append(tid)
                L_by_tid[tid] = L_row.copy()
                log_c = np.log(np.stack([capture_by_tid[tid][n] for n in names]))
                if reference_gauge in {"arithmetic", "power_mean"}:
                    centered_log_c = log_c - log_c[:, mask].mean(1, keepdims=True)
                    reference_log_c = (1.0 / reference_power_tau) * np.log(
                        np.clip((pi[:, None] * np.exp(reference_power_tau * centered_log_c)).sum(0), 1e-30, None)
                    )
                    expected_g = centered_log_c - reference_log_c
                else:
                    reference_log_c = pi @ log_c
                    expected_g = log_c - reference_log_c
                    expected_g -= expected_g[:, mask].mean(1, keepdims=True)
                expected_g_by_tid[tid] = expected_g[:, mask]
                q_bar_masked = t_info.get("q_bar_masked")
                if q_bar_masked is None:
                    q_bar_masked = np.asarray(t_info["q_bar"], dtype=np.float64)[mask]
                H_masked_by_tid[tid] = q_bar_masked * np.exp(reference_log_c[mask])
            else:
                if not np.allclose(L_by_tid[tid], L_row, rtol=2e-5, atol=2e-5):
                    raise ValueError("Coordinate or library-invariance mismatch")

            seen_libs_by_tid[tid].add(j)
            g_row = np.asarray(g_val[g_off[i]:g_off[i + 1]], dtype=np.float64)
            errors_by_tid[tid].append(float(np.mean((np.log(g_row[mask]) - expected_g_by_tid[tid][j]) ** 2)))
            ot_row = np.asarray(ot_val[ot_off[i]:ot_off[i + 1]], dtype=np.float64)
            if has_pred_rep_tots:
                pred_rep_row = np.asarray(prt_val[prt_off[i]:prt_off[i + 1]], dtype=np.float64)
            elif use_cfg_offsets:
                ds_key = str(int(ds_ids[i])) if str(int(ds_ids[i])) in offset_table else int(ds_ids[i])
                pred_rep_row = float(pred_tots[i]) * np.exp(np.asarray(offset_table[ds_key], dtype=np.float64))
            else:
                pred_rep_row = float(pred_tots[i])
            total_errors_by_tid[tid].extend(((pred_rep_row - ot_row) ** 2).tolist())
            nb_by_tid[tid].append(float(nb_crs[i]))
            if len(seen_libs_by_tid[tid]) == n_libs:
                expected_g_by_tid.pop(tid, None)

    if set(L_by_tid) != set(truth):
        raise ValueError("Neural and pooling test cohorts differ")
    rows = []
    for tid in tid_order:
        if len(seen_libs_by_tid[tid]) != n_libs:
            raise ValueError("Missing/duplicate neural library prediction")
        t_info = truth[tid]
        mask = np.asarray(t_info["profile_mask"], dtype=bool)
        L = L_by_tid.pop(tid)
        H_masked = H_masked_by_tid.pop(tid)
        row = metric_row(task, tid, t_info, L)
        row["pcc_L_reference_consensus"] = correlation(mean_one(L[mask]), mean_one(H_masked))
        row.update(rmse_log_gamma_centered=float(np.sqrt(np.mean(errors_by_tid.pop(tid)))),
                   rmse_replica_total=float(np.sqrt(np.mean(total_errors_by_tid.pop(tid)))),
                   nb_crossreplica=float(np.mean(nb_by_tid.pop(tid))))
        rows.append(row)
    return pd.DataFrame(rows)


def capture_truth(root: Path, truth: dict) -> dict:
    """Evaluate generating coefficients only inside this final evaluator."""
    design = yaml.safe_load((root / "capture_design.yaml").read_text())
    coefficients = json.loads((root / "capture_coefficients.json").read_text())
    result = {}
    for batch in pq.ParquetFile(root / "sequences.parquet").iter_batches(batch_size=128, columns=["transcript_id", "codons"]):
        for row in batch.to_pylist():
            tid = row["transcript_id"]
            if tid not in truth:
                continue
            features = fragment_features(row["codons"], design)
            cells = {}
            for mechanism in design["mechanisms"]:
                c = capture_effects(features, mechanism, design, coefficients)[0]
                cells.update({f"artificial_tasep_{mechanism['name']}_{lib['name']}": np.asarray(c[j], dtype=np.float64)
                              for j, lib in enumerate(design["libraries"])})
            result[tid] = cells
    return result


from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing as mp
import os

_EVAL_STATE: dict = {}


def _task_dir(root: Path, task: dict) -> Path:
    p = Path(task["root"])
    return p if p.exists() else (root / "runs" / task["task_id"])


def _eval_neural_worker(task: dict) -> pd.DataFrame:
    root = _EVAL_STATE["root"]
    truth = _EVAL_STATE["truth"]
    tdir = _task_dir(root, task)
    cache_csv = tdir / "predictions" / "neural_metrics.csv"
    if cache_csv.exists():
        try:
            cached = pd.read_csv(cache_csv)
            if len(cached) == len(truth) and "pcc_L_reference_consensus" in cached.columns:
                return cached
        except Exception:
            pass
    task_local = dict(task, root=str(tdir))
    df = neural_metrics(root, task_local, _EVAL_STATE["encoding"], truth, _EVAL_STATE["captures"])
    try:
        tmp = cache_csv.with_suffix(".csv.tmp")
        df.to_csv(tmp, index=False)
        tmp.replace(cache_csv)
    except OSError:
        pass
    return df


def _eval_pair_worker(args: tuple[str, float, str, str]) -> list[dict]:
    panel, depth, a_name, b_name = args
    group = _EVAL_STATE["groups"][(panel, depth)]
    metrics = _EVAL_STATE["metrics"]
    a, b = group[group.arm == a_name], group[group.arm == b_name]
    if a.empty or b.empty:
        return []
    if set(a.transcript_id) != set(b.transcript_id):
        raise ValueError("Paired comparison is not cohort-matched")
    rows = []
    for metric in metrics:
        if not a[metric].notna().any() or not b[metric].notna().any():
            continue
        estimate, lo, hi = paired_gene_interval(a, b, metric)
        rows.append({"panel": panel, "depth": depth, "comparison": f"{a_name} - {b_name}",
                     "metric": metric, "median_paired_difference": estimate,
                     "ci95_lower": lo, "ci95_upper": hi,
                     "uncertainty_scope": "gene bootstrap, seed42 only"})
    return rows


def _load_traffic_regimes(root: Path, plan: dict) -> pd.DataFrame | None:
    """Load per-transcript traffic_regime and initiation_interval_sec from biological_references.parquet."""
    candidates = []
    if plan.get("capture_root"):
        candidates.append(Path(plan["capture_root"]) / "biological_references.parquet")
        candidates.append(ROOT / Path(plan["capture_root"]).name / "biological_references.parquet")
        candidates.append(ROOT / "Datasets" / Path(plan["capture_root"]).name / "biological_references.parquet")
    candidates.extend([
        root / "biological_references.parquet",
        ROOT / "Datasets/Synthetic_realistic_tasep_capture_data/biological_references.parquet",
        ROOT / "Datasets/Synthetic_realistic_tasep_capture_replica_imbalance_data/biological_references.parquet",
    ])
    for cand in candidates:
        if cand.is_file():
            try:
                tbl = pq.read_table(cand, columns=["transcript_id", "traffic_regime", "initiation_interval_sec"])
                return tbl.to_pandas()
            except Exception:
                continue
    return None


def analyze(root: Path, *, max_workers: int | None = None) -> None:
    plan = json.loads((root / "experiment_manifest.json").read_text())
    if plan.get("formulation") != "relative_only_v2_20261010":
        raise ValueError("Wrong campaign formulation")
    destination = root / "analysis"
    destination.mkdir(exist_ok=True)
    truth = _load_truth(root)
    frames, status, neural_todo, hash_jobs = [], [], [], []
    for task in plan["tasks"]:
        tdir = _task_dir(root, task)
        path = tdir / "execution_status.json"
        state = json.loads(path.read_text()) if path.exists() else {"status": "not_started"}
        status.append({"index": task["index"], "panel": task["panel"], "depth": task["depth"], "arm": task["arm"], "status": state["status"]})
        if state["status"] != "complete":
            continue
        if task["kind"] == "pooling" and not (tdir / "pooling_metrics.csv").exists():
            status[-1]["status"] = "syncing_outputs"
            continue
        if (
            task["kind"] != "pooling"
            and not (tdir / "predictions" / "test_predictions.parquet").exists()
            and not (tdir / "predictions" / "neural_metrics.csv").exists()
        ):
            status[-1]["status"] = "syncing_outputs"
            continue
        cache_csv = tdir / "predictions" / "neural_metrics.csv"
        has_valid_cache = False
        if task["kind"] != "pooling" and cache_csv.exists():
            try:
                cached = pd.read_csv(cache_csv)
                if len(cached) == len(truth) and "pcc_L_reference_consensus" in cached.columns:
                    frames.append(cached)
                    has_valid_cache = True
            except Exception:
                pass
        for p, h in state.get("output_sha256", {}).items():
            cand = Path(p) if Path(p).exists() else (tdir / Path(p).relative_to(Path(task["root"])))
            if not cand.exists():
                continue
            # Skip re-hashing large checkpoints/parquets when cached neural metrics already exist
            if has_valid_cache and cand.suffix in {".ckpt", ".parquet"}:
                continue
            hash_jobs.append((task["task_id"], cand, h, Path(p).exists()))
        if task["kind"] == "pooling":
            frames.append((task["task_id"], pd.read_csv(tdir / "pooling_metrics.csv")))
        elif has_valid_cache:
            frames[-1] = (task["task_id"], frames[-1])
        else:
            neural_todo.append(task)
    syncing_tids: set[str] = set()
    if hash_jobs:
        from run_synthetic_capture_bias import file_hash
        def _check_hash(job: tuple[str, Path, str, bool]) -> str | None:
            tid_name, cand_path, expected_h, is_local_exact_path = job
            if file_hash(cand_path) != expected_h:
                if not is_local_exact_path:
                    return tid_name
                raise ValueError(f"Completed output changed: {tid_name}")
            return None
        with ThreadPoolExecutor(max_workers=min(len(hash_jobs), os.cpu_count() or 4, 16)) as tex:
            for failed_tid in tex.map(_check_hash, hash_jobs):
                if failed_tid is not None:
                    syncing_tids.add(failed_tid)
    if syncing_tids:
        for st_row, task in zip(status, plan["tasks"]):
            if task["task_id"] in syncing_tids:
                st_row["status"] = "syncing_outputs"
        frames = [df for tid_name, df in frames if tid_name not in syncing_tids]
        neural_todo = [t for t in neural_todo if t["task_id"] not in syncing_tids]
    else:
        frames = [df for _, df in frames]
    if neural_todo:
        print(f"[v2 analysis] evaluator-only centered capture truth + {len(neural_todo)} uncached neural tasks", flush=True)
        captures = capture_truth(root, truth)
        _EVAL_STATE.update(root=root, encoding=plan["encoding"], truth=truth, captures=captures)
        worker_cap = max_workers or min(os.cpu_count() or 1, 12)
        workers = min(len(neural_todo), worker_cap)
        if workers > 1 and "fork" in mp.get_all_start_methods():
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
                frames.extend(ex.map(_eval_neural_worker, neural_todo))
        else:
            frames.extend(_eval_neural_worker(t) for t in neural_todo)
    pd.DataFrame(status).to_csv(destination / "status.csv", index=False)
    if not frames:
        print("[v2 analysis] no completed tasks", flush=True)
        return
    combined = pd.concat(frames, ignore_index=True)
    bio_reg = _load_traffic_regimes(root, plan)
    if bio_reg is not None:
        for col in ("traffic_regime", "initiation_interval_sec"):
            if col in combined.columns:
                combined = combined.drop(columns=[col])
        combined = combined.merge(bio_reg, on="transcript_id", how="left")
    combined.to_csv(destination / "per_transcript_metrics.csv", index=False)
    metrics = [k for k in combined if k.startswith(("pcc_", "spearman_", "rmse_", "top10_", "local_peak_", "nb_"))]
    summary = combined.groupby(["panel", "depth", "arm"])[metrics].agg(["mean", "median", "count"])
    summary.to_csv(destination / "summary.csv")
    regime_html = ""
    if "traffic_regime" in combined.columns and combined["traffic_regime"].notna().any():
        summary_regime = combined.groupby(["panel", "depth", "traffic_regime", "arm"])[metrics].agg(["mean", "median", "count"])
        summary_regime.to_csv(destination / "summary_by_traffic_regime.csv")
        reg_means = combined.groupby(["panel", "depth", "arm", "traffic_regime"])[metrics].mean().groupby(level=["panel", "depth", "arm"]).mean()
        reg_medians = combined.groupby(["panel", "depth", "arm", "traffic_regime"])[metrics].median().groupby(level=["panel", "depth", "arm"]).mean()
        macro_cols = {}
        for m in metrics:
            macro_cols[(m, "macro_mean_3regime")] = reg_means[m]
            macro_cols[(m, "macro_median_3regime")] = reg_medians[m]
        summary_macro = pd.DataFrame(macro_cols)
        summary_macro.to_csv(destination / "summary_macro_3regime.csv")
        regime_html = (
            "<h2>3-Regime Balanced Macro-Average (1/3 Dilute + 1/3 Moderate Traffic + 1/3 High Queueing)</h2>"
            "<p>Weights each physical traffic regime equally (33.3% each) so the 50.3% dilute vs. 8.9% high-queueing "
            "transcript-count skew does not mask TASEP queueing performance.</p>"
            "<div class='scroll'>" + summary_macro.to_html() + "</div>"
            "<h2>Completed experiments stratified by TASEP traffic regime</h2>"
            "<div class='scroll'>" + summary_regime.to_html() + "</div>"
        )
    pairs = [("predicted_gamma_score", b) for b in ("predicted_gamma_equal", "predicted_unity",
             "pool_equal", "pool_score", "pool_equal_shape_balanced", "pool_score_shape_balanced")]
    pairs += [("predicted_gamma_equal", "predicted_unity"), ("pool_score", "pool_equal"),
              ("predicted_unity", "normalized_unity"), ("predicted_gamma_equal", "normalized_gamma_equal"),
              ("predicted_gamma_score_tau2", "predicted_gamma_score_tau1"),
              ("predicted_gamma_score_tau3", "predicted_gamma_score_tau2"),
              ("predicted_gamma_score_tau3", "predicted_gamma_score_tau1"),
              ("predicted_gamma_score", "predicted_gamma_score_tau1"),
              ("predicted_gamma_score_tau3", "predicted_gamma_score")]
    beta_arms = [f"predicted_gamma_score_beta{b}" for b in ("0p1", "0p2", "0p4", "0p6", "0p8", "1p0")]
    for b_arm in beta_arms:
        pairs += [(b_arm, "predicted_gamma_score"), (b_arm, "pool_equal"), (b_arm, "pool_score")]
    for i in range(len(beta_arms) - 1):
        pairs.append((beta_arms[i + 1], beta_arms[i]))
    pairs += [
        ("predicted_gamma_score_beta0p4", "predicted_gamma_equal_beta0p4"),
        ("normalized_gamma_score", "normalized_gamma_equal"),
        ("normalized_gamma_score_beta0p4", "normalized_gamma_score"),
        ("normalized_gamma_score_beta0p4", "normalized_gamma_equal"),
        ("normalized_gamma_score_beta0p4", "normalized_gamma_equal_beta0p4"),
        ("normalized_gamma_score_beta0p4", "predicted_gamma_score_beta0p4"),
        ("normalized_gamma_score_beta0p4", "predicted_gamma_score_offset_beta0p4"),
        ("predicted_gamma_score_offset_beta0p4", "predicted_gamma_score_beta0p4"),
        ("profiled_gamma_score_beta0p4", "predicted_gamma_score_beta0p4"),
        ("profiled_gamma_score_beta0p4", "normalized_gamma_score_beta0p4"),
        ("normalized_gamma_score_beta0p4", "pool_score"),
        ("profiled_gamma_score_beta0p4", "pool_score"),
    ]
    groups = {k: g for k, g in combined.groupby(["panel", "depth"])}
    _EVAL_STATE.update(groups=groups, metrics=metrics)
    pair_jobs = [(panel, depth, a_name, b_name) for (panel, depth) in groups for (a_name, b_name) in pairs]
    comparisons = []
    worker_cap = max_workers or min(os.cpu_count() or 1, 12)
    workers = min(len(pair_jobs), worker_cap) if pair_jobs else 1
    if workers > 1 and "fork" in mp.get_all_start_methods():
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
            for rows in ex.map(_eval_pair_worker, pair_jobs):
                comparisons.extend(rows)
    else:
        for job in pair_jobs:
            comparisons.extend(_eval_pair_worker(job))
    pd.DataFrame(comparisons).to_csv(destination / "paired_comparisons.csv", index=False)
    body = ("<!doctype html><html lang='en'><meta charset='utf-8'><title>RiboUnmix v2 QC comparison</title>"
            "<style>body{font:16px/1.6 system-ui;margin:32px;color:#172c42}table{border-collapse:collapse;font-size:13px}"
            "th,td{padding:8px;border-bottom:1px solid #ddd}.scroll{overflow:auto}</style>"
            "<h1>Relative-only v2: frozen quality-score comparison</h1><p>" + html.escape(str(root)) + "</p>"
            "<p>No shared-s head. In predicted_* arms A is predicted without count inputs; normalized_* arms use "
            "the v1 observed replica mean, so their replica-total errors are conditioned on the target. "
            "Scores use training observations only. "
            "These results do not prove removal of common technical bias.</p>"
            + ("<p><strong>SMOKE ONLY: implementation check, not a scientific result.</strong></p>" if plan["smoke_only"] else "")
            + "<h2>Completed experiments (Unstratified Micro-Average)</h2><div class='scroll'>" + summary.to_html() + "</div>"
            + regime_html
            + "<h2>Paired comparisons</h2><p>Positive PCC, Spearman and recall changes favor the first method; "
            "negative RMSE and NLL changes favor it. Intervals resample genes, not training seeds.</p><div class='scroll'>"
            + pd.DataFrame(comparisons).to_html(index=False) + "</div></html>")
    (destination / "report.html").write_text(body)
    print(f"[v2 analysis] {len(frames)} completed tasks -> {destination / 'report.html'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=None, help="Maximum worker processes for multiprocess evaluation")
    args = parser.parse_args()
    analyze(args.run_root.expanduser().resolve(), max_workers=args.workers)
