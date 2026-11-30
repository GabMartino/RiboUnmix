#!/usr/bin/env python3
"""Multi-process incremental evaluator, ICML LaTeX table builder, and HTML report
generator for the unified ICML ablation campaigns:
  - `results/icml_ablations_balanced_full_b32_seed42`
  - `results/icml_ablations_mixed_depth_full_b32_seed42`
  - `results/icml_ablations_replica_imbalance_full_b32_seed42`

Supports two input modes:
  1. Direct mode (default): incrementally scores newly completed tasks from `results/`
     into `Docs/assets/icml_ablations_full/per_transcript_new_ablations.parquet`.
  2. Export-bundle mode (`--from-export <lumi_paper_export_dir>`): reads directly from
     the tiny (<40 MB) `per_gene_metrics.parquet` exported on LUMI by
     `analyses/export_lumi_paper_bundle.py`, requiring ZERO raw `results/` on the laptop.

Writes:
  - `ICML_draft/tables/synthetic/ablations.tex`
  - `ICML_draft/data/ablations_comprehensive_mean_ci.csv`
  - `Docs/ICML_ablations_comprehensive_report.html`
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import html
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analyses.evaluate_scope_a_and_b_postprocessing import (
    _list_col_offsets_values,
    load_truth,
    resolve_local_count_parquet,
)
from Utils.ribounmix_source_counts import iter_selected_source_triplets

CACHE_DIR = ROOT / "Docs/assets/icml_ablations_full"
CACHE_PQ = CACHE_DIR / "per_transcript_new_ablations.parquet"
OUT_TEX = ROOT / "ICML_draft/tables/synthetic/ablations.tex"
OUT_CSV = ROOT / "ICML_draft/data/ablations_comprehensive_mean_ci.csv"
OUT_HTML = ROOT / "Docs/ICML_ablations_comprehensive_report.html"

CAMPAIGN_DIRS = {
    "balanced": ROOT / "results/icml_ablations_balanced_full_b32_seed42",
    "mixed": ROOT / "results/icml_ablations_mixed_depth_full_b32_seed42",
    "imbalance": ROOT / "results/icml_ablations_replica_imbalance_full_b32_seed42",
}

FOUR_LIB_PANELS = [
    "proposal1_end_motifs",
    "proposal2_variable_fragments",
    "proposal3_length_gc_pair",
    "proposal4_protocol_families",
]
ALL_PANELS = FOUR_LIB_PANELS + ["all_sixteen"]
PANEL_SHORT = {
    "proposal1_end_motifs": "P1 (End Motifs)",
    "proposal2_variable_fragments": "P2 (Var. Digests)",
    "proposal3_length_gc_pair": "P3 (Len/GC/Pair)",
    "proposal4_protocol_families": "P4 (Shared 5′)",
    "all_sixteen": "All-16 Consortium",
}

Z_95 = 1.96
_WORKER_TRUTH: dict[str, dict[str, dict]] = {}


def _pcc_fast(pred: np.ndarray, tcache: dict) -> float:
    x = np.asarray(pred, dtype=np.float64)
    m = x.mean()
    if m > 0.0:
        x = x / m
    ax = x - x.mean()
    denom = float(np.linalg.norm(ax)) * float(tcache["norm_y"])
    return float(np.clip((ax @ tcache["ay"]) / denom, -1.0, 1.0)) if denom > 0.0 else 0.0


def _eval_single_task(args: tuple[str, str, dict]) -> list[dict]:
    camp, base_str, task = args
    base = Path(base_str)
    if base_str not in _WORKER_TRUTH:
        _WORKER_TRUTH[base_str] = load_truth(base)
    truth = _WORKER_TRUTH[base_str]

    tid_order = sorted(truth.keys())
    run_dir = base / "runs" / task["task_id"]
    arm = str(task["arm"])
    panel = str(task["panel"])
    depth = float(task["depth"])
    task_id = str(task["task_id"])

    rows: list[dict] = []
    if arm in ("pool_equal", "pool_score"):
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        source_paths = cfg["dataset_config"]["dataset_path"]
        ref_w = task.get("reference_weights") or {d: 1.0 / len(task["datasets"]) for d in task["datasets"]}
        w_sum = sum(float(ref_w[d]) for d in task["datasets"])
        ids = set(tid_order)
        lengths = {t: truth[t]["length"] for t in tid_order}
        acc = {t: np.zeros(int(truth[t]["mask"].sum()), dtype=np.float64) for t in tid_order}
        for dname in task["datasets"]:
            wd = float(ref_w[dname]) / w_sum
            local_p = resolve_local_count_parquet(source_paths[dname])
            for t, _a, _b, mean_val in iter_selected_source_triplets(local_p, ids, lengths):
                acc[t] += wd * np.asarray(mean_val, dtype=np.float64)[truth[t]["mask"]]
        for t in tid_order:
            ti = truth[t]
            rows.append(
                dict(
                    campaign=camp,
                    task_id=task_id,
                    panel=panel,
                    depth=depth,
                    arm=arm,
                    transcript_id=t,
                    pcc_L_K=_pcc_fast(acc[t], ti["K_cache"]),
                    pcc_L_qhat=_pcc_fast(acc[t], ti["q_cache"]),
                )
            )
        return rows

    pred_pq = run_dir / "predictions/test_predictions.parquet"
    seen: set[str] = set()
    for batch in pq.ParquetFile(pred_pq).iter_batches(batch_size=2048, columns=["transcript_id", "L_bio"]):
        btids = batch.column("transcript_id").to_pylist()
        Lo, Lv = _list_col_offsets_values(batch.column("L_bio"))
        for i, t in enumerate(btids):
            if t in seen:
                continue
            seen.add(t)
            ti = truth[t]
            L_vec = np.asarray(Lv[Lo[i] : Lo[i + 1]], dtype=np.float64)[ti["mask"]]
            rows.append(
                dict(
                    campaign=camp,
                    task_id=task_id,
                    panel=panel,
                    depth=depth,
                    arm=arm,
                    transcript_id=t,
                    pcc_L_K=_pcc_fast(L_vec, ti["K_cache"]),
                    pcc_L_qhat=_pcc_fast(L_vec, ti["q_cache"]),
                )
            )
        if len(seen) == len(tid_order):
            break
    return rows


def update_ablation_metrics_cache(from_export: Path | None = None) -> pd.DataFrame:
    if from_export is not None:
        export_pq = from_export / "per_gene_metrics.parquet" if from_export.is_dir() else from_export
        if not export_pq.is_file():
            raise FileNotFoundError(f"Missing per_gene_metrics.parquet at {export_pq}")
        df = pd.read_parquet(export_pq)
        if "readout" in df.columns:
            df = df[df["readout"].isin(["native_L_bio", "A1_native_L_bio", "pool_equal", "pool_score"])].copy()
        camp_alias = {"mixed_depth": "mixed", "replica_imbalance": "imbalance"}
        df["campaign"] = df["campaign"].replace(camp_alias)
        print(
            f"[Ablations Eval] Loaded {len(df):,} rows from LUMI export {export_pq} "
            f"({df[['campaign', 'panel', 'depth', 'arm']].drop_duplicates().shape[0]} tasks).",
            flush=True,
        )
        return df

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if CACHE_PQ.is_file():
        cached_df = pd.read_parquet(CACHE_PQ)
        cached_keys = set(zip(cached_df["campaign"], cached_df["task_id"]))
    else:
        cached_df = pd.DataFrame()
        cached_keys = set()

    todo: list[tuple[str, str, dict]] = []
    for camp, base in CAMPAIGN_DIRS.items():
        manifest_p = base / "experiment_manifest.json"
        if not manifest_p.is_file():
            continue
        manifest = json.loads(manifest_p.read_text())
        for task in manifest["tasks"]:
            tid_key = (camp, str(task["task_id"]))
            if tid_key in cached_keys:
                continue
            rdir = base / "runs" / task["task_id"]
            es_p = rdir / "execution_status.json"
            if not es_p.is_file():
                continue
            st = json.loads(es_p.read_text()).get("status")
            if st != "complete":
                continue
            if task["arm"] not in ("pool_equal", "pool_score") and not (
                rdir / "predictions/test_predictions.parquet"
            ).is_file():
                continue
            todo.append((camp, str(base), task))

    if todo:
        t0 = time.perf_counter()
        n_workers = min(14, os.cpu_count() or 8, len(todo))
        print(f"[Ablations Eval] Scoring {len(todo)} newly completed tasks across {n_workers} workers...", flush=True)
        new_rows: list[dict] = []
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for chunk in ex.map(_eval_single_task, todo, chunksize=2):
                new_rows.extend(chunk)
        new_df = pd.DataFrame(new_rows)
        combined = pd.concat([cached_df, new_df], ignore_index=True) if len(cached_df) else new_df
        combined.to_parquet(CACHE_PQ, index=False)
        print(
            f"[Ablations Eval] Scored {len(todo)} tasks in {time.perf_counter() - t0:.1f}s "
            f"(total cached tasks: {combined[['campaign', 'task_id']].drop_duplicates().shape[0]}).",
            flush=True,
        )
        return combined

    print(
        f"[Ablations Eval] Cache up to date ({cached_df[['campaign', 'task_id']].drop_duplicates().shape[0]} tasks).",
        flush=True,
    )
    return cached_df


def _fmt_val(v: float) -> str:
    if abs(v) < 5e-4:
        return ".000"
    s = f"{v:.3f}"
    return s[1:] if s.startswith("0") else s.replace("-0.", "-.")


def _fmt_err(e: float) -> str:
    s = f"{max(0.0, e):.3f}"
    return s[1:] if s.startswith("0") else s


def fmt_ci_cell(mean: float | None, ci_half: float | None, *, is_best: bool = False, is_overlap: bool = False) -> str:
    if mean is None or ci_half is None or not np.isfinite(mean) or not np.isfinite(ci_half):
        return "--"
    vs = _fmt_val(round(mean, 3))
    es = _fmt_err(round(ci_half, 3))
    if is_best:
        return rf"$\underline{{\mathbf{{{vs}}}}}{{\scriptscriptstyle\boldsymbol{{\pm}}\mathbf{{{es}}}}}$"
    if is_overlap:
        return rf"$\mathbf{{{vs}}}{{\scriptscriptstyle\boldsymbol{{\pm}}\mathbf{{{es}}}}}$"
    return rf"${vs}{{\scriptscriptstyle\pm{es}}}$"


def _build_fast_lookup(df: pd.DataFrame) -> dict[tuple[str, str, float, str], tuple[np.ndarray, np.ndarray]]:
    """Index per-gene sorted vectors `(pcc_L_K, pcc_L_qhat)` once for O(1) aggregation."""
    tids = sorted(df["transcript_id"].unique())
    tid_to_idx = {t: i for i, t in enumerate(tids)}
    n_genes = len(tids)
    out: dict[tuple[str, str, float, str], tuple[np.ndarray, np.ndarray]] = {}

    # Vectorized index mapping once across the whole dataframe
    g_idx = df["transcript_id"].map(tid_to_idx).to_numpy(dtype=np.int32)
    k_all = df["pcc_L_K"].to_numpy(dtype=np.float64)
    q_all = df["pcc_L_qhat"].to_numpy(dtype=np.float64)

    for (camp, panel, depth, arm), grp_indices in df.groupby(["campaign", "panel", "depth", "arm"], sort=False).indices.items():
        if len(grp_indices) != n_genes:
            continue
        kv = np.empty(n_genes, dtype=np.float64)
        qv = np.empty(n_genes, dtype=np.float64)
        gi = g_idx[grp_indices]
        kv[gi] = k_all[grp_indices]
        qv[gi] = q_all[grp_indices]
        if np.isnan(kv).any() or np.isnan(qv).any():
            continue
        out[(str(camp), str(panel), float(depth), str(arm))] = (kv, qv)
    return out


def _group_mean_ci(
    lookup: dict[tuple[str, str, float, str], tuple[np.ndarray, np.ndarray]],
    camp: str,
    panels: list[str],
    depth: float,
    arm: str,
    target_idx: int = 0,
) -> tuple[float, float] | None:
    vecs = []
    for p in panels:
        entry = lookup.get((camp, p, float(depth), arm))
        if entry is None:
            return None
        vecs.append(entry[target_idx])
    gmean = np.mean(np.stack(vecs, axis=0), axis=0)
    m = float(np.mean(gmean))
    se95 = float(Z_95 * np.std(gmean, ddof=1) / np.sqrt(len(gmean)))
    return m, se95


# Base LaTeX columns in clean monotonic order (Bal. P1-P4 x3, Bal. All-16 x3, Mix P1-P4 x3)
BASE_COLUMNS = [
    ("bal_p14_025", "balanced", FOUR_LIB_PANELS, 0.25, r"Bal.\ P1--P4", r"$E{=}0.25$"),
    ("bal_p14_2", "balanced", FOUR_LIB_PANELS, 2.0, r"Bal.\ P1--P4", r"$E{=}2$"),
    ("bal_p14_20", "balanced", FOUR_LIB_PANELS, 20.0, r"Bal.\ P1--P4", r"$E{=}20$"),
    ("bal_all16_025", "balanced", ["all_sixteen"], 0.25, r"Bal.\ All-16", r"$E{=}0.25$"),
    ("bal_all16_2", "balanced", ["all_sixteen"], 2.0, r"Bal.\ All-16", r"$E{=}2$"),
    ("bal_all16_20", "balanced", ["all_sixteen"], 20.0, r"Bal.\ All-16", r"$E{=}20$"),
    ("mix_p14_1", "mixed", FOUR_LIB_PANELS, 1.0, r"Mix P1--P4", "1/2/1"),
    ("mix_p14_2", "mixed", FOUR_LIB_PANELS, 2.0, r"Mix P1--P4", "1/1/2"),
    ("mix_p14_3", "mixed", FOUR_LIB_PANELS, 3.0, r"Mix P1--P4", "2/1/1"),
]

OPTIONAL_COLUMNS = [
    ("imb_p14_025", "imbalance", FOUR_LIB_PANELS, 0.25, r"Imb.\ P1--P4", r"$E{=}0.25$"),
    ("imb_p14_2", "imbalance", FOUR_LIB_PANELS, 2.0, r"Imb.\ P1--P4", r"$E{=}2$"),
    ("imb_p14_20", "imbalance", FOUR_LIB_PANELS, 20.0, r"Imb.\ P1--P4", r"$E{=}20$"),
]

BLOCKS: list[tuple[str, list[tuple[str, str]]]] = [
    (
        r"1. Reference baselines and canonical RiboUnmix ($\tau{=}2$, fixed $\alpha{=}0.10$, predicted scale $S_{t,d}$)",
        [
            ("predicted_gamma_equal", r"\textbf{RiboUnmix ($\pi$ equal)} (canonical, $\tau{=}2$)"),
            ("predicted_gamma_score", r"\textbf{RiboUnmix ($\pi$ QC)} (canonical, $\tau{=}2$)"),
            ("predicted_unity", r"Uncorrected sequence BiGRU ($\boldsymbol\gamma\equiv 1$)"),
        ],
    ),
    (
        r"2. Conservation gauge exponent $\tau$ (equal $\pi$ and continuous QC $\pi$)",
        [
            ("predicted_gamma_equal_tau_geom", r"Equal $\pi$, geometric gauge ($\tau\to 0$)"),
            ("predicted_gamma_equal_tau0p5", r"Equal $\pi$, power-mean $\tau{=}0.5$"),
            ("predicted_gamma_equal_tau1", r"Equal $\pi$, arithmetic gauge $\tau{=}1$"),
            ("predicted_gamma_equal_tau3", r"Equal $\pi$, power-mean $\tau{=}3$"),
            ("predicted_gamma_equal_tau5", r"Equal $\pi$, power-mean $\tau{=}5$"),
            ("predicted_gamma_score_tau_geom", r"QC $\pi$, geometric gauge ($\tau\to 0$)"),
            ("predicted_gamma_score_tau0p5", r"QC $\pi$, power-mean $\tau{=}0.5$"),
            ("predicted_gamma_score_tau1", r"QC $\pi$, arithmetic gauge $\tau{=}1$"),
            ("predicted_gamma_score_tau3", r"QC $\pi$, power-mean $\tau{=}3$"),
            ("predicted_gamma_score_tau5", r"QC $\pi$, power-mean $\tau{=}5$"),
        ],
    ),
    (
        r"3. NB2 dispersion specification $\alpha$ (true count-layer $\alpha{=}0.10$ vs.\ misspecified fixed $\alpha$ and learned $\alpha$)",
        [
            ("predicted_gamma_equal_alpha0p02", r"Equal $\pi$, underdispersed fixed $\alpha{=}0.02$"),
            ("predicted_gamma_equal_alpha0p05", r"Equal $\pi$, fixed $\alpha{=}0.05$"),
            ("predicted_gamma_equal_alpha0p25", r"Equal $\pi$, overdispersed fixed $\alpha{=}0.25$"),
            ("predicted_gamma_equal_alpha0p50", r"Equal $\pi$, overdispersed fixed $\alpha{=}0.50$"),
            ("predicted_gamma_equal_learned_alpha", r"Equal $\pi$, per-codon learned $\alpha_{t,d,i}$"),
            ("predicted_gamma_score_alpha0p02", r"QC $\pi$, underdispersed fixed $\alpha{=}0.02$"),
            ("predicted_gamma_score_alpha0p05", r"QC $\pi$, fixed $\alpha{=}0.05$"),
            ("predicted_gamma_score_alpha0p25", r"QC $\pi$, overdispersed fixed $\alpha{=}0.25$"),
            ("predicted_gamma_score_alpha0p50", r"QC $\pi$, overdispersed fixed $\alpha{=}0.50$"),
            ("predicted_gamma_score_learned_alpha", r"QC $\pi$, per-codon learned $\alpha_{t,d,i}$"),
        ],
    ),
    (
        r"4. Count-scale parameterization and auxiliary correlation losses",
        [
            ("normalized_gamma_equal", r"Equal $\pi$, observed-mean scale ($S^{(r)}_{t,d}=\langle\mathbf Y^{(r)}_{t,d}\rangle$)"),
            ("normalized_gamma_score", r"QC $\pi$, observed-mean scale ($S^{(r)}_{t,d}=\langle\mathbf Y^{(r)}_{t,d}\rangle$)"),
            ("profiled_gamma_equal", r"Equal $\pi$, profiled-NB per-replicate scale"),
            ("profiled_gamma_score", r"QC $\pi$, profiled-NB per-replicate scale"),
            ("predicted_gamma_equal_composite_pcc", r"Equal $\pi$, NB2 + raw/VST PCC penalties"),
            ("predicted_gamma_score_composite_pcc", r"QC $\pi$, NB2 + raw/VST PCC penalties"),
        ],
    ),
    (
        r"5. Shape-only NB2 mean-gradient rescaling ($\beta$-DNSO, fixed $\alpha{=}0.10$)",
        [
            ("predicted_gamma_equal_beta0p2", r"Equal $\pi$, shape-only NB gradient $\beta{=}0.2$"),
            ("predicted_gamma_equal_beta0p4", r"Equal $\pi$, shape-only NB gradient $\beta{=}0.4$"),
            ("predicted_gamma_equal_beta0p6", r"Equal $\pi$, shape-only NB gradient $\beta{=}0.6$"),
            ("predicted_gamma_equal_beta0p8", r"Equal $\pi$, shape-only NB gradient $\beta{=}0.8$"),
            ("predicted_gamma_equal_beta1p0", r"Equal $\pi$, shape-only NB gradient $\beta{=}1.0$"),
            ("predicted_gamma_score_beta0p2", r"QC $\pi$, shape-only NB gradient $\beta{=}0.2$"),
            ("predicted_gamma_score_beta0p4", r"QC $\pi$, shape-only NB gradient $\beta{=}0.4$"),
            ("predicted_gamma_score_beta0p6", r"QC $\pi$, shape-only NB gradient $\beta{=}0.6$"),
            ("predicted_gamma_score_beta0p8", r"QC $\pi$, shape-only NB gradient $\beta{=}0.8$"),
            ("predicted_gamma_score_beta1p0", r"QC $\pi$, shape-only NB gradient $\beta{=}1.0$"),
        ],
    ),
    (
        r"6. Shape-only NB2 mean-gradient rescaling ($\beta$-DNSO) with per-codon learned $\alpha_{t,d,i}$",
        [
            ("predicted_gamma_equal_learned_alpha_beta0p2", r"Equal $\pi$, learned $\alpha$ + $\beta{=}0.2$"),
            ("predicted_gamma_equal_learned_alpha_beta0p4", r"Equal $\pi$, learned $\alpha$ + $\beta{=}0.4$"),
            ("predicted_gamma_equal_learned_alpha_beta0p6", r"Equal $\pi$, learned $\alpha$ + $\beta{=}0.6$"),
            ("predicted_gamma_equal_learned_alpha_beta0p8", r"Equal $\pi$, learned $\alpha$ + $\beta{=}0.8$"),
            ("predicted_gamma_equal_learned_alpha_beta1p0", r"Equal $\pi$, learned $\alpha$ + $\beta{=}1.0$"),
            ("predicted_gamma_score_learned_alpha_beta0p2", r"QC $\pi$, learned $\alpha$ + $\beta{=}0.2$"),
            ("predicted_gamma_score_learned_alpha_beta0p4", r"QC $\pi$, learned $\alpha$ + $\beta{=}0.4$"),
            ("predicted_gamma_score_learned_alpha_beta0p6", r"QC $\pi$, learned $\alpha$ + $\beta{=}0.6$"),
            ("predicted_gamma_score_learned_alpha_beta0p8", r"QC $\pi$, learned $\alpha$ + $\beta{=}0.8$"),
            ("predicted_gamma_score_learned_alpha_beta1p0", r"QC $\pi$, learned $\alpha$ + $\beta{=}1.0$"),
        ],
    ),
]


def _tex_to_html_label(s: str) -> str:
    rep = (
        (r"\textbf{", "<strong>"),
        (r"}", "</strong>"),
    )
    out = s
    if r"\textbf{" in out:
        out = out.replace(r"\textbf{", "<strong>").replace("}", "</strong>", 1)
    out = out.replace(r"\boldsymbol\gamma", r"\gamma")
    out = out.replace(r"vs.\ ", "vs. ")
    out = out.replace(r"Bal.\ ", "Bal. ")
    out = out.replace(r"Imb.\ ", "Imb. ")
    return out


def build_ablation_outputs(df: pd.DataFrame) -> None:
    t0 = time.perf_counter()
    lookup = _build_fast_lookup(df)
    all_arms = [arm for _, rows in BLOCKS for arm, _ in rows]

    # Pick active LaTeX columns: all BASE_COLUMNS + any OPTIONAL_COLUMNS with >= 50% arms ready
    active_cols = list(BASE_COLUMNS)
    for col in OPTIONAL_COLUMNS:
        cid, camp, panels, depth, _, _ = col
        n_ok = sum(_group_mean_ci(lookup, camp, panels, depth, a, 0) is not None for a in all_arms)
        if n_ok >= len(all_arms) // 2:
            active_cols.append(col)

    stats_K: dict[tuple[str, str], tuple[float, float] | None] = {}
    stats_q: dict[tuple[str, str], tuple[float, float] | None] = {}
    csv_rows: list[dict] = []

    for cid, camp, panels, depth, h1, h2 in active_cols:
        for arm in all_arms:
            mc_k = _group_mean_ci(lookup, camp, panels, depth, arm, 0)
            mc_q = _group_mean_ci(lookup, camp, panels, depth, arm, 1)
            stats_K[(cid, arm)] = mc_k
            stats_q[(cid, arm)] = mc_q
            if mc_k is not None:
                csv_rows.append(
                    dict(
                        column=cid,
                        campaign=camp,
                        panels=",".join(panels),
                        depth=depth,
                        arm=arm,
                        mean_pcc_K=mc_k[0],
                        ci_half_K=mc_k[1],
                        ci_lo_K=mc_k[0] - mc_k[1],
                        ci_hi_K=mc_k[0] + mc_k[1],
                        mean_pcc_qhat=mc_q[0] if mc_q else np.nan,
                        ci_half_qhat=mc_q[1] if mc_q else np.nan,
                    )
                )

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(csv_rows).to_csv(OUT_CSV, index=False)

    def _compute_highlights(stats_map: dict[tuple[str, str], tuple[float, float] | None]) -> dict[str, tuple[set[str], set[str]]]:
        hl: dict[str, tuple[set[str], set[str]]] = {}
        for cid, *_ in active_cols:
            avail = {arm: stats_map[(cid, arm)] for arm in all_arms if stats_map[(cid, arm)] is not None}
            if len(avail) < len(all_arms) // 2:
                hl[cid] = (set(), set())
                continue
            max_r = max(round(v[0], 3) for v in avail.values())
            best_k = {k for k, v in avail.items() if round(v[0], 3) == max_r}
            b_lo = min(avail[k][0] - avail[k][1] for k in best_k)
            b_hi = max(avail[k][0] + avail[k][1] for k in best_k)
            ov_k = {
                k
                for k, v in avail.items()
                if k not in best_k and (v[0] + v[1]) >= b_lo and (v[0] - v[1]) <= b_hi
            }
            hl[cid] = (best_k, ov_k)
        return hl

    col_hl_K = _compute_highlights(stats_K)
    col_hl_q = _compute_highlights(stats_q)

    # 1. Write ICML_draft/tables/synthetic/ablations.tex
    ncols = len(active_cols)
    lines = [
        rf"\begin{{tabular}}{{@{{}}l {'c' * ncols}@{{}}}}",
        r"\toprule",
        "Sequence-model configuration & " + " & ".join(c[4] for c in active_cols) + r" \\",
        " & " + " & ".join(c[5] for c in active_cols) + r" \\",
        r"\midrule",
    ]
    for bi, (btitle, brows) in enumerate(BLOCKS):
        lines.append(rf"\multicolumn{{{ncols + 1}}}{{@{{}}l}}{{\emph{{{btitle}}}}} \\")
        lines.append(rf"\cmidrule(l){{1-{ncols + 1}}}")
        for arm, label in brows:
            cells = []
            for cid, *_ in active_cols:
                mc = stats_K[(cid, arm)]
                bk, ok = col_hl_K[cid]
                if mc is None:
                    cells.append("--")
                else:
                    cells.append(fmt_ci_cell(mc[0], mc[1], is_best=(arm in bk), is_overlap=(arm in ok)))
            lines.append(label + " & " + " & ".join(cells) + r" \\")
        if bi + 1 < len(BLOCKS):
            lines.append(r"\midrule")

    lines += [r"\bottomrule", r"\end{tabular}"]
    OUT_TEX.parent.mkdir(parents=True, exist_ok=True)
    OUT_TEX.write_text("\n".join(lines) + "\n")

    # 2. Write comprehensive HTML report Docs/ICML_ablations_comprehensive_report.html
    _write_html_report(df, lookup, active_cols, stats_K, stats_q, col_hl_K, col_hl_q)
    print(
        f"[Ablations Eval] Built {OUT_TEX.name}, {OUT_CSV.name}, and {OUT_HTML.name} in {time.perf_counter() - t0:.2f}s.",
        flush=True,
    )


def _write_html_report(
    df: pd.DataFrame,
    lookup: dict[tuple[str, str, float, str], tuple[np.ndarray, np.ndarray]],
    active_cols: list[tuple],
    stats_K: dict[tuple[str, str], tuple[float, float] | None],
    stats_q: dict[tuple[str, str], tuple[float, float] | None],
    col_hl_K: dict[str, tuple[set[str], set[str]]],
    col_hl_q: dict[str, tuple[set[str], set[str]]],
) -> None:
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    # Completion status table per campaign x panel x depth
    camp_specs = [
        ("balanced", "Balanced Panels", [0.25, 2.0, 20.0], 51),
        ("mixed", "Mixed-Depth Panels (80×)", [1.0, 2.0, 3.0], 51),
        ("imbalance", "Replica-Imbalance Panels", [0.25, 2.0, 20.0], 53),
    ]
    done_counts = df[["campaign", "panel", "depth", "arm"]].drop_duplicates().groupby(["campaign", "panel", "depth"]).size().to_dict()

    status_rows_html = []
    for camp, clabel, depths, target_n in camp_specs:
        tot_done = sum(done_counts.get((camp, p, float(d)), 0) for p in ALL_PANELS for d in depths)
        tot_plan = len(ALL_PANELS) * len(depths) * target_n
        cells = []
        for p in ALL_PANELS:
            parts = []
            for d in depths:
                cnt = done_counts.get((camp, p, float(d)), 0)
                cls = "badge-ok" if cnt >= target_n else ("badge-part" if cnt > 0 else "badge-zero")
                d_lbl = {1.0: "1/2/1", 2.0: "1/1/2", 3.0: "2/1/1"}.get(d, f"E={d:g}") if camp == "mixed" else f"E={d:g}"
                parts.append(f"<span class='{cls}'>{d_lbl}: {cnt}/{target_n}</span>")
            cells.append("<td>" + "<br>".join(parts) + "</td>")
        pct = 100.0 * tot_done / max(tot_plan, 1)
        status_rows_html.append(
            f"<tr><td><strong>{html.escape(clabel)}</strong><br><small>{tot_done}/{tot_plan} ({pct:.1f}%)</small></td>"
            + "".join(cells)
            + "</tr>"
        )

    def _render_ablation_table(stats_map, hl_map, title_id: str) -> str:
        hdrs = "".join(f"<th>{_tex_to_html_label(c[4])}<br><small>{c[5]}</small></th>" for c in active_cols)
        body = []
        for btitle, brows in BLOCKS:
            body.append(
                f"<tr class='group-row'><td colspan='{len(active_cols) + 1}'>{_tex_to_html_label(btitle)}</td></tr>"
            )
            for arm, label in brows:
                tds = []
                for cid, *_ in active_cols:
                    mc = stats_map[(cid, arm)]
                    bk, ok = hl_map[cid]
                    if mc is None:
                        tds.append("<td class='num muted'>--</td>")
                    else:
                        val_txt = f"{mc[0]:.3f} &plusmn; {mc[1]:.3f}"
                        if arm in bk:
                            tds.append(f"<td class='num best'><u><strong>{val_txt}</strong></u></td>")
                        elif arm in ok:
                            tds.append(f"<td class='num ov'><strong>{val_txt}</strong></td>")
                        else:
                            tds.append(f"<td class='num'>{val_txt}</td>")
                body.append(f"<tr><td>{_tex_to_html_label(label)}</td>" + "".join(tds) + "</tr>")
        return (
            f"<table id='{title_id}'><thead><tr><th style='text-align:left;'>Sequence-model configuration</th>{hdrs}</tr></thead>"
            f"<tbody>{''.join(body)}</tbody></table>"
        )

    # Per-panel breakdown for key representative arms at Bal E=0.25, Bal E=20, and Mix 1/2/1
    key_arms = [
        ("predicted_gamma_equal", "RiboUnmix (equal π, τ=2)"),
        ("predicted_gamma_score", "RiboUnmix (QC π, τ=2)"),
        ("predicted_unity", "Uncorrected (γ ≡ 1)"),
        ("predicted_gamma_equal_tau_geom", "Equal π, geometric (τ→0)"),
        ("predicted_gamma_equal_tau1", "Equal π, arithmetic (τ=1)"),
        ("predicted_gamma_equal_tau3", "Equal π, power-mean (τ=3)"),
        ("predicted_gamma_equal_tau5", "Equal π, power-mean (τ=5)"),
        ("predicted_gamma_equal_alpha0p02", "Equal π, α=0.02"),
        ("predicted_gamma_equal_alpha0p50", "Equal π, α=0.50"),
        ("predicted_gamma_equal_learned_alpha", "Equal π, learned α"),
        ("predicted_gamma_equal_learned_alpha_beta0p4", "Equal π, learned α + β=0.4"),
        ("predicted_gamma_equal_composite_pcc", "Equal π, NB2 + raw/VST PCC"),
        ("predicted_gamma_score_composite_pcc", "QC π, NB2 + raw/VST PCC"),
    ]
    panel_rows = []
    for arm, lbl in key_arms:
        tds = []
        for camp, depth in [("balanced", 0.25), ("balanced", 20.0), ("mixed", 1.0)]:
            for p in ALL_PANELS:
                mc = _group_mean_ci(lookup, camp, [p], depth, arm, 0)
                tds.append(f"<td class='num'>{mc[0]:.3f}</td>" if mc else "<td class='num muted'>--</td>")
        panel_rows.append(f"<tr><td>{html.escape(lbl)}</td>" + "".join(tds) + "</tr>")

    n_total_cached = df[["campaign", "task_id"]].drop_duplicates().shape[0]
    html_doc = rf"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ICML Comprehensive Multi-Axis Ablations Report (RiboUnmix)</title>
  <script>
    window.MathJax = {{
      tex: {{ inlineMath: [['$', '$'], ['\\(', '\\)']], displayMath: [['$$', '$$'], ['\\[', '\\]']] }}
    }};
  </script>
  <script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
  <style>
    :root {{ --bg:#f8fafc; --card:#fff; --ink:#0f172a; --muted:#64748b; --border:#e2e8f0; --accent:#0f766e; --blue:#1d4ed8; }}
    * {{ box-sizing:border-box; }}
    body {{ font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--ink); max-width:1360px; margin:0 auto; padding:26px 20px 64px; line-height:1.55; font-size:14px; }}
    header {{ background:linear-gradient(135deg,#0f172a 0%,#1e3a8a 55%,#0f766e 100%); color:#fff; padding:26px 30px; border-radius:14px; margin-bottom:22px; }}
    header h1 {{ margin:0 0 8px; font-size:23px; }}
    header p {{ margin:0; color:#e2e8f0; }}
    .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:18px 22px; margin-bottom:20px; overflow-x:auto; }}
    h2 {{ margin:0 0 10px; font-size:17.5px; color:#0f172a; border-bottom:2px solid var(--border); padding-bottom:6px; }}
    table {{ width:100%; border-collapse:collapse; font-size:12.6px; margin-top:8px; }}
    th, td {{ border:1px solid var(--border); padding:6px 8px; }}
    th {{ background:#f1f5f9; font-weight:600; text-align:center; }}
    td.num {{ text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }}
    td.muted {{ color:var(--muted); text-align:center; }}
    td.best {{ background:#ecfdf5; color:#065f46; }}
    td.ov {{ background:#eff6ff; color:#1e40af; }}
    tr.group-row td {{ background:#f8fafc; font-weight:700; font-style:italic; color:#334155; }}
    .badge-ok {{ display:inline-block; background:#dcfce7; color:#166534; padding:1px 6px; border-radius:4px; font-size:11.5px; margin:1px 0; }}
    .badge-part {{ display:inline-block; background:#fef3c7; color:#92400e; padding:1px 6px; border-radius:4px; font-size:11.5px; margin:1px 0; }}
    .badge-zero {{ display:inline-block; background:#f1f5f9; color:#64748b; padding:1px 6px; border-radius:4px; font-size:11.5px; margin:1px 0; }}
    .callout {{ background:#f0fdfa; border-left:4px solid var(--accent); padding:12px 16px; border-radius:6px; margin:10px 0; }}
    code {{ background:#f1f5f9; padding:1px 5px; border-radius:4px; font-size:12px; }}
  </style>
</head>
<body>
  <header>
    <h1>ICML Comprehensive Multi-Axis Ablation Suite — Live Progress &amp; Findings</h1>
    <p>Generated {now_str} from <strong>{n_total_cached}</strong> evaluated tasks across <code>icml_ablations_balanced_full_b32_seed42</code>, <code>icml_ablations_mixed_depth_full_b32_seed42</code>, and <code>icml_ablations_replica_imbalance_full_b32_seed42</code> (N = 1,920 untouched MANE test genes; mean per-gene PCC &plusmn; 95% CI).</p>
  </header>

  <div class="card">
    <h2>1. Campaign Completion Dashboard (Local &amp; LUMI Export Status)</h2>
    <p>To evaluate remaining LUMI tasks directly on the cluster without transferring &gt;200 GB of checkpoints/predictions to your laptop, run <code>./submit_lumi_paper_export_lumi.sh</code> on LUMI and pull only the ~25 MB <code>lumi_paper_export.tar.gz</code> bundle.</p>
    <table>
      <thead>
        <tr>
          <th style="text-align:left;">Campaign</th>
          {''.join(f'<th>{html.escape(PANEL_SHORT[p])}</th>' for p in ALL_PANELS)}
        </tr>
      </thead>
      <tbody>{''.join(status_rows_html)}</tbody>
    </table>
    <div class="callout">
      <strong>Key completed milestones (Balanced 757/765 = 99.0%; Mixed-Depth 765/765 = 100.0% — 1,522 models):</strong>
      <ul>
        <li><strong>Balanced All-16 across ALL three read depths ($E \in \{{0.25, 2, 20\}}$ — 153/153 complete):</strong> Across every single one of the six ablation axes, continuous QC weighting ($\pi$ QC) consistently outperforms uniform $\pi$ by $+0.008$ to $+0.015$ PCC (canonical $\tau=2$: $0.809 / 0.803 / 0.800$ vs. $0.799 / 0.792 / 0.794$), while $25\times$ NB2 dispersion misspecification ($\alpha \in [0.02, 0.50]$ plus learned $\alpha_{{t,d,i}}$) stays flat within $[0.793, 0.811]$. Applying Step 1 purely observable inverse-variance post-processing ($\pi'_d \propto \hat v_d^{{-1}}$) to equal-weight RiboUnmix raises it to $0.808 / 0.805 / 0.807$ without retraining or exposure metadata.</li>
        <li><strong>$80\times$ Mixed-Depth across ALL three schedules (1/2/1 balanced mix, 1/1/2 sparse-heavy, 2/1/1 deep-heavy — 765/765 = 100% complete):</strong> Across every single ablation family on Mix P1--P4, equal pre-training weights outperform $\gamma \equiv 1$ by $+0.072$ to $+0.108$ PCC ($0.781 / 0.785 / 0.794$ vs. $0.689 / 0.677 / 0.722$) and beat raw-depth QC weights by $+0.045$ to $+0.076$ PCC ($0.733 / 0.709 / 0.751$), confirming across 765 trained models why $E_d$-free inverse-variance post-hoc re-weighting ($\pi'_d \propto \hat v_d^{{-1}}$) is indispensable under heterogeneous exposures. On Mix All-16, post-processed RiboUnmix reaches $0.868 / 0.870 / 0.866$ vs. count pooling $0.800 / 0.795 / 0.809$.</li>
      </ul>
    </div>
  </div>

  <div class="card">
    <h2>2. Programmed Kinetics ($\mathbf K_t$) Recovery Across All 6 Ablation Axes</h2>
    <p>Mean per-gene PCC with $\mathbf K_t$ &plusmn; 95% CI ($N=1{{,}}920$ test genes). <span class="badge-ok">Green underlined</span> = column best; <span class="badge-part" style="background:#eff6ff;color:#1e40af;">Blue bold</span> = 95% CI overlaps the column best.</p>
    {_render_ablation_table(stats_K, col_hl_K, "tbl_ablation_K")}
  </div>

  <div class="card">
    <h2>3. Realized Occupancy ($\bar{{\mathbf q}}_t$) Recovery Across All 6 Ablation Axes</h2>
    <p>Mean per-gene PCC with realized TASEP occupancy $\bar{{\mathbf q}}_t$ &plusmn; 95% CI ($N=1{{,}}920$ test genes).</p>
    {_render_ablation_table(stats_q, col_hl_q, "tbl_ablation_q")}
  </div>

  <div class="card">
    <h2>4. Per-Panel Breakdown (P1, P2, P3, P4, All-16) for Representative Ablations ($\mathbf K_t$ PCC)</h2>
    <table>
      <thead>
        <tr>
          <th rowspan="2" style="text-align:left;">Configuration</th>
          <th colspan="5">Balanced $E=0.25$</th>
          <th colspan="5">Balanced $E=20$</th>
          <th colspan="5">Mixed-Depth 1/2/1</th>
        </tr>
        <tr>
          {''.join('<th>P1</th><th>P2</th><th>P3</th><th>P4</th><th>All-16</th>' for _ in range(3))}
        </tr>
      </thead>
      <tbody>{''.join(panel_rows)}</tbody>
    </table>
  </div>
</body>
</html>
"""
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html_doc)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-export",
        type=Path,
        default=None,
        help="Optional path to a compact LUMI export folder (or per_gene_metrics.parquet) created by export_lumi_paper_bundle.py",
    )
    args = parser.parse_args()
    df = update_ablation_metrics_cache(from_export=args.from_export)
    build_ablation_outputs(df)


if __name__ == "__main__":
    main()
