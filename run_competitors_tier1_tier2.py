#!/usr/bin/env python3
"""Prepare, run, and analyze Tier 1 & Tier 2 External Competitor Baselines
(Choros, Choros->BiGRU, Codon-ComBat, Riboclette-Cond, Riboformer) on the
frozen Realistic TASEP Capture Benchmark, writing strictly to `results_competitors/`.

Supports both local GPU/CPU execution and 8-GCD-per-node LUMI-G SLURM array runs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

for _env_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import numpy as np
import pandas as pd
import torch
import yaml

from Models.Competitors import (
    ChorosFitResult,
    fit_choros_glm,
    fit_codon_combat_glm,
    load_cell_bundle,
    load_evaluation_truth,
    predict_choros_glm_readouts,
    predict_codon_combat_readouts,
    train_and_predict_choros_to_bigru,
    train_and_predict_riboclette_cond,
    train_and_predict_riboformer,
)
from Models.Competitors.common import evaluate_predictions_dict

ROOT = Path(__file__).resolve().parent
DEFAULT_DESIGN = ROOT / "config/experiment_designs/competitors_tier1_tier2_tasep.yaml"
DEFAULT_OUTPUT_ROOT = ROOT / "results_competitors"

REQUIRED_PREPARED_FILES = (
    "folds.json",
    "sequences.parquet",
    "quality_scores.tsv",
    "evaluation_truth.parquet",
)


def _depth_tag(depth: float) -> str:
    return str(float(depth)).rstrip("0").rstrip(".").replace(".", "p")


def _build_task_manifest(design: dict[str, Any]) -> list[dict[str, Any]]:
    """Build portable, host-independent task entries using relative `run_rel_dir` paths."""
    core9_set = {
        (c["campaign"], c["panel"], float(c["depth"]))
        for c in design.get("core9_cells", [])
    }
    methods_cfg: dict[str, dict[str, Any]] = design["methods"]
    tasks: list[dict[str, Any]] = []
    idx = 0
    for campaign, cinfo in design["campaigns"].items():
        for panel in design["panels"]:
            for depth in cinfo["depths"]:
                d_val = float(depth)
                is_core9 = (campaign, panel, d_val) in core9_set
                cell_id = f"{campaign}__{panel}__E{_depth_tag(d_val)}"
                for method_name, mcfg in methods_cfg.items():
                    task_id = f"{cell_id}__{method_name}"
                    tasks.append({
                        "index": idx,
                        "task_id": task_id,
                        "cell_id": cell_id,
                        "campaign": campaign,
                        "panel": panel,
                        "depth": d_val,
                        "method": method_name,
                        "tier": int(mcfg["tier"]),
                        "is_core9": is_core9,
                        "run_rel_dir": f"runs/{campaign}/{cell_id}/{method_name}",
                    })
                    idx += 1
    return tasks


def _resolve_task_run_dir(output_root: Path, task: dict[str, Any]) -> Path:
    """Resolve a task's output directory strictly inside `output_root` (never using stale absolute paths)."""
    rel = task.get("run_rel_dir")
    if rel:
        return output_root / str(rel)
    return output_root / "runs" / str(task["campaign"]) / str(task["cell_id"]) / str(task["method"])


def _required_campaigns(
    design: dict[str, Any],
    *,
    preset: str = "all45",
    campaigns: str = "",
) -> list[str]:
    camp_set = {x.strip() for x in campaigns.split(",") if x.strip()}
    all_camps = list(design["campaigns"].keys())
    if camp_set:
        return [c for c in all_camps if c in camp_set]
    if preset == "core9":
        core_camps = {c["campaign"] for c in design.get("core9_cells", [])}
        return [c for c in all_camps if c in core_camps]
    return all_camps


def prepare_campaign_metadata(
    design: dict[str, Any],
    output_root: Path,
    *,
    required_campaigns: list[str] | None = None,
) -> None:
    """Populate `<output_root>/prepared/<campaign>/` and portable `experiment_manifest.json`."""
    output_root.mkdir(parents=True, exist_ok=True)
    lock_path = output_root / ".prepare.lock"
    with lock_path.open("w") as lock_fp:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
        prep_base = output_root / "prepared"
        prep_base.mkdir(parents=True, exist_ok=True)

        target_camps = set(required_campaigns) if required_campaigns is not None else set(design["campaigns"].keys())

        for campaign, cinfo in design["campaigns"].items():
            dest = prep_base / campaign
            if all((dest / f).is_file() for f in REQUIRED_PREPARED_FILES):
                print(f"[Competitors Prepare] {campaign}: already prepared at {dest}", flush=True)
                continue

            ref_root = ROOT / cinfo["reference_v2_root"]
            if all((ref_root / f).is_file() for f in REQUIRED_PREPARED_FILES):
                dest.mkdir(parents=True, exist_ok=True)
                for fname in REQUIRED_PREPARED_FILES:
                    shutil.copy2(ref_root / fname, dest / fname)
                print(f"[Competitors Prepare] {campaign}: copied frozen metadata from {ref_root}", flush=True)
                continue

            cap_root = ROOT / cinfo["capture_root"]
            if campaign not in target_camps and not (cap_root / "manifest.json").is_file():
                print(
                    f"[Competitors Prepare] {campaign}: skipped (not in active preset/filter and {cap_root} absent)",
                    flush=True,
                )
                continue

            # Fallback for clean LUMI scratch checkout where only `Datasets/` exists:
            # invoke the canonical v2 prepare script into a temporary directory and copy the 4 frozen files.
            print(
                f"[Competitors Prepare] {campaign}: {ref_root} not found locally; building frozen metadata from {cinfo['capture_root']}...",
                flush=True,
            )
            tmp_v2 = output_root / f"_tmp_v2_prep_{campaign}_{os.getpid()}"
            if tmp_v2.exists():
                shutil.rmtree(tmp_v2)
            script = (
                ROOT / "run_ribounmix_mixed_depth_quality.py"
                if campaign == "mixed_depth"
                else ROOT / "run_ribounmix_tasep_quality.py"
            )
            subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--design",
                    str(ROOT / cinfo["v2_design"]),
                    "--output-root",
                    str(tmp_v2),
                    "--prepare",
                ],
                check=True,
            )
            dest.mkdir(parents=True, exist_ok=True)
            for fname in REQUIRED_PREPARED_FILES:
                shutil.copy2(tmp_v2 / fname, dest / fname)
            shutil.rmtree(tmp_v2)
            print(f"[Competitors Prepare] {campaign}: built frozen metadata cleanly at {dest}", flush=True)

        tasks = _build_task_manifest(design)
        manifest = {
            "study_id": design["study_id"],
            "manifest_format": "portable_rel_v2",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "seed": int(design.get("seed", 42)),
            "total_tasks": len(tasks),
            "design": design,
            "tasks": tasks,
        }
        manifest_path = output_root / "experiment_manifest.json"
        with tempfile.NamedTemporaryFile("w", dir=output_root, prefix=".manifest_", suffix=".json", delete=False) as tf:
            json.dump(manifest, tf, indent=2)
            tmp_manifest = Path(tf.name)
        os.replace(tmp_manifest, manifest_path)
        print(
            f"[Competitors Prepare] Wrote portable {manifest_path} ({len(tasks)} total tasks).",
            flush=True,
        )


def _save_predictions_archive(
    out_dir: Path,
    preds: dict[str, dict[str, np.ndarray]],
    scopes: dict[str, str],
    test_tids: list[str],
) -> Path:
    """Save compactragged test predictions into `test_predictions.npz` + `readouts.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    lengths = np.asarray([len(next(iter(preds.values()))[tid]) for tid in test_tids], dtype=np.int32)
    offsets = np.zeros(len(test_tids) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)

    arrays: dict[str, np.ndarray] = {
        "transcript_ids": np.asarray(test_tids, dtype="U64"),
        "offsets": offsets,
    }
    for rname, by_tid in preds.items():
        flat = np.concatenate([np.asarray(by_tid[tid], dtype=np.float32) for tid in test_tids], axis=0)
        arrays[f"pred__{rname}"] = flat

    npz_path = out_dir / "test_predictions.npz"
    np.savez_compressed(npz_path, **arrays)
    (out_dir / "readouts.json").write_text(json.dumps({"scopes": scopes, "readouts": list(preds.keys())}, indent=2))
    return npz_path


def _load_predictions_archive(out_dir: Path) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, str]]:
    meta = json.loads((out_dir / "readouts.json").read_text())
    scopes: dict[str, str] = meta["scopes"]
    z = np.load(out_dir / "test_predictions.npz", allow_pickle=False)
    tids = [str(x) for x in z["transcript_ids"].tolist()]
    offsets = z["offsets"]
    preds: dict[str, dict[str, np.ndarray]] = {}
    for rname in meta["readouts"]:
        flat = z[f"pred__{rname}"]
        preds[rname] = {
            tid: flat[offsets[i]:offsets[i + 1]]
            for i, tid in enumerate(tids)
        }
    return preds, scopes


def _filter_tasks(
    tasks: list[dict[str, Any]],
    output_root: Path,
    *,
    preset: str = "all45",
    tier: str = "all",
    campaigns: str = "",
    panels: str = "",
    depths: str = "",
    methods: str = "",
    pending_only: bool = False,
) -> list[dict[str, Any]]:
    camp_set = {x.strip() for x in campaigns.split(",") if x.strip()}
    panel_set = {x.strip() for x in panels.split(",") if x.strip()}
    depth_set = {float(x.strip()) for x in depths.split(",") if x.strip()}
    method_set = {x.strip() for x in methods.split(",") if x.strip()}

    out: list[dict[str, Any]] = []
    for t in tasks:
        if preset == "core9" and not t["is_core9"]:
            continue
        if tier != "all" and int(t["tier"]) != int(tier):
            continue
        if camp_set and t["campaign"] not in camp_set:
            continue
        if panel_set and t["panel"] not in panel_set:
            continue
        if depth_set and not any(np.isclose(float(t["depth"]), d) for d in depth_set):
            continue
        if method_set and t["method"] not in method_set:
            continue
        if pending_only and (_resolve_task_run_dir(output_root, t) / "done.json").is_file():
            continue
        out.append(t)
    return out


def execute_single_task(
    task: dict[str, Any],
    design: dict[str, Any],
    output_root: Path,
    *,
    device: torch.device,
    smoke: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    run_dir = _resolve_task_run_dir(output_root, task)
    done_path = run_dir / "done.json"
    if done_path.is_file() and not force:
        print(f"[Competitors Skip] Task {task['index']:03d} ({task['task_id']}) already completed.", flush=True)
        return json.loads(done_path.read_text())

    t0 = time.perf_counter()
    campaign = task["campaign"]
    panel = task["panel"]
    depth = float(task["depth"])
    method = task["method"]
    seed = int(design.get("seed", 42))
    mcfg = dict(design["methods"][method])

    prep_dir = output_root / "prepared" / campaign
    cap_root = ROOT / design["campaigns"][campaign]["capture_root"]
    if not all((prep_dir / f).is_file() for f in REQUIRED_PREPARED_FILES):
        prepare_campaign_metadata(design, output_root, required_campaigns=[campaign])

    print(
        f"[Competitors Start] Task {task['index']:03d} | {task['task_id']} | out={run_dir} | device={device} | smoke={smoke}",
        flush=True,
    )
    bundle = load_cell_bundle(
        campaign,
        panel,
        depth,
        campaign_root=prep_dir,
        capture_root=cap_root,
    )
    test_tids = sorted(bundle.folds["test"])

    max_tr = 64 if smoke else None
    max_va = 32 if smoke else None

    if method == "tier1_glm":
        ch_fit = fit_choros_glm(
            bundle,
            device=device,
            ridge_lambda=float(mcfg.get("ridge_lambda", 1e-4)),
            adam_steps=15 if smoke else int(mcfg.get("adam_steps", 200)),
            lbfgs_steps=0 if smoke else int(mcfg.get("lbfgs_steps", 0)),
            lr=float(mcfg.get("lr", 0.08)),
            max_train_transcripts=max_tr,
            seed=seed,
        )
        ch_fit.save_npz(run_dir / "choros_glm_params.npz")
        ch_preds, ch_scopes = predict_choros_glm_readouts(bundle, ch_fit, split="test")

        cb_fit = fit_codon_combat_glm(
            bundle,
            device=device,
            ridge_lambda=float(mcfg.get("ridge_lambda", 1e-4)),
            adam_steps=15 if smoke else int(mcfg.get("adam_steps", 200)),
            lbfgs_steps=0 if smoke else int(mcfg.get("lbfgs_steps", 0)),
            lr=float(mcfg.get("lr", 0.08)),
            max_train_transcripts=max_tr,
            seed=seed,
        )
        cb_fit.save_npz(run_dir / "codon_combat_glm_params.npz")
        cb_preds, cb_scopes = predict_codon_combat_readouts(bundle, cb_fit, split="test")

        preds = {**ch_preds, **cb_preds}
        scopes = {**ch_scopes, **cb_scopes}
        method_meta: dict[str, Any] = {
            "choros_alpha": ch_fit.alpha.tolist(),
            "choros_losses": ch_fit.train_losses,
            "choros_sec": ch_fit.elapsed_sec,
            "codon_combat_alpha": cb_fit.alpha.tolist(),
            "codon_combat_loss": cb_fit.final_loss,
            "codon_combat_sec": cb_fit.elapsed_sec,
        }

    elif method == "choros_to_bigru":
        sibling_glm_npz = run_dir.parent / "tier1_glm" / "choros_glm_params.npz"
        if sibling_glm_npz.is_file() and not smoke:
            ch_fit = ChorosFitResult.load_npz(sibling_glm_npz)
        else:
            ch_fit = fit_choros_glm(
                bundle,
                device=device,
                adam_steps=15 if smoke else 200,
                lbfgs_steps=0,
                lr=0.08,
                max_train_transcripts=max_tr,
                seed=seed,
            )
            ch_fit.save_npz(run_dir / "choros_stage1_params.npz")
        preds, scopes, method_meta = train_and_predict_choros_to_bigru(
            bundle,
            ch_fit,
            run_dir,
            device=device,
            batch_size=16 if smoke else int(mcfg.get("batch_size", 32)),
            max_epochs=2 if smoke else int(mcfg.get("max_epochs", 80)),
            patience=int(mcfg.get("patience", 10)),
            lr_bio=float(mcfg.get("lr_bio", 5e-4)),
            lr_rest=float(mcfg.get("lr_rest", 1e-3)),
            weight_decay=float(mcfg.get("weight_decay", 1e-2)),
            max_train_transcripts=max_tr,
            max_val_transcripts=max_va,
            seed=seed,
            resume=(not force and not smoke),
        )

    elif method == "riboclette_cond":
        preds, scopes, method_meta = train_and_predict_riboclette_cond(
            bundle,
            run_dir,
            device=device,
            batch_size=16 if smoke else int(mcfg.get("batch_size", 32)),
            max_epochs=2 if smoke else int(mcfg.get("max_epochs", 80)),
            patience=int(mcfg.get("patience", 10)),
            lr_trunk=float(mcfg.get("lr_trunk", 5e-4)),
            lr_delta=float(mcfg.get("lr_delta", 1e-3)),
            weight_decay=float(mcfg.get("weight_decay", 1e-2)),
            max_train_transcripts=max_tr,
            max_val_transcripts=max_va,
            seed=seed,
            resume=(not force and not smoke),
        )

    elif method in {"riboformer_anchor", "riboformer_pool", "riboformer_seqonly"}:
        rf_mode = method.removeprefix("riboformer_")
        preds, scopes, method_meta = train_and_predict_riboformer(
            bundle,
            run_dir,
            mode=rf_mode,
            device=device,
            batch_size=16 if smoke else int(mcfg.get("batch_size", 32)),
            max_epochs=2 if smoke else int(mcfg.get("max_epochs", 60)),
            patience=int(mcfg.get("patience", 10)),
            lr=float(mcfg.get("lr", 5e-4)),
            weight_decay=float(mcfg.get("weight_decay", 1e-2)),
            max_train_transcripts=max_tr,
            max_val_transcripts=max_va,
            seed=seed,
            resume=(not force and not smoke),
        )
    else:
        raise ValueError(f"Unknown competitor method {method!r}")

    _save_predictions_archive(run_dir, preds, scopes, test_tids)
    done_payload = {
        "task_id": task["task_id"],
        "index": task["index"],
        "campaign": campaign,
        "panel": panel,
        "depth": depth,
        "method": method,
        "readouts": list(preds.keys()),
        "smoke": smoke,
        "elapsed_sec": time.perf_counter() - t0,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "meta": method_meta,
    }
    done_path.write_text(json.dumps(done_payload, indent=2))
    print(
        f"[Competitors Done] Task {task['index']:03d} | {task['task_id']} | readouts={list(preds.keys())} | {done_payload['elapsed_sec']:.1f}s",
        flush=True,
    )
    return done_payload


def analyze_completed_runs(design: dict[str, Any], output_root: Path) -> None:
    """Evaluate all completed competitor runs against K and q_bar on the 1,920 test genes."""
    manifest_p = output_root / "experiment_manifest.json"
    if not manifest_p.is_file():
        prepare_campaign_metadata(design, output_root)
    manifest = json.loads(manifest_p.read_text())
    tasks: list[dict[str, Any]] = manifest["tasks"]

    analysis_dir = output_root / "analysis"
    cache_dir = analysis_dir / "per_task_gene_metrics"
    cache_dir.mkdir(parents=True, exist_ok=True)

    truth_by_campaign: dict[str, dict[str, dict[str, Any]]] = {}
    gene_dfs: list[pd.DataFrame] = []
    completed_tasks = 0

    for t in tasks:
        run_dir = _resolve_task_run_dir(output_root, t)
        done_p = run_dir / "done.json"
        if not done_p.is_file():
            continue
        completed_tasks += 1
        cached_pq = cache_dir / f"{t['task_id']}.parquet"
        if cached_pq.is_file() and cached_pq.stat().st_mtime >= done_p.stat().st_mtime:
            gene_dfs.append(pd.read_parquet(cached_pq))
            continue

        camp = t["campaign"]
        if camp not in truth_by_campaign:
            prep_dir = output_root / "prepared" / camp
            cap_root = ROOT / design["campaigns"][camp]["capture_root"]
            truth_by_campaign[camp] = load_evaluation_truth(camp, campaign_root=prep_dir, capture_root=cap_root)

        preds, scopes = _load_predictions_archive(run_dir)
        gdf = evaluate_predictions_dict(
            camp,
            t["panel"],
            float(t["depth"]),
            t["method"],
            preds,
            scopes,
            truth_by_campaign[camp],
        )
        gdf.to_parquet(cached_pq, index=False)
        gene_dfs.append(gdf)
        print(f"[Competitors Analyze] Scored {t['task_id']} ({len(preds)} readouts)", flush=True)

    if not gene_dfs:
        print("[Competitors Analyze] No completed tasks found yet.", flush=True)
        return

    full_df = pd.concat(gene_dfs, ignore_index=True)
    metric_cols = [
        "pcc_L_K",
        "rmse_L_K",
        "peak_rec_L_K",
        "top10_rec_L_K",
        "pcc_L_qhat",
        "rmse_L_qhat",
        "peak_rec_L_qhat",
    ]

    def _agg_median_and_mean(df_in: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
        med = df_in.groupby(group_cols, as_index=False)[metric_cols].median()
        med = med.rename(columns={c: f"median_{c}" for c in metric_cols})
        mn = df_in.groupby(group_cols, as_index=False)[metric_cols].mean()
        return mn.merge(med, on=group_cols)

    cell_summary = _agg_median_and_mean(
        full_df, ["campaign", "panel", "depth", "method_family", "readout", "scope"]
    ).sort_values(["campaign", "panel", "depth", "scope", "readout"])
    cell_summary.to_csv(analysis_dir / "competitors_cell_summary.csv", index=False)

    regime_summary = _agg_median_and_mean(
        full_df,
        ["campaign", "panel", "depth", "traffic_regime", "method_family", "readout", "scope"],
    ).sort_values(["campaign", "panel", "depth", "traffic_regime", "scope", "readout"])
    regime_summary.to_csv(analysis_dir / "competitors_regime_summary.csv", index=False)

    campaign_means = (
        cell_summary.groupby(["campaign", "method_family", "readout", "scope"], as_index=False)[
            [*metric_cols, *[f"median_{c}" for c in metric_cols]]
        ]
        .mean()
        .merge(
            cell_summary.groupby(["campaign", "readout"], as_index=False)["panel"]
            .count()
            .rename(columns={"panel": "n_cells"}),
            on=["campaign", "readout"],
        )
        .sort_values(["campaign", "scope", "median_pcc_L_K"], ascending=[True, True, False])
    )
    campaign_means.to_csv(analysis_dir / "competitors_campaign_means.csv", index=False)

    # Join against ICML_draft RiboUnmix v2 main arms (per_transcript_icml_main_arms*.parquet)
    post_dir = ROOT / "Docs/assets/ribounmix_scope_ab_postprocessing"
    icml_parquets = {
        "balanced": (post_dir / "per_transcript_icml_main_arms.parquet", "predicted_gamma_equal"),
        "mixed_depth": (post_dir / "per_transcript_icml_main_arms_mixed.parquet", "predicted_gamma_equal"),
        "imbalanced": (post_dir / "per_transcript_icml_main_arms_imbalance.parquet", "predicted_gamma_score"),
    }
    ru_gene_frames: list[pd.DataFrame] = []
    done_cells = full_df[["campaign", "panel", "depth"]].drop_duplicates()

    for camp_name, (pq_path, ru_arm) in icml_parquets.items():
        if not pq_path.is_file():
            continue
        cells_c = done_cells[done_cells["campaign"] == camp_name][["panel", "depth"]]
        if cells_c.empty:
            continue
        pdf = pd.read_parquet(pq_path)
        pdf = pdf.merge(cells_c, on=["panel", "depth"], how="inner")
        if pdf.empty:
            continue

        mapping = [
            (ru_arm, "B0_pool_equal", "internal_pooling", "pool", "Scope_B_with_counts"),
            ("predicted_unity", "A1_native_L_bio", "ribounmix_ablation", "gamma=1", "Scope_A_seq_only"),
            (ru_arm, "A1_native_L_bio", "ribounmix", "RU", "Scope_A_seq_only"),
            (ru_arm, "A7_canonical_L_tilde", "ribounmix", "RU_rho", "Scope_A_seq_only"),
            ("predicted_unity", "B10_canonical_nb2_map", "ribounmix_ablation", "gamma=1+MAP", "Scope_B_with_counts"),
            (ru_arm, "B10_canonical_nb2_map", "ribounmix", "RU+MAP", "Scope_B_with_counts"),
        ]
        for arm_key, rd_key, mfam, label, scope_label in mapping:
            sub = pdf[(pdf["arm"] == arm_key) & (pdf["readout"] == rd_key)].copy()
            if sub.empty:
                continue
            for mc in metric_cols:
                if mc not in sub.columns:
                    sub[mc] = np.nan
            sub["campaign"] = camp_name
            sub["method_family"] = mfam
            sub["readout"] = label
            sub["scope"] = scope_label
            ru_gene_frames.append(
                sub[
                    [
                        "campaign",
                        "panel",
                        "depth",
                        "method_family",
                        "readout",
                        "scope",
                        "transcript_id",
                        "traffic_regime",
                        *metric_cols,
                    ]
                ]
            )

    if ru_gene_frames:
        ru_full = pd.concat(ru_gene_frames, ignore_index=True)
        ru_cell = _agg_median_and_mean(
            ru_full, ["campaign", "panel", "depth", "method_family", "readout", "scope"]
        )
        combined = pd.concat([ru_cell, cell_summary], ignore_index=True).sort_values(
            ["campaign", "panel", "depth", "scope", "median_pcc_L_K"],
            ascending=[True, True, True, True, False],
        )
        combined.to_csv(analysis_dir / "head_to_head_with_ribounmix.csv", index=False)

        ru_reg = _agg_median_and_mean(
            ru_full,
            ["campaign", "panel", "depth", "traffic_regime", "method_family", "readout", "scope"],
        )
        combined_reg = pd.concat([ru_reg, regime_summary], ignore_index=True).sort_values(
            ["campaign", "panel", "depth", "traffic_regime", "scope", "median_pcc_L_K"],
            ascending=[True, True, True, True, True, False],
        )
        combined_reg.to_csv(analysis_dir / "head_to_head_regimes_with_ribounmix.csv", index=False)

        # Paired gene-bootstrap differences (N=1000, seed=42): RU_rho - ScopeA_comp, RU+MAP - ScopeB_comp
        rng = np.random.default_rng(42)
        boot_rows: list[dict[str, Any]] = []
        for (camp_n, panel_n, depth_n), g_comp in full_df.groupby(["campaign", "panel", "depth"]):
            g_ru = ru_full[
                (ru_full["campaign"] == camp_n)
                & (ru_full["panel"] == panel_n)
                & np.isclose(ru_full["depth"], float(depth_n))
            ]
            if g_ru.empty:
                continue
            ru_a = g_ru[g_ru["readout"] == "RU_rho"].set_index("transcript_id")
            ru_b = g_ru[g_ru["readout"] == "RU+MAP"].set_index("transcript_id")
            if ru_a.empty or ru_b.empty:
                continue
            tids_ord = sorted(ru_a.index)
            boot_idx = rng.integers(0, len(tids_ord), size=(1000, len(tids_ord)))

            for (rd_comp, sc_comp), sub_c in g_comp.groupby(["readout", "scope"]):
                sub_ci = sub_c.set_index("transcript_id").loc[tids_ord]
                ref_df = ru_a.loc[tids_ord] if sc_comp == "Scope_A_seq_only" else ru_b.loc[tids_ord]
                ref_name = "RU_rho" if sc_comp == "Scope_A_seq_only" else "RU+MAP"
                for mcol in ("pcc_L_K", "pcc_L_qhat"):
                    diff = ref_df[mcol].to_numpy() - sub_ci[mcol].to_numpy()
                    med_diff = float(np.nanmedian(diff))
                    b_meds = np.nanmedian(diff[boot_idx], axis=1)
                    ci_lo, ci_hi = float(np.percentile(b_meds, 2.5)), float(np.percentile(b_meds, 97.5))
                    verdict = "RU_better" if ci_lo > 0.0 else ("competitor_better" if ci_hi < 0.0 else "tie")
                    boot_rows.append({
                        "campaign": camp_n,
                        "panel": panel_n,
                        "depth": float(depth_n),
                        "scope": sc_comp,
                        "ribounmix_readout": ref_name,
                        "competitor_readout": rd_comp,
                        "metric": mcol,
                        "median_paired_diff": med_diff,
                        "ci95_low": ci_lo,
                        "ci95_high": ci_hi,
                        "verdict": verdict,
                    })
        if boot_rows:
            pd.DataFrame(boot_rows).to_csv(analysis_dir / "paired_bootstrap_vs_ribounmix.csv", index=False)

    print(
        f"[Competitors Analyze] Completed tasks={completed_tasks}/{len(tasks)}. Wrote summaries to {analysis_dir}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--list-tasks", action="store_true")
    parser.add_argument("--run-task", type=int, default=None, help="Global task index from experiment_manifest.json")
    parser.add_argument("--run-all-filtered", action="store_true", help="Run all matching tasks sequentially")
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--preset", choices=["all45", "core9"], default="all45")
    parser.add_argument("--tier", choices=["all", "1", "2"], default="all")
    parser.add_argument("--campaigns", type=str, default="")
    parser.add_argument("--panels", type=str, default="")
    parser.add_argument("--depths", type=str, default="")
    parser.add_argument("--methods", type=str, default="")
    parser.add_argument("--pending-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    design = yaml.safe_load(args.design.read_text())
    output_root = args.output_root.resolve()
    req_camps = _required_campaigns(design, preset=args.preset, campaigns=args.campaigns)

    if args.prepare:
        prepare_campaign_metadata(design, output_root, required_campaigns=req_camps)

    manifest_p = output_root / "experiment_manifest.json"
    if args.list_tasks or args.run_task is not None or args.run_all_filtered:
        if not manifest_p.is_file():
            prepare_campaign_metadata(design, output_root, required_campaigns=req_camps)
        else:
            existing_m = json.loads(manifest_p.read_text())
            if existing_m.get("manifest_format") != "portable_rel_v2":
                prepare_campaign_metadata(design, output_root, required_campaigns=req_camps)

    if args.list_tasks:
        manifest = json.loads(manifest_p.read_text())
        filtered = _filter_tasks(
            manifest["tasks"],
            output_root,
            preset=args.preset,
            tier=args.tier,
            campaigns=args.campaigns,
            panels=args.panels,
            depths=args.depths,
            methods=args.methods,
            pending_only=args.pending_only,
        )
        for t in filtered:
            print(t["index"])
        return

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")

    if args.run_task is not None:
        manifest = json.loads(manifest_p.read_text())
        tasks = manifest["tasks"]
        if args.run_task < 0 or args.run_task >= len(tasks):
            raise IndexError(f"Task index {args.run_task} out of range 0..{len(tasks) - 1}")
        execute_single_task(
            tasks[args.run_task],
            design,
            output_root,
            device=device,
            smoke=args.smoke,
            force=args.force,
        )

    if args.run_all_filtered:
        manifest = json.loads(manifest_p.read_text())
        filtered = _filter_tasks(
            manifest["tasks"],
            output_root,
            preset=args.preset,
            tier=args.tier,
            campaigns=args.campaigns,
            panels=args.panels,
            depths=args.depths,
            methods=args.methods,
            pending_only=args.pending_only,
        )
        for t in filtered:
            execute_single_task(
                t,
                design,
                output_root,
                device=device,
                smoke=args.smoke,
                force=args.force,
            )

    if args.analyze:
        analyze_completed_runs(design, output_root)


if __name__ == "__main__":
    main()
