#!/usr/bin/env python3
"""Unified, portable orchestrator for the ICML HEK293 Real-Data Campaign (`R1a`, `R1b`, `R2`, `R3`, `R4`).

Key guarantees:
  1. Strict 114-dataset HEK293 cohort from `weighted_hek_riboseq_codon_replicas.yaml` +
     `hek293_114_audited_manifest.tsv` (`zhu_2025` explicitly excluded).
  2. Strict Lab / GSE / PubMed / GEO-reanalysis cluster atomicity (`{gillen_2021, wilczynska_2019}`
     and multi-study labs never split across disjoint panels in R1a or R1b).
  3. Zero oracle or test-set leakage:
     - Shared `common_validation_ids` and `common_test_ids` across all panels.
     - Pair reliability references (`reliability_<panel>.json`) and continuous QC weights
       (`qc_weights_<panel>.tsv`) fitted strictly on `train_ids`.
     - Proposition-2 observable inverse-variance weights `pi'_d` (`v_hat_d`) fitted strictly
       on `validation_ids` (`val_inverse_variance_weights.json`).
  4. Host-independent relative-path manifest (`portable_rel_v2`): can be prepared on LUMI
     or locally, resumed seamlessly across SLURM walltimes from `last.ckpt`, and analyzed
     offline via compact `.npz` / `.json` exports (`--analyze`).
"""
from __future__ import annotations

import argparse
import contextlib
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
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
import pyarrow.parquet as pq
import torch
import yaml

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analyses.build_hek293_114_audited_manifest import build_manifest as build_audited_114_manifest
from Utils.hek293_icml_baselines import (
    compute_hek293_count_averages,
    compute_training_only_panel_qc_weights,
    fit_hek293_choros_glm,
    fit_hek293_codon_combat_glm,
    load_hek293_panel_bundle,
    predict_hek293_choros_for_gene,
    predict_hek293_codon_combat_for_gene,
)
from Utils.real_panel_convergence import (
    assert_panel_partition,
    build_common_transcript_split,
    deterministic_stratified_panel_assignment,
    fit_panel_reliability_manifest,
    load_sequence_metadata,
)
from Utils.ribounmix_postprocessing import (
    compute_observable_inverse_variance_weights,
    reanchor_power_gauge,
)

DEFAULT_DESIGN = ROOT / "config/experiment_designs/hek293_icml_real.yaml"
DEFAULT_OUTPUT_ROOT = ROOT / "results_hek293_icml"


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, prefix=f".{path.name}_", suffix=".tmp", delete=False, encoding="utf-8"
    ) as tf:
        json.dump(payload, tf, indent=2)
        tf.write("\n")
        tmp_p = Path(tf.name)
    os.replace(tmp_p, path)


def _sha256_obj(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _resolve_task_run_dir(output_root: Path, task: dict[str, Any]) -> Path:
    return output_root / str(task["run_rel_dir"])


def _ensure_audited_manifest(design: dict[str, Any]) -> pd.DataFrame:
    manifest_path = ROOT / str(design["paths"]["audited_manifest_tsv"])
    if not manifest_path.is_file():
        df, summary = build_audited_114_manifest()
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(manifest_path, sep="\t", index=False)
        (manifest_path.parent / "hek293_114_audit_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
    df = pd.read_csv(manifest_path, sep="\t")
    if len(df) != 114 or "zhu_2025" in set(df["dataset"]):
        raise ValueError("Audited HEK293 manifest must have exactly 114 datasets and exclude zhu_2025.")
    return df


def _fast_quality_summary_for_panel_builder(
    manifest_df: pd.DataFrame,
    sequences_path: Path,
    max_cds_codons: int | None,
) -> pd.DataFrame:
    """Fast 2-second dataset feature summary from materialized parquet columns."""
    seq_meta, _ = load_sequence_metadata(sequences_path, max_cds_codons=max_cds_codons)
    elig_ids = set(seq_meta.index.astype(str))
    rows: list[dict[str, Any]] = []
    for _, mr in manifest_df.sort_values("dataset").iterrows():
        d = str(mr["dataset"])
        pq_path = ROOT / str(mr["parquet_rel_path"])
        df = pd.read_parquet(pq_path, columns=["id", "weight", "read_density", "coverage"])
        df["id"] = df["id"].astype(str)
        w = pd.to_numeric(df["weight"], errors="coerce").to_numpy(dtype=np.float64)
        rd = pd.to_numeric(df["read_density"], errors="coerce").to_numpy(dtype=np.float64)
        df = df[np.isfinite(w) & (w > 0.0) & np.isfinite(rd) & (rd > 0.0) & df["id"].isin(elig_ids)]
        if df.empty:
            raise ValueError(f"Dataset {d!r} has zero positive-weight eligible rows")
        med_rd = float(df["read_density"].median())
        med_cov = float(df["coverage"].median())
        n_bs = int(mr["biosample_count"])
        rows.append({
            "dataset_name": d,
            "eligible": True,
            "median_read_density": med_rd,
            "log1p_median_read_density": float(np.log1p(med_rd)),
            "median_positive_codon_coverage": med_cov,
            "number_of_eligible_transcripts": int(len(df)),
            "median_replica_PCC": (
                float(115 - int(mr["rank_replicate_agreement"])) / 114.0 if n_bs >= 2 else np.nan
            ),
            "source_identifier": str(mr["strict_source_cluster"]),
        })
    return pd.DataFrame(rows)


def _build_all_suites_and_panels(
    design: dict[str, Any],
    manifest_df: pd.DataFrame,
    qdf: pd.DataFrame,
) -> tuple[dict[str, dict[str, list[str]]], pd.DataFrame]:
    """Construct R1a (4 disjoint panels), R1b (2 disjoint protocol-clash panels), and R2/R4 `all114`."""
    seed = int(design.get("seed", 42))
    r1a_assigned, _ = deterministic_stratified_panel_assignment(qdf, number_of_panels=4, seed=seed)
    assert_panel_partition(r1a_assigned, expected_datasets=manifest_df["dataset"].tolist())

    # Order datasets inside each panel deterministically by global quality_rank then name
    rank_map = manifest_df.set_index("dataset")["quality_rank"].to_dict()
    cluster_map = manifest_df.set_index("dataset")["strict_source_cluster"].to_dict()
    gse_map = manifest_df.set_index("dataset")["gse"].to_dict()

    r1a_panels: dict[str, list[str]] = {}
    for pname, grp in r1a_assigned.groupby("panel", sort=True):
        r1a_panels[str(pname)] = sorted(
            grp["dataset_name"].astype(str).tolist(),
            key=lambda d: (int(rank_map[d]), d),
        )

    # Verify zero GSE / cluster / reanalysis leakage across R1a
    seen_clusters: set[str] = set()
    seen_gses: set[str] = set()
    for pname, dlist in r1a_panels.items():
        p_clusters = {cluster_map[d] for d in dlist}
        p_gses = {gse_map[d] for d in dlist}
        if seen_clusters & p_clusters:
            raise AssertionError(f"Cluster leakage in R1a {pname}: {seen_clusters & p_clusters}")
        if seen_gses & p_gses:
            raise AssertionError(f"GSE leakage in R1a {pname}: {seen_gses & p_gses}")
        seen_clusters |= p_clusters
        seen_gses |= p_gses
    if cluster_map["gillen_2021"] != cluster_map["wilczynska_2019"]:
        raise AssertionError("gillen_2021 and wilczynska_2019 must belong to the same strict cluster!")

    # Build R1b protocol-clash panels from predeclared disjoint strict_source_clusters
    by_cluster: dict[str, list[str]] = {
        str(cid): sorted(grp["dataset"].astype(str).tolist(), key=lambda d: (int(rank_map[d]), d))
        for cid, grp in manifest_df.groupby("strict_source_cluster")
    }
    clash_spec = design["protocol_clash_clusters"]
    r1b_panels: dict[str, list[str]] = {}
    clash_seen_clusters: set[str] = set()
    clash_seen_gses: set[str] = set()
    for cname, c_list in clash_spec.items():
        c_set = [str(c) for c in c_list]
        missing_c = [c for c in c_set if c not in by_cluster]
        if missing_c:
            raise KeyError(f"Unknown strict_source_cluster(s) in R1b {cname}: {missing_c}")
        if clash_seen_clusters & set(c_set):
            raise AssertionError(f"Cluster overlap between R1b panels: {clash_seen_clusters & set(c_set)}")
        clash_seen_clusters |= set(c_set)
        d_members = sorted(
            [d for c in c_set for d in by_cluster[c]],
            key=lambda d: (int(rank_map[d]), d),
        )
        p_gses = {gse_map[d] for d in d_members}
        if clash_seen_gses & p_gses:
            raise AssertionError(f"GSE overlap between R1b panels: {clash_seen_gses & p_gses}")
        clash_seen_gses |= p_gses
        r1b_panels[str(cname)] = d_members

    all_114_sorted = sorted(manifest_df["dataset"].astype(str).tolist(), key=lambda d: (int(rank_map[d]), d))
    suites = {
        "r1a_four_panel": r1a_panels,
        "r1b_protocol_clash": r1b_panels,
        "r2_r4_all114": {"all114": all_114_sorted},
    }

    assignment_rows: list[dict[str, Any]] = []
    for suite_name, pdict in suites.items():
        for pname, dlist in pdict.items():
            for d in dlist:
                assignment_rows.append({
                    "suite": suite_name,
                    "panel": pname,
                    "dataset": d,
                    "strict_source_cluster": cluster_map[d],
                    "gse": gse_map[d],
                    "quality_rank": int(rank_map[d]),
                })
    return suites, pd.DataFrame(assignment_rows)


def _build_task_list(design: dict[str, Any], suites: dict[str, dict[str, list[str]]]) -> list[dict[str, Any]]:
    arms_cfg: dict[str, dict[str, Any]] = design["arms"]
    tasks: list[dict[str, Any]] = []
    idx = 0
    for suite_name, pdict in suites.items():
        for panel_id, dlist in pdict.items():
            for arm_name, acfg in arms_cfg.items():
                task_id = f"{suite_name}__{panel_id}__{arm_name}"
                tasks.append({
                    "index": idx,
                    "task_id": task_id,
                    "suite": suite_name,
                    "panel": panel_id,
                    "arm": arm_name,
                    "kind": str(acfg["kind"]),
                    "N": len(dlist),
                    "datasets": list(dlist),
                    "run_rel_dir": f"runs/{suite_name}/{panel_id}/{arm_name}",
                })
                idx += 1
    return tasks


def prepare_campaign(design: dict[str, Any], output_root: Path, *, smoke: bool = False) -> dict[str, Any]:
    """Prepare portable splits, training-only reliability references, QC weights, and task manifest."""
    output_root.mkdir(parents=True, exist_ok=True)
    lock_path = output_root / ".prepare.lock"
    with lock_path.open("w") as lock_fp:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
        manifest_path = output_root / "experiment_manifest.json"
        if manifest_path.is_file():
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                existing.get("manifest_format") == "portable_rel_v2"
                and existing.get("study_id") == design["study_id"]
                and bool(existing.get("smoke", False)) == bool(smoke)
            ):
                return existing

        print(f"[HEK293 Prepare] Building audited 114-dataset manifest & splits in {output_root}...", flush=True)
        manifest_df = _ensure_audited_manifest(design)
        prep_dir = output_root / "prepared"
        prep_dir.mkdir(parents=True, exist_ok=True)
        manifest_df.to_csv(prep_dir / "hek293_114_audited_manifest.tsv", sep="\t", index=False)

        # Save filtered 114-only ranking TSV so main_ribounmix_multidataset never sees extra 115th zhu_2025
        qc_cols = [
            "dataset", "quality_rank", "quality_rank_score", "rank_component_count",
            "rank_periodicity", "rank_cds_enrichment", "rank_depth", "rank_transcript_support",
            "rank_rpf_length_center", "rank_rpf_length_spread", "rank_star_unique_mapping",
            "rank_star_total_mapping", "rank_rtrna_contamination", "rank_replicate_agreement",
        ]
        manifest_df[qc_cols].sort_values("quality_rank").to_csv(
            prep_dir / "ranking_114_strict.tsv", sep="\t", index=False
        )

        seq_path = ROOT / str(design["paths"]["sequences_parquet"])
        max_codons = int(design["split"]["max_cds_codons"])
        qdf = _fast_quality_summary_for_panel_builder(manifest_df, seq_path, max_codons)
        qdf.to_csv(prep_dir / "dataset_fast_quality_summary.csv", index=False)

        suites, assign_df = _build_all_suites_and_panels(design, manifest_df, qdf)
        assign_df.to_csv(prep_dir / "panel_assignments.csv", index=False)

        # Build ONE common evaluation split across all 7 panels (R1a 4 panels + R1b 2 panels + all114)
        all_panels_flat: dict[str, list[str]] = {
            pname: dlist
            for pdict in suites.values()
            for pname, dlist in pdict.items()
        }
        abs_mapping = {
            str(r["dataset"]): str((ROOT / str(r["parquet_rel_path"])).resolve())
            for _, r in manifest_df.iterrows()
        }
        split_cfg = design["split"]
        split_payload = build_common_transcript_split(
            experiment_name=str(design["study_id"]),
            dataset_mapping=abs_mapping,
            panels=all_panels_flat,
            sequences_path=seq_path,
            seed=int(design["seed"]),
            validation_fraction=float(split_cfg["validation_fraction"]),
            test_fraction=float(split_cfg["test_fraction"]),
            reliability_bins=int(split_cfg["reliability_bins"]),
            maximum_cds_codons=max_codons,
            minimum_panel_support=int(split_cfg["minimum_panel_support"]),
        )
        if smoke:
            # Select medium-length transcripts (<= 600 codons, prioritizing CSS-positive in test) for fast smoke verification
            stbl = pq.read_table(seq_path, columns=["transcript_id", "codons", "conserved_stalling_sites"])
            smoke_len_map = {}
            smoke_css_map = {}
            for tid_r, cod_r, css_r in zip(
                stbl.column("transcript_id").to_pylist(),
                stbl.column("codons").to_pylist(),
                stbl.column("conserved_stalling_sites").to_pylist(),
                strict=True,
            ):
                ts = str(tid_r)
                smoke_len_map[ts] = len(cod_r)
                smoke_css_map[ts] = bool(css_r is not None and len(css_r) > 0)
            short_val = [t for t in split_payload["common_validation_ids"] if smoke_len_map.get(t, 9999) <= 600]
            short_test_css = [
                t for t in split_payload["common_test_ids"]
                if smoke_len_map.get(t, 9999) <= 600 and smoke_css_map.get(t, False)
            ]
            short_test_rest = [
                t for t in split_payload["common_test_ids"]
                if smoke_len_map.get(t, 9999) <= 600 and not smoke_css_map.get(t, False)
            ]
            short_test = short_test_css[:6] + short_test_rest[:6]
            split_payload["common_validation_ids"] = (short_val or split_payload["common_validation_ids"])[:12]
            split_payload["common_test_ids"] = (short_test or split_payload["common_test_ids"])[:12]
            for pname in list(split_payload["panel_train_eligible_ids"].keys()):
                short_tr = [
                    t for t in split_payload["panel_train_eligible_ids"][pname]
                    if smoke_len_map.get(t, 9999) <= 600
                ]
                split_payload["panel_train_eligible_ids"][pname] = (
                    short_tr or split_payload["panel_train_eligible_ids"][pname]
                )[:24]
            split_payload["fold_id_hashes"] = {
                "validation": hashlib.sha256("\n".join(sorted(split_payload["common_validation_ids"])).encode()).hexdigest(),
                "test": hashlib.sha256("\n".join(sorted(split_payload["common_test_ids"])).encode()).hexdigest(),
            }
        # Strip machine-specific paths inside split_payload for portability
        split_payload["source_sequences_path"] = str(design["paths"]["sequences_parquet"])
        _write_json_atomic(prep_dir / "split.json", split_payload)

        # Fit training-only pair reliability references & training-only dataset QC weights per panel
        rel_dir = prep_dir / "reliability"
        qc_dir = prep_dir / "train_qc_weights"
        rel_dir.mkdir(parents=True, exist_ok=True)
        qc_dir.mkdir(parents=True, exist_ok=True)

        val_ids = split_payload["common_validation_ids"]
        test_ids = split_payload["common_test_ids"]
        for pname, dlist in all_panels_flat.items():
            tr_ids = split_payload["panel_train_eligible_ids"][pname]
            print(
                f"[HEK293 Prepare] Panel {pname} (D={len(dlist)}, train={len(tr_ids)}): fitting train-only reliability & QC...",
                flush=True,
            )
            rel_manifest = fit_panel_reliability_manifest(
                experiment_name=str(design["study_id"]),
                panel_name=pname,
                panel_datasets=dlist,
                dataset_mapping=abs_mapping,
                panel_training_ids=tr_ids,
                validation_ids=val_ids,
                test_ids=test_ids,
                source_split_manifest="prepared/split.json",
            )
            for d_entry in rel_manifest["datasets"].values():
                d_entry["source_dataset_path"] = Path(d_entry["source_dataset_path"]).name
            _write_json_atomic(rel_dir / f"reliability_{pname}.json", rel_manifest)

            _, panel_qc_df = compute_training_only_panel_qc_weights(abs_mapping, dlist, tr_ids)
            panel_qc_df.to_csv(qc_dir / f"qc_weights_{pname}.tsv", sep="\t", index=False)

        tasks = _build_task_list(design, suites)
        manifest = {
            "study_id": str(design["study_id"]),
            "manifest_format": "portable_rel_v2",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "seed": int(design["seed"]),
            "smoke": bool(smoke),
            "total_tasks": len(tasks),
            "common_validation_count": len(val_ids),
            "common_test_count": len(test_ids),
            "suites": suites,
            "design": design,
            "tasks": tasks,
        }
        _write_json_atomic(manifest_path, manifest)
        print(
            f"[HEK293 Prepare] Ready: {len(tasks)} portable tasks | val={len(val_ids)}, test={len(test_ids)} -> {manifest_path}",
            flush=True,
        )
        return manifest


def _build_runtime_hydra_config(
    design: dict[str, Any],
    output_root: Path,
    task: dict[str, Any],
    *,
    smoke: bool = False,
    use_cpu: bool = False,
) -> dict[str, Any]:
    """Generate a host-local resolved Hydra configuration for `main_ribounmix_multidataset.py`."""
    base_cfg = yaml.safe_load((ROOT / str(design["paths"]["base_config"])).read_text(encoding="utf-8"))
    ds_yaml = yaml.safe_load((ROOT / str(design["paths"]["dataset_yaml"])).read_text(encoding="utf-8"))["dataset_path"]

    cfg = copy.deepcopy(base_cfg)
    cfg.pop("defaults", None)
    cfg["name"] = task["task_id"]

    dlist = list(task["datasets"])
    panel_id = str(task["panel"])
    arm_cfg = design["arms"][task["arm"]]
    ncfg = design["neural"]
    prep_dir = output_root / "prepared"
    run_dir = _resolve_task_run_dir(output_root, task)

    cfg["dataset_config"] = {
        "dataset_path": {d: str((ROOT / str(ds_yaml[d])).resolve()) for d in dlist}
    }
    cfg["paths"]["sequences_path"] = str((ROOT / str(design["paths"]["sequences_parquet"])).resolve())
    enc_dir = ROOT / str(design["paths"]["encodings_dir"])
    cfg["paths"]["encodings"] = {
        "nt": str((enc_dir / "nt_encoding.yaml").resolve()),
        "codon_to_aa": str((enc_dir / "codon2aa.yaml").resolve()),
        "codon": str((enc_dir / "codon_encoding.yaml").resolve()),
        "aa": str((enc_dir / "aa_encoding.yaml").resolve()),
        "datasets": str((enc_dir / "dataset_encoding.yaml").resolve()),
    }
    cfg["paths"].update(
        checkpoints=str((run_dir / "checkpoints").resolve()),
        logs=str((run_dir / "logs").resolve()),
        results=str((run_dir / "predictions").resolve()),
    )

    cfg["experiment"].update(
        dataset=dlist,
        seed=int(design["seed"]),
        train=True,
        predict=True,
        from_checkpoint=False,
        resume_training_state=False,
        resume_checkpoint_path=None,
        allow_weights_only_resume=False,
    )
    cfg["prediction"].update(
        checkpoint_variants=["best_val_loss"],
        sequence_only_shared_profile=True,
    )
    cfg["split"].update(
        master_dataset_universe=sorted(ds_yaml.keys()),
        external_manifest=str((prep_dir / "split.json").resolve()),
        external_panel_name=panel_id,
    )
    cfg["data"].update(
        batch_size=8 if smoke else int(ncfg["batch_size"]),
        num_workers=int(ncfg["num_workers"]),
        predict_num_workers=int(ncfg["predict_num_workers"]),
        max_cds_codons=int(design["split"]["max_cds_codons"]),
        reliability_reference_manifest=str((prep_dir / "reliability" / f"reliability_{panel_id}.json").resolve()),
    )
    cfg["data"]["dataset_quality_ranking"].update(
        path=str((prep_dir / "ranking_114_strict.tsv").resolve()),
        dataset_column="dataset",
        rank_column="quality_rank",
        strict=True,
    )

    is_unity = str(arm_cfg["correction_mode"]) == "unity"
    cfg["model"].update(
        mass_conservation=False,
        alpha_mode=str(ncfg["alpha_mode"]),
        fixed_alpha=float(ncfg["fixed_alpha"]),
        mean_correction="unity" if is_unity else "learned",
    )
    cfg["model"]["dataset_bias_params"].update(
        context_gru_precision="float32",
        context_gru_tbptt_window=0,
    )
    cfg["model"]["dataset_bias_params"]["dataset_log_sigma_submodule_params"]["init_log_sigma"] = float(
        ncfg["init_log_sigma"]
    )
    cfg["model"]["ribounmix"].update(
        amplitude_mode=str(ncfg["amplitude_mode"]),
        correction_mode="unity" if is_unity else "learned",
        reference_gauge=str(ncfg["reference_gauge"]),
        reference_power_tau=float(ncfg["reference_power_tau"]),
        shape_orthogonalization=bool(ncfg["shape_orthogonalization"]),
        cross_replica_scale_mode=str(ncfg.get("cross_replica_scale_mode", "target_replica")),
    )

    if str(arm_cfg["weighting_policy"]) == "train_qc":
        qc_df = pd.read_csv(prep_dir / "train_qc_weights" / f"qc_weights_{panel_id}.tsv", sep="\t").set_index("dataset")
        explicit_weights = {d: float(qc_df.loc[d, "pi_qc"]) for d in dlist}
    else:
        explicit_weights = {d: 1.0 for d in dlist}
    cfg["model"]["gamma_centering"]["mode"] = "fixed_reference"
    cfg["model"]["gamma_centering"]["reference"].update(
        dataset_names=dlist,
        weighting="explicit",
        quality_rank_power=1.0,
        explicit_weights=explicit_weights,
        minimum_datasets=2,
    )

    cfg["loss"].update(**copy.deepcopy(ncfg["loss"]))
    exec_mb = copy.deepcopy(ncfg["execution_microbatching"])
    # Scale max_transcript_groups_per_forward inversely with reference panel size D so
    # fixed-reference centering (groups * D BiGRU rows) stays bounded on both D=29 and D=114!
    D_ref = max(len(dlist), 1)
    base_groups = int(exec_mb.get("max_transcript_groups_per_forward") or 8)
    scaled_groups = max(2, min(base_groups, 256 // D_ref))
    exec_mb["max_transcript_groups_per_forward"] = scaled_groups
    exec_mb["max_pair_rows_per_forward"] = max(D_ref * scaled_groups, int(exec_mb.get("max_pair_rows_per_forward", 256)))
    if D_ref > 60:
        exec_mb["max_padded_codon_tokens_per_forward"] = min(
            int(exec_mb.get("max_padded_codon_tokens_per_forward", 160000)), 128000
        )
        cfg["model"]["gamma_centering"]["reference"]["chunk_size"] = 16

    low_vram_gpu = (
        not use_cpu
        and torch.cuda.is_available()
        and (torch.cuda.get_device_properties(0).total_memory < 20 * (1024 ** 3))
    )
    if smoke or low_vram_gpu:
        exec_mb["max_transcript_groups_per_forward"] = 1
        exec_mb["max_pair_rows_per_forward"] = max(D_ref, 32)
        exec_mb["max_padded_codon_tokens_per_forward"] = 48000
        cfg["model"]["gamma_centering"]["reference"]["chunk_size"] = 8

    cfg["training"]["execution_microbatching"] = exec_mb
    cfg["training"]["grouped_optimizer_batch"] = copy.deepcopy(ncfg["grouped_optimizer_batch"])
    if smoke:
        cfg["training"]["grouped_optimizer_batch"]["target_unique_transcripts_per_optimizer_step"] = 8

    cfg["trainer"].update(
        accelerator="cpu" if use_cpu else "gpu",
        devices=1 if use_cpu else [0],
        num_nodes=1,
        precision="32-true" if use_cpu else str(ncfg["precision"]),
        max_epochs=2 if smoke else int(ncfg["max_epochs"]),
        accumulate_grad_batches=1,
        use_distributed_sampler=False,
    )
    cfg["callbacks"].update(
        early_stopping_patience=int(ncfg["early_stopping_patience"]),
        save_best_pcc_checkpoint=False,
    )
    cfg["metrics"].update(
        log_example_plot=False,
        log_validation_transcript_mu_pcc_distribution=False,
    )
    cfg["orchestrator"] = {
        "experiment": str(design["study_id"]),
        "suite": str(task["suite"]),
        "panel_id": panel_id,
        "N": int(task["N"]),
        "arm": str(task["arm"]),
        "training_seed": int(design["seed"]),
    }
    return cfg


def _export_neural_val_and_test_readouts(
    cfg_dict: dict[str, Any],
    run_dir: Path,
    split_payload: dict[str, Any],
    post_cfg: dict[str, Any],
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Load `best_val_loss` checkpoint and export compact validation/test `(L_t, L'_t, log_gamma)`."""
    from omegaconf import OmegaConf
    from analyses.analyze_real_panel_posthoc_robustness_streaming import SequenceBatchEncoder
    from main_ribounmix_multidataset import (
        find_prediction_checkpoint,
        load_weights_only,
        open_file,
        resolve_gamma_reference_panel,
    )
    from Models.RiboUnmix import RiboUnmix
    from Models.RiboUnmixLightningModule import RiboUnmixLightningModule
    from lightning.pytorch.utilities import move_data_to_device

    ckpt_str = find_prediction_checkpoint(
        run_dir / "checkpoints", "best_val_loss", validation_monitor="val_loss"
    )
    if ckpt_str is None:
        raise FileNotFoundError(f"No best_val_loss checkpoint found in {run_dir / 'checkpoints'}")

    cfg = OmegaConf.create(cfg_dict)
    dlist = [str(d) for d in cfg.experiment.dataset]
    D = len(dlist)
    nt_enc = open_file(cfg.paths.encodings.nt)
    c2aa_enc = open_file(cfg.paths.encodings.codon_to_aa)
    codon_enc = open_file(cfg.paths.encodings.codon)
    aa_enc = open_file(cfg.paths.encodings.aa)
    ds_enc = open_file(cfg.paths.encodings.datasets)

    gamma_panel = resolve_gamma_reference_panel(
        cfg=cfg, experiment_datasets=dlist, dataset_encoding=ds_enc
    )
    torch_model = RiboUnmix(
        model_configs=cfg.model,
        eps=float(cfg.model.get("eps", 1.0e-8)),
        selected_dataset_names=gamma_panel["selected_names"],
        selected_dataset_ids=gamma_panel["selected_ids"],
        reference_dataset_names=gamma_panel["reference_names"],
        reference_dataset_ids=gamma_panel["reference_ids"],
        reference_dataset_quality_weights=gamma_panel["reference_quality"],
        nt_encoding=nt_enc,
        codon_to_aa_encoding=c2aa_enc,
        codon_encoding=codon_enc,
        aa_encoding=aa_enc,
    )
    lit_module = RiboUnmixLightningModule(torch_model, config=cfg, dataset_encoding=ds_enc)
    load_weights_only(lit_module, ckpt_str)
    lit_module.to(device)
    lit_module.eval()
    lit_module.requires_grad_(False)
    model = lit_module.model

    encoder = SequenceBatchEncoder(
        nt_encoding=nt_enc,
        codon_to_aa_encoding=c2aa_enc,
        codon_encoding=codon_enc,
        aa_encoding=aa_enc,
        dataset_encoding=ds_enc,
        additional_sequence_features={},
        dummy_dataset_name=dlist[0],
    )

    val_ids = [str(x) for x in split_payload["common_validation_ids"]]
    test_ids = [str(x) for x in split_payload["common_test_ids"]]
    needed = set(val_ids) | set(test_ids)
    seq_tbl = pq.read_table(cfg.paths.sequences_path, columns=["transcript_id", "codons"])
    codons_by_tid: dict[str, tuple[str, ...]] = {}
    for tid_raw, cod_raw in zip(
        seq_tbl.column("transcript_id").to_pylist(),
        seq_tbl.column("codons").to_pylist(),
        strict=True,
    ):
        tid = str(tid_raw)
        if tid in needed:
            codons_by_tid[tid] = tuple(str(c).upper().replace("U", "T") for c in cod_raw)

    ds_ids = gamma_panel["reference_ids"]
    use_bf16 = device.type == "cuda" and "bf16" in str(cfg.trainer.precision).lower()
    ac_ctx = (
        (lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16))
        if use_bf16
        else contextlib.nullcontext
    )

    def infer_one_transcript(tid: str) -> tuple[np.ndarray, np.ndarray]:
        codons = codons_by_tid[tid]
        L = len(codons)
        chunk_sz = max(1, min(32, 32000 // max(L, 1)))
        model.gamma_reference_chunk_size = chunk_sz
        batch = move_data_to_device(encoder.collate([(tid, codons)]), device)
        logs = np.empty((D, L), dtype=np.float64)
        L_bio_out: np.ndarray | None = None
        for st in range(0, D, chunk_sz):
            cnt = min(chunk_sz, D - st)
            with torch.inference_mode(), ac_ctx():
                _, _, extra = model(
                    x_packed=batch[2],
                    codon_ids=batch[6].expand(cnt, -1),
                    id_datasets=torch.tensor(ds_ids[st:st + cnt], device=device, dtype=torch.long),
                    mask=batch[5].expand(cnt, -1),
                    target=batch[3].expand(cnt, -1),
                    sample_ids=[tid] * cnt,
                    transcript_group_index=torch.zeros(cnt, dtype=torch.long, device=device),
                )
            logs[st:st + cnt] = extra["log_gamma"].detach().float().cpu().numpy()[:, :L]
            if st == 0:
                L_bio_out = extra["L_bio"][0, :L].detach().float().cpu().numpy().astype(np.float64)
        assert L_bio_out is not None
        return L_bio_out, logs

    # 1. Validation pass -> observable Proposition-2 inverse-variance weights pi'_d + validation geometry
    val_gamma_stacks: list[np.ndarray] = []
    val_sq_dist_sum = np.zeros((D, D), dtype=np.float64)
    for tid in val_ids:
        _, logs_v = infer_one_transcript(tid)
        val_gamma_stacks.append(np.exp(np.clip(logs_v, -15.0, 15.0)))
        # Double-centred log_gamma residual distance across datasets (gauge-invariant!)
        centered = logs_v - logs_v.mean(axis=1, keepdims=True)
        norms = np.sum(centered * centered, axis=1)
        sq_d = (norms[:, None] + norms[None, :] - 2.0 * (centered @ centered.T)) / float(logs_v.shape[1])
        val_sq_dist_sum += np.maximum(sq_d, 0.0)

    pi_prime, v_hat = compute_observable_inverse_variance_weights(
        val_gamma_stacks, return_variances=True
    )
    del val_gamma_stacks
    val_rms_dist = np.sqrt(val_sq_dist_sum / float(max(len(val_ids), 1)))

    # 2. Test pass -> native L_t, Step-1 L'_t, compact float16 log_gamma stack (for R3), and test geometry
    tau = float(post_cfg.get("tau", 2.0))
    test_tids_sorted = sorted(test_ids)
    lengths = np.asarray([len(codons_by_tid[t]) for t in test_tids_sorted], dtype=np.int32)
    offsets = np.zeros(len(test_tids_sorted) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    total_tok = int(offsets[-1])

    flat_L = np.empty(total_tok, dtype=np.float32)
    flat_L_prime = np.empty(total_tok, dtype=np.float32)
    save_full_gamma = D <= 40  # Store per-test-codon float16 log_gamma on all R1a (D<=29) & R1b (D<=27) panels
    flat_log_gamma = np.empty((D, total_tok), dtype=np.float16) if save_full_gamma else None
    test_sq_dist_sum = np.zeros((D, D), dtype=np.float64)

    for i, tid in enumerate(test_tids_sorted):
        L_b, logs_t = infer_one_transcript(tid)
        g_t = np.exp(np.clip(logs_t, -15.0, 15.0))
        L_p, _, _ = reanchor_power_gauge(L_b, g_t, pi_prime, tau=tau)
        sl = slice(int(offsets[i]), int(offsets[i + 1]))
        flat_L[sl] = L_b.astype(np.float32)
        flat_L_prime[sl] = L_p.astype(np.float32)
        if flat_log_gamma is not None:
            flat_log_gamma[:, sl] = np.clip(logs_t, -12.0, 12.0).astype(np.float16)
        centered = logs_t - logs_t.mean(axis=1, keepdims=True)
        norms = np.sum(centered * centered, axis=1)
        sq_d = (norms[:, None] + norms[None, :] - 2.0 * (centered @ centered.T)) / float(logs_t.shape[1])
        test_sq_dist_sum += np.maximum(sq_d, 0.0)

    test_rms_dist = np.sqrt(test_sq_dist_sum / float(max(len(test_tids_sorted), 1)))

    arm_name = str(cfg_dict["orchestrator"]["arm"])
    readouts = {
        f"{arm_name}__L": flat_L,
        f"{arm_name}__L_prime": flat_L_prime,
    }
    npz_payload: dict[str, np.ndarray] = {
        "transcript_ids": np.asarray(test_tids_sorted, dtype="U64"),
        "offsets": offsets,
        "datasets": np.asarray(dlist, dtype="U64"),
        "pi_prime": pi_prime.astype(np.float64),
        "v_hat": v_hat.astype(np.float64),
        **{f"pred__{k}": v for k, v in readouts.items()},
    }
    if flat_log_gamma is not None:
        npz_payload["log_gamma_f16"] = flat_log_gamma

    np.savez_compressed(run_dir / "test_predictions.npz", **npz_payload)
    np.savez_compressed(
        run_dir / "gamma_geometry_summary.npz",
        datasets=np.asarray(dlist, dtype="U64"),
        val_rms_distance=val_rms_dist,
        test_rms_distance=test_rms_dist,
        v_hat=v_hat,
        pi_prime=pi_prime,
    )
    _write_json_atomic(
        run_dir / "readouts.json",
        {
            "readouts": list(readouts.keys()),
            "has_log_gamma_f16": bool(save_full_gamma),
            "checkpoint_name": Path(ckpt_str).name,
        },
    )
    _write_json_atomic(
        run_dir / "val_inverse_variance_weights.json",
        {
            "datasets": dlist,
            "v_hat": [float(x) for x in v_hat.tolist()],
            "pi_prime": [float(x) for x in pi_prime.tolist()],
            "effective_N_pi_prime": float(1.0 / np.sum(pi_prime * pi_prime)),
            "validation_transcript_count": len(val_ids),
            "checkpoint_name": Path(ckpt_str).name,
        },
    )
    return {
        "checkpoint_name": Path(ckpt_str).name,
        "readouts": list(readouts.keys()),
        "effective_N_pi_prime": float(1.0 / np.sum(pi_prime * pi_prime)),
    }


def _execute_competitors_task(
    task: dict[str, Any],
    design: dict[str, Any],
    output_root: Path,
    split_payload: dict[str, Any],
    *,
    device: torch.device,
    smoke: bool = False,
) -> dict[str, Any]:
    run_dir = _resolve_task_run_dir(output_root, task)
    run_dir.mkdir(parents=True, exist_ok=True)
    ds_yaml = yaml.safe_load((ROOT / str(design["paths"]["dataset_yaml"])).read_text(encoding="utf-8"))["dataset_path"]
    abs_mapping = {d: str((ROOT / str(ds_yaml[d])).resolve()) for d in task["datasets"]}
    panel_id = str(task["panel"])
    folds = {
        "train": split_payload["panel_train_eligible_ids"][panel_id],
        "validation": split_payload["common_validation_ids"],
        "test": split_payload["common_test_ids"],
    }

    bundle = load_hek293_panel_bundle(
        panel_id=panel_id,
        datasets=task["datasets"],
        dataset_paths=abs_mapping,
        sequences_path=ROOT / str(design["paths"]["sequences_parquet"]),
        folds=folds,
        encodings_dir=ROOT / str(design["paths"]["encodings_dir"]),
        max_train_transcripts=48 if smoke else None,
    )
    ccfg = design["competitors"]
    seed = int(design["seed"])

    ch_fit = fit_hek293_choros_glm(
        bundle,
        device=device,
        ridge_lambda=float(ccfg["ridge_lambda"]),
        adam_steps=12 if smoke else int(ccfg["choros_adam_steps"]),
        lr=float(ccfg["lr"]),
        seed=seed,
    )
    ch_fit.save_npz(run_dir / "choros_glm_params.npz")

    cb_fit = fit_hek293_codon_combat_glm(
        bundle,
        device=device,
        ridge_lambda=float(ccfg["ridge_lambda"]),
        adam_steps=12 if smoke else int(ccfg["codon_combat_adam_steps"]),
        lr=float(ccfg["lr"]),
        seed=seed,
    )
    cb_fit.save_npz(run_dir / "codon_combat_glm_params.npz")

    test_tids_sorted = sorted(folds["test"])
    lengths = np.asarray([len(bundle.features_by_tid[t]["codon_ids"]) for t in test_tids_sorted], dtype=np.int32)
    offsets = np.zeros(len(test_tids_sorted) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    total_tok = int(offsets[-1])

    readout_names = (
        "average",
        "average_shape",
        "weighted_average",
        "weighted_average_shape",
        "choros_epa_seq",
        "choros_avg",
        "choros_eb",
        "codon_combat_seq",
        "codon_combat_avg",
        "codon_combat_eb",
    )
    flat_preds = {r: np.empty(total_tok, dtype=np.float32) for r in readout_names}

    for i, tid in enumerate(test_tids_sorted):
        sl = slice(int(offsets[i]), int(offsets[i + 1]))
        y_dl = bundle.consensus_counts_by_tid[tid]
        feats = bundle.features_by_tid[tid]
        avgs = compute_hek293_count_averages(y_dl, bundle.train_qc_weights)
        ch_p = predict_hek293_choros_for_gene(feats, ch_fit, bundle.train_qc_weights, y_dl=y_dl)
        cb_p = predict_hek293_codon_combat_for_gene(feats, cb_fit, bundle.train_qc_weights, y_dl=y_dl)
        merged = {**avgs, **ch_p, **cb_p}
        for rname in readout_names:
            flat_preds[rname][sl] = merged[rname]

    np.savez_compressed(
        run_dir / "test_predictions.npz",
        transcript_ids=np.asarray(test_tids_sorted, dtype="U64"),
        offsets=offsets,
        datasets=np.asarray(bundle.datasets, dtype="U64"),
        train_qc_weights=bundle.train_qc_weights,
        **{f"pred__{k}": v for k, v in flat_preds.items()},
    )
    _write_json_atomic(
        run_dir / "readouts.json",
        {"readouts": list(readout_names), "has_log_gamma_f16": False},
    )
    return {
        "readouts": list(readout_names),
        "choros_sec": ch_fit.elapsed_sec,
        "codon_combat_sec": cb_fit.elapsed_sec,
        "choros_mean_alpha": float(np.mean(ch_fit.alpha)),
        "codon_combat_mean_alpha": float(np.mean(cb_fit.alpha)),
    }


def _cfg_dict_matches_neural_design(saved: dict[str, Any], design: dict[str, Any]) -> bool:
    ncfg = design["neural"]
    saved_loss = saved.get("loss") or {}
    target_loss = ncfg["loss"]
    for k in (
        "replica_nb_weight",
        "consensus_raw_pcc_weight",
        "consensus_nb_vst_pcc_weight",
        "gamma_reg_weight",
        "nb_mean_gradient_beta",
    ):
        if abs(float(saved_loss.get(k, -999.0)) - float(target_loss.get(k, 0.0))) > 1e-9:
            return False
    if str(saved_loss.get("experiment_mode", "")) != str(target_loss.get("experiment_mode", "")):
        return False
    saved_model = saved.get("model") or {}
    if str(saved_model.get("alpha_mode", "")) != str(ncfg["alpha_mode"]):
        return False
    saved_ru = saved_model.get("ribounmix") or {}
    if str(saved_ru.get("amplitude_mode", "")) != str(ncfg["amplitude_mode"]):
        return False
    if "cross_replica_scale_mode" in ncfg:
        if str(saved_ru.get("cross_replica_scale_mode", "")) != str(ncfg["cross_replica_scale_mode"]):
            return False
    saved_init_ls = (
        (saved_model.get("dataset_bias_params") or {})
        .get("dataset_log_sigma_submodule_params") or {}
    ).get("init_log_sigma")
    if saved_init_ls is None or abs(float(saved_init_ls) - float(ncfg["init_log_sigma"])) > 1e-6:
        return False
    return True


def neural_run_matches_design(run_dir: Path, design: dict[str, Any]) -> bool:
    """Verify an existing neural task directory matches the active `design['neural']` objective,
    and that any `done.json` was actually produced by a matching run (not left over from a stale run
    while a new run overwrote `runtime_config/config.yaml`)."""
    cfg_file = run_dir / "runtime_config" / "config.yaml"
    if not cfg_file.is_file():
        return False
    try:
        saved = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
    except Exception:
        return False
    if not _cfg_dict_matches_neural_design(saved, design):
        return False

    done_file = run_dir / "done.json"
    if done_file.is_file():
        t_done = done_file.stat().st_mtime
        t_cfg = cfg_file.stat().st_mtime
        # If runtime_config was rewritten well after done.json, done.json is stale from an earlier run.
        if t_cfg > t_done + 60.0:
            return False
        log_cfgs = sorted(run_dir.rglob("logs/**/config.yaml"), key=lambda p: p.stat().st_mtime)
        if log_cfgs:
            earlier = [p for p in log_cfgs if p.stat().st_mtime <= t_done + 120.0]
            prod_cfg_p = earlier[-1] if earlier else log_cfgs[-1]
            try:
                prod_saved = yaml.safe_load(prod_cfg_p.read_text(encoding="utf-8")) or {}
            except Exception:
                return False
            if not _cfg_dict_matches_neural_design(prod_saved, design):
                return False
    return True


def _clean_stale_neural_run_dir(run_dir: Path) -> None:
    """Remove stale neural checkpoints, logs, and prediction archives while keeping `.task.lock`."""
    for sub in ("checkpoints", "predictions", "logs", "hydra", "runtime_config"):
        p = run_dir / sub
        if p.is_dir():
            shutil.rmtree(p)
    for fn in (
        "done.json",
        "test_predictions.npz",
        "gamma_geometry_summary.npz",
        "readouts.json",
        "val_inverse_variance_weights.json",
    ):
        fp = run_dir / fn
        if fp.is_file():
            fp.unlink()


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
    is_valid_done = (
        done_path.is_file()
        and (task["kind"] != "neural" or neural_run_matches_design(run_dir, design))
    )
    if is_valid_done and not force:
        print(f"[HEK293 Skip] Task {task['index']:02d} ({task['task_id']}) already completed.", flush=True)
        return json.loads(done_path.read_text(encoding="utf-8"))

    run_dir.mkdir(parents=True, exist_ok=True)
    lock_file = run_dir / ".task.lock"
    with lock_file.open("w") as lfp:
        fcntl.flock(lfp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        is_valid_done = (
            done_path.is_file()
            and (task["kind"] != "neural" or neural_run_matches_design(run_dir, design))
        )
        if is_valid_done and not force:
            return json.loads(done_path.read_text(encoding="utf-8"))

        t0 = time.perf_counter()
        split_payload = json.loads((output_root / "prepared" / "split.json").read_text(encoding="utf-8"))
        print(
            f"[HEK293 Start] Task {task['index']:02d} | {task['task_id']} (D={task['N']}) | device={device} | smoke={smoke}",
            flush=True,
        )

        if task["kind"] == "competitors":
            meta = _execute_competitors_task(
                task, design, output_root, split_payload, device=device, smoke=smoke
            )
        elif task["kind"] == "neural":
            has_existing_artifacts = any(
                (run_dir / x).exists()
                for x in ("runtime_config", "checkpoints", "done.json", "test_predictions.npz")
            )
            if force or (has_existing_artifacts and not neural_run_matches_design(run_dir, design)):
                reason = "--force" if force else "stale neural config mismatch"
                print(f"[HEK293 Clean] Clearing previous neural artifacts in {run_dir} ({reason})", flush=True)
                _clean_stale_neural_run_dir(run_dir)
            use_cpu = device.type == "cpu"
            cfg_dict = _build_runtime_hydra_config(
                design, output_root, task, smoke=smoke, use_cpu=use_cpu
            )
            # Check if an interrupted run with matching config left a full-state `last.ckpt` for automatic resume
            last_ckpts = sorted((run_dir / "checkpoints").rglob("last.ckpt"))
            if last_ckpts and not force:
                resume_ckpt = str(last_ckpts[-1].resolve())
                print(f"[HEK293 Resume] Resuming Trainer state from {resume_ckpt}", flush=True)
                cfg_dict["experiment"]["from_checkpoint"] = True
                cfg_dict["experiment"]["resume_training_state"] = True
                cfg_dict["experiment"]["resume_checkpoint_path"] = resume_ckpt
            cfg_dir = run_dir / "runtime_config"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            cfg_file = cfg_dir / "config.yaml"
            cfg_file.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")

            # Bypass Hydra's argparse CLI (breaks on Python 3.14 due to LazyCompletionHelp);
            # load the resolved YAML directly via OmegaConf and invoke run_training_from_cfg.
            cmd = [
                sys.executable,
                "-u",
                "-c",
                (
                    "import sys; "
                    "from omegaconf import OmegaConf; "
                    "from main_ribounmix_multidataset import run_training_from_cfg; "
                    "run_training_from_cfg(OmegaConf.load(sys.argv[1]))"
                ),
                str(cfg_file.resolve()),
            ]
            env = dict(os.environ)
            env.setdefault("RIBOUNMIX_LOGGER_VERSION", "v0")
            subprocess.run(cmd, cwd=ROOT, env=env, check=True)

            meta = _export_neural_val_and_test_readouts(
                cfg_dict,
                run_dir,
                split_payload,
                design["postprocessing"],
                device=device,
            )
        else:
            raise ValueError(f"Unknown task kind {task['kind']!r}")

        done_payload = {
            "task_id": task["task_id"],
            "index": task["index"],
            "suite": task["suite"],
            "panel": task["panel"],
            "arm": task["arm"],
            "N": task["N"],
            "smoke": bool(smoke),
            "elapsed_sec": time.perf_counter() - t0,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "meta": meta,
        }
        _write_json_atomic(done_path, done_payload)
        print(
            f"[HEK293 Done] Task {task['index']:02d} | {task['task_id']} | {done_payload['elapsed_sec']:.1f}s",
            flush=True,
        )
        return done_payload


def _filter_tasks(
    tasks: list[dict[str, Any]],
    output_root: Path,
    design: dict[str, Any],
    *,
    suites: str = "",
    panels: str = "",
    arms: str = "",
    pending_only: bool = False,
) -> list[dict[str, Any]]:
    s_set = {x.strip() for x in suites.split(",") if x.strip()}
    p_set = {x.strip() for x in panels.split(",") if x.strip()}
    a_set = {x.strip() for x in arms.split(",") if x.strip()}
    out = []
    for t in tasks:
        if s_set and t["suite"] not in s_set:
            continue
        if p_set and t["panel"] not in p_set:
            continue
        if a_set and t["arm"] not in a_set:
            continue
        if pending_only:
            rdir = _resolve_task_run_dir(output_root, t)
            is_done = (rdir / "done.json").is_file() and (
                t["kind"] != "neural" or neural_run_matches_design(rdir, design)
            )
            if is_done:
                continue
        out.append(t)
    return out


def print_status(manifest: dict[str, Any], output_root: Path, design: dict[str, Any]) -> None:
    tasks = manifest["tasks"]
    done_cnt = 0
    for t in tasks:
        rdir = _resolve_task_run_dir(output_root, t)
        has_done = (rdir / "done.json").is_file()
        matches = (t["kind"] != "neural") or neural_run_matches_design(rdir, design)
        is_done = has_done and matches
        done_cnt += int(is_done)
        status_str = "DONE" if is_done else ("STALE" if has_done else "PENDING")
        print(f"  [{t['index']:02d}] {status_str:7s} | {t['task_id']} (D={t['N']})")
    print(f"\nCompleted {done_cnt}/{len(tasks)} tasks in {output_root}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--list-tasks", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--run-task", type=int, default=None)
    parser.add_argument("--run-all-filtered", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--suites", type=str, default="")
    parser.add_argument("--panels", type=str, default="")
    parser.add_argument("--arms", type=str, default="")
    parser.add_argument("--pending-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    design = yaml.safe_load(args.design.read_text(encoding="utf-8"))
    output_root = args.output_root.resolve()

    if args.prepare:
        prepare_campaign(design, output_root, smoke=args.smoke)

    manifest_p = output_root / "experiment_manifest.json"
    if args.list_tasks or args.status or args.run_task is not None or args.run_all_filtered or args.analyze:
        if not manifest_p.is_file():
            prepare_campaign(design, output_root, smoke=args.smoke)
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    else:
        return

    if args.status:
        print_status(manifest, output_root, design)
        return

    if args.list_tasks:
        filtered = _filter_tasks(
            manifest["tasks"],
            output_root,
            design,
            suites=args.suites,
            panels=args.panels,
            arms=args.arms,
            pending_only=args.pending_only,
        )
        for t in filtered:
            print(t["index"])
        return

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")

    if args.run_task is not None:
        tasks = manifest["tasks"]
        if not 0 <= args.run_task < len(tasks):
            raise IndexError(f"--run-task {args.run_task} out of range 0..{len(tasks) - 1}")
        execute_single_task(
            tasks[args.run_task], design, output_root, device=device, smoke=args.smoke, force=args.force
        )

    if args.run_all_filtered:
        filtered = _filter_tasks(
            manifest["tasks"],
            output_root,
            design,
            suites=args.suites,
            panels=args.panels,
            arms=args.arms,
            pending_only=args.pending_only,
        )
        for t in filtered:
            execute_single_task(
                t, design, output_root, device=device, smoke=args.smoke, force=args.force
            )

    if args.analyze:
        from analyses.analyze_hek293_icml_real import analyze_hek293_campaign
        analyze_hek293_campaign(design, output_root)


if __name__ == "__main__":
    main()
