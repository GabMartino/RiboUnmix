#!/usr/bin/env python3
"""Compare controlled RiboUnmix with ungauged and independent baselines.

Every shared-output comparison uses the same prepared test genes, oracle H,
and simulator occupancy q_bar. For the ungauged/independent models the shared
output is the normalized equal-weight geometric mean of *predicted dataset
shapes*; the ungauged joint model's internal L is never evaluated as biology.
No fitted model is loaded and no test count is used to form that aggregate.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analyses.analyze_synthetic_input_data import iter_rows
from analyses.analyze_synthetic_controlled_studies import (
    _cluster_median_ci, _count_rows, _gene_ids, _oracle_rows,
    _read_json, _resolve_saved_file, _sha256, _write_csv, profile_metrics,
    STOP_CODON_IDS,
)
from analyses.analyze_synthetic_correction_interventions import nb2_nll
from run_synthetic_controlled_bias import DATASETS

METHODS = ("RiboUnmix_normalized", "pooled_gamma_one",
           "ungauged_joint_aggregate", "independent_aggregate")
METRICS = ("H_pcc", "H_rmse", "q_pcc", "q_rmse", "count_nb_nll_raw")


def geometric_aggregate(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Mean-one equal-weight geometric aggregate of two positive shapes."""
    if a.shape != b.shape or a.ndim != 1 or a.size < 2:
        raise ValueError("Dataset shapes must share a nontrivial positional support")
    if (not np.isfinite(a).all() or not np.isfinite(b).all()
            or np.any(a <= 0) or np.any(b <= 0)):
        raise ValueError("Dataset shapes must be finite and positive")
    log_shape = 0.5 * (np.log(a) + np.log(b))
    shape = np.exp(log_shape - np.max(log_shape))
    return shape / shape.mean()


def _shapes(path: Path, test_ids: set[str], task_id: str,
            expected_datasets: set[int]) -> dict[str, dict[int, tuple[np.ndarray, tuple[Any, ...]]]]:
    needed = {"transcript_id", "dataset_id", "length", "mask", "codon_ids", "shape", "task_id"}
    if not needed.issubset(pq.read_schema(path).names):
        raise ValueError(f"Dataset-shape export is incomplete: {path}")
    result: dict[str, dict[int, tuple[np.ndarray, tuple[Any, ...]]]] = {}
    for row in iter_rows(path, sorted(needed), batch_size=32):
        tid, dataset_id = str(row["transcript_id"]), int(row["dataset_id"])
        if (tid not in test_ids or dataset_id not in expected_datasets
                or row["task_id"] != task_id or dataset_id in result.get(tid, {})):
            raise ValueError(f"Unexpected or duplicate baseline shape: {tid}/{dataset_id}")
        n = int(row["length"])
        shape = np.asarray(row["shape"], dtype=np.float64)
        if (shape.shape != (n,) or row["mask"] != [True] * n
                or len(row["codon_ids"]) != n or np.any(shape <= 0)
                or not np.isfinite(shape).all() or abs(float(shape.mean()) - 1) > 2e-4):
            raise ValueError(f"Invalid baseline shape or mask: {tid}/{dataset_id}")
        support = (n, tuple(row["mask"]), tuple(row["codon_ids"]))
        result.setdefault(tid, {})[dataset_id] = shape, support
    if set(result) != test_ids or any(set(rows) != expected_datasets for rows in result.values()):
        raise ValueError(f"Baseline shapes do not cover every test transcript/dataset: {task_id}")
    return result


def _ribounmix_shapes(prediction_path: Path, test_ids: set[str]
                      ) -> dict[str, dict[int, tuple[np.ndarray, tuple[Any, ...]]]]:
    columns = ("transcript_id", "dataset_id", "length", "mask", "codon_ids", "normalized_shape")
    if not set(columns).issubset(pq.read_schema(prediction_path).names):
        raise ValueError(f"RiboUnmix count prediction lacks shape fields: {prediction_path}")
    result: dict[str, dict[int, tuple[np.ndarray, tuple[Any, ...]]]] = {}
    for row in iter_rows(prediction_path, columns, batch_size=32):
        tid, d = str(row["transcript_id"]), int(row["dataset_id"])
        if tid not in test_ids or d not in (0, 1) or d in result.get(tid, {}):
            raise ValueError(f"Unexpected RiboUnmix test row: {tid}/{d}")
        n = int(row["length"])
        shape = np.asarray(row["normalized_shape"], dtype=np.float64)
        support = (n, tuple(row["mask"]), tuple(row["codon_ids"]))
        if (shape.shape != (n,) or support[1] != (True,) * n
                or len(support[2]) != n or not np.isfinite(shape).all()
                or np.any(shape <= 0) or abs(float(shape.mean()) - 1) > 2e-4):
            raise ValueError(f"Invalid RiboUnmix shape or mask: {tid}/{d}")
        result.setdefault(tid, {})[d] = shape, support
    if set(result) != test_ids or any(set(rows) != {0, 1} for rows in result.values()):
        raise ValueError("RiboUnmix test predictions lack either dataset")
    return result


def _shared_L(path: Path, test_ids: set[str], task_id: str
              ) -> dict[str, tuple[np.ndarray, tuple[Any, ...]]]:
    columns = ("transcript_id", "transcript_length", "L_t", "valid_position_mask", "codon_ids", "run_id")
    if not set(columns).issubset(pq.read_schema(path).names):
        raise ValueError(f"Compact L export is incomplete: {path}")
    result: dict[str, tuple[np.ndarray, tuple[Any, ...]]] = {}
    for row in iter_rows(path, columns, batch_size=32):
        tid = str(row["transcript_id"])
        if tid not in test_ids or tid in result or row["run_id"] != task_id:
            raise ValueError(f"Unexpected compact L: {tid}")
        n = int(row["transcript_length"])
        L = np.asarray(row["L_t"], dtype=np.float64)
        support = (n, tuple(row["valid_position_mask"]), tuple(row["codon_ids"]))
        if (L.shape != (n,) or support[1] != (True,) * n or len(support[2]) != n
                or not np.isfinite(L).all() or np.any(L <= 0)
                or abs(float(L.mean()) - 1) > 1e-4):
            raise ValueError(f"Invalid mean-one L support: {tid}")
        result[tid] = L, support
    if set(result) != test_ids:
        raise ValueError("Compact L does not cover common test cohort")
    return result


def _status_output(root: Path, task: dict[str, Any], *, kind: str) -> dict[str, Path] | None:
    task_root = root / "runs" / task["task_id"]
    path = task_root / "execution_status.json"
    status = _read_json(path) if path.is_file() else {}
    if status.get("status") != "complete":
        return None
    fields = (("test_count_predictions", "common_test_L_profiles") if kind == "source"
              else ("test_shapes",))
    resolved = {key: _resolve_saved_file(str(status[key]), task_root)[0] for key in fields}
    resolved["status_path"] = path
    return resolved


def _regime_task_map(source: dict[str, Any], baselines: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    result: dict[str, dict[str, dict[str, Any]]] = {}
    for task in source["tasks"]:
        if task["arm"] in {"full_normalized", "gamma_unity"}:
            result.setdefault(task["regime"], {})[task["arm"]] = task
    for task in baselines["tasks"]:
        result.setdefault(task["regime"], {})[task["arm"]] = task
    return result


def _raw_nll(dataset_shapes: dict[int, tuple[np.ndarray, tuple[Any, ...]]],
             raw: tuple[np.ndarray, np.ndarray], alpha: float) -> float:
    values = []
    for d in (0, 1):
        shape, _ = dataset_shapes[d]
        for replica in raw[d]:
            modeled_length = shape.size
            if replica.shape != (modeled_length,) or replica[-1] != 0:
                raise ValueError("Raw count and predicted shape supports differ")
            scale = max(float(replica.mean()), 1e-8)
            values.append(nb2_nll(replica[:-1], scale * shape[:-1], alpha))
    return float(np.mean(values))


def analyze(source_root: Path, baseline_root: Path, output_dir: Path, *,
            allow_partial: bool, audit_only: bool, draws: int, seed: int,
            gene_map_path: Path | None = None) -> dict[str, Any]:
    source = _read_json(source_root / "experiment_manifest.json")
    baselines = _read_json(baseline_root / "experiment_manifest.json")
    if (source.get("study_id") != "synthetic_controlled_bias_v1"
            or baselines.get("study_id") != "synthetic_joint_baselines_v1"
            or baselines["source_manifest_sha256"] != _sha256(source_root / "experiment_manifest.json")
            or baselines["source_split_sha256"] != _sha256(source_root / "transcript_split_manifest.json")):
        raise ValueError("Baseline campaign does not match this frozen controlled source")
    split = _read_json(source_root / "transcript_split_manifest.json")
    test_ids = list(map(str, split["common_test_ids"]))
    if not test_ids or len(test_ids) != len(set(test_ids)):
        raise ValueError("Invalid common test transcript IDs")
    task_map = _regime_task_map(source, baselines)
    required = {"full_normalized", "gamma_unity", "joint_ungauged", "independent_A", "independent_B"}
    eligible: dict[str, dict[str, dict[str, Path]]] = {}
    audit: list[dict[str, Any]] = []
    for regime in sorted({task["regime"] for task in baselines["tasks"]}):
        tasks = task_map.get(regime, {})
        if set(tasks) != required:
            raise ValueError(f"Baseline/source arm inventory is incomplete for {regime}")
        outputs: dict[str, dict[str, Path]] = {}
        for arm, task in tasks.items():
            kind = "source" if arm in {"full_normalized", "gamma_unity"} else "baseline"
            found = _status_output(source_root if kind == "source" else baseline_root,
                                   task, kind=kind)
            audit.append({"regime": regime, "arm": arm,
                          "task_id": task["task_id"], "complete": found is not None})
            if found is not None:
                outputs[arm] = found
        if set(outputs) == required:
            eligible[regime] = outputs
    overview = {"expected_regimes": len({task["regime"] for task in baselines["tasks"]}),
                "complete_regimes": len(eligible), "test_transcripts": len(test_ids),
                "tasks": audit}
    print(json.dumps(overview, indent=2))
    if audit_only:
        return overview
    if not allow_partial and len(eligible) != overview["expected_regimes"]:
        raise RuntimeError("Refusing final baseline comparison while any regime is incomplete")
    if not eligible:
        raise RuntimeError("No regime has all source and baseline predictions complete")
    if draws < 100:
        raise ValueError("At least 100 gene-cluster bootstrap draws are required")
    if output_dir.exists():
        raise FileExistsError(f"Analysis output already exists: {output_dir}")
    gene_path = gene_map_path if gene_map_path is not None else Path(source["source_paths"]["gene_map"])
    if not gene_path.is_file():
        raise FileNotFoundError(f"Prepared gene map is unavailable at {gene_path}; use --gene-map")
    gene_map_sha256 = _sha256(gene_path)
    if gene_map_sha256 != source["source_sha256"]["gene_map"]:
        raise ValueError("Gene map differs from the file recorded in the prepared source manifest")
    genes = _gene_ids(gene_path, set(test_ids))
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    rows: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    with tempfile.TemporaryDirectory(prefix=f".{output_dir.name}.", dir=output_dir.parent) as temporary:
        stage = Path(temporary)
        columns = ("regime", "method", "transcript_id", "gene_id", "n_codons", *METRICS)
        with (stage / "per_transcript.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for regime, outputs in eligible.items():
                oracle = _oracle_rows(source_root / "data" / regime / "oracle.parquet", set(test_ids))
                raw = tuple(_count_rows(source_root / "data" / regime / f"{name}.parquet", set(test_ids))
                            for name in DATASETS)
                normalized_task = task_map[regime]["full_normalized"]
                pooled_task = task_map[regime]["gamma_unity"]
                normalized_L = _shared_L(outputs["full_normalized"]["common_test_L_profiles"],
                                         set(test_ids), normalized_task["task_id"])
                pooled_L = _shared_L(outputs["gamma_unity"]["common_test_L_profiles"],
                                     set(test_ids), pooled_task["task_id"])
                normalized_shapes = _ribounmix_shapes(outputs["full_normalized"]["test_count_predictions"], set(test_ids))
                pooled_shapes = _ribounmix_shapes(outputs["gamma_unity"]["test_count_predictions"], set(test_ids))
                joint = _shapes(outputs["joint_ungauged"]["test_shapes"], set(test_ids),
                                task_map[regime]["joint_ungauged"]["task_id"], {0, 1})
                separate_A = _shapes(outputs["independent_A"]["test_shapes"], set(test_ids),
                                     task_map[regime]["independent_A"]["task_id"], {0})
                separate_B = _shapes(outputs["independent_B"]["test_shapes"], set(test_ids),
                                     task_map[regime]["independent_B"]["task_id"], {1})
                for method in METHODS:
                    rows[regime, method] = {}
                for tid in test_ids:
                    n_sense = len(oracle[tid]["H"])
                    independent = {0: separate_A[tid][0], 1: separate_B[tid][1]}
                    methods = {
                        "RiboUnmix_normalized": (
                            normalized_L[tid][0][:n_sense] / float(normalized_L[tid][0][:n_sense].mean()),
                            normalized_shapes[tid]),
                        "pooled_gamma_one": (
                            pooled_L[tid][0][:n_sense] / float(pooled_L[tid][0][:n_sense].mean()),
                            pooled_shapes[tid]),
                        "ungauged_joint_aggregate": (
                            geometric_aggregate(joint[tid][0][0][:n_sense], joint[tid][1][0][:n_sense]), joint[tid]),
                        "independent_aggregate": (
                            geometric_aggregate(independent[0][0][:n_sense], independent[1][0][:n_sense]), independent),
                    }
                    common_support = normalized_L[tid][1]
                    if (common_support[0] != n_sense + 1
                            or int(common_support[2][-1]) not in STOP_CODON_IDS):
                        raise ValueError(f"Expected one appended terminal stop: {regime}/{tid}")
                    for method, (shared, dataset_shapes) in methods.items():
                        if shared.shape != oracle[tid]["H"].shape:
                            raise ValueError(f"Oracle/shared shape length differs: {regime}/{tid}")
                        if method == "pooled_gamma_one" and pooled_L[tid][1] != common_support:
                            raise ValueError(f"RiboUnmix model supports differ: {regime}/{tid}")
                        if any(value[1] != common_support for value in dataset_shapes.values()):
                            raise ValueError(f"Dataset codon support differs across methods: {regime}/{tid}/{method}")
                        H_pcc, H_rmse = profile_metrics(shared, oracle[tid]["H"])
                        q_pcc, q_rmse = profile_metrics(shared, oracle[tid]["q_bar"])
                        record = {"regime": regime, "method": method, "transcript_id": tid,
                                  "gene_id": genes[tid], "n_codons": shared.size,
                                  "H_pcc": H_pcc, "H_rmse": H_rmse,
                                  "q_pcc": q_pcc, "q_rmse": q_rmse,
                                  "count_nb_nll_raw": _raw_nll(dataset_shapes,
                                      (raw[0][tid], raw[1][tid]), float(source["nb2_alpha"]))}
                        writer.writerow(record)
                        rows[regime, method][tid] = record
                print(f"[analyzed] {regime}: {len(test_ids)} matched transcripts × {len(METHODS)} methods", flush=True)
        summary: list[dict[str, Any]] = []
        contrasts: list[dict[str, Any]] = []
        gene_order = [genes[tid] for tid in test_ids]
        for regime in eligible:
            for method in METHODS:
                for metric in METRICS:
                    values = np.asarray([rows[regime, method][tid][metric] for tid in test_ids], dtype=float)
                    statistic, low, high, valid = _cluster_median_ci(
                        values, gene_order, draws=draws,
                        seed=seed + int.from_bytes(hashlib.sha256(f"{regime}/{method}/{metric}".encode()).digest()[:4], "little"))
                    summary.append({"regime": regime, "method": method, "metric": metric,
                                    "n_total": len(test_ids), "n_valid": valid,
                                    "median": statistic, "ci95_low": low, "ci95_high": high})
                    if method != "RiboUnmix_normalized":
                        reference = np.asarray([rows[regime, "RiboUnmix_normalized"][tid][metric]
                                                for tid in test_ids], dtype=float)
                        delta = values - reference
                        statistic, low, high, valid = _cluster_median_ci(
                            delta, gene_order, draws=draws,
                            seed=seed + int.from_bytes(hashlib.sha256(f"{regime}/{method}/{metric}/delta".encode()).digest()[:4], "little"))
                        contrasts.append({"regime": regime, "method": method,
                                          "reference": "RiboUnmix_normalized", "metric": metric,
                                          "n_matched": valid, "median_paired_delta": statistic,
                                          "ci95_low": low, "ci95_high": high})
        _write_csv(stage / "method_summary.csv", (
            "regime", "method", "metric", "n_total", "n_valid", "median", "ci95_low", "ci95_high"
        ), summary)
        _write_csv(stage / "paired_contrasts.csv", (
            "regime", "method", "reference", "metric", "n_matched",
            "median_paired_delta", "ci95_low", "ci95_high"
        ), contrasts)
        _write_csv(stage / "task_status.csv", ("regime", "arm", "task_id", "complete"), audit)
        provenance = {
            "analysis": "synthetic_joint_baseline_comparison_v1",
            "source_root": str(source_root), "baseline_root": str(baseline_root),
            "source_manifest_sha256": _sha256(source_root / "experiment_manifest.json"),
            "baseline_manifest_sha256": _sha256(baseline_root / "experiment_manifest.json"),
            "analysis_script_sha256": _sha256(Path(__file__)),
            "gene_map_path": str(gene_path), "gene_map_sha256": gene_map_sha256,
            "test_transcripts": len(test_ids), "analyzed_regimes": sorted(eligible),
            "partial": len(eligible) != overview["expected_regimes"],
            "bootstrap_unit": "test gene", "bootstrap_draws": draws, "bootstrap_seed": seed,
            "aggregation": "mean-one exp[0.5(log predicted_shape_A + log predicted_shape_B)]",
            "position_support": "validate one appended terminal stop, then compare sense codons; re-gauge RiboUnmix L and aggregated baseline shapes to mean one over that support",
            "count_score": "sense-codon raw-replica NB2 working NLL with each replica's full-CDS observed-derived mean scale",
            "paired_contrast": "median over transcript-level method minus normalized-RiboUnmix differences",
            "limitations": [
                "Intervals condition on one fitted model per arm, panel, and split.",
                "Ungauged joint is a capacity-matched two-branch control, not a new single-backbone architecture.",
                "Two independent models require two fits; compare their combined compute before an efficiency claim.",
                "Count score is conditional on a scale estimated from the scored observations.",
            ],
        }
        (stage / "analysis_manifest.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        shutil.move(str(stage), str(output_dir))
    return provenance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gene-map", type=Path,
                        help="Local copy of the manifest-recorded gene map for a moved campaign")
    args = parser.parse_args(argv)
    if not args.audit_only and args.output_dir is None:
        parser.error("--output-dir is required unless --audit-only is selected")
    analyze(args.source_root.expanduser().resolve(), args.baseline_root.expanduser().resolve(),
            args.output_dir.expanduser().resolve() if args.output_dir else Path(),
            allow_partial=args.allow_partial, audit_only=args.audit_only,
            draws=args.bootstrap_draws, seed=args.seed,
            gene_map_path=args.gene_map.expanduser().resolve() if args.gene_map else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
