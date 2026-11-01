#!/usr/bin/env python3
"""Evaluate finished controlled-bias and loss-ablation fits on one test cohort.

The simulator-defined occupancy q_bar and the weighted geometric reference H
are distinct targets. This script neither loads a model nor selects a
checkpoint: each task's execution_status.json points to its preselected
best-validation-loss prediction export. Test oracles are used only here.

Rows are transcript-level, not pooled codon-level. Confidence intervals
resample whole test genes and are conditional on the fitted checkpoints and
the single prepared panel/split. The analysis remains explicitly partial
unless all requested task outputs are complete.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Iterable

import numpy as np
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analyses.analyze_synthetic_input_data import iter_rows
from analyses.analyze_synthetic_correction_interventions import nb2_nll
from run_synthetic_controlled_bias import DATASETS

CODON_ENCODING = yaml.safe_load((ROOT / "Datasets/encodings/codon_encoding.yaml").read_text(encoding="utf-8"))
STOP_CODON_IDS = {int(CODON_ENCODING[codon]) for codon in ("TAA", "TAG", "TGA")}

PROFILE_COLUMNS = (
    "task_id", "study", "regime", "arm", "transcript_id", "gene_id", "n_codons",
    "L_H_pcc", "L_H_rmse", "L_q_pcc", "L_q_rmse", "H_q_pcc", "H_q_rmse",
    "gamma_gstar_rmse", "gamma_gstar_pcc", "count_nb_nll_raw",
    "count_consensus_pcc", "count_mean_ratio",
)
METRICS = (
    "L_H_pcc", "L_H_rmse", "L_q_pcc", "L_q_rmse", "H_q_pcc", "H_q_rmse",
    "gamma_gstar_rmse", "gamma_gstar_pcc", "count_nb_nll_raw",
    "count_consensus_pcc", "count_mean_ratio",
)
PREDICTION_COLUMNS = (
    "transcript_id", "dataset_id", "length", "mask", "codon_ids", "L_bio",
    "gamma", "target", "mu", "normalized_shape", "scale_dt", "log_sigma",
)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_saved_file(saved: str, task_root: Path) -> tuple[Path, bool]:
    """Allow a copied campaign to move, but require a unique replacement."""
    original = Path(saved)
    if original.is_file():
        return original, False
    candidates = list(task_root.rglob(original.name))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Saved artifact {saved} is missing; found {len(candidates)} local "
            f"candidates under {task_root}"
        )
    return candidates[0], True


def _vector(value: Any, n: int, label: str, *, positive: bool = False) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (n,) or not np.isfinite(result).all():
        raise ValueError(f"{label} must have {n} finite positions")
    if positive and np.any(result <= 0):
        raise ValueError(f"{label} must be positive")
    return result


def _pcc(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or b.shape != a.shape:
        return float("nan")
    x, y = a - a.mean(), b - b.mean()
    denominator = float(np.sqrt(np.dot(x, x) * np.dot(y, y)))
    return float(np.dot(x, y) / denominator) if denominator > 0 else float("nan")


def profile_metrics(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """PCC and unrenormalized linear RMSE on identical modeled sense codons."""
    if a.shape != b.shape or a.ndim != 1 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Profile shapes or finite-value support differ")
    return _pcc(a, b), float(np.sqrt(np.mean(np.square(a - b))))


def _mean(values: Iterable[float]) -> float:
    finite = np.asarray(list(values), dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    return float(finite.mean()) if finite.size else float("nan")


def _gene_ids(path: Path, test_ids: set[str]) -> dict[str, str]:
    genes: dict[str, str] = {}
    for row in iter_rows(path, ["transcript_id", "gene_id"], batch_size=128):
        tid = str(row["transcript_id"])
        if tid not in test_ids:
            continue
        if tid in genes:
            raise ValueError(f"Duplicate gene mapping for {tid}")
        genes[tid] = str(row["gene_id"])
    if set(genes) != test_ids or any(not gene or gene == "None" for gene in genes.values()):
        raise ValueError("Test transcript gene mapping is missing or invalid")
    return genes


def _oracle_rows(path: Path, test_ids: set[str]) -> dict[str, dict[str, np.ndarray]]:
    columns = ["transcript_id", "q_bar", "H", "g_star_A", "g_star_B"]
    if not set(columns).issubset(pq.read_schema(path).names):
        raise ValueError(f"Oracle schema is incomplete: {path}")
    result: dict[str, dict[str, np.ndarray]] = {}
    for row in iter_rows(path, columns, batch_size=32):
        tid = str(row["transcript_id"])
        if tid not in test_ids:
            continue
        if tid in result:
            raise ValueError(f"Duplicate oracle transcript {tid}")
        n = len(row["q_bar"])
        if n < 2:
            raise ValueError(f"Short oracle profile {tid}")
        arrays = {key: _vector(row[key], n, f"{tid}/{key}", positive=key in {"q_bar", "H"})
                  for key in ("q_bar", "H", "g_star_A", "g_star_B")}
        if any(abs(float(arrays[key].mean()) - 1) > 1e-4 for key in ("q_bar", "H")):
            raise ValueError(f"Oracle profile is not mean-one: {tid}")
        if np.max(np.abs(arrays["g_star_A"] + arrays["g_star_B"])) > 2e-5:
            raise ValueError(f"Oracle equal-reference gauge failed: {tid}")
        result[tid] = arrays
    if set(result) != test_ids:
        raise ValueError(f"Oracle test IDs differ: missing {len(test_ids - set(result))}")
    return result


def _count_rows(path: Path, test_ids: set[str]) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    for row in iter_rows(path, ["id", "ribo", "ribo_cds_replicas", "replica_ids"], batch_size=32):
        tid = str(row["id"])
        if tid not in test_ids:
            continue
        if tid in result or row["replica_ids"] != ["rep1", "rep2"]:
            raise ValueError(f"Duplicate transcript or unexpected count replicas: {tid}")
        counts = np.asarray(row["ribo_cds_replicas"], dtype=np.float64)
        consensus = np.asarray(row["ribo"], dtype=np.float64)
        if (counts.ndim != 2 or counts.shape != (2, consensus.size)
                or not np.isfinite(counts).all() or np.any(counts < 0)
                or not np.equal(counts, np.floor(counts)).all()
                or not np.allclose(consensus, counts.mean(axis=0), rtol=0, atol=1e-5)):
            raise ValueError(f"Invalid prepared count arrays for {tid}")
        result[tid] = counts
    if set(result) != test_ids:
        raise ValueError(f"Prepared count test IDs differ: missing {len(test_ids - set(result))}")
    return result


def _shared_profiles(path: Path, task_id: str, oracle: dict[str, dict[str, np.ndarray]],
                     genes: dict[str, str], study: str, regime: str, arm: str
                     ) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    needed = {"transcript_id", "transcript_length", "L_t", "valid_position_mask", "codon_ids", "run_id"}
    if not needed.issubset(pq.read_schema(path).names):
        raise ValueError(f"Compact L export lacks {sorted(needed - set(pq.read_schema(path).names))}")
    profiles: dict[str, dict[str, Any]] = {}
    scalars: dict[str, dict[str, Any]] = {}
    for row in iter_rows(path, sorted(needed), batch_size=32):
        tid = str(row["transcript_id"])
        if tid not in oracle or tid in profiles or row["run_id"] != task_id:
            raise ValueError(f"Unexpected or duplicate shared-profile row {tid}")
        n = len(oracle[tid]["q_bar"])
        modeled_length = int(row["transcript_length"])
        if (modeled_length != n + 1 or len(row["codon_ids"]) != modeled_length
                or row["valid_position_mask"] != [True] * modeled_length
                or int(row["codon_ids"][-1]) not in STOP_CODON_IDS):
            raise ValueError(f"Shared profile must have exactly one appended terminal stop for {tid}")
        L_full = _vector(row["L_t"], modeled_length, f"{tid}/L", positive=True)
        if abs(float(L_full.mean()) - 1) > 1e-4:
            raise ValueError(f"Predicted full-CDS L is not mean-one for {tid}")
        # The fitted model normalizes over sense codons plus the appended stop;
        # the simulator oracle is mean-one over sense codons only. Project onto
        # the oracle support and set the same mean-one gauge before linear RMSE.
        L_sense = L_full[:n] / float(L_full[:n].mean())
        q, H = oracle[tid]["q_bar"], oracle[tid]["H"]
        L_H_pcc, L_H_rmse = profile_metrics(L_sense, H)
        L_q_pcc, L_q_rmse = profile_metrics(L_sense, q)
        H_q_pcc, H_q_rmse = profile_metrics(H, q)
        profiles[tid] = {"L_full": L_full, "codon_ids": row["codon_ids"], "n": n}
        scalars[tid] = {
            "task_id": task_id, "study": study, "regime": regime, "arm": arm,
            "transcript_id": tid, "gene_id": genes[tid], "n_codons": n,
            "L_H_pcc": L_H_pcc, "L_H_rmse": L_H_rmse,
            "L_q_pcc": L_q_pcc, "L_q_rmse": L_q_rmse,
            "H_q_pcc": H_q_pcc, "H_q_rmse": H_q_rmse,
        }
    if set(profiles) != set(oracle):
        raise ValueError(f"Compact L export differs from common test cohort: {task_id}")
    return profiles, scalars


def _score_predictions(path: Path, profiles: dict[str, dict[str, Any]],
                       oracle: dict[str, dict[str, np.ndarray]],
                       counts: tuple[dict[str, np.ndarray], dict[str, np.ndarray]],
                       records: dict[str, dict[str, Any]], alpha: float) -> None:
    missing = set(PREDICTION_COLUMNS) - set(pq.read_schema(path).names)
    if missing:
        raise ValueError(f"Prediction export lacks {sorted(missing)}: {path}")
    seen: set[tuple[str, int]] = set()
    paired_log_gamma: dict[str, np.ndarray] = {}
    per_transcript: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in iter_rows(path, PREDICTION_COLUMNS, batch_size=16):
        tid, d = str(row["transcript_id"]), int(row["dataset_id"])
        if tid not in profiles or d not in (0, 1) or (tid, d) in seen:
            raise ValueError(f"Unexpected or duplicate count prediction: {tid}/{d}")
        seen.add((tid, d))
        profile = profiles[tid]
        n = profile["n"]
        modeled_length = n + 1
        if (int(row["length"]) != modeled_length or row["mask"] != [True] * modeled_length
                or row["codon_ids"] != profile["codon_ids"]):
            raise ValueError(f"Prediction support differs from compact L: {tid}/{d}")
        L = _vector(row["L_bio"], modeled_length, f"{tid}/{d}/L", positive=True)
        if not np.allclose(L, profile["L_full"], rtol=1e-6, atol=1e-6):
            raise ValueError(f"Prediction L differs from compact L: {tid}/{d}")
        gamma = _vector(row["gamma"], modeled_length, f"{tid}/{d}/gamma", positive=True)
        target = _vector(row["target"], modeled_length, f"{tid}/{d}/target")
        mu = _vector(row["mu"], modeled_length, f"{tid}/{d}/mu", positive=True)
        shape = _vector(row["normalized_shape"], modeled_length, f"{tid}/{d}/shape", positive=True)
        log_sigma = _vector(row["log_sigma"], modeled_length, f"{tid}/{d}/log_sigma")
        if not np.allclose(log_sigma, np.log(alpha), rtol=1e-4, atol=1e-5):
            raise ValueError(f"Prediction does not use fixed oracle dispersion: {tid}/{d}")
        raw = counts[d][tid]
        if raw.shape != (2, modeled_length) or np.any(raw[:, -1] != 0):
            raise ValueError(f"Raw count stop support differs: {tid}/{d}")
        if not np.allclose(target, raw.mean(axis=0), rtol=0, atol=1e-5):
            raise ValueError(f"Prediction target differs from prepared counts: {tid}/{d}")
        scale = float(row["scale_dt"])
        if (not np.isfinite(scale) or scale <= 0
                or not np.isclose(scale, target.mean(), rtol=1e-5, atol=1e-5)
                or not np.allclose(mu, scale * shape, rtol=2e-4, atol=2e-5)):
            raise ValueError(f"Prediction mean/observed-derived scale mismatch: {tid}/{d}")
        g_star = oracle[tid][f"g_star_{DATASETS[d].split('_')[-1]}"]
        log_gamma_full = np.log(gamma)
        g_hat = log_gamma_full[:n] - float(log_gamma_full[:n].mean())
        if tid in paired_log_gamma:
            if np.max(np.abs(paired_log_gamma.pop(tid) + log_gamma_full)) > 2e-4:
                raise ValueError(f"Predicted equal-reference gamma gauge failed: {tid}")
        else:
            paired_log_gamma[tid] = log_gamma_full
        per_transcript[tid]["gamma_gstar_rmse"].append(float(np.sqrt(np.mean((g_hat - g_star) ** 2))))
        per_transcript[tid]["gamma_gstar_pcc"].append(_pcc(g_hat, g_star))
        per_transcript[tid]["count_nb_nll_raw"].append(_mean(
            nb2_nll(replica[:n], max(float(replica.mean()), 1e-8) * shape[:n], alpha)
            for replica in raw
        ))
        per_transcript[tid]["count_consensus_pcc"].append(_pcc(mu[:n], target[:n]))
        per_transcript[tid]["count_mean_ratio"].append(float(mu[:n].mean() / target[:n].mean()))
    if len(seen) != 2 * len(profiles) or paired_log_gamma:
        raise ValueError(f"Count prediction lacks {2 * len(profiles) - len(seen)} test dataset rows")
    for tid, metrics in per_transcript.items():
        if any(len(metrics[metric]) != 2 for metric in (
            "gamma_gstar_rmse", "gamma_gstar_pcc", "count_nb_nll_raw",
            "count_consensus_pcc", "count_mean_ratio"
        )):
            raise ValueError(f"Missing dataset metric for {tid}")
        records[tid].update({key: _mean(values) for key, values in metrics.items()})


def _completed_tasks(root: Path, manifest: dict[str, Any], study: str
                     ) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    completed: list[dict[str, Any]] = []
    audit: list[dict[str, str]] = []
    for task in manifest["tasks"]:
        task_root = root / "runs" / task["task_id"]
        status_file = task_root / "execution_status.json"
        state = _read_json(status_file) if status_file.is_file() else {}
        state_name = str(state.get("status", "not_started"))
        if state_name == "complete":
            if study == "loss" and state.get("selection_metric") != "val_nb_nll_raw":
                raise ValueError(f"Loss task has a different checkpoint criterion: {task['task_id']}")
            paths: dict[str, str] = {}
            field_map = (
                {"best_val_checkpoint": "best_val_checkpoint",
                 "test_count_predictions": "test_count_predictions",
                 "common_test_L_profiles": "common_test_L_profiles"}
                if study == "controlled" else
                {"best_val_checkpoint": "checkpoint",
                 "test_count_predictions": "test_predictions",
                 "common_test_L_profiles": "common_test_L_profiles"}
            )
            for destination, source in field_map.items():
                resolved, _ = _resolve_saved_file(str(state[source]), task_root)
                paths[destination] = str(resolved)
            completed.append({**task, **paths, "study": study})
        audit.append({"study": study, "task_id": task["task_id"],
                      "regime": task["regime"], "arm": task.get("arm", task.get("loss_arm", "")),
                      "status": state_name})
    return completed, audit


def _cluster_median_ci(values: np.ndarray, genes: list[str], *, draws: int,
                       seed: int) -> tuple[float, float, float, int]:
    finite = np.isfinite(values)
    values, genes = values[finite], [gene for gene, keep in zip(genes, finite, strict=True) if keep]
    if not values.size:
        return float("nan"), float("nan"), float("nan"), 0
    groups: dict[str, list[int]] = defaultdict(list)
    for i, gene in enumerate(genes):
        groups[gene].append(i)
    units = list(groups.values())
    rng = np.random.default_rng(seed)
    samples = np.empty(draws, dtype=np.float64)
    for draw in range(draws):
        chosen = rng.integers(0, len(units), size=len(units))
        indices = [index for unit_index in chosen for index in units[int(unit_index)]]
        samples[draw] = np.median(values[indices])
    return (float(np.median(values)), float(np.quantile(samples, 0.025)),
            float(np.quantile(samples, 0.975)), int(values.size))


def _write_csv(path: Path, columns: Iterable[str], rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def analyze(source_root: Path, loss_root: Path | None, output_dir: Path, *,
            allow_partial: bool, draws: int, seed: int, audit_only: bool,
            gene_map_path: Path | None = None) -> dict[str, Any]:
    source = _read_json(source_root / "experiment_manifest.json")
    if source.get("study_id") != "synthetic_controlled_bias_v1" or source.get("smoke_only"):
        raise ValueError("Source must be a full prepared controlled-bias campaign")
    split_path = source_root / "transcript_split_manifest.json"
    split = _read_json(split_path)
    test_ids = list(map(str, split["common_test_ids"]))
    if len(test_ids) != len(set(test_ids)) or not test_ids:
        raise ValueError("Common test cohort is empty or duplicated")
    all_tasks, audit = _completed_tasks(source_root, source, "controlled")
    requested = len(source["tasks"])
    loss_manifest = None
    if loss_root is not None:
        loss_manifest = _read_json(loss_root / "experiment_manifest.json")
        if loss_manifest.get("study_id") != "synthetic_loss_ablation_v1":
            raise ValueError("Loss root is not a synthetic_loss_ablation_v1 campaign")
        if loss_manifest["split_sha256"] != _sha256(split_path):
            raise ValueError("Loss and source campaigns use different transcript splits")
        source_digests = [digest for path, digest in loss_manifest["input_sha256"].items()
                          if Path(path).name == "experiment_manifest.json"]
        if source_digests != [_sha256(source_root / "experiment_manifest.json")]:
            raise ValueError("Loss design was prepared from a different controlled source campaign")
        loss_tasks, loss_audit = _completed_tasks(loss_root, loss_manifest, "loss")
        all_tasks.extend(loss_tasks)
        audit.extend(loss_audit)
        requested += len(loss_manifest["tasks"])
    overview = {"requested_tasks": requested, "complete_tasks": len(all_tasks),
                "test_transcripts": len(test_ids), "task_status": audit}
    print(json.dumps(overview, indent=2))
    if audit_only:
        return overview
    if not allow_partial and len(all_tasks) != requested:
        raise RuntimeError("Refusing final analysis of incomplete campaigns; use --allow-partial for an explicitly preliminary analysis")
    if not all_tasks:
        raise RuntimeError("No completed task exports are available for analysis")
    if draws < 100:
        raise ValueError("At least 100 gene-cluster bootstrap draws are required")
    if output_dir.exists():
        raise FileExistsError(f"Analysis output already exists: {output_dir}")
    gene_path = gene_map_path if gene_map_path is not None else Path(source["source_paths"]["gene_map"])
    if not gene_path.is_file():
        raise FileNotFoundError(
            f"Prepared gene map is unavailable at {gene_path}; use --gene-map with "
            "a local copy of the exact file recorded in the source manifest"
        )
    gene_map_sha256 = _sha256(gene_path)
    if gene_map_sha256 != source["source_sha256"]["gene_map"]:
        raise ValueError("Gene map differs from the file recorded in the prepared source manifest")
    genes = _gene_ids(gene_path, set(test_ids))
    by_regime: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for task in all_tasks:
        by_regime[task["regime"]].append(task)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output_dir.name}.", dir=output_dir.parent) as temporary:
        stage = Path(temporary)
        scalar_rows: dict[str, dict[str, dict[str, Any]]] = {}
        output_paths: dict[str, dict[str, str]] = {}
        with (stage / "per_transcript.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=PROFILE_COLUMNS)
            writer.writeheader()
            for regime in sorted(by_regime):
                oracle = _oracle_rows(source_root / "data" / regime / "oracle.parquet", set(test_ids))
                counts = tuple(_count_rows(source_root / "data" / regime / f"{dataset}.parquet", set(test_ids))
                               for dataset in DATASETS)
                canonical_codons: dict[str, list[int]] = {}
                for task in by_regime[regime]:
                    task_id = task["task_id"]
                    arm = task.get("arm", task.get("loss_arm", ""))
                    profiles, rows = _shared_profiles(Path(task["common_test_L_profiles"]), task_id,
                                                       oracle, genes, task["study"], regime, arm)
                    if canonical_codons:
                        if any(profiles[tid]["codon_ids"] != canonical_codons[tid] for tid in test_ids):
                            raise ValueError(f"Codon token identities differ across arms in {regime}")
                    else:
                        canonical_codons = {tid: profiles[tid]["codon_ids"] for tid in test_ids}
                    _score_predictions(Path(task["test_count_predictions"]), profiles, oracle,
                                       counts, rows, float(source["nb2_alpha"]))
                    for tid in test_ids:
                        writer.writerow(rows[tid])
                    scalar_rows[task_id] = rows
                    output_paths[task_id] = {
                        "checkpoint": task["best_val_checkpoint"],
                        "count_predictions": task["test_count_predictions"],
                        "shared_profiles": task["common_test_L_profiles"],
                    }
                    print(f"[analyzed] {task_id}: {len(rows)} test transcripts", flush=True)
        summaries: list[dict[str, Any]] = []
        for task in all_tasks:
            records = scalar_rows[task["task_id"]]
            for metric in METRICS:
                values = np.asarray([records[tid][metric] for tid in test_ids], dtype=np.float64)
                median, low, high, valid = _cluster_median_ci(
                    values, [genes[tid] for tid in test_ids], draws=draws,
                    seed=seed + int.from_bytes(hashlib.sha256(f"{task['task_id']}/{metric}".encode()).digest()[:4], "little")
                )
                summaries.append({"study": task["study"], "task_id": task["task_id"],
                                  "regime": task["regime"], "arm": task.get("arm", task.get("loss_arm", "")),
                                  "metric": metric, "n_total": len(test_ids), "n_valid": valid,
                                  "median": median, "ci95_low": low, "ci95_high": high})
        _write_csv(stage / "task_summary.csv", (
            "study", "task_id", "regime", "arm", "metric", "n_total", "n_valid",
            "median", "ci95_low", "ci95_high"
        ), summaries)
        contrasts: list[dict[str, Any]] = []
        for regime in sorted(by_regime):
            tasks = by_regime[regime]
            for study, reference_arm in (("controlled", "full_original"), ("loss", "nb_only")):
                subset = [task for task in tasks if task["study"] == study]
                reference = next((task for task in subset if task.get("arm", task.get("loss_arm")) == reference_arm), None)
                if reference is None:
                    continue
                for task in subset:
                    if task is reference:
                        continue
                    for metric in METRICS:
                        left = scalar_rows[task["task_id"]]
                        right = scalar_rows[reference["task_id"]]
                        difference = np.asarray([left[tid][metric] - right[tid][metric] for tid in test_ids], dtype=np.float64)
                        median, low, high, valid = _cluster_median_ci(
                            difference, [genes[tid] for tid in test_ids], draws=draws,
                            seed=seed + int.from_bytes(hashlib.sha256(f"{task['task_id']}/{metric}/delta".encode()).digest()[:4], "little")
                        )
                        contrasts.append({"study": study, "regime": regime,
                                          "task_id": task["task_id"], "reference_task_id": reference["task_id"],
                                          "metric": metric, "n_matched": valid, "median_paired_delta": median,
                                          "ci95_low": low, "ci95_high": high})
        _write_csv(stage / "paired_contrasts.csv", (
            "study", "regime", "task_id", "reference_task_id", "metric",
            "n_matched", "median_paired_delta", "ci95_low", "ci95_high"
        ), contrasts)
        _write_csv(stage / "task_status.csv", ("study", "task_id", "regime", "arm", "status"), audit)
        provenance = {
            "analysis": "synthetic_controlled_studies_v1",
            "source_root": str(source_root), "loss_root": str(loss_root) if loss_root else None,
            "source_manifest_sha256": _sha256(source_root / "experiment_manifest.json"),
            "analysis_script_sha256": _sha256(Path(__file__)),
            "split_manifest_sha256": _sha256(split_path),
            "gene_map_path": str(gene_path),
            "gene_map_sha256": gene_map_sha256,
            "loss_manifest_sha256": _sha256(loss_root / "experiment_manifest.json") if loss_root else None,
            "requested_tasks": requested, "analyzed_tasks": len(all_tasks),
            "task_outputs": output_paths,
            "partial": len(all_tasks) != requested, "test_transcripts": len(test_ids),
            "bootstrap_unit": "test gene", "bootstrap_draws": draws, "bootstrap_seed": seed,
            "estimands": {
                "profile": "exclude the appended terminal stop; explicitly re-gauge L to mean one on the simulator's sense-codon support before linear RMSE; PCC is scale invariant",
                "correction": "compare sense-codon centered log gamma with the sense-codon oracle g_star",
                "count": "exclude the appended terminal stop from NB2 working NLL and PCC; use each replica's full-CDS observed-derived mean scale as in the fitted decoder",
                "contrast": "median of within-transcript metric differences, gene-cluster bootstrap",
            },
            "limitations": [
                "Intervals condition on one fitted checkpoint per arm and one generated panel/split.",
                "Count score is a working shape score: its scale is computed from the scored counts.",
                "The model output contains one appended terminal stop; it is excluded from oracle and count metrics after validating its stop-codon token and zero observed count.",
                "A partial campaign cannot support a final all-arm claim.",
            ],
        }
        (stage / "analysis_manifest.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        shutil.move(str(stage), str(output_dir))
    return provenance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--loss-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--gene-map", type=Path,
                        help="Local copy of the manifest-recorded gene map for a moved campaign")
    args = parser.parse_args(argv)
    if not args.audit_only and args.output_dir is None:
        parser.error("--output-dir is required unless --audit-only is selected")
    analyze(args.source_root.expanduser().resolve(),
            args.loss_root.expanduser().resolve() if args.loss_root else None,
            args.output_dir.expanduser().resolve() if args.output_dir else Path(),
            allow_partial=args.allow_partial, draws=args.bootstrap_draws,
            seed=args.seed, audit_only=args.audit_only,
            gene_map_path=args.gene_map.expanduser().resolve() if args.gene_map else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
