#!/usr/bin/env python3
"""Offline diagnostics of frozen RiboUnmix v2 fits; never trains or selects a checkpoint.

Run from the repository root. ``--prepare-only`` freezes the available campaign
exports and records unavailable arms. A subsequent run with ``--snapshot`` uses
that frozen inventory, including its unavailable arms, even if training elsewhere
has since finished. New scientific outputs must go in a fresh directory.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import itertools
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.special import gammaln
import yaml

from analyses.analyze_ribounmix_v2_tasep_quality import correlation, profile_metrics
from Utils.ribounmix_v2_source_counts import iter_selected_source_triplets
from Utils.synthetic_capture_features import capture_effects, fragment_features
from run_synthetic_tasep_capture_bias import generating_means

CAMPAIGN = ROOT / "results/ribounmix_v2_tasep_quality_score_b32_grouped_direct_source_seed42"
CAPTURE = ROOT / "Datasets/Synthetic_tasep_capture_data"
FORMULATION = "relative_only_v2_20261010"
METRICS = ("pcc", "spearman", "rmse", "top10_site_recall", "local_peak_recall")
RECOVERED = {("all_sixteen", "predicted_gamma_equal"),
             ("proposal4_protocol_families", "predicted_gamma_equal"),
             ("proposal4_protocol_families", "predicted_gamma_score"),
             ("proposal3_length_gc_pair", "predicted_gamma_equal")}


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def local_path(value: str) -> Path:
    """Only translate the recorded checkout prefix; never change campaign identity."""
    remote = "/export/share/gabrielem96dm/QueuingRiboAI/"
    return ROOT / value[len(remote):] if value.startswith(remote) else Path(value)


def normalize(v: np.ndarray) -> np.ndarray:
    """N(v), on an already selected interior mask. Undefined normalization is NaN."""
    v = np.asarray(v, dtype=np.float64)
    if v.ndim != 1 or not len(v) or np.any(v < 0) or not np.isfinite(v).all():
        raise ValueError("N requires a finite nonnegative nonempty vector")
    return v / v.mean() if v.mean() > 0 else np.full_like(v, np.nan)


def center(v: np.ndarray) -> np.ndarray:
    return v - v.mean(axis=-1, keepdims=True)


def readouts(profiles: np.ndarray, weights: np.ndarray) -> dict[str, np.ndarray]:
    """Aggregate [datasets, interior positions] after replica averaging.

    Zero-weight datasets are excluded. Geometric means use the zero-limit:
    a site is zero if any positive-weight input is zero. No pseudocounts.
    A zero dataset profile makes shape normalization undefined; a geometric
    product zero everywhere also makes subsequent normalization undefined.
    """
    x, w = np.asarray(profiles, float), np.asarray(weights, float)
    if x.ndim != 2 or w.shape != (len(x),) or np.any(w < 0) or not np.isclose(w.sum(), 1):
        raise ValueError("Invalid profiles or normalized dataset weights")
    if not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("Invalid dataset profile")
    x, w = x[w > 0], w[w > 0]
    raw = normalize(w @ x)
    if np.any(x.mean(axis=1) == 0):
        undefined = np.full(x.shape[1], np.nan)
        return {"A_raw": raw, "A_shape": undefined, "G": undefined.copy()}
    h = x / x.mean(axis=1, keepdims=True)
    positive = (h > 0).all(axis=0)
    geometric = np.zeros(x.shape[1])
    if positive.any():
        log_product = w @ np.log(h[:, positive])
        # A common shift cancels under N, and prevents overflow/underflow.
        geometric[positive] = np.exp(log_product - log_product.max())
    return {"A_raw": raw, "A_shape": w @ h, "G": normalize(geometric)}


def metric_values(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    if not np.isfinite(prediction).all():
        return {**{m: np.nan for m in METRICS}, "prediction_zero": np.nan,
                "normalization_defined": False}
    return {**profile_metrics(prediction, target), "normalization_defined": True}


def paired_interval(difference: np.ndarray, draws: int = 1000) -> tuple[float, float, float, int]:
    """Existing gene-bootstrap statistic, vectorized for one transcript per gene.

    Callers align/sort transcript IDs first and verify unique genes. Undefined
    pairs are removed before drawing. PCG64(42), median paired differences,
    and percentile intervals reproduce paired_gene_interval's algorithm.
    """
    x = np.asarray(difference, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan, np.nan, 0
    rng = np.random.default_rng(42)
    # Chunking preserves the sequential RNG stream while bounding memory.
    boot = np.concatenate([np.median(x[rng.integers(len(x), size=(min(100, draws-i), len(x)))], axis=1)
                           for i in range(0, draws, 100)])
    lo, hi = np.quantile(boot, [.025, .975])
    return float(np.median(x)), float(lo), float(hi), len(x)


def freeze_campaign(campaign: Path, destination: Path) -> Path:
    """Copy authenticated existing exports, preserving every original artifact."""
    destination.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((campaign / "experiment_manifest.json").read_text())
    tasks = [t for t in manifest["tasks"] if t["depth"] == 20]
    inventory, files = [], []

    def copy(relative: str, expected: str | None = None) -> str:
        source, target = campaign / relative, destination / relative
        actual = digest(source)
        if expected is not None and actual != expected:
            raise ValueError(f"Hash mismatch: {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if digest(target) != actual or digest(source) != actual:
            raise ValueError(f"Copy or concurrent mutation: {source}")
        files.append({"path": relative, "source": str(source), "sha256": actual,
                      "recorded_sha256": expected})
        return actual

    copy("experiment_manifest.json")
    for name, expected in manifest["prepared_sha256"].items():
        if not name.startswith("runs/"):
            copy(name, expected)
    for task in tasks:
        rel = f"runs/{task['task_id']}"
        config_hash = copy(rel + "/config.yaml", manifest["prepared_sha256"][rel + "/config.yaml"])
        status_path = campaign / rel / "execution_status.json"
        status = json.loads(status_path.read_text()) if status_path.exists() else {}
        if status_path.exists():
            copy(rel + "/execution_status.json")
        if status.get("config_sha256") not in (None, config_hash):
            raise ValueError("Execution config differs from frozen config")
        filename = "pooling_metrics.csv" if task["kind"] == "pooling" else "predictions/test_predictions.parquet"
        prediction = campaign / rel / filename
        item = {"task_id": task["task_id"], "panel": task["panel"], "arm": task["arm"],
                "kind": task["kind"], "status_at_snapshot": status.get("status", "missing"),
                "available": False, "artifact": rel + "/" + filename,
                "recorded_source": str(Path(task["root"]) / filename),
                "expected_rows": 1920 * (2 if task["kind"] == "pooling" else len(task["datasets"])),
                "config_sha256": config_hash, "regenerated": False,
                "previously_unusable": (task["panel"], task["arm"]) in RECOVERED}
        if prediction.exists() and status.get("status") == "complete":
            expected = next((v for k, v in status.get("output_sha256", {}).items()
                             if k.endswith("/" + filename)), None)
            if not expected:
                raise ValueError(f"Completed export lacks a recorded hash: {prediction}")
            item["sha256"] = copy(rel + "/" + filename, expected)
            item["rows"] = (len(pd.read_csv(prediction)) if task["kind"] == "pooling"
                            else pq.read_metadata(prediction).num_rows)
            if item["rows"] != item["expected_rows"]:
                raise ValueError("Unexpected export rows")
            item.update(available=True, hash_matches=True,
                        recovery="authenticated existing local mirror; copied without regeneration")
            if task["kind"] != "pooling":
                summary_name = rel + "/predictions/training_summary.json"
                expected_summary = next((v for k, v in status["output_sha256"].items()
                                         if k.endswith("/training_summary.json")), None)
                copy(summary_name, expected_summary)
                summary = json.loads((destination / summary_name).read_text())
                item.update(selected_checkpoint=summary["selected_checkpoint"],
                            selected_validation_nb=summary["selected_score"])
                checkpoint = local_path(summary["selected_checkpoint"])
                item["selected_checkpoint_sha256_local"] = digest(checkpoint) if checkpoint.is_file() else None
                item["checkpoint_original_hash_available"] = summary["selected_checkpoint"] in status["output_sha256"]
        else:
            item["recovery"] = "unavailable: no completed prediction or final selected-checkpoint record; intermediate checkpoints not reselected"
        inventory.append(item)
    write_json(destination / "snapshot.json", {"created_at": datetime.now(timezone.utc).isoformat(),
               "campaign": str(campaign), "tasks": inventory, "files": files,
               "regenerated_artifacts": []})
    return destination


class Audit:
    """Track exact input bytes and explicit checks, including historical hashes."""
    def __init__(self) -> None:
        self.inputs: dict[str, dict] = {}
        self.checks: list[dict] = []

    def input(self, path: Path, role: str, expected: str | None = None, *, strict: bool = True) -> str:
        path = path.resolve()
        key = str(path.relative_to(ROOT))
        actual = digest(path)
        self.inputs[key] = {"path": key, "sha256": actual, "bytes": path.stat().st_size, "role": role,
                            "recorded_sha256": expected, "recorded_hash_matches": actual == expected if expected else None}
        if strict and expected and actual != expected:
            raise ValueError(f"Input does not match recorded provenance: {path}")
        return actual

    def check(self, name: str, condition: bool, **details: Any) -> None:
        self.checks.append({"name": name, "passed": bool(condition), **details})
        if not condition:
            raise ValueError(f"Failed check: {name}; {details}")


def flatten(mapping: dict, prefix: str = "") -> dict:
    result = {}
    for key, value in mapping.items():
        name = f"{prefix}.{key}" if prefix else key
        result.update(flatten(value, name) if isinstance(value, dict) else {name: value})
    return result


def audit_configs(snapshot: Path, manifest: dict, tasks: list[dict], audit: Audit, out: Path) -> dict[str, dict]:
    configs, weight_rows, differences, code_rows = {}, [], [], []
    score = pd.read_csv(snapshot / "quality_scores.tsv", sep="\t")
    score = score[score.exposure == 20].set_index("dataset")
    for task in tasks:
        tid, names = task["task_id"], task["datasets"]
        cfg = yaml.safe_load((snapshot / "runs" / tid / "config.yaml").read_text())
        configs[tid] = cfg
        audit.check(tid + ": configuration contract",
                    cfg["experiment"]["seed"] == 42 and cfg["v2_data"]["depth"] == 20
                    and cfg["data"]["num_workers"] == cfg["data"]["predict_num_workers"] == 0
                    and cfg["data"]["batch_size"] == 32 and cfg["model"]["mass_conservation"] is False
                    and cfg["model"]["v2"]["amplitude_mode"] == "predicted"
                    and cfg["model"]["alpha_mode"] == "fixed" and cfg["model"]["fixed_alpha"] == .1
                    and cfg["v2_data"]["support"] == "complete_fragments"
                    and cfg["loss"]["replica_nb_weight"] == 1
                    and all(cfg["loss"][k] == 0 for k in ("consensus_raw_pcc_weight", "consensus_nb_vst_pcc_weight", "gamma_reg_weight"))
                    and cfg["loss"]["nb_sequence_reduction"] == "mean"
                    and cfg["loss"]["sample_reduction"] == "transcript_balanced"
                    and cfg["v2_quality"]["loss_dataset_weights"] == "equal"
                    and cfg["v2_data"]["count_format"] == "source_triplets")
        raw_score = 1 / score.loc[names, "quality_rank_score"].to_numpy(float)
        frozen = np.array([task["score_weights"][n] for n in names])
        audit.check(tid + ": frozen inverse score", np.allclose(frozen, raw_score / raw_score.sum(), atol=1e-15, rtol=1e-14))
        ref = cfg["model"]["gamma_centering"]["reference"]
        audit.check(tid + ": reference membership", ref["dataset_names"] == names)
        for j, name in enumerate(names):
            weight_rows.append({"task_id": tid, "panel": task["panel"], "arm": task["arm"], "dataset": name,
                                "uniform_weight": 1/len(names), "frozen_score_weight": frozen[j],
                                "quality_rank_score": float(score.loc[name, "quality_rank_score"]),
                                "reference_centering_weight": ref["explicit_weights"][name] if task["kind"] != "pooling" else np.nan,
                                "reference_applied": task["arm"].startswith("predicted_gamma"),
                                "direct_pooling_weight": task["reference_weights"][name] if task["kind"] == "pooling" else np.nan,
                                "observation_loss_input_weight": 1.0 if task["kind"] != "pooling" else np.nan,
                                "observation_loss_normalized_dataset_weight": 1/len(names) if task["kind"] != "pooling" else np.nan})
        if task["kind"] != "pooling":
            audit.check(tid + ": task reference equals model reference",
                        task["reference_weights"] == ref["explicit_weights"])
        state = json.loads((snapshot / "runs" / tid / "execution_status.json").read_text())
        for path, expected in state.get("code_sha256_at_execution", {}).items():
            p = local_path(path)
            if not p.is_absolute():
                p = ROOT / p
            if p.is_file():
                actual = audit.input(p, "execution code", expected, strict=False)
                code_rows.append({"task_id": tid, "path": str(p.relative_to(ROOT)), "recorded_sha256": expected,
                                  "current_sha256": actual, "matches": actual == expected})
    allowed = {"name", "paths.logs", "paths.results", "paths.checkpoints", "model.v2.correction_mode",
               "model.mean_correction", "v2_quality.reference_policy"}
    for panel in sorted({t["panel"] for t in tasks}):
        candidates = [t for t in tasks if t["panel"] == panel and t["kind"] != "pooling"]
        for a, b in itertools.combinations(candidates, 2):
            x, y = flatten(configs[a["task_id"]]), flatten(configs[b["task_id"]])
            for k in sorted(x.keys() | y.keys()):
                if x.get(k) != y.get(k):
                    differences.append({"panel": panel, "arm_a": a["arm"], "arm_b": b["arm"], "key": k,
                                        "value_a": json.dumps(x.get(k)), "value_b": json.dumps(y.get(k)),
                                        "intended_or_bookkeeping": k in allowed or k.startswith("model.gamma_centering.reference.explicit_weights.")})
    pd.DataFrame(weight_rows).to_csv(out / "weights.csv", index=False)
    pd.DataFrame(differences).to_csv(out / "configuration_differences.csv", index=False)
    pd.DataFrame(code_rows).to_csv(out / "execution_code_verification.csv", index=False)
    return configs


def prediction_groups(path: Path, size: int) -> Iterator[tuple[str, list[dict]]]:
    """Stream complete transcript panels, detecting duplicate/partial panels."""
    pending: dict[str, list[dict]] = defaultdict(list)
    seen = set()
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
        for row in batch.to_pylist():
            tid = row["transcript_id"]
            if tid in seen:
                raise ValueError("Repeated completed prediction panel")
            pending[tid].append(row)
            if len(pending[tid]) == size:
                seen.add(tid)
                yield tid, pending.pop(tid)
    if pending:
        raise ValueError("Incomplete prediction panel")


def nb_loss(counts: np.ndarray, log_mu: np.ndarray, alpha: np.ndarray) -> float:
    """Float64 NB2 mean NLL over both replicas and interior positions."""
    r = 1 / alpha
    z = log_mu + np.log(alpha)
    return float(np.mean(gammaln(r) + gammaln(counts + 1) - gammaln(counts + r)
                         + r * np.logaddexp(0, z) + counts * np.logaddexp(0, -z)))


def contrast_metrics(gamma: np.ndarray, mu: np.ndarray, expected: np.ndarray,
                     capture: np.ndarray, names: list[str]) -> list[dict]:
    """Reference-invariant contrasts on pair-specific common positive support.

    Each input is [datasets, interior positions]; no log is evaluated at zero.
    Unity is identified exactly, so its undefined correlation remains NaN.
    """
    rows = []
    for d, e in itertools.combinations(range(len(names)), 2):
        support = ((gamma[[d, e]] > 0).all(axis=0) & (mu[[d, e]] > 0).all(axis=0)
                   & (expected[[d, e]] > 0).all(axis=0) & (capture[[d, e]] > 0).all(axis=0))
        count = int(support.sum())
        record = {"dataset_d": names[d], "dataset_e": names[e], "interior_positions": gamma.shape[1],
                  "positive_support_positions": count, "excluded_positions": gamma.shape[1]-count,
                  "support_fraction": count/gamma.shape[1],
                  "mechanism_relation": "within" if names[d].split("_capture_")[0] == names[e].split("_capture_")[0] else "between",
                  "protocol_family_relation": "within" if names[d].split("_capture_")[1][0] == names[e].split("_capture_")[1][0] else "between"}
        if count < 2:
            record.update({key: np.nan for key in ("log_rmse", "pcc", "zero_log_rmse", "mu_contrast_residual", "capture_contrast_residual")})
        else:
            predicted = center(np.log(gamma[d, support]) - np.log(gamma[e, support]))
            truth = center(np.log(expected[d, support]) - np.log(expected[e, support]))
            from_mu = center(np.log(mu[d, support]) - np.log(mu[e, support]))
            technical = center(np.log(capture[d, support]) - np.log(capture[e, support]))
            record.update(log_rmse=float(np.sqrt(np.mean((predicted-truth)**2))),
                          pcc=correlation(predicted, truth), zero_log_rmse=float(np.sqrt(np.mean(truth**2))),
                          mu_contrast_residual=float(np.max(abs(predicted-from_mu))),
                          capture_contrast_residual=float(np.max(abs(truth-technical))))
        rows.append(record)
    return rows


def load_data(snapshot: Path, manifest: dict, configs: dict, audit: Audit, out: Path) -> dict:
    """Authenticate saved trajectories/counts; reconstruct only pre-sampling means."""
    truth_rows = pq.read_table(snapshot / "evaluation_truth.parquet").to_pylist()
    truth = {r["transcript_id"]: r for r in truth_rows}
    ids = sorted(truth)
    folds = json.loads((snapshot / "folds.json").read_text())
    audit.check("exact test cohort, unique genes and disjoint folds",
                len(truth_rows) == len(truth) == len({r["gene_id"] for r in truth_rows}) == 1920
                and len(folds["test"]) == 1920 and set(folds["test"]) == set(ids)
                and all(not set(folds[a]) & set(folds[b]) for a, b in itertools.combinations(folds, 2)))
    design = yaml.safe_load((snapshot / "capture_design.yaml").read_text())
    coefficients = json.loads((snapshot / "capture_coefficients.json").read_text())
    generator_manifest = json.loads((CAPTURE / "manifest.json").read_text())
    generator_design = yaml.safe_load((CAPTURE / "design.yaml").read_text())
    audit.input(CAPTURE / "manifest.json", "simulator provenance")
    for name in ("design.yaml", "capture_design.yaml", "bias_profile/coefficients.json", "biological_references.parquet",
                 "artificial_ground_truth_kinetics_target_mean_one.parquet"):
        audit.input(CAPTURE / name, "simulator input/output", generator_manifest["output_sha256"][name])
    for key in ("generator", "capture_functions", "count_writer"):
        audit.input(local_path(generator_manifest["source_paths"][key]), "simulator implementation",
                    generator_manifest["source_sha256"][key])
    audit.check("campaign capture equals generator capture",
                design == yaml.safe_load((CAPTURE / "capture_design.yaml").read_text())
                and coefficients == json.loads((CAPTURE / "bias_profile/coefficients.json").read_text()))
    audit.check("v2 conditional count-mean convention",
                generator_manifest["complete"] and not generator_manifest["smoke_only"]
                and not generator_manifest["post_capture_normalization"]
                and generator_manifest["occupancy_scale"] == "mean_one_before_capture"
                and generator_manifest["replica_exposures"] == generator_design["replica_exposures"] == [1., 1.]
                and generator_manifest["nb2_alpha"] == .1 and generator_manifest["count_seed"] == 42)
    bio_rows = pq.read_table(CAPTURE / "biological_references.parquet", filters=[("transcript_id", "in", ids)]).to_pylist()
    biology = {r["transcript_id"]: r for r in bio_rows}
    seq_rows = pq.read_table(snapshot / "sequences.parquet", columns=["transcript_id", "codons"],
                             filters=[("transcript_id", "in", ids)]).to_pylist()
    seq = {r["transcript_id"]: r["codons"] for r in seq_rows}
    k_rows = pq.read_table(CAPTURE / "artificial_ground_truth_kinetics_target_mean_one.parquet",
                           filters=[("transcript_id", "in", ids)]).to_pylist()
    original_k = {r["transcript_id"]: np.asarray(r["rib_profile"]) for r in k_rows}
    audit.check("saved biology and sequence cohort", len(bio_rows) == len(seq_rows) == len(k_rows) == 1920
                and set(seq) == set(biology) == set(original_k) == set(ids))
    all_names = next(t["datasets"] for t in manifest["tasks"] if t["panel"] == "all_sixteen")
    names_index = {name: i for i, name in enumerate(all_names)}
    result, cohort = {}, []
    for tid in ids:
        row = truth[tid]
        n = len(row["K"])
        mask = np.asarray(row["profile_mask"], bool)
        explicit = np.zeros(n, bool)
        explicit[5:n-6] = True
        q = np.array([biology[tid]["q_rep1"], biology[tid]["q_rep2"]])
        features = fragment_features(seq[tid], design)
        if not (np.array_equal(mask, explicit) and mask.any()
                and np.array_equal(mask, features["complete_fragment_mask"])
                and np.array_equal(mask, biology[tid]["complete_fragment_mask"])
                and len(seq[tid]) == n and q.shape == (2, n)
                and np.array_equal(original_k[tid], row["K"])
                and np.array_equal(q.mean(axis=0), row["q_bar"])
                and np.array_equal(row["q_bar"], biology[tid]["q_bar"])
                and np.isfinite(q).all() and (q >= 0).all()):
            raise ValueError(f"Truth/trajectory/mask/sequence mismatch: {tid}")
        c = np.empty((len(all_names), n))
        for mechanism in design["mechanisms"]:
            values, _ = capture_effects(features, mechanism, design, coefficients)
            for j, library in enumerate(design["libraries"]):
                name = f"artificial_tasep_{mechanism['name']}_{library['name']}"
                c[names_index[name]] = values[j]
        lam = np.stack([generating_means(q, current, 20, generator_design["replica_exposures"]).mean(axis=0)
                        for current in c])
        if not np.isfinite(lam).all() or (lam < 0).any():
            raise ValueError("Invalid reconstructed conditional means")
        result[tid] = {"gene_id": row["gene_id"], "n": n, "mask": mask, "codons": seq[tid],
                       "K": np.asarray(row["K"])[mask], "q_bar": np.asarray(row["q_bar"])[mask],
                       "lambda": lam[:, mask], "capture": c[:, mask],
                       "counts": np.empty((len(all_names), 2, int(mask.sum())), dtype=np.int32)}
        cohort.append({"transcript_id": tid, "gene_id": row["gene_id"], "full_length": n,
                       "interior_positions": int(mask.sum()), "distinct_biological_replicas": not np.array_equal(q[0], q[1]),
                       "positive_qbar_fraction": float((q.mean(axis=0)[mask] > 0).mean())})
    pd.DataFrame(cohort).to_csv(out / "cohort_and_masks.csv", index=False)
    audit.check("truth and mask validation", True, transcripts=len(ids),
                interior_positions=sum(x["interior_positions"] for x in cohort))
    config = next(cfg for cfg in configs.values() if cfg["v2_data"]["panel"] == "all_sixteen")
    count_info = []
    for name in all_names:
        path = local_path(config["dataset_config"]["dataset_path"][name])
        recorded = manifest["input_sha256"][config["dataset_config"]["dataset_path"][name]]
        audit.input(path, "depth-20 source counts", recorded)
        audit.check(name + ": generator count hash", recorded == generator_manifest["output_sha256"][str(path.relative_to(CAPTURE))])
        metadata = {k.decode(): v.decode() for k, v in (pq.read_metadata(path).metadata or {}).items() if k != b"ARROW:schema"}
        audit.check(name + ": source count metadata", float(metadata["exposure"]) == 20
                    and metadata["post_capture_normalization"] == "none"
                    and json.loads(metadata["replica_exposures"]) == [1., 1.])
        seen = set()
        zero_replicas = 0
        for tid, a, b, mean in iter_selected_source_triplets(path, set(ids), {tid: r["n"] for tid, r in result.items()}):
            mask = result[tid]["mask"]
            result[tid]["counts"][names_index[name]] = np.stack([a[mask], b[mask]])
            seen.add(tid)
            zero_replicas += int(a[mask].sum() == 0) + int(b[mask].sum() == 0)
        count_info.append({"dataset": name, "transcripts": len(seen), "zero_interior_replicas": zero_replicas,
                           "rows_in_file": pq.read_metadata(path).num_rows, "metadata": json.dumps(metadata)})
        print(f"Validated observed replicas: {name}", flush=True)
    pd.DataFrame(count_info).to_csv(out / "source_count_verification.csv", index=False)
    return {"transcripts": result, "names": all_names, "names_index": names_index,
            "generator_manifest": generator_manifest, "fold_counts": {k: len(v) for k, v in folds.items()}}


def recovery_rows(profiles: dict[str, np.ndarray], row: dict, tid: str, *, panel: str, source: str,
                  arm: str, weighting: str, task_id: str = "") -> list[dict]:
    values = []
    for method, profile in profiles.items():
        for target in ("K", "q_bar"):
            values.append({"task_id": task_id, "panel": panel, "source": source, "arm": arm,
                           "weighting": weighting, "readout": method, "target": target,
                           "transcript_id": tid, "gene_id": row["gene_id"],
                           "interior_positions": len(row[target]), **metric_values(profile, row[target])})
    return values


def compute_references(data: dict, tasks: list[dict], out: Path) -> pd.DataFrame:
    rows = []
    panels = {t["panel"]: t for t in tasks}
    for tid, row in data["transcripts"].items():
        rows.extend(recovery_rows({"q_bar": row["q_bar"]}, row, tid, panel="biology", source="biology",
                                  arm="saved_trajectories", weighting="none"))
    for panel, task in panels.items():
        names = task["datasets"]
        idx = [data["names_index"][n] for n in names]
        for weighting, weights in (("uniform", np.full(len(names), 1/len(names))),
                                   ("score", np.array([task["score_weights"][n] for n in names]))):
            for tid, row in data["transcripts"].items():
                for source, profiles in (("noiseless", row["lambda"][idx]),
                                         ("observed", row["counts"][idx].mean(axis=1))):
                    values = readouts(profiles, weights)
                    rows.extend(recovery_rows(values, row, tid, panel=panel, source=source,
                                              arm="reference" if source == "noiseless" else "pooling", weighting=weighting))
            print(f"Calculated observed/noiseless references: {panel}, {weighting}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_parquet(out / "reference_recovery.parquet", index=False)
    return frame


def compute_model(task: dict, artifact: dict, snapshot: Path, data: dict, encoding: dict,
                  out: Path, audit: Audit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    names, task_id = task["datasets"], task["task_id"]
    idx = [data["names_index"][n] for n in names]
    native = np.array([task["reference_weights"][n] for n in names])
    weight_sets = {"native": native, "uniform": np.full(len(names), 1/len(names)),
                   "score": np.array([task["score_weights"][n] for n in names])}
    codon_encoding = yaml.safe_load((ROOT / "Datasets/encodings/codon_encoding.yaml").read_text())
    rows, agreement, nb_rows, identities, contrast_rows = [], [], [], [], []
    seen = set()
    path = snapshot / artifact["artifact"]
    is_unity = task["arm"] == "predicted_unity"
    for i, (tid, cells) in enumerate(prediction_groups(path, len(names))):
        if tid not in data["transcripts"]:
            raise ValueError("Unexpected prediction transcript")
        seen.add(tid)
        cell_by_id = {c["dataset_id"]: c for c in cells}
        if len(cell_by_id) != len(names) or set(cell_by_id) != {encoding[n] for n in names}:
            raise ValueError("Prediction dataset uniqueness/membership failure")
        cells = [cell_by_id[encoding[n]] for n in names]
        row = data["transcripts"][tid]
        mask = row["mask"]
        L_all = np.array([c["L_bio"] for c in cells])
        gamma_all = np.array([c["gamma"] for c in cells])
        log_shapes = np.array([c["log_shape"] for c in cells])
        log_gamma = np.array([c["log_gamma_relative"] for c in cells])
        alpha_all = np.array([c["alpha"] for c in cells])
        amp = np.array([c["amplitude"] for c in cells])
        log_amps = np.array([c["calibration_log_amplitudes"] for c in cells])
        for x in (L_all, gamma_all, log_shapes, log_gamma, alpha_all, amp, log_amps):
            if not np.isfinite(x).all():
                raise ValueError("Nonfinite prediction field")
        if (L_all.shape != (len(names), row["n"]) or log_amps.shape != (len(names), 2)
                or np.any(L_all <= 0) or np.any(gamma_all <= 0) or np.any(amp <= 0)
                or not np.allclose(alpha_all, .1, rtol=1e-6)
                or not np.array_equal(log_amps[:, 0], log_amps[:, 1])
                or not np.allclose(np.exp(log_amps[:, 0]), amp, rtol=2e-7)):
            raise ValueError("Prediction amplitude/shape/alpha contract failure")
        if any(c["formulation"] != FORMULATION or c["model_version"] != "RiboUnmixv2Model"
               or not np.array_equal(c["profile_mask"], mask)
               or c["codon_ids"] != [codon_encoding[codon] for codon in row["codons"]] for c in cells):
            raise ValueError("Prediction sequence, mask or formulation mismatch")
        if is_unity and not np.array_equal(gamma_all, np.ones_like(gamma_all)):
            raise ValueError("Unity export gamma differs from one")
        L, gamma = L_all[0, mask], gamma_all[:, mask]
        if not np.allclose(L_all, L_all[0], rtol=2e-5, atol=2e-5):
            raise ValueError("Shared profile varies across datasets")
        # Authoritative log_shape + exported calibration log amplitudes.
        # Both predicted replicas coincide; average *means*, never log means.
        replica_log_mu = log_shapes[:, None, mask] + log_amps[:, :, None]
        mu = np.exp(replica_log_mu).mean(axis=1)
        algebraic_mu = amp[:, None] * L_all[:, mask] * gamma
        h = mu / mu.mean(axis=1, keepdims=True)
        Lgamma = L_all[:, mask] * gamma
        h_algebraic = Lgamma / Lgamma.mean(axis=1, keepdims=True)
        native_values = readouts(mu, native)
        identity = {"task_id": task_id, "transcript_id": tid,
                    "L_dataset_max_abs": float(np.max(abs(L_all-L_all[0]))),
                    "L_mean_one_max_abs": float(np.max(abs(L_all[:, mask].mean(axis=1)-1))),
                    "mu_reconstruction_max_relative": float(np.max(abs(mu/algebraic_mu-1))),
                    "h_equivalence_max_abs": float(np.max(abs(h-h_algebraic))),
                    "native_G_L_max_abs": float(np.max(abs(native_values["G"]-normalize(L)))),
                    "weighted_log_gamma_max_abs": float(np.max(abs(native @ np.log(gamma)))),
                    "positional_log_gamma_max_abs": float(np.max(abs(np.log(gamma).mean(axis=1)))),
                    "log_gamma_export_max_abs": float(np.max(abs(np.log(gamma_all)-log_gamma))),
                    "amplitude_min": float(amp.min()), "amplitude_max": float(amp.max())}
        identities.append(identity)
        rows.extend(recovery_rows({"L": L}, row, tid, panel=task["panel"], source="fitted", arm=task["arm"],
                                  weighting="native", task_id=task_id))
        cached = []
        if not is_unity:
            for weighting, weights in weight_sets.items():
                # Preserve separate labels even when predefined vectors coincide.
                previous = next((v for w, v in cached if np.array_equal(weights, w)), None)
                if previous is None:
                    fitted = native_values if weighting == "native" else readouts(mu, weights)
                    expected = readouts(row["lambda"][idx], weights)
                    local_rows = recovery_rows(fitted, row, tid, panel=task["panel"], source="fitted",
                                               arm=task["arm"], weighting=weighting, task_id=task_id)
                    local_agree = [{"task_id": task_id, "panel": task["panel"], "arm": task["arm"],
                                    "transcript_id": tid, "gene_id": row["gene_id"], "weighting": weighting,
                                    "readout": method, **metric_values(profile, expected[method])}
                                   for method, profile in fitted.items()]
                    cached.append((weights, (local_rows, local_agree)))
                else:
                    local_rows = [{**r, "weighting": weighting} for r in previous[0]]
                    local_agree = [{**r, "weighting": weighting} for r in previous[1]]
                rows.extend(local_rows)
                agreement.extend(local_agree)
        for d, cell in enumerate(cells):
            observed = row["counts"][idx[d]]
            if not np.array_equal(observed.sum(axis=1), cell["observed_totals"]):
                raise ValueError("Predictions and count-source replica totals differ")
            recomputed = nb_loss(observed, replica_log_mu[d, 0], alpha_all[d, mask])
            nb_rows.append({"task_id": task_id, "panel": task["panel"], "arm": task["arm"],
                            "transcript_id": tid, "gene_id": row["gene_id"], "dataset": names[d],
                            "nb_export": cell["nb_crossreplica"], "nb_reconstruction_export": cell["nb_reconstruction"],
                            "nb_float64": recomputed, "nb_residual": recomputed-cell["nb_crossreplica"],
                            "predicted_total_relative_residual": float(mu[d].sum()/cell["predicted_total"]-1),
                            "amplitude": float(amp[d])})
        contrast_rows.extend([{**r, "task_id": task_id, "panel": task["panel"], "arm": task["arm"],
                               "transcript_id": tid, "gene_id": row["gene_id"]}
                              for r in contrast_metrics(gamma, mu, row["lambda"][idx], row["capture"][idx], names)])
        if (i+1) % 480 == 0:
            print(f"Frozen model {task['panel']} / {task['arm']}: {i+1}/1920 transcripts", flush=True)
    audit.check(task_id + ": prediction test cohort", seen == set(data["transcripts"]))
    identity_frame = pd.DataFrame(identities)
    for column, tolerance in (("native_G_L_max_abs", 2e-5), ("h_equivalence_max_abs", 2e-5),
                              ("mu_reconstruction_max_relative", 2e-5), ("weighted_log_gamma_max_abs", 2e-5)):
        maximum = float(identity_frame[column].max())
        audit.check(task_id + ": " + column, maximum < tolerance, maximum=maximum, tolerance=tolerance)
    contrasts = pd.DataFrame(contrast_rows)
    audit.check(task_id + ": contrast equivalences", contrasts.mu_contrast_residual.max() < 2e-5
                and contrasts.capture_contrast_residual.max() < 1e-12)
    pair_dir = out / "pairwise_contrasts"
    pair_dir.mkdir(exist_ok=True)
    contrasts.to_parquet(pair_dir / (task_id + ".parquet"), index=False)
    groups = [("all", contrasts)]
    for classification in ("mechanism_relation", "protocol_family_relation"):
        groups.extend((classification + ":" + str(name), frame) for name, frame in contrasts.groupby(classification))
    summaries = []
    for stratum, frame in groups:
        summary = frame.groupby(["task_id", "panel", "arm", "transcript_id", "gene_id"], sort=True).agg(
            log_rmse=("log_rmse", "mean"), pcc=("pcc", "mean"), zero_log_rmse=("zero_log_rmse", "mean"),
            pairs=("log_rmse", "size"), valid_rmse_pairs=("log_rmse", "count"), valid_pcc_pairs=("pcc", "count"),
            excluded_positions=("excluded_positions", "sum"), total_positions=("interior_positions", "sum")).reset_index()
        summary["stratum"] = stratum
        summary["paired_delta_vs_zero"] = summary.log_rmse-summary.zero_log_rmse
        summaries.append(summary)
    identity_frame.to_parquet(out / (task_id + "_identities.parquet"), index=False)
    pd.DataFrame(nb_rows).to_parquet(out / (task_id + "_nb.parquet"), index=False)
    verified = {**artifact, "unique_test_transcripts": len(seen), "distinct_genes": 1920,
                "masks_match": True, "finite_values": True, "dataset_invariant_L": True,
                "unity_gamma_one": True if is_unity else None,
                **{key + "_maximum": float(identity_frame[key].max()) for key in identity_frame if key not in ("task_id", "transcript_id")},
                "nb_float64_max_abs_residual": float(np.max(abs(pd.DataFrame(nb_rows).nb_residual))),
                "contrast_mu_max_abs_residual": float(contrasts.mu_contrast_residual.max()),
                "contrast_capture_max_abs_residual": float(contrasts.capture_contrast_residual.max()),
                "contrast_excluded_positions": int(contrasts.excluded_positions.sum())}
    return pd.DataFrame(rows), pd.DataFrame(agreement), pd.concat(summaries, ignore_index=True), verified


def summary_metrics(frame: pd.DataFrame, keys: list[str], metrics: tuple[str, ...] = METRICS) -> pd.DataFrame:
    rows = []
    for group, values in frame.groupby(keys, sort=True, dropna=False):
        if not isinstance(group, tuple):
            group = (group,)
        for metric in metrics:
            v = values[metric].to_numpy(float)
            finite = v[np.isfinite(v)]
            rows.append({**dict(zip(keys, group)), "metric": metric, "n_total": len(v), "n_valid": len(finite),
                         "n_undefined": int(len(v)-len(finite)),
                         "median": float(np.median(finite)) if len(finite) else np.nan,
                         "mean": float(np.mean(finite)) if len(finite) else np.nan})
    return pd.DataFrame(rows)


def paired_recovery(frame: pd.DataFrame) -> pd.DataFrame:
    keys = ["panel", "source", "arm", "weighting", "readout", "target"]
    groups = {key: value.sort_values("transcript_id").set_index("transcript_id")
              for key, value in frame.groupby(keys, sort=True)}
    rows = []
    for key, current in groups.items():
        panel, source, arm, weight, method, target = key
        baselines = {}
        unity_key = (panel, "fitted", "predicted_unity", "native", "L", target)
        if source == "fitted":
            if arm != "predicted_unity":
                baselines["matched_unity"] = unity_key
                if method != "L":
                    baselines["original_L"] = (panel, source, arm, "native", "L", target)
            if arm == "predicted_gamma_score" and method == "L":
                baselines["learned_equal_L"] = (panel, source, "predicted_gamma_equal", "native", "L", target)
        if source in ("fitted", "noiseless", "observed") and method in ("A_raw", "A_shape"):
            baselines["same_weights_G"] = (panel, source, arm, weight, "G", target)
        if source == "fitted" and method == "L":
            for weighting in ("uniform", "score"):
                baselines["observed_"+weighting+"_A_raw"] = (panel, "observed", "pooling", weighting, "A_raw", target)
        for label, baseline_key in baselines.items():
            if baseline_key not in groups:
                continue
            base = groups[baseline_key].reindex(current.index)
            if not current.gene_id.is_unique or not np.array_equal(current.gene_id, base.gene_id):
                raise ValueError("Paired transcript/gene alignment failure")
            for metric in METRICS:
                a, b = current[metric].to_numpy(float), base[metric].to_numpy(float)
                estimate, low, high, count = paired_interval(a-b)
                rows.append({**dict(zip(keys, key)), "baseline": label,
                             "baseline_definition": "|".join(baseline_key), "metric": metric,
                             "median_paired_difference": estimate, "ci_low": low, "ci_high": high,
                             "n_paired": count, "n_undefined_pairs": len(a)-count,
                             "difference_of_marginal_medians": float(np.nanmedian(a)-np.nanmedian(b)),
                             "fraction_improved": float(np.mean((a-b)[np.isfinite(a-b)] * (-1 if metric == "rmse" else 1) > 0)) if count else np.nan})
    return pd.DataFrame(rows)


def historical_checks(snapshot: Path, recovery: pd.DataFrame, tasks: list[dict], out: Path) -> None:
    """Compare, never modify, historical per-transcript pooling and report medians."""
    rows = []
    for task in tasks:
        if task["kind"] != "pooling":
            continue
        old = pd.read_csv(snapshot / "runs" / task["task_id"] / "pooling_metrics.csv")
        weight = "uniform" if task["arm"] == "pool_equal" else "score"
        for suffix, method in (("", "A_raw"), ("_shape_balanced", "A_shape")):
            previous = old[old.arm == task["arm"]+suffix].set_index("transcript_id")
            for target, historical_target in (("K", "K"), ("q_bar", "qhat")):
                new = recovery[(recovery.panel == task["panel"]) & (recovery.source == "observed")
                               & (recovery.weighting == weight) & (recovery.readout == method)
                               & (recovery.target == target)].set_index("transcript_id").reindex(previous.index)
                for metric in METRICS:
                    a, b = new[metric].to_numpy(), previous[f"{metric}_L_{historical_target}"].to_numpy()
                    rows.append({"task_id": task["task_id"], "target": target, "readout": method, "metric": metric,
                                 "n": len(a), "undefined_disagreement": int((np.isfinite(a) != np.isfinite(b)).sum()),
                                 "max_abs_difference": float(np.nanmax(abs(a-b))),
                                 "median_recomputed": float(np.nanmedian(a)), "median_historical": float(np.nanmedian(b))})
    pd.DataFrame(rows).to_csv(out / "historical_pooling_recalculation.csv", index=False)
    # Published rounded values, transcribed explicitly with their source file.
    expected = [("all_sixteen", "predicted_unity", "K", "pcc", .925883),
                ("all_sixteen", "predicted_gamma_score", "K", "pcc", .903355),
                ("proposal3_length_gc_pair", "predicted_unity", "K", "pcc", .938653),
                ("proposal3_length_gc_pair", "predicted_gamma_score", "K", "pcc", .930505),
                ("proposal4_protocol_families", "predicted_unity", "K", "pcc", .736682),
                ("proposal2_variable_fragments", "predicted_unity", "K", "pcc", .925933),
                ("all_sixteen", "predicted_unity", "q_bar", "pcc", .893068),
                ("all_sixteen", "predicted_gamma_score", "q_bar", "pcc", .871108),
                ("all_sixteen", "predicted_gamma_score", "K", "rmse", .234475),
                ("all_sixteen", "predicted_unity", "K", "rmse", .200977)]
    records = []
    for panel, arm, target, metric, value in expected:
        group = recovery[(recovery.panel == panel) & (recovery.arm == arm) & (recovery.target == target)
                         & (recovery.readout == "L")]
        result = float(group[metric].median())
        records.append({"panel": panel, "arm": arm, "target": target, "metric": metric,
                        "reported_rounded": value, "recomputed": result,
                        "difference": result-value, "agrees_at_report_precision": abs(result-value) <= .0000005})
    pd.DataFrame(records).to_csv(out / "historical_report_recalculation.csv", index=False)


def analyze(snapshot: Path, out: Path) -> None:
    started, clock = datetime.now(timezone.utc).isoformat(), time.monotonic()
    audit = Audit()
    frozen = json.loads((snapshot / "snapshot.json").read_text())
    manifest = json.loads((snapshot / "experiment_manifest.json").read_text())
    tasks = [t for t in manifest["tasks"] if t["depth"] == 20]
    artifacts = {a["task_id"]: a for a in frozen["tasks"]}
    audit.input(snapshot / "snapshot.json", "immutable availability inventory")
    for file in frozen["files"]:
        audit.input(snapshot / file["path"], "campaign frozen snapshot", file["sha256"])
    for source in (Path(__file__), ROOT / "analyses/report_ribounmix_v2_offline_diagnostics.py",
                   ROOT / "Tests/test_ribounmix_v2_offline_diagnostics.py",
                   ROOT / "analyses/analyze_ribounmix_v2_tasep_quality.py", ROOT / "analyses/analyze_ribounmix_v2.py",
                   ROOT / "Utils/ribounmix_v2_source_counts.py", ROOT / "analyses/analyze_synthetic_capture_pooling.py",
                   ROOT / "Models/RiboUnmixv2Model/RiboUnmixv2Model.py", ROOT / "Models/RiboUnmixModel/RiboUnmixModel.py",
                   ROOT / "Models/RiboUnmixv2LightningModule.py", ROOT / "Models/utils/stable_numerics.py",
                   ROOT / "Utils/ribounmix_v2_tasep_data.py", ROOT / "Utils/ribounmix_v2_data.py",
                   ROOT / "Dataloaders/RiboUnmixMultiDataset/RiboUnmixMultiDataset.py",
                   ROOT / "Utils/ribounmix_v2_quality.py", ROOT / "Datasets/encodings/codon_encoding.yaml",
                   ROOT / "Docs/RiboUnmixv2_K_recovery_results_20261012.md", ROOT / "analyses/README.md"):
        audit.input(source, "analysis code, implementation or interpretation source")
    contract = {"assertion_tested": "Retrospective comparison of reference weighting, frozen fitted readouts, noiseless reference distortion, and relative technical contrasts",
                "coefficient_domain": "float64 diagnostic arithmetic on authenticated float32 neural exports and saved float64 simulator profiles",
                "conventions": "Common interior [5:n-6]; N(v)=v/mean(v), C(v)=v-mean(v); replicas averaged before datasets; mean NB over replicas/positions then datasets/transcripts",
                "inputs": [str(snapshot.relative_to(ROOT)), str(CAPTURE.relative_to(ROOT))],
                "bounds": {"exposure": 20, "training_seed": 42, "test_genes": 1920, "settings": 16,
                           "saved_biological_replicas": 2, "bootstrap_draws": 1000, "bootstrap_seed": 42,
                           "availability_frozen_at": frozen["created_at"]},
                "exclusions": "Incomplete exports/final checkpoint selections stay unavailable; undefined correlations remain NaN; pairwise logs use common positive support with coverage",
                "resource_policy": "CPU only, no training, no new simulations, no inference regeneration; streamed predictions; BLAS threads capped by rerun command",
                "non_claims": ["No independent validation of a retrospectively selected reference or architecture", "No training-seed or biological-realization uncertainty", "No noiseless performance ceiling for sequence learning", "No universal superiority of arithmetic pooling"],
                "decision_rule": "Positive paired PCC difference or negative paired shape-RMSE difference favors first readout; intervals are descriptive paired gene-bootstrap percentiles, not multiplicity-adjusted tests",
                "failure_rule": "Abort on unexpected provenance, cohort, configuration, reconstruction, or centering identity mismatch; report historical metric differences explicitly"}
    write_json(out / "analysis_contract.json", contract)
    configs = audit_configs(snapshot, manifest, tasks, audit, out)
    data = load_data(snapshot, manifest, configs, audit, out)
    frames = [compute_references(data, tasks, out)]
    agreements, contrasts, verified = [], [], []
    encoding = manifest["encoding"]
    for task in tasks:
        artifact = artifacts[task["task_id"]]
        if not artifact["available"] or task["kind"] == "pooling":
            verified.append(artifact)
            continue
        recovery, agreement, contrast, verification = compute_model(task, artifact, snapshot, data, encoding, out, audit)
        frames.append(recovery)
        if not agreement.empty:
            agreements.append(agreement)
        contrasts.append(contrast)
        verified.append(verification)
    recovery = pd.concat(frames, ignore_index=True)
    recovery.to_parquet(out / "per_transcript_recovery.parquet", index=False)
    agreement = pd.concat(agreements, ignore_index=True)
    agreement.to_parquet(out / "fitted_noiseless_agreement.parquet", index=False)
    contrast = pd.concat(contrasts, ignore_index=True)
    contrast.to_parquet(out / "transcript_contrast_summary.parquet", index=False)
    pd.DataFrame(verified).to_csv(out / "artifact_verification.csv", index=False)
    summary_metrics(recovery, ["panel", "source", "arm", "weighting", "readout", "target"]).to_csv(out / "recovery_summary.csv", index=False)
    summary_metrics(agreement, ["panel", "arm", "weighting", "readout"]).to_csv(out / "fitted_noiseless_summary.csv", index=False)
    print("Computing paired gene-bootstrap intervals (1,000 resamples, seed 42)", flush=True)
    paired_recovery(recovery).to_csv(out / "paired_recovery_differences.csv", index=False)
    summary_metrics(contrast, ["panel", "arm", "stratum"], ("log_rmse", "pcc", "zero_log_rmse")).to_csv(out / "contrast_summary.csv", index=False)
    contrast_paired = []
    for key, values in contrast.groupby(["panel", "arm", "stratum"], sort=True):
        values = values.sort_values("transcript_id")
        if not values.gene_id.is_unique:
            raise ValueError("Contrast uncertainty must bootstrap distinct genes")
        estimate, low, high, n = paired_interval(values.paired_delta_vs_zero.to_numpy())
        contrast_paired.append({"panel": key[0], "arm": key[1], "stratum": key[2], "median_paired_difference": estimate,
                                "ci_low": low, "ci_high": high, "n_paired_genes": n,
                                "fraction_genes_improved": float((values.paired_delta_vs_zero < 0).mean()),
                                "pairs_aggregated_per_gene_min": int(values.pairs.min()), "pairs_aggregated_per_gene_max": int(values.pairs.max())})
    pd.DataFrame(contrast_paired).to_csv(out / "paired_contrast_differences.csv", index=False)
    nb = pd.concat([pd.read_parquet(p) for p in sorted(out.glob("*_nb.parquet"))], ignore_index=True)
    nb_gene = nb.groupby(["task_id", "panel", "arm", "transcript_id", "gene_id"], sort=True)[["nb_export", "nb_float64", "nb_reconstruction_export"]].mean().reset_index()
    nb_gene.to_parquet(out / "per_transcript_nb.parquet", index=False)
    summary_metrics(nb_gene, ["panel", "arm"], ("nb_export", "nb_float64", "nb_reconstruction_export")).to_csv(out / "nb_summary.csv", index=False)
    nb_pairs = []
    for panel, panel_rows in nb_gene.groupby("panel"):
        for a, b in itertools.combinations(sorted(panel_rows.arm.unique()), 2):
            left = panel_rows[panel_rows.arm == a].set_index("transcript_id").sort_index()
            right = panel_rows[panel_rows.arm == b].set_index("transcript_id").reindex(left.index)
            estimate, low, high, n = paired_interval((left.nb_export-right.nb_export).to_numpy())
            nb_pairs.append({"panel": panel, "arm_a": a, "arm_b": b, "median_paired_difference": estimate,
                             "ci_low": low, "ci_high": high, "n_paired": n})
    pd.DataFrame(nb_pairs).to_csv(out / "paired_nb_differences.csv", index=False)
    historical_checks(snapshot, recovery, tasks, out)
    write_json(out / "checks.json", audit.checks)
    # Import only the offline renderer. It never reads/replaces campaign outputs.
    from analyses.report_ribounmix_v2_offline_diagnostics import render
    render(out, snapshot, contract)
    for entry in audit.inputs.values():
        entry["sha256_after"] = digest(ROOT / entry["path"])
        if entry["sha256"] != entry["sha256_after"]:
            raise ValueError("Input changed during diagnostics: " + entry["path"])
    versions = [{"name": name, "version": importlib.metadata.version(name)}
                for name in ("numpy", "pandas", "scipy", "pyarrow", "matplotlib", "PyYAML")]
    versions.append({"name": "python", "version": sys.version})
    command = shlex.join([str(Path(sys.executable).relative_to(ROOT)) if Path(sys.executable).is_relative_to(ROOT) else sys.executable,
                          *sys.argv])
    provenance = {"schema_version": 1, "claim_id": "ribounmix-v2-depth20-seed42-offline-diagnostics",
                  "repository": {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                                 "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()),
                                 "note": "Most research files are untracked; exact source hashes are authoritative."},
                  "command": command, "environment": {"software": versions, "hardware": platform.platform(),
                                                        "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}},
                  "mathematics": contract,
                  "randomness": {"used": True, "generator": "numpy.random.default_rng / PCG64; paired gene bootstrap", "seed": 42},
                  "run": {"started_at": started, "runtime_seconds": time.monotonic()-clock, "exit_status": 0},
                  "input_artifacts": list(audit.inputs.values()),
                  "outputs": [{"path": str(p.relative_to(ROOT)), "sha256": digest(p)} for p in sorted(out.rglob("*")) if p.is_file()],
                  "checks": audit.checks, "result": "Finite offline diagnostics completed; see report.md and uncertainty tables for conditional findings.",
                  "regenerated_artifacts": [], "artifact_recovery": frozen,
                  "residual_risks": contract["non_claims"] + ["Float32 exports reconstructed in float64; numerical identity residuals reported", "Historical and current evaluator code hashes differ; metric discrepancies audited", "Version-1 computation manifest with additional explicit before/after input hashes; not a bounded-runner v2 attestation"]}
    write_json(out / "provenance_manifest.json", provenance)
    print(f"Completed offline diagnostics: {out / 'report.md'}", flush=True)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign", type=Path, default=CAMPAIGN)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--snapshot", type=Path, help="Use this prior immutable input_snapshot")
    p.add_argument("--prepare-only", action="store_true")
    return p


def main() -> None:
    args = parser().parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    snapshot = args.snapshot.resolve() if args.snapshot else freeze_campaign(args.campaign.resolve(), out / "input_snapshot")
    if args.prepare_only:
        print(f"Frozen input inventory: {snapshot}", flush=True)
        return
    analyze(snapshot, out)


if __name__ == "__main__":
    main()
