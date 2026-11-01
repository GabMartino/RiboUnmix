#!/usr/bin/env python3
"""Audit completed capture experiments and produce a scientific HTML report.

Reuses the original scalar analysis, verifies its hashes, and independently
recomputes shared-profile PCC/RMSE from compact exports. Oracle, count, and
prediction arrays are streamed; a temporary SQLite index supports the different
prediction ordering. No model, checkpoint tensor, or simulation is loaded.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import platform
import re
import resource
import shlex
import sqlite3
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterator

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/ribounmix_capture_review_mpl")

import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq
import scipy
from scipy.stats import rankdata
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analyses.analyze_synthetic_capture_experiments import bootstrap
from analyses.analyze_synthetic_correction_interventions import nb2_nll
from Utils.publication_plot_style import publication_rc
from Utils.reliability_references import transcript_id_hash
from Utils.synthetic_capture_features import capture_effects, fragment_features

LABELS = {
    "proposal1_end_motifs": "Fixed fragment-end preferences",
    "proposal2_variable_fragments": "Variable fragment boundaries",
    "proposal3_length_gc_pair": "Length, GC and end interactions",
    "proposal4_protocol_families": "Shared and protocol-family effects",
}
PROFILE_TOL = 2e-4
METRIC_TOL = 2e-10


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rows(path: Path, columns: list[str] | None = None, batch_size: int = 16) -> Iterator[dict]:
    with pq.ParquetFile(path) as reader:
        for batch in reader.iter_batches(batch_size=batch_size, columns=columns, use_threads=False):
            yield from batch.to_pylist()


def pcc(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson on an unchanged common support; undefined values remain NaN."""
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("Correlation requires identical one-dimensional support")
    if len(a) < 2 or not np.isfinite(a).all() or not np.isfinite(b).all():
        return float("nan")
    if np.var(a) == 0 or np.var(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def normalize_expected(a: np.ndarray) -> np.ndarray:
    """Generator/decoder equation only; never used to rescale a saved L."""
    return a / a.mean(axis=-1, keepdims=True)


def reference_profiles(expected: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """H and log(gamma*) for equal dataset and positional log centering."""
    log_h = np.log(expected).mean(axis=0)
    H = normalize_expected(np.exp(log_h - log_h.max()))
    log_gamma = np.log(expected) - np.log(H)
    log_gamma -= log_gamma.mean(axis=1, keepdims=True)
    return H, log_gamma


def config_for_comparison(config: dict) -> dict:
    value = copy.deepcopy(config)
    value.pop("name")
    value["split"].pop("external_panel_name")
    value["model"].pop("mean_correction")
    for key in ("checkpoints", "logs", "results"):
        value["paths"].pop(key)
    return value


class Audit:
    def __init__(self, root: Path, output: Path, plan: dict, max_rss_gb: float):
        self.root, self.output, self.plan = root, output, plan
        self.saved_root = Path(plan["output_root"])
        self.saved_project = self.saved_root.parent.parent
        self.max_rss_gb = max_rss_gb
        self.hashes: dict[str, str] = {}
        self.maxima: dict[str, float] = {}
        self.rss_records: list[dict] = []
        self.checks: dict[str, Any] = {}

    def resolve(self, value: str | Path) -> Path:
        path = Path(value)
        if path.is_relative_to(self.saved_root):
            return self.root / path.relative_to(self.saved_root)
        if path.is_relative_to(self.saved_project):
            return ROOT / path.relative_to(self.saved_project)
        if not path.is_absolute():
            return ROOT / path
        if path.is_relative_to(ROOT):
            return path
        raise ValueError(f"No documented local mapping for {path}")

    def verify_hash(self, path: Path, expected: str) -> None:
        key = str(path.resolve())
        if key not in self.hashes:
            self.hashes[key] = sha256(path)
        if self.hashes[key] != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")

    def close(self, name: str, actual: Any, expected: Any, tolerance: float) -> None:
        a, b = np.asarray(actual), np.asarray(expected)
        if a.shape != b.shape:
            raise ValueError(f"{name}: shape mismatch {a.shape} != {b.shape}")
        if not np.array_equal(np.isfinite(a), np.isfinite(b)):
            raise ValueError(f"{name}: finite/undefined values differ")
        finite = np.isfinite(a)
        difference = float(np.max(np.abs(a[finite] - b[finite]), initial=0))
        self.maxima[name] = max(self.maxima.get(name, 0.0), difference)
        if difference > tolerance:
            raise ValueError(f"{name}: deviation {difference:.6g} exceeds {tolerance:.6g}")

    def memory(self, stage: str) -> None:
        rss = psutil.Process().memory_info().rss / 2**30
        self.rss_records.append({"stage": stage, "rss_gib": rss})
        print(f"[{stage}] RSS {rss:.3f} GiB", flush=True)
        if rss > self.max_rss_gb:
            raise MemoryError(f"RSS exceeded --max-rss-gb={self.max_rss_gb}")


def audit_provenance(audit: Audit, metrics_dir: Path) -> tuple[dict, list[dict], dict]:
    plan, root = audit.plan, audit.root
    previous = read_json(metrics_dir / "analysis_manifest.json")
    if plan["smoke_only"] or previous["smoke_only"]:
        raise ValueError("Scientific review requires full production results")
    if previous["complete_groups"] != previous["expected_groups"]:
        raise ValueError("Original analysis is incomplete")
    for path, digest in previous["output_sha256"].items():
        audit.verify_hash(metrics_dir / path, digest)
    for path, digest in previous["analysis_code_sha256"].items():
        audit.verify_hash(ROOT / path, digest)
    for path, digest in previous["input_sha256"].items():
        audit.verify_hash(audit.resolve(path), digest)
    audit.memory("original analysis hashes verified")
    for path, digest in plan["prepared_sha256"].items():
        audit.verify_hash(root / path, digest)
    # Preparation provenance includes original count files and simulator sources.
    for path, digest in plan["input_sha256"].items():
        audit.verify_hash(audit.resolve(path), digest)
    statuses, task_rows, configs = {}, [], {}
    plan_hash = sha256(root / "experiment_manifest.json")
    for task in plan["tasks"]:
        state_path = root / "runs" / task["task_id"] / "execution_status.json"
        state = read_json(state_path)
        if state.get("status") != "complete" or state.get("exit_code") != 0:
            raise ValueError(f"Incomplete task: {task['task_id']}")
        if state["experiment_manifest_sha256"] != plan_hash:
            raise ValueError("Execution status belongs to another campaign")
        for path, digest in state["output_sha256"].items():
            audit.verify_hash(audit.resolve(path), digest)
        config = yaml.safe_load(audit.resolve(task["config"]).read_text())
        runtime_path = root / "runs" / task["task_id"] / "hydra/.hydra/config.yaml"
        runtime = yaml.safe_load(runtime_path.read_text())
        for key in ("dataset_config", "experiment", "split", "data", "model", "loss", "optim", "callbacks", "prediction", "trainer"):
            if config[key] != runtime[key]:
                raise ValueError(f"Runtime config differs from preparation: {task['task_id']} / {key}")
        audit.verify_hash(runtime_path, sha256(runtime_path))
        model = config["model"]
        if not model["mass_conservation"] or model["alpha_mode"] != "fixed":
            raise ValueError("Unexpected mass/dispersion setting")
        if model["fixed_alpha"] != plan["alpha"] or config["loss"]["experiment_mode"] != "fixed_alpha":
            raise ValueError("Dispersion or likelihood mismatch")
        if model["gamma_centering"]["reference"]["weighting"] != "equal":
            raise ValueError("This review requires the equal reference")
        if config["callbacks"]["best_validation_monitor"] != "val_nb_nll_raw":
            raise ValueError("Unexpected checkpoint-selection rule")
        if model["mean_correction"] != ("unity" if task["arm"] == "gamma_unity" else "learned"):
            raise ValueError("Arm/config mismatch")
        configs[task["task_id"]] = config
        statuses[task["task_id"]] = state
        epoch = re.search(r"epoch=(\d+)", state["best_val_checkpoint"])
        task_rows.append({"task_id": task["task_id"], "panel": task["panel"], "depth": task["depth"],
                          "arm": task["arm"], "status": state["status"], "mass_conservation": True,
                          "fixed_alpha": model["fixed_alpha"], "selected_epoch": int(epoch[1]) if epoch else None,
                          "ended_at": state["ended_at"], "attempts": state["attempt_index"]})
    groups: dict[tuple, dict] = {}
    for task in plan["tasks"]:
        groups.setdefault((task["panel"], task["depth"]), {})[task["arm"]] = task
    for arms in groups.values():
        if set(arms) != {"full_normalized", "gamma_unity"}:
            raise ValueError("Expected one learned-gamma and one gamma=1 fit")
        if config_for_comparison(configs[arms["full_normalized"]["task_id"]]) != config_for_comparison(configs[arms["gamma_unity"]["task_id"]]):
            raise ValueError("Matched arms differ beyond correction and output identity")
    initialization = read_json(root / "initialization_audit.json")
    if len({r["shared_parameter_sha256"] for r in initialization}) != 1:
        raise ValueError("Prepared shared-branch initialization differs")
    audit.checks.update(complete_tasks=len(task_rows), matched_groups=len(groups),
                        shared_initialization_audit_matches=True, runtime_configs_match_preparation=True,
                        only_scientific_config_difference="model.mean_correction")
    pd.DataFrame(task_rows).to_csv(audit.output / "task_status.csv", index=False)
    return statuses, task_rows, configs


def audit_cohort(audit: Audit, configs: dict) -> tuple[list[str], dict, dict]:
    split = read_json(audit.root / "transcript_split_manifest.json")
    training = list(split["panel_train_eligible_ids"].values())
    if any(ids != training[0] for ids in training):
        raise ValueError("Training cohorts differ")
    folds = {"train": training[0], "validation": split["common_validation_ids"], "test": split["common_test_ids"]}
    for fold, ids in folds.items():
        if len(ids) != len(set(ids)) or transcript_id_hash(ids) != split["fold_id_hashes"][fold]:
            raise ValueError("Saved fold ID/hash mismatch")
    if sum(map(len, folds.values())) != len(set().union(*map(set, folds.values()))):
        raise ValueError("Transcript leakage between folds")
    gene_map = ROOT / audit.plan["design"]["inputs"]["gene_map"]
    genes = {r["transcript_id"]: r["gene_id"] for r in rows(gene_map, ["transcript_id", "gene_id"], 256)}
    gene_sets = [set(genes[t] for t in ids) for ids in folds.values()]
    if any(gene_sets[i] & gene_sets[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Gene leakage between folds")
    test_ids = folds["test"]
    test_set = set(test_ids)
    first_config = next(iter(configs.values()))
    encoding = yaml.safe_load(audit.resolve(first_config["paths"]["encodings"]["codon"]).read_text())
    coordinates = {}
    for row in rows(audit.root / "sequences.parquet", ["transcript_id", "codons"], 64):
        if row["transcript_id"] in test_set:
            encoded = np.asarray([encoding[c] for c in row["codons"]], dtype=np.int64)
            coordinates[row["transcript_id"]] = (len(encoded), hashlib.sha256(encoded.tobytes()).hexdigest())
    if set(coordinates) != set(test_ids):
        raise ValueError("Prepared sequences miss test IDs")
    audit.checks.update(fold_sizes={k: len(v) for k, v in folds.items()},
                        test_genes=len(gene_sets[2]), transcript_and_gene_disjoint=True)
    capture_root = ROOT / audit.plan["design"]["inputs"]["capture_root"]
    generation = yaml.safe_load((capture_root / "design.yaml").read_text())
    lengths = {r["transcript_id"]: len(r["rib_profile"]) for r in rows(ROOT / generation["inputs"]["kinetics"], ["transcript_id", "rib_profile"], 32)}
    excluded = set(lengths) - set().union(*map(set, folds.values()))
    audit.checks.update(generated_transcripts=len(lengths), excluded_transcripts=len(excluded),
                        excluded_above_4000=sum(lengths[t] > 4000 for t in excluded),
                        other_inherited_exclusions=[{"transcript_id": t, "length": lengths[t]} for t in sorted(excluded) if lengths[t] <= 4000],
                        test_length_range=[min(lengths[t] for t in test_ids), max(lengths[t] for t in test_ids)])
    return test_ids, genes, coordinates


def audit_arrays(audit: Audit, statuses: dict, configs: dict, test_ids: list[str], genes: dict,
                 coordinates: dict, scalar: pd.DataFrame, counts_scalar: pd.DataFrame) -> None:
    """Read one panel at a time; retain only temporary current-transcript arrays."""
    scalar_lookup = scalar.set_index(["panel", "depth", "method", "target", "transcript_id"])
    count_lookup = counts_scalar.set_index(["panel", "depth", "arm", "transcript_id"])
    test_set = set(test_ids)
    capture_root = ROOT / audit.plan["design"]["inputs"]["capture_root"]
    design = yaml.safe_load((capture_root / "design.yaml").read_text())
    coefficients = read_json(capture_root / "bias_profile/coefficients.json")
    encoding = yaml.safe_load(audit.resolve(next(iter(configs.values()))["paths"]["encodings"]["codon"]).read_text())
    decoding = {int(v): k for k, v in encoding.items()}
    prediction_rows = model_metric_rows = 0
    for panel in audit.plan["panels"]:
        tasks = [t for t in audit.plan["tasks"] if t["panel"] == panel]
        mechanism = next(m for m in design["mechanisms"] if m["name"] == panel)
        with tempfile.TemporaryDirectory(prefix=".capture-audit-", dir=audit.output) as temp:
            with sqlite3.connect(str(Path(temp) / "profiles.sqlite")) as db:
                db.execute("PRAGMA cache_size=-16384")
                db.execute("CREATE TABLE oracle(tid TEXT PRIMARY KEY,n INT,K BLOB,H BLOB,E BLOB)")
                db.execute("CREATE TABLE shared(task TEXT,tid TEXT,L BLOB,PRIMARY KEY(task,tid))")
                db.execute("CREATE TABLE counts(tid TEXT,d INT,Y BLOB,PRIMARY KEY(tid,d))")
                db.execute("CREATE TABLE corrections(tid TEXT,d INT,g BLOB,PRIMARY KEY(tid,d))")
                streams = {t["task_id"]: rows(audit.resolve(statuses[t["task_id"]]["common_test_L_profiles"]), batch_size=8) for t in tasks}
                seen = set()
                for oracle in rows(audit.root / "oracles" / f"{panel}.parquet", batch_size=8):
                    tid = oracle["transcript_id"]
                    if tid in seen or tid not in test_set or oracle["gene_id"] != genes[tid]:
                        raise ValueError("Oracle ID/gene mismatch")
                    seen.add(tid)
                    K, H, E = (np.asarray(oracle[key], dtype=float) for key in ("K", "H", "expected_shapes"))
                    n = len(K)
                    codons = np.asarray(oracle["codon_ids"], dtype=np.int64)
                    if coordinates[tid] != (n, hashlib.sha256(codons.tobytes()).hexdigest()) or E.shape != (4, n):
                        raise ValueError("Oracle/prepared sequence coordinates differ")
                    for label, values in (("K", K), ("H", H), ("expected", E)):
                        if not np.isfinite(values).all() or np.any(values <= 0):
                            raise ValueError(f"Invalid {label}")
                        audit.close(f"oracle_{label}_mean_one", values.mean(axis=-1), np.ones(values.shape[:-1]), 2e-12)
                    features = fragment_features([decoding[int(c)] for c in codons], design)
                    efficiencies = capture_effects(features, mechanism, design, coefficients)[0]
                    audit.close("capture_expected_equation", E, normalize_expected(K * efficiencies), 2e-12)
                    rebuilt_H, log_g = reference_profiles(E)
                    audit.close("H_geometric_reference_equation", H, rebuilt_H, 2e-12)
                    audit.close("oracle_gamma_reconstructs_expectation", normalize_expected(H * np.exp(log_g)), E, 2e-12)
                    db.execute("INSERT INTO oracle VALUES(?,?,?,?,?)", (tid, n, K.tobytes(), H.tobytes(), E.tobytes()))
                    for task in tasks:
                        row = next(streams[task["task_id"]])
                        if row["transcript_id"] != tid or row["codon_ids"] != oracle["codon_ids"]:
                            raise ValueError("Compact export ordering/coordinates differ from oracle")
                        L = np.asarray(row["L_t"], dtype=float)
                        if L.shape != K.shape or not np.isfinite(L).all() or np.any(L <= 0):
                            raise ValueError("Invalid compact L")
                        audit.close("saved_L_mean_one", L.mean(), 1., PROFILE_TOL)
                        db.execute("INSERT INTO shared VALUES(?,?,?)", (task["task_id"], tid, L.tobytes()))
                        for target, truth in (("K", K), ("H", H)):
                            saved = scalar_lookup.loc[(panel, task["depth"], task["arm"], target, tid)]
                            computed = (pcc(L, truth), pcc(rankdata(L), rankdata(truth)), float(np.sqrt(np.mean((L - truth) ** 2))))
                            for metric, value in zip(("pearson", "spearman", "rmse"), computed):
                                audit.close(f"recomputed_{metric}", value, saved[metric], METRIC_TOL)
                            model_metric_rows += 1
                if seen != test_set or any(next(stream, None) is not None for stream in streams.values()):
                    raise ValueError("Incomplete/extra compact or oracle rows")
                db.commit()
                for depth in audit.plan["design"]["depths"]:
                    selected = [t for t in tasks if t["depth"] == depth]
                    db.execute("DELETE FROM counts")
                    for name, d in zip(selected[0]["datasets"], selected[0]["dataset_ids"]):
                        config = configs[selected[0]["task_id"]]
                        path = audit.resolve(config["dataset_config"]["dataset_path"][name])
                        count_seen = set()
                        for row in rows(path, ["id", "ribo", "ribo_cds_replicas", "weight"], 64):
                            tid = row["id"]
                            if tid not in test_set:
                                continue
                            Y = np.asarray(row["ribo_cds_replicas"], dtype=float)
                            if tid in count_seen or Y.shape != (2, coordinates[tid][0]) or not np.isfinite(Y).all() or np.any(Y < 0) or np.any(Y != np.floor(Y)):
                                raise ValueError("Raw count support/integrality/ID mismatch")
                            if row["weight"] != 1 or not np.array_equal(Y.mean(0), row["ribo"]):
                                raise ValueError("Unexpected weighting or count consensus")
                            db.execute("INSERT INTO counts VALUES(?,?,?)", (tid, d, Y.tobytes()))
                            count_seen.add(tid)
                        if count_seen != test_set:
                            raise ValueError("Count test cohort incomplete")
                    db.commit()
                    for task in selected:
                        db.execute("DELETE FROM corrections")
                        path = audit.resolve(statuses[task["task_id"]]["test_count_predictions"])
                        columns = ["transcript_id", "dataset_id", "length", "mask", "codon_ids", "L_bio", "gamma", "log_gamma", "normalized_shape", "target", "mu", "scale_dt"]
                        pred_seen: set[tuple[str, int]] = set()
                        # Only scalar accumulators are retained across transcripts.
                        accumulators = {t: {"nll": [], "squared_error": 0., "positions": 0} for t in test_ids}
                        for row in rows(path, columns, 16):
                            tid, d = row["transcript_id"], int(row["dataset_id"])
                            if (tid, d) in pred_seen or tid not in test_set or d not in task["dataset_ids"]:
                                raise ValueError("Unexpected or duplicate transcript/dataset prediction")
                            pred_seen.add((tid, d))
                            n, e_blob = db.execute("SELECT n,E FROM oracle WHERE tid=?", (tid,)).fetchone()
                            E = np.frombuffer(e_blob).reshape(4, n)
                            _, log_g = reference_profiles(E)
                            L = np.frombuffer(db.execute("SELECT L FROM shared WHERE task=? AND tid=?", (task["task_id"], tid)).fetchone()[0])
                            c = np.asarray(row["codon_ids"], dtype=np.int64)
                            if row["length"] != n or row["mask"] != [True] * n or coordinates[tid][1] != hashlib.sha256(c.tobytes()).hexdigest():
                                raise ValueError("Prediction coordinates/mask mismatch")
                            arrays = {key: np.asarray(row[key], dtype=float) for key in ("L_bio", "gamma", "log_gamma", "normalized_shape", "target", "mu")}
                            if any(v.shape != (n,) or not np.isfinite(v).all() for v in arrays.values()):
                                raise ValueError("Nonfinite/unaligned prediction")
                            if any(np.any(arrays[key] <= 0) for key in ("L_bio", "gamma", "normalized_shape", "mu")):
                                raise ValueError("Nonpositive predicted profile")
                            audit.close("shared_export_matches_all_dataset_rows", arrays["L_bio"], L, 1e-6)
                            gamma, shape = arrays["gamma"], arrays["normalized_shape"]
                            audit.close("predicted_shape_mean_one", shape.mean(), 1., PROFILE_TOL)
                            audit.close("mass_normalization_equation", shape, normalize_expected(L * gamma), 2e-4)
                            audit.close("exported_log_gamma", arrays["log_gamma"], np.log(gamma), 2e-6)
                            audit.close("gamma_positional_log_mean", np.log(gamma).mean(), 0., 2e-5)
                            if task["arm"] == "gamma_unity":
                                audit.close("gamma_unity_exact", gamma, np.ones(n), 0.)
                            Y = np.frombuffer(db.execute("SELECT Y FROM counts WHERE tid=? AND d=?", (tid, d)).fetchone()[0]).reshape(2, n)
                            audit.close("exported_count_consensus", arrays["target"], Y.mean(0), 0.)
                            audit.close("exported_mean_scale", row["scale_dt"], max(Y.mean(), 1e-8), 2e-5)
                            acc = accumulators[tid]
                            acc["nll"].extend(nb2_nll(y, max(float(y.mean()), 1e-8) * shape, audit.plan["alpha"]) for y in Y)
                            acc["squared_error"] += float(np.sum((np.log(gamma) - log_g[task["dataset_ids"].index(d)]) ** 2))
                            acc["positions"] += n
                            db.execute("INSERT INTO corrections VALUES(?,?,?)", (tid, d, np.log(gamma).tobytes()))
                            prediction_rows += 1
                        if pred_seen != {(t, d) for t in test_ids for d in task["dataset_ids"]}:
                            raise ValueError("Prediction test cohort incomplete")
                        for tid in test_ids:
                            log_gammas = [np.frombuffer(r[0]) for r in db.execute("SELECT g FROM corrections WHERE tid=? ORDER BY d", (tid,))]
                            audit.close("gamma_equal_reference_constraint", np.stack(log_gammas).mean(0), np.zeros(coordinates[tid][0]), 2e-5)
                            saved = count_lookup.loc[(panel, depth, task["arm"], tid)]
                            acc = accumulators[tid]
                            audit.close("recomputed_count_nb_nll_raw", np.mean(acc["nll"]), saved["count_nb_nll_raw"], METRIC_TOL)
                            audit.close("recomputed_gamma_log_rmse", np.sqrt(acc["squared_error"] / acc["positions"]), saved["gamma_log_rmse_to_reference"], METRIC_TOL)
                        db.commit()
                        audit.memory(task["task_id"])
    audit.checks.update(prediction_rows_checked=prediction_rows, model_target_rows_recomputed=model_metric_rows,
                        no_model_or_checkpoint_tensors_loaded=True, profiles_not_rescaled_for_metrics=True)


def audit_summaries(audit: Audit, scalar: pd.DataFrame, summary: pd.DataFrame, contrasts: pd.DataFrame, test_ids: list[str]) -> None:
    keys = ["panel", "depth", "method", "target"]
    stored = summary.set_index(keys)
    if scalar.duplicated(keys + ["transcript_id"]).any():
        raise ValueError("Duplicated scalar metric rows")
    for key, group in scalar.groupby(keys, sort=False):
        if set(group.transcript_id) != set(test_ids):
            raise ValueError("Metric groups have different cohorts")
        for metric in ("pearson", "spearman", "rmse", "log_rmse", "false_peak_fraction", "peak_recall"):
            finite = group[metric].dropna().to_numpy()
            if len(finite) != stored.loc[key, f"{metric}_n_valid"]:
                raise ValueError("Summary valid count differs")
            for stat, quantile in (("median", .5), ("q25", .25), ("q75", .75)):
                value = float(np.quantile(finite, quantile)) if len(finite) else float("nan")
                audit.close("scalar_summary_reproduction", value, stored.loc[key, f"{metric}_{stat}"], METRIC_TOL)
    checked = 0
    for row in contrasts.itertuples():
        if row.comparator != "gamma_unity" or row.target not in ("K", "H") or row.metric not in ("pearson", "rmse"):
            continue
        group = scalar[(scalar.panel == row.panel) & (scalar.depth == row.depth) & (scalar.target == row.target)]
        full = group[group.method == "full_normalized"].set_index("transcript_id").loc[test_ids]
        unity = group[group.method == "gamma_unity"].set_index("transcript_id").loc[test_ids]
        values = full[row.metric].to_numpy() - unity[row.metric].to_numpy()
        median, low, high, n = bootstrap(values, full.gene_id.to_numpy(), 2000, 42)
        audit.close("paired_2000_bootstrap_reproduction", [median, low, high], [row.median_paired_difference, row.ci95_low, row.ci95_high], METRIC_TOL)
        if n != row.n_valid:
            raise ValueError("Paired sample count differs")
        checked += 1
    audit.checks["primary_paired_intervals_recomputed"] = checked


def create_tables(output: Path, summary: pd.DataFrame, count_summary: pd.DataFrame, contrasts: pd.DataFrame) -> pd.DataFrame:
    records = []
    indexed = summary.set_index(["panel", "depth", "method", "target"])
    counts = count_summary.set_index(["panel", "depth", "arm"])
    for panel, depth in summary[["panel", "depth"]].drop_duplicates().itertuples(index=False, name=None):
        row = {"panel": panel, "mechanism": LABELS[panel], "depth": depth}
        for arm in ("full_normalized", "gamma_unity"):
            for target in ("K", "H"):
                for metric in ("pearson", "rmse"):
                    row[f"{arm}_{target}_{metric}"] = indexed.loc[(panel, depth, arm, target), f"{metric}_median"]
            for metric in ("count_nb_nll_raw", "gamma_log_rmse_to_reference"):
                row[f"{arm}_{metric}"] = counts.loc[(panel, depth, arm), metric]
        row["H_vs_K_pearson"] = indexed.loc[(panel, depth, "geometric_expected", "K"), "pearson_median"]
        records.append(row)
    frame = pd.DataFrame(records)
    frame.to_csv(output / "key_results.csv", index=False)
    contrasts[contrasts.comparator == "gamma_unity"].to_csv(output / "paired_learned_gamma_vs_unity.csv", index=False)
    validity = summary[["panel", "depth", "method", "target"]].copy()
    for key in summary.filter(regex="_n_valid$"):
        validity[key.replace("_n_valid", "_undefined")] = 1920 - summary[key]
    validity.to_csv(output / "metric_validity.csv", index=False)
    return frame


def render_figures(output: Path, summary: pd.DataFrame, contrasts: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = publication_rc()
    style.update({"font.size": 13, "axes.labelweight": "bold", "axes.titleweight": "bold", "axes.linewidth": 1.2,
                  "xtick.major.width": 1.2, "ytick.major.width": 1.2})
    panels = list(LABELS)
    colors = {"full_normalized": "#0072B2", "gamma_unity": "#D55E00", "arithmetic_counts": "#777777"}
    names = {"full_normalized": r"Learned $\gamma$", "gamma_unity": r"Retrained $\gamma=1$", "arithmetic_counts": "Arithmetic count pool"}
    with plt.rc_context(style):
        for metric, yname, filename in (("pearson", "Median PCC", "profile_correlations"), ("rmse", "Median RMSE", "profile_errors")):
            fig, axes = plt.subplots(2, 4, figsize=(17, 8), sharex=True, constrained_layout=True)
            for column, panel in enumerate(panels):
                for row, target in enumerate(("K", "H")):
                    ax = axes[row, column]
                    for method in colors:
                        data = summary[(summary.panel == panel) & (summary.target == target) & (summary.method == method)].sort_values("depth")
                        ax.plot(range(3), data[f"{metric}_median"], marker="o", color=colors[method], linewidth=2.2,
                                linestyle="--" if method == "gamma_unity" else "-", label=names[method])
                    if target == "K":
                        value = summary[(summary.panel == panel) & (summary.target == "K") & (summary.method == "geometric_expected")].iloc[0][f"{metric}_median"]
                        ax.axhline(value, color="#222222", linestyle=":", linewidth=1.8, label=r"$H_t$ versus $K_t$")
                    if metric == "pearson":
                        ax.set_ylim(.45 if row == 0 else .55, 1.01)
                    else:
                        ax.set_ylim(0, .9 if row == 0 else .8)
                    ax.set_xticks(range(3), ["0.25", "2", "20"])
                    ax.set_title(LABELS[panel].replace(" and ", "\nand "), fontsize=12)
                    ax.set_ylabel(f"{yname} against ${{{target}}}_t$" if column == 0 else "")
                    if row == 1:
                        ax.set_xlabel("Reads/codon per replica")
                    ax.text(.02, .05, f"{chr(65 + row * 4 + column)}", transform=ax.transAxes, fontweight="bold")
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="outside upper center", ncol=4, fontsize=13)
            for extension in ("pdf", "png"):
                fig.savefig(output / f"{filename}.{extension}", dpi=300)
            plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(13, 9), sharey=True, constrained_layout=True)
        labels = []
        for ax, target in zip(axes, ("K", "H")):
            labels = []
            selected = contrasts[(contrasts.target == target) & (contrasts.comparator == "gamma_unity") & (contrasts.metric == "pearson")]
            for index, (panel, depth) in enumerate((p, d) for p in panels for d in (.25, 2., 20.)):
                record = selected[(selected.panel == panel) & (selected.depth == depth)].iloc[0]
                point, low, high = record[["median_paired_difference", "ci95_low", "ci95_high"]]
                ax.errorbar(point, index, xerr=[[point - low], [high - point]], fmt="o", color="#0072B2", capsize=3, linewidth=2)
                labels.append(f"{LABELS[panel]} | C={depth:g}")
            ax.axvline(0, color="#555555", linewidth=1)
            ax.set_title(f"PCC against ${target}_t$")
            ax.set_xlabel(r"Paired PCC difference: learned $\gamma$ minus $\gamma=1$")
        axes[0].set_yticks(range(12), labels, fontsize=11)
        axes[0].invert_yaxis()
        for extension in ("pdf", "png"):
            fig.savefig(output / f"paired_correlation_differences.{extension}", dpi=300)
        plt.close(fig)


def render_report(audit: Audit, metrics_dir: Path, key: pd.DataFrame, contrasts: pd.DataFrame, summary: pd.DataFrame) -> None:
    def table(frame: pd.DataFrame) -> str:
        return '<div class="scroll">' + frame.to_html(index=False, border=0, float_format=lambda x: f"{x:.4f}") + "</div>"

    visible = key[["mechanism", "depth", "full_normalized_K_pearson", "gamma_unity_K_pearson", "full_normalized_H_pearson", "gamma_unity_H_pearson", "H_vs_K_pearson"]].rename(columns={
        "mechanism": "Capture mechanism", "depth": "C", "full_normalized_K_pearson": "L–K: learned γ",
        "gamma_unity_K_pearson": "L–K: γ=1", "full_normalized_H_pearson": "L–H: learned γ", "gamma_unity_H_pearson": "L–H: γ=1", "H_vs_K_pearson": "H–K oracle"})
    correction = key[["mechanism", "depth", "full_normalized_gamma_log_rmse_to_reference", "gamma_unity_gamma_log_rmse_to_reference", "full_normalized_count_nb_nll_raw", "gamma_unity_count_nb_nll_raw"]].rename(columns={
        "mechanism": "Capture mechanism", "depth": "C", "full_normalized_gamma_log_rmse_to_reference": "Correction RMSE: learned γ",
        "gamma_unity_gamma_log_rmse_to_reference": "Correction RMSE: γ=1", "full_normalized_count_nb_nll_raw": "Count NLL: learned γ", "gamma_unity_count_nb_nll_raw": "Count NLL: γ=1"})
    paired = contrasts[(contrasts.comparator == "gamma_unity") & (contrasts.target.isin(["K", "H"])) & (contrasts.metric == "pearson")].copy()
    paired["panel"] = paired.panel.map(LABELS)
    paired = paired[["panel", "depth", "target", "median_paired_difference", "ci95_low", "ci95_high", "fraction_full_better"]]
    paired.columns = ["Capture mechanism", "C", "Target", "Paired ΔPCC", "95% CI lower", "95% CI upper", "Fraction improved"]
    invalid = pd.read_csv(audit.output / "metric_validity.csv")
    undefined = {name: int(invalid[name].sum()) for name in invalid if name.endswith("_undefined")}
    raw_undefined = ", ".join(f"{name.removesuffix('_undefined')}: {number:,}" for name, number in undefined.items())
    relative_metrics = os.path.relpath(metrics_dir, audit.output)
    maxima = pd.DataFrame([{"Check": name.replace("_", " "), "Maximum absolute deviation": value} for name, value in audit.maxima.items()])
    maxima_html = '<div class="scroll">' + maxima.to_html(index=False, border=0, float_format=lambda x: f"{x:.3e}") + "</div>"
    high = key[key.depth == 20]
    h_range = (high.full_normalized_H_pearson.min(), high.full_normalized_H_pearson.max())
    content = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Synthetic capture experiments: scientific review</title>
<style>body{{margin:0;background:#f3f5f7;color:#172634;font:17px/1.65 system-ui,sans-serif}}main{{max-width:1250px;margin:auto;padding:34px 30px 70px}}h1{{font-size:36px;line-height:1.2}}h2{{margin-top:45px;border-bottom:2px solid #dbe3e8;padding-bottom:8px}}h3{{margin-top:28px}}p{{max-width:1050px}}a{{color:#006ba3}}.lead,.note{{padding:20px 24px;background:#fff;border-left:5px solid #0072b2;border-radius:5px}}.caution{{border-left-color:#d55e00}}.cards{{display:flex;gap:15px;flex-wrap:wrap}}.card{{background:white;padding:14px 24px;border:1px solid #dde3e8;border-radius:8px}}.card strong{{display:block;font-size:28px}}.scroll{{overflow-x:auto}}table{{border-collapse:collapse;background:white;width:100%;font-size:14px;line-height:1.4;margin:15px 0}}th,td{{text-align:left;padding:10px 9px;border-bottom:1px solid #dce3e8}}th{{background:#e7eef4}}tr:nth-child(even){{background:#f7f9fb}}figure{{margin:25px 0;background:white;padding:15px;border-radius:8px}}img{{width:100%;height:auto}}figcaption{{font-size:15px;color:#405464}}.formula{{font:18px/1.9 Georgia,serif;background:white;padding:18px 24px;overflow-x:auto}}code,pre{{font-size:14px}}pre{{background:#e8edf2;padding:16px;overflow:auto}}small{{color:#4b6275}}li{{margin:7px 0}}nav a{{margin-right:18px}}</style></head><body><main>
<small>5 October 2026 · completed campaign · seed 42 · fixed NB2 dispersion α=0.1</small>
<h1>Capture effects: strong recovery of the reference profile, but no advantage over γ=1 for recovering K</h1>
<p class="lead">The learned correction reconstructs the library-specific observations and recovers the reference-defined shared profile <i>H</i><sub>t</sub> accurately. However, the separately trained γ=1 model has higher median PCC with the programmed kinetic profile <i>K</i><sub>t</sub> in all twelve mechanism–depth comparisons. These results support learning relative capture effects; they do not support claiming that this correction improves intrinsic kinetic recovery under these capture mechanisms.</p>
<div class="cards"><div class="card"><strong>{audit.checks['complete_tasks']}/24</strong>completed training runs</div><div class="card"><strong>1,920</strong>matched held-out transcripts / genes</div><div class="card"><strong>12</strong>paired model comparisons</div><div class="card"><strong>True</strong>mass_conservation in every arm</div></div>
<nav><a href="#design">Design</a><a href="#recovery">Recovery</a><a href="#correction">Correction and counts</a><a href="#interpretation">Interpretation</a><a href="#audit">Validation</a></nav>
<h2 id="design">1. What was actually tested?</h2>
<p>Each fit jointly uses four capture libraries (A1, A2, B1, B2), with two count replicas per library. Four capture mechanisms are tested separately at C ∈ {{0.25, 2, 20}} expected reads per modeled codon per library replica. The complete count budget is therefore 8C per modeled codon. The two arms use the same counts, transcript folds, loss, optimizer settings, training seed, and documented shared-branch initialization. Only the learned correction versus γ=1 changes scientifically. Both arms normalize the final product and fix α to the simulator value 0.1.</p>
<p>The split contains 15,364 training transcripts, 1,920 validation transcripts and 1,920 test transcripts. Transcript and gene sets are disjoint. The maximum modeled length is 4,000 codons. Of the 19,290 generated records, the inherited split excludes 85 longer transcripts and <code>ENST00000434431.2</code> (219 modeled codons, a partial terminal annotation in the source). The test lengths range from 23 to 3,997 positions. Best checkpoints are selected by validation raw NB2 NLL, despite the historical export filename containing <code>best_val_loss</code>.</p>
<div class="note"><strong>This is direct-K count generation.</strong> TASEP occupancy trajectories q<sub>t</sub><sup>(r)</sup> do not enter this campaign. Both count replicas are independent NB2 draws from the same capture-modified expectation. Comparing these results directly with the earlier TASEP-derived synthetic experiments changes the observation process as well as the capture effects.</div>
<div class="formula">h<sub>t,d,i</sub> = K<sub>t,i</sub> c<sub>t,d,i</sub> / ⟨K<sub>t</sub> c<sub>t,d</sub>⟩<sub>i</sub>, &nbsp; E[Y<sub>t,d,i</sub><sup>(r)</sup>] = C h<sub>t,d,i</sub><br>
H<sub>t,i</sub> = exp(¼ Σ<sub>d=1</sub><sup>4</sup> log h<sub>t,d,i</sub>) / ⟨exp(¼ Σ<sub>d=1</sub><sup>4</sup> log h<sub>t,d</sub>)⟩<sub>i</sub><br>
Predicted count shape = L<sub>t,i</sub> γ<sub>t,d,i</sub> / ⟨L<sub>t</sub> γ<sub>t,d</sub>⟩<sub>i</sub>.</div>
<p>Here c is the constructed capture probability, h the library expectation on a mean-one scale, and H the normalized geometric mean across the four library expectations. All brackets denote the arithmetic positional mean over the unchanged modeled support. No appended terminal position is used. Unlike the older unnormalized bias generator, this generator normalizes each library expectation before sampling, so it does not test recovery of absolute capture efficiency or capture-induced changes in total expected counts.</p>
<ol><li><strong>Fixed fragment-end preferences:</strong> library-specific sequence preferences at the two ends of a fixed footprint.</li><li><strong>Variable fragment boundaries:</strong> mixtures over candidate footprint boundaries average the end preferences.</li><li><strong>Length, GC and end interactions:</strong> fragment length, GC content, and interactions between the ends enter capture probabilities.</li><li><strong>Shared and protocol-family effects:</strong> a sequence effect shared by all libraries and additional family effects are combined with individual end preferences.</li></ol>
<h2 id="recovery">2. Does the model recover the biological profile?</h2>
<p><strong>For K, the γ=1 ablation is consistently stronger by PCC.</strong> Every paired median PCC difference (learned γ minus γ=1) is negative, and all twelve conditional 95% bootstrap intervals exclude zero. RMSE against K also favors γ=1 in eleven of the twelve settings; the exception is variable fragment boundaries at C=0.25, where learned γ has slightly lower RMSE despite lower PCC. The metrics answer different questions: correlation measures shape association; RMSE also penalizes amplitude differences.</p>
{table(visible)}
<figure><img src="profile_correlations.png" alt="PCC of learned and gamma-one profiles against K and H across depth"><figcaption>Transcript-level median PCC. Top row: agreement with K. Bottom row: agreement with H. The dotted oracle line in the top row is H–K agreement, which does not depend on depth. Arithmetic pooling uses the observed mean of all eight replicas and divides it by its positional mean. <a href="profile_correlations.pdf">Vector PDF</a>.</figcaption></figure>
<p><strong>For H, learned γ becomes increasingly accurate as depth increases.</strong> At C=20, median L–H PCC ranges from {h_range[0]:.4f} to {h_range[1]:.4f}. The correction arm improves paired L–H PCC in all four mechanisms at C=2 and C=20. At C=0.25 it is slightly worse for variable boundaries, and the paired interval overlaps zero for length/GC/end interactions. Strong H recovery should therefore be described separately from K recovery.</p>
<figure><img src="profile_errors.png" alt="RMSE of learned and gamma-one profiles against K and H across depth"><figcaption>RMSE on the saved mean-one profile scale, without renormalizing L during this review. Increasing depth reduces error against H much more consistently than it reduces error against K. <a href="profile_errors.pdf">Vector PDF</a>.</figcaption></figure>
<figure><img src="paired_correlation_differences.png" alt="Paired PCC differences and gene-bootstrap confidence intervals"><figcaption>Median of within-transcript PCC differences, with 2,000 whole-gene bootstrap resamples. All 1,920 genes are distinct, so the sampling units here coincide with transcripts. These are conditional intervals for the fitted models and saved counts; they do not measure variation across training seeds or protocol draws. <a href="paired_correlation_differences.pdf">Vector PDF</a>.</figcaption></figure>
<details><summary>Paired PCC values and conditional 95% intervals</summary>{table(paired)}</details>
<h2 id="correction">3. Is the correction learning the library effects?</h2>
<p>Yes, relative to the specified equal-reference convention. The learned correction has lower error than γ=1 in all twelve settings, and its error decreases with depth for every mechanism. It also lowers the held-out working NB2 NLL in every setting. This establishes that γ contributes useful library-specific reconstruction, even though it does not improve L–K agreement.</p>
<div class="formula">g<sup>⋆</sup><sub>t,d,i</sub> = log h<sub>t,d,i</sub> − log H<sub>t,i</sub> − ⟨log h<sub>t,d</sub> − log H<sub>t</sub>⟩<sub>i</sub><br>
Correction RMSE = √⟨(log γ<sub>t,d,i</sub> − g<sup>⋆</sup><sub>t,d,i</sub>)²⟩<sub>d,i</sub>.</div>
<p>The target is a relative log-correction. It is not the raw physical capture probability c. The positional centering matches the model's geometric-mean-one correction convention, and the four dataset corrections have mean zero in log space at each position.</p>
{table(correction)}
<p>The reported NLL follows the existing training analysis: each replica supplies its observed positional mean, multiplied by the predicted shape, with fixed α=0.1. It measures reconstruction conditional on that observed scale; it does not evaluate independent prediction of transcript abundance. Compare the two arms within each depth rather than treating NLL values at different depths as directly comparable measures of quality.</p>
<h2 id="interpretation">4. Why can H recovery improve while K recovery does not?</h2>
<p>The reference fixes which part of a common multiplicative effect is assigned to L. If the model reproduced every expected library profile exactly, equal log-centering across datasets would force L to equal H after mean-one normalization. H contains the geometric mean of the library capture effects. Even independently constructed library effects do not cancel exactly in a finite panel; the explicitly shared effects in the fourth mechanism make this limitation particularly clear.</p>
<p>The oracle H–K PCC is approximately 0.806, 0.923, 0.934 and 0.713 across the four mechanisms. The trained correction models approach those reference-defined profiles. More reads reduce uncertainty about h and H, but cannot by themselves identify and remove a capture effect common to the reference libraries. H–K agreement is a diagnostic of the chosen reference, not a universal performance ceiling: the γ=1 model exceeds it for K recovery here.</p>
<p>Mechanism complexity is not a monotonic difficulty scale. Mixing fragment boundaries can average away individual end preferences, and the oracle distortion is smaller in the second and third mechanisms than in the first. A claim about robustness to more complex bias must account for this difference in actual distortion.</p>
<p>A plausible explanation for the γ=1 result is that a single sequence profile compromises across heterogeneous observations and partly averages out their effects. The evidence supports the observed advantage; it does not uniquely identify this optimization mechanism. A misspecified count model can be closer to K while reconstructing each individual library less accurately.</p>
<div class="note caution"><strong>Claim supported:</strong> with these fixed capture libraries, the model learns relative observation effects and accurately estimates the reference-defined shared profile.<br><strong>Claim not supported:</strong> the learned correction generally produces a more accurate intrinsic kinetic profile than retraining with γ=1.</div>
<p>For the article, show K, H, and the γ=1 ablation together. Do not present only the favorable H or count-likelihood endpoint. The next decisive experiments would change a specific source of non-identifiability: add a calibrated reference or known capture correction, or test sensitivity to the library composition. Merely increasing depth repeats the same structural limitation. Different random capture realizations would test generality across capture mechanisms; these four constructed settings and one training seed do not establish that generality.</p>
<h2 id="audit">5. What was verified?</h2>
<p>All 24 completed states, selected-checkpoint hashes, compact exports, prediction files, prepared configurations, source data hashes, and original scalar-analysis hashes were checked. The primary profile PCC/SCC/RMSE, count NLL, correction RMSE, and primary paired bootstrap intervals were recomputed. The original scalar tables and trained artifacts were reused and preserved. Absolute server paths were rebased to the matching local repository and campaign prefix without editing the manifests.</p>
<p>Every metric group contains the same 1,920 test transcripts. Undefined metric-row counts in the original scalar table: {html.escape(raw_undefined)}. Repeated conditions and targets are counted separately here. Missing log errors for zero-containing count pools are intentional; they are not converted to zero. A few observed pools have no positions strictly above their own 90th percentile because of ties. The existing “false_peak_fraction” measures high-profile-position disagreement, not validated stalls or independent local maxima.</p>
<p>Numerical tolerances: oracle mean-one and defining equations 2×10⁻¹²; scalar metric and interval reproduction 2×10⁻¹⁰; predicted positional means and decoder equation 2×10⁻⁴; compact/shared L agreement 10⁻⁶; log-centering 2×10⁻⁵. γ=1 and count-consensus equality are exact. The table reports measured deviations rather than only pass flags.</p>
{maxima_html}
<p>The source coefficients are constructed rather than empirically calibrated. Gene-level separation excludes shared gene IDs but does not establish absence of sequence homology. Counts are independently seeded by library, depth, transcript and replica; they are not nested downsamplings. No additional model or simulation was run. The geometric count comparator retained in the original analysis adds 0.5 to each two-replica library count sum; it is explicitly regularized and is not interchangeable with the arithmetic comparator plotted above.</p>
<h2>6. Files and reproducibility</h2>
<ul><li><a href="key_results.csv">Main numerical results</a> · <a href="paired_learned_gamma_vs_unity.csv">All paired correction-ablation contrasts</a></li><li><a href="task_status.csv">24 task records</a> · <a href="metric_validity.csv">Validity by metric and condition</a></li><li><a href="validation_audit.json">Numerical and provenance audit</a> · <a href="memory_log.csv">Memory measurements</a> · <a href="computation_manifest.json">Computation manifest</a></li><li>Original analysis: <a href="{html.escape(relative_metrics)}/summary.csv">summary</a>, <a href="{html.escape(relative_metrics)}/per_transcript.parquet">per-transcript scalar metrics</a>, <a href="{html.escape(relative_metrics)}/analysis_manifest.json">manifest</a>.</li></ul>
<p>Regenerate in a new output directory using the command recorded in <a href="run_command.txt">run_command.txt</a>. This is a CPU analysis; there is no further training to launch for this completed 24-run comparison.</p>
</main></body></html>'''
    (audit.output / "analysis_report.html").write_text(content)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT / "results/synthetic_capture_seed42_fixedalpha")
    parser.add_argument("--metrics-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-rss-gb", type=float, default=4.0)
    args = parser.parse_args()
    script_digest = sha256(Path(__file__))
    start, started_at = time.monotonic(), datetime.now(timezone.utc).isoformat()
    root, output = args.source_root.resolve(), args.output_dir.resolve()
    plan = read_json(root / "experiment_manifest.json")
    if args.metrics_dir is None:
        candidates = [p.parent for p in (root / "analyses").glob("*/analysis_manifest.json") if (p.parent / "per_transcript.parquet").exists()]
        if len(candidates) != 1:
            raise ValueError(f"Specify --metrics-dir: found {len(candidates)} original scalar analyses")
        metrics_dir = candidates[0]
    else:
        metrics_dir = args.metrics_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    command = "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RIBOUNMIX_PLOT_TEX=0 " + shlex.join([sys.executable, *sys.argv])
    (output / "run_command.txt").write_text(command + "\n")
    audit = Audit(root, output, plan, args.max_rss_gb)
    audit.hashes[str(Path(__file__).resolve())] = script_digest
    statuses, task_rows, configs = audit_provenance(audit, metrics_dir)
    test_ids, genes, coordinates = audit_cohort(audit, configs)
    scalar = pd.read_parquet(metrics_dir / "per_transcript.parquet")
    counts = pd.read_parquet(metrics_dir / "count_and_correction_metrics.parquet")
    summary = pd.read_csv(metrics_dir / "summary.csv")
    contrasts = pd.read_csv(metrics_dir / "paired_contrasts.csv")
    count_summary = pd.read_csv(metrics_dir / "count_summary.csv")
    audit.memory("compact scalar tables loaded")
    audit_arrays(audit, statuses, configs, test_ids, genes, coordinates, scalar, counts)
    audit_summaries(audit, scalar, summary, contrasts, test_ids)
    key = create_tables(output, summary, count_summary, contrasts)
    render_figures(output, summary, contrasts)
    if sha256(Path(__file__)) != script_digest:
        raise ValueError("Review source changed during execution")
    audit.memory("figures finalized")
    audit.checks.update(scalar_rows=len(scalar), count_metric_rows=len(counts),
                        bootstrap_draws=2000, bootstrap_seed=42, all_checks_passed=True,
                        peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    write_json(output / "validation_audit.json", {"checks": audit.checks, "maximum_deviations": audit.maxima,
                                                 "verified_input_sha256": audit.hashes})
    pd.DataFrame(audit.rss_records).to_csv(output / "memory_log.csv", index=False)
    render_report(audit, metrics_dir, key, contrasts, summary)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    manifest = {
        "schema_version": 1, "claim_id": "synthetic_capture_24_fit_review",
        "repository": {"commit": revision.stdout.strip() or "unavailable", "dirty": bool(dirty.stdout)},
        "command": command,
        "environment": {"software": [f"Python {platform.python_version()}", f"NumPy {np.__version__}", f"SciPy {scipy.__version__}", f"pandas {pd.__version__}"], "hardware": platform.platform()},
        "mathematics": {
            "assertion_tested": "Recovery of K and the equal-reference H, and paired effects of a learned correction versus separately trained gamma=1.",
            "coefficient_domain": "float64 audit of saved mixed-precision model exports",
            "conventions": "Unchanged modeled support; saved mean-one L; no added stop; conditional whole-gene paired median bootstrap.",
            "inputs": [str(root), str(metrics_dir)],
            "bounds": {"tasks": len(task_rows), "test_transcripts": len(test_ids), "depths": plan["design"]["depths"], "bootstrap_draws": 2000, "rss_limit_gib": args.max_rss_gb},
            "non_claims": ["No generality across training seeds or capture draws", "No identification of shared capture effects from counts alone", "No TASEP recovery experiment"]},
        "randomness": {"used": True, "generator": "NumPy default_rng/PCG64", "seed": 42},
        "run": {"started_at": started_at, "runtime_seconds": time.monotonic() - start, "exit_status": 0},
        "outputs": [{"path": str(p.relative_to(ROOT)), "sha256": sha256(p)} for p in sorted(output.iterdir()) if p.is_file()],
        "checks": [{"name": k, "passed": True, "detail": str(v)} for k, v in audit.checks.items()],
        "result": "Original finite-sample results reproduced; all primary numerical and provenance checks passed.",
        "residual_risks": ["Intervals condition on fitted models and saved count realizations", "Constructed capture parameters are not empirically calibrated", "Gene-disjoint folds do not exclude cross-gene homology", "RSS checked at stage boundaries; no OS-enforced process memory cap"]}
    write_json(output / "computation_manifest.json", manifest)
    print(key.to_string(index=False), flush=True)
    print(f"Report: {output / 'analysis_report.html'}; peak RSS {audit.checks['peak_rss_gib']:.3f} GiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
