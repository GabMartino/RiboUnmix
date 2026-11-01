#!/usr/bin/env python3
"""Compare arithmetic/geometric pooling against the saved kinetic target K.

Run from the repository root with .venv/bin/python. Streams all saved count
tables; bounded process batches evaluate transcripts independently. Neither K
nor capture truth enters an observed-data estimator. Capture truth is used
only to reconstruct a separate conditional-mean diagnostic.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any, Iterator

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
from scipy.stats import rankdata
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analyses.analyze_synthetic_tasep_capture_pooling import (
    DEFAULT_SPLIT, file_hash, load_sequences, make_pools,
)
from Utils.synthetic_capture_features import capture_effects, fragment_features

DATA = ROOT / "Datasets/Synthetic_tasep_capture_data"
PSEUDOCOUNTS = (0.1, 0.5, 1.0)
METRICS = ("k_rmse", "k_pcc", "k_spearman", "k_log_rmse",
           "q_rmse", "q_pcc", "q_spearman", "q_log_rmse")
DIAGNOSTICS = ("shape_defined", "prediction_zero_fraction", "input_zero_fraction",
               "pooled_mean_count", "empty_input_libraries")
KEYS = ["layer", "exposure", "domain", "pool", "method"]
CONTEXT: dict[str, Any] = {}


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def geometric_mean(values: np.ndarray, pseudocount: float = 0.0) -> np.ndarray:
    """Pool [views, positions] in count units; retain an added pseudocount.

    A zero in any view produces exactly zero for the strict mean. Log-space
    computation avoids overflowing a product and never drops zero observations.
    """
    values = np.asarray(values, dtype=np.float64)
    if (values.ndim != 2 or not values.shape[0] or not values.shape[1]
            or not np.isfinite(values).all() or np.any(values < 0)
            or not np.isfinite(pseudocount) or pseudocount < 0):
        raise ValueError("Expected finite nonnegative [views, positions] and offset")
    shifted = values + pseudocount
    positive = (shifted > 0).all(axis=0)
    result = np.zeros(values.shape[1], dtype=np.float64)
    result[positive] = np.exp(np.log(shifted[:, positive]).mean(axis=0))
    return result


def estimators(counts: np.ndarray, *, observed: bool) -> tuple[list[str], np.ndarray]:
    """Pool [libraries, 2 replicas, positions]; return [methods, positions].

    Primary geometry pools the two-replica library arithmetic means. Direct
    geometry across all original replicas is an explicitly named sensitivity.
    Offsets are counts per replica (0.5 here equals one read in a replica sum).
    Per-library normalization, if used, is on the full CDS, before evaluation.
    """
    if counts.ndim != 3 or counts.shape[1] != 2:
        raise ValueError("Expected [libraries, two replicas, positions]")
    if not np.isfinite(counts).all() or np.any(counts < 0):
        raise ValueError("Invalid measurements")
    library_means = counts.mean(axis=1)
    arithmetic = library_means.mean(axis=0)
    means = library_means.mean(axis=1)
    balanced = ((library_means / means[:, None]).mean(axis=0)
                if np.all(means > 0) else np.full_like(arithmetic, np.nan))
    flat = counts.reshape(-1, counts.shape[-1])
    names = ["arithmetic", "arithmetic_equal_shape", "geometric_strict",
             "geometric_replicas_strict", "uniform"]
    values = [arithmetic, balanced, geometric_mean(library_means),
              geometric_mean(flat), np.ones_like(arithmetic)]
    if observed:
        for offset in PSEUDOCOUNTS:
            names.extend([f"arithmetic_pc{offset:g}", f"geometric_pc{offset:g}"])
            values.extend([arithmetic + offset, geometric_mean(library_means, offset)])
        names.extend(["geometric_subtract_pc0.5", "geometric_replicas_pc0.5"])
        values.extend([np.maximum(geometric_mean(library_means, 0.5) - 0.5, 0.0),
                       geometric_mean(flat, 0.5)])
    return names, np.stack(values)


def correlations(rows: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Pearson per row; truly constant profiles have undefined correlation."""
    centered = rows - rows.mean(axis=1, keepdims=True)
    target = truth - truth.mean()
    denominator = np.linalg.norm(centered, axis=1) * np.linalg.norm(target)
    result = np.full(len(rows), np.nan)
    # Centering a non-binary constant such as 4.1 can leave a common rounding
    # residual. Check variation directly, so it cannot produce a false PCC.
    varying = (np.ptp(rows, axis=1) > 0) & (np.ptp(truth) > 0)
    np.divide(centered @ target, denominator, out=result, where=(denominator > 0) & varying)
    return np.clip(result, -1.0, 1.0)


def tolerant_ranks(rows: np.ndarray, tolerance: float = 1e-12) -> np.ndarray:
    """Average ranks, merging adjacent values within absolute unit-mean tolerance.

    Algebraically equal geometric products can differ by a few floating-point
    ulps depending on summation order. They must not acquire spurious ranks.
    Transitive adjacent ties are intentional and documented. Values supplied
    here have already been normalized to unit arithmetic mean.
    """
    order = np.argsort(rows, axis=1, kind="stable")
    sorted_rows = np.take_along_axis(rows, order, axis=1)
    starts = np.ones(rows.shape, dtype=bool)
    starts[:, 1:] = np.diff(sorted_rows, axis=1) > tolerance
    ends = np.ones(rows.shape, dtype=bool)
    ends[:, :-1] = starts[:, 1:]
    positions = np.broadcast_to(np.arange(rows.shape[1]), rows.shape)
    first = np.maximum.accumulate(np.where(starts, positions, 0), axis=1)
    last = np.minimum.accumulate(np.where(ends, positions, rows.shape[1])[:, ::-1], axis=1)[:, ::-1]
    ranks = np.empty(rows.shape, dtype=np.float64)
    np.put_along_axis(ranks, order, (first+last)/2+1, axis=1)
    return ranks


def scores(predictions: np.ndarray, targets: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Score same-coordinate shapes, with equal positional weight per transcript.

    Final shapes have unit arithmetic mean on the evaluation domain. Failed
    shapes (all-zero or unavailable balancing) explicitly fall back to uniform
    for RMSE, and remain undefined for PCC/rank/log error. This prevents a
    failed geometric mean from benefiting from deletion of difficult cases.
    Uniform is also reported separately as the no-information baseline.
    """
    n_rows, n_positions = predictions.shape
    result = {key: np.full(n_rows, np.nan) for key in METRICS}
    finite = np.isfinite(predictions).all(axis=1)
    means = predictions.mean(axis=1)
    valid = finite & (means > 0)
    result["shape_defined"] = valid.astype(float)
    result["prediction_zero_fraction"] = np.where(
        finite, (predictions == 0).mean(axis=1), np.nan)
    normalized = np.ones_like(predictions)
    normalized[valid] = predictions[valid] / means[valid, None]
    # One interior position contains no positional variation; keep it in the
    # file and diagnostics, but do not let it trivially win any recovery metric.
    if n_positions < 2:
        return result
    ranks = tolerant_ranks(normalized)
    positive = valid & (normalized > 0).all(axis=1)
    log_predictions = np.log(normalized[positive])
    log_predictions -= log_predictions.mean(axis=1, keepdims=True)
    for prefix, truth in targets.items():
        if truth.shape != (n_positions,) or not np.isfinite(truth).all() or np.any(truth <= 0):
            raise ValueError("Misaligned or nonpositive target")
        truth = truth / truth.mean()
        result[prefix + "_rmse"] = np.sqrt(np.mean((normalized - truth) ** 2, axis=1))
        result[prefix + "_pcc"] = correlations(normalized, truth)
        result[prefix + "_spearman"] = correlations(ranks, tolerant_ranks(truth[None, :])[0])
        result[prefix + "_pcc"][~valid] = np.nan
        result[prefix + "_spearman"][~valid] = np.nan
        log_truth = np.log(truth)
        log_truth -= log_truth.mean()
        result[prefix + "_log_rmse"][positive] = np.sqrt(
            np.mean((log_predictions - log_truth) ** 2, axis=1))
    return result


def count_rows(path: Path) -> Iterator[tuple[str, np.ndarray]]:
    """Stream authenticated triplets, validating raw replicas and saved mean."""
    with pq.ParquetFile(path) as source:
        if source.metadata.num_rows % 3:
            raise ValueError(f"Incomplete count triplet: {path}")
        for batch in source.iter_batches(batch_size=192, use_threads=False):
            ids = batch.column("transcript_id").to_pylist()
            samples = batch.column("sample").to_pylist()
            if len(ids) % 3:
                raise ValueError(f"Split triplet: {path}")
            for i in range(0, len(ids), 3):
                if (len(set(ids[i:i+3])) != 1 or not samples[i].endswith("rep1")
                        or not samples[i+1].endswith("rep2") or not samples[i+2].endswith("mean")):
                    raise ValueError(f"Invalid triplet annotation: {path}, {ids[i]}")
                a, b, mean = [batch.column("rib_profile")[j].values.to_numpy(
                    zero_copy_only=False) for j in range(i, i+3)]
                values = np.stack([a, b])
                if (not np.isfinite(values).all() or np.any(values < 0)
                        or np.any(values != np.floor(values)) or not np.array_equal(values.mean(axis=0), mean)):
                    raise ValueError(f"Invalid count values or stored mean: {path}, {ids[i]}")
                yield ids[i], values


def initialize(context: dict[str, Any]) -> None:
    global CONTEXT
    CONTEXT = context


def evaluate_batch(batch: list[dict[str, Any]]) -> tuple[dict[str, list], dict | None]:
    """Worker: deterministic metrics; no RNG, filesystem writes or global fitting."""
    columns: dict[str, list] = {name: [] for name in CONTEXT["columns"]}
    example = None
    for item in batch:
        k, q, mask = item["k"], item["q"], item["mask"]
        qbar = q.mean(axis=0)
        dna = item["dna"]
        features = fragment_features([dna[i:i+3] for i in range(0, len(dna), 3)], CONTEXT["design"])
        if not np.array_equal(features["complete_fragment_mask"], mask):
            raise ValueError(f"Capture-mask mismatch: {item['tid']}")
        capture = np.concatenate([np.ones((1, len(k)))] + [capture_effects(
            features, mechanism, CONTEXT["design"], CONTEXT["coefficients"])[0]
            for mechanism in CONTEXT["design"]["mechanisms"]])
        expected = capture[:, None, :] * q[None, :, :]
        layers = [("expected", -1., expected)] + [
            ("counts", exposure, counts) for exposure, counts in zip(CONTEXT["exposures"], item["counts"])]
        domains = [("interior", mask)]
        if item["cohort"] == "test":
            domains.append(("full_cds", np.ones(len(k), dtype=bool)))
        is_example = item["tid"] == CONTEXT["example_id"]
        if is_example:
            example = {"transcript_id": item["tid"], "selection": "First test transcript with 300-700 codons, independent of performance",
                       "k": k.tolist(), "q_bar": qbar.tolist(), "mask": mask.tolist(), "profiles": {}}
        for layer, exposure, data in layers:
            for pool in CONTEXT["pools"]:
                selected = data[np.asarray(pool["indices"])]
                names, predicted = estimators(selected, observed=layer == "counts")
                for domain, selected_mask in domains:
                    metrics = scores(predicted[:, selected_mask], {"k": k[selected_mask], "q": qbar[selected_mask]})
                    metadata = {"transcript_id": item["tid"], "cohort": item["cohort"], "n_codons": len(k),
                                "n_positions": int(selected_mask.sum()), "layer": layer, "exposure": exposure,
                                "domain": domain, "pool": pool["key"], "n_libraries": len(pool["indices"]),
                                "input_zero_fraction": float((selected[:, :, selected_mask] == 0).mean()),
                                "pooled_mean_count": float(selected[:, :, selected_mask].mean()),
                                "empty_input_libraries": float(np.sum(selected.mean(axis=(1, 2)) == 0))}
                    for j, name in enumerate(names):
                        for column in columns:
                            columns[column].append(name if column == "method" else
                                metadata[column] if column in metadata else float(metrics[column][j]))
                if is_example and pool["key"] == "cross_bias/all16":
                    example["profiles"][f"{layer}_{exposure:g}"] = {
                        name: predicted[j].tolist() for j, name in enumerate(names)
                        if name in {"arithmetic", "geometric_strict", "geometric_pc0.5", "arithmetic_pc0.5"}}
    return columns, example


def schema() -> pa.Schema:
    categorical = lambda: pa.dictionary(pa.int16(), pa.string())
    fields = [("transcript_id", pa.string()), ("cohort", categorical()),
              ("n_codons", pa.int32()), ("n_positions", pa.int32()),
              ("layer", categorical()), ("exposure", pa.float64()),
              ("domain", categorical()), ("pool", categorical()), ("n_libraries", pa.int8()),
              ("method", categorical())]
    return pa.schema(fields + [(key, pa.float64()) for key in METRICS + DIAGNOSTICS])


def bootstrap_difference(a: np.ndarray, b: np.ndarray, *, seed: int, draws: int) -> dict[str, Any]:
    """Paired percentile bootstrap of mean(a-b), resampling whole transcripts."""
    finite = np.isfinite(a) & np.isfinite(b)
    differences = a[finite] - b[finite]
    differences[np.abs(differences) <= 1e-12] = 0.0
    if not len(differences):
        return {"n_pairs": 0, "mean_difference": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                "fraction_positive": np.nan, "fraction_negative": np.nan, "fraction_tied": np.nan}
    rng = np.random.default_rng(seed)
    means = np.empty(draws)
    for start in range(0, draws, 64):
        size = min(64, draws - start)
        indices = rng.integers(0, len(differences), size=(size, len(differences)))
        means[start:start+size] = differences[indices].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"n_pairs": len(differences), "mean_difference": float(differences.mean()),
            "ci_low": float(lo), "ci_high": float(hi),
            "fraction_positive": float(np.mean(differences > 1e-12)),
            "fraction_negative": float(np.mean(differences < -1e-12)),
            "fraction_tied": float(np.mean(np.abs(differences) <= 1e-12))}


def summaries(output: Path, bootstrap_draws: int, seed: int) -> dict[str, Any]:
    """Summarize one layer at a time and tune offsets only on validation IDs."""
    summary_rows, pair_rows, selection_rows = [], [], []
    for layer, exposure in [("expected", -1.)] + [("counts", value) for value in (0.25, 2., 20.)]:
        frame = pd.read_parquet(output / "per_transcript.parquet", filters=[("layer", "==", layer), ("exposure", "==", exposure)])
        for cohort, subset in [("all", frame[frame.domain == "interior"]),
                               ("validation", frame[frame.cohort == "validation"]),
                               ("test", frame[frame.cohort == "test"])]:
            for key, group in subset.groupby(KEYS, observed=True, sort=True):
                base = {**dict(zip(KEYS, key)), "cohort": cohort}
                for metric in METRICS + DIAGNOSTICS:
                    values = group[metric].to_numpy()
                    values = values[np.isfinite(values)]
                    q25, median, q75 = np.quantile(values, [.25, .5, .75]) if len(values) else [np.nan] * 3
                    summary_rows.append({**base, "metric": metric, "n_total": len(group), "n_defined": len(values),
                                         "mean": values.mean() if len(values) else np.nan,
                                         "median": median, "q25": q25, "q75": q75})
        for (pool, domain), group in frame[frame.cohort == "test"].groupby(["pool", "domain"], observed=True):
            available = set(group.method.astype(str))
            pairs = [("arithmetic", name, "fixed") for name in ["arithmetic_equal_shape", "geometric_strict",
                "geometric_replicas_strict", "uniform", "geometric_pc0.1", "geometric_pc0.5", "geometric_pc1",
                "geometric_subtract_pc0.5", "geometric_replicas_pc0.5"] if name in available]
            if layer == "counts":
                pairs.append(("arithmetic_pc0.5", "geometric_pc0.5", "matched_offset"))
                validation = frame[(frame.cohort == "validation") & (frame.pool == pool) & (frame.domain == "interior")]
                chosen = {}
                for family, candidates in [
                    ("arithmetic", ["arithmetic"] + [f"arithmetic_pc{x:g}" for x in PSEUDOCOUNTS]),
                    ("geometric", [f"geometric_pc{x:g}" for x in PSEUDOCOUNTS])]:
                    errors = validation[validation.method.isin(candidates)].groupby("method", observed=True).k_rmse.mean()
                    errors = errors[np.isfinite(errors)]
                    if len(errors):
                        chosen[family] = str(errors.idxmin())
                        if domain == "interior":
                            selection_rows.append({"pool": pool, "exposure": exposure, "family": family,
                                "selected_method": chosen[family], "validation_mean_k_rmse": float(errors.min()),
                                "candidates": ",".join(candidates), "n_validation": validation.transcript_id.nunique()})
                if len(chosen) == 2:
                    pairs.append((chosen["arithmetic"], chosen["geometric"], "validation_selected"))
            for baseline, candidate, comparison in pairs:
                a = group[group.method == baseline].set_index("transcript_id").sort_index()
                b = group[group.method == candidate].set_index("transcript_id").sort_index()
                if not a.index.equals(b.index):
                    raise ValueError("Unpaired comparison")
                for metric in ("k_rmse", "k_pcc", "k_spearman", "q_rmse"):
                    address = f"{seed}/{layer}/{exposure}/{domain}/{pool}/{baseline}/{candidate}/{metric}"
                    local_seed = int.from_bytes(hashlib.sha256(address.encode()).digest()[:8], "little")
                    result = bootstrap_difference(a[metric].to_numpy(), b[metric].to_numpy(),
                                                  seed=local_seed, draws=bootstrap_draws)
                    pair_rows.append({"layer": layer, "exposure": exposure, "domain": domain, "pool": pool,
                                      "baseline": baseline, "candidate": candidate, "comparison": comparison,
                                      "metric": metric, "n_test": len(a), **result})
        print(f"Summarized {layer}, exposure {exposure:g}", flush=True)
    pd.DataFrame(summary_rows).to_csv(output / "summary.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(output / "paired_test.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(output / "validation_selection.csv", index=False)
    return {"summary_rows": len(summary_rows), "paired_test_rows": len(pair_rows),
            "offset_selections": len(selection_rows)}


def run(args: argparse.Namespace) -> None:
    start = time.monotonic()
    output, data = args.output_dir.resolve(), args.data_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("per_transcript.parquet", "manifest.json")):
        raise FileExistsError("Use a fresh output directory")
    manifest = json.loads((data / "manifest.json").read_text())
    design = yaml.safe_load((data / "capture_design.yaml").read_text())
    generation = yaml.safe_load((data / "design.yaml").read_text())
    if (not manifest["complete"] or manifest["smoke_only"] or manifest["post_capture_normalization"]
            or generation["occupancy_scale"] != "mean_one_before_capture"
            or generation["replica_exposures"] != [1., 1.]
            or generation["exposures"] != [0.25, 2., 20.]):
        raise ValueError("Unexpected data-generating contract")
    sequence_path = ROOT / design["inputs"]["sequences"]
    k_path = data / "artificial_ground_truth_kinetics_target_mean_one.parquet"
    authenticated = {data / name: digest for name, digest in manifest["output_sha256"].items()
                     if name.startswith("exposure_") or name in {"design.yaml", "capture_design.yaml",
                         "bias_profile/coefficients.json", "biological_references.parquet"}}
    authenticated.update({sequence_path: manifest["source_sha256"]["sequences"],
                          k_path: manifest["source_sha256"]["kinetics"],
                          ROOT / "Utils/synthetic_capture_features.py": manifest["source_sha256"]["capture_functions"]})
    for path, digest in authenticated.items():
        if file_hash(path) != digest:
            raise ValueError(f"Input authentication failed: {path}")
    split = json.loads(args.split.read_text())
    cohorts = {"test": set(split["common_test_ids"]), "validation": set(split["common_validation_ids"])}
    if cohorts["test"] & cohorts["validation"]:
        raise ValueError("Validation and test overlap")
    sequences = load_sequences(sequence_path)
    datasets, all_pools = make_pools(design)
    if datasets != manifest["datasets"]:
        raise ValueError("Dataset ordering mismatch")
    pools = [dict(key=p.key, label=p.label, indices=p.indices) for p in all_pools
             if p.level in {"control", "within_mechanism", "cross_mechanism"}]
    k_source = pq.ParquetFile(k_path)
    kinetics = {}
    for batch in k_source.iter_batches(batch_size=128, use_threads=False):
        for i, tid in enumerate(batch.column("transcript_id").to_pylist()):
            k = batch.column("rib_profile")[i].values.to_numpy(zero_copy_only=False)
            if (tid in kinetics or batch.column("sample")[i].as_py() != "kinetics_target"
                    or not np.isfinite(k).all() or np.any(k <= 0) or not np.isclose(k.mean(), 1, atol=2e-12, rtol=0)):
                raise ValueError(f"Invalid K: {tid}")
            kinetics[tid] = k
    k_source.close()
    readers = []
    for exposure in generation["exposures"]:
        label = "exposure_" + f"{exposure:g}".replace(".", "p")
        readers.append([iter(count_rows(data / label / f"{name}_psite_counts_{label}.parquet")) for name in datasets])
    example_id = next((tid for tid in sorted(cohorts["test"]) if tid in kinetics and 300 <= len(kinetics[tid]) <= 700), None)
    output_schema = schema()
    context = {"columns": output_schema.names, "design": design,
               "coefficients": json.loads((data / "bias_profile/coefficients.json").read_text()),
               "pools": pools, "exposures": generation["exposures"], "example_id": example_id}
    provenance = {"status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv, "data_root": str(data), "workers": args.workers, "smoke_only": args.limit is not None,
        "bootstrap_seed": args.seed, "bootstrap_draws": args.bootstrap_draws,
        "bootstrap_unit": "Paired transcript; pointwise percentile 95% intervals conditional on these fixed libraries and count seed",
        "numerical_tie_tolerance": 1e-12,
        "spearman_ties": "Average ranks; adjacent unit-mean values separated by <=1e-12 are tied transitively, preventing log/product roundoff from breaking exact ties",
        "primary_metric": "Mean per-transcript unit-mean RMSE versus K; uniform fallback for an undefined pooled shape",
        "secondary_metrics": list(METRICS), "pseudocounts_per_replica_count": list(PSEUDOCOUNTS),
        "target_k": "Programmed residence time / within-transcript arithmetic mean (dimensionless), not an elongation rate",
        "primary_geometry": "Arithmetic consensus of two replicas, then geometric mean across libraries",
        "geometry_sensitivity": "Geometric mean directly across all 2D original replica count vectors",
        "zero_policy": "Strict geometry retains zeros; no dropping positions. Failed shape uses explicit uniform RMSE fallback; PCC/Spearman/log error undefined.",
        "normalization": "Every estimate and target rescaled to unit arithmetic mean on the chosen evaluation domain; no truth-fitted scaling",
        "primary_domain": "Complete fragment interior; first five and last six codons excluded",
        "boundary_sensitivity": "Full CDS, all existing test transcripts",
        "offset_selection": "Smallest validation mean K RMSE separately per pool and exposure; never select on test",
        "source_sha256": {str(path): digest for path, digest in authenticated.items()},
        "split_sha256": file_hash(args.split), "code_sha256": file_hash(Path(__file__)),
        "helper_sha256": file_hash(ROOT / "analyses/analyze_synthetic_tasep_capture_pooling.py"),
        "data_manifest_sha256": file_hash(data / "manifest.json"),
        "software": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "pyarrow": pa.__version__, "scipy": scipy.__version__},
        "limitations": ["Shared two biological trajectories across all capture libraries; not independent biological replicates",
            "Single capture-coefficient realization and one count seed; transcript bootstrap does not measure variability across new library designs",
            "K differs from TASEP occupancy; simple pooling is not inversion of the traffic dynamics",
            "Equal input/read budget within each method comparison; larger pools are not matched-read-budget experiments",
            "Existing test split is reused descriptively, not a newly untouched external validation set",
            "Pseudocount grid is a limited regularization sensitivity, not a globally optimal estimator search",
            "No neural training, count resampling, learned correction, or likelihood fitting"]}
    write_json(output / "manifest.json", provenance)
    write_json(output / "pools.json", pools)
    seen: set[str] = set()
    cohort_counts: dict[str, int] = {}
    positions = 0

    def batches() -> Iterator[list[dict[str, Any]]]:
        nonlocal positions
        chunk = []
        with pq.ParquetFile(data / "biological_references.parquet") as reference:
            for batch in reference.iter_batches(batch_size=64, use_threads=False):
                for i, tid in enumerate(batch.column("transcript_id").to_pylist()):
                    if args.limit is not None and len(seen) >= args.limit:
                        if chunk:
                            yield chunk
                        return
                    if tid in seen or tid not in kinetics or tid not in sequences:
                        raise ValueError(f"Duplicate or missing reference: {tid}")
                    seen.add(tid)
                    q = np.stack([batch.column(name)[i].values.to_numpy(zero_copy_only=False)
                                  for name in ("q_rep1", "q_rep2")])
                    qbar = batch.column("q_bar")[i].values.to_numpy(zero_copy_only=False)
                    mask = batch.column("complete_fragment_mask")[i].values.to_numpy(zero_copy_only=False)
                    k = kinetics[tid]
                    if (q.shape != (2, len(k)) or mask.shape != k.shape or len(sequences[tid]) != 3 * len(k)
                            or not np.array_equal(q.mean(axis=0), qbar) or not np.isfinite(q).all()
                            or np.any(q <= 0) or not np.allclose(q.mean(axis=1), 1, atol=1e-12, rtol=0)
                            or not mask.any()):
                        raise ValueError(f"Invalid biological alignment/scale: {tid}")
                    counts = []
                    for sources in readers:
                        views = []
                        for source in sources:
                            observed_id, values = next(source)
                            if observed_id != tid or values.shape != q.shape:
                                raise ValueError(f"Count alignment failed: {tid}, {observed_id}")
                            views.append(values)
                        counts.append(np.stack(views))
                    cohort = "test" if tid in cohorts["test"] else "validation" if tid in cohorts["validation"] else "other"
                    cohort_counts[cohort] = cohort_counts.get(cohort, 0) + 1
                    positions += len(k)
                    chunk.append(dict(tid=tid, q=q, k=k, mask=mask, dna=sequences[tid], counts=counts, cohort=cohort))
                    if len(chunk) >= args.batch_size:
                        yield chunk
                        chunk = []
            if chunk:
                yield chunk

    completed = 0
    writer = pq.ParquetWriter(output / "per_transcript.parquet", output_schema, compression="zstd")
    def save(result: tuple[dict[str, list], dict | None]) -> None:
        nonlocal completed
        columns, example = result
        writer.write_table(pa.Table.from_pydict(columns, schema=output_schema))
        completed += len(set(columns["transcript_id"]))
        if example:
            write_json(output / "example.json", example)
        if completed % (args.batch_size * 16) == 0:
            print(f"{completed:,}/{args.limit or manifest['transcripts']:,} transcripts; {time.monotonic()-start:.1f}s", flush=True)
    print(f"Authenticated {len(authenticated)} scientific inputs; {len(pools)} pools; {args.workers} workers", flush=True)
    try:
        if args.workers == 1:
            initialize(context)
            for batch in batches():
                save(evaluate_batch(batch))
        else:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(context,)) as executor:
                pending = deque()
                for batch in batches():
                    pending.append(executor.submit(evaluate_batch, batch))
                    if len(pending) >= 2 * args.workers:
                        save(pending.popleft().result())
                while pending:
                    save(pending.popleft().result())
        if args.limit is None:
            if len(seen) != manifest["transcripts"] or seen != set(kinetics):
                raise ValueError("Incomplete transcript coverage")
            for sources in readers:
                for source in sources:
                    if next(source, None) is not None:
                        raise ValueError("Count data have unconsumed rows")
    finally:
        writer.close()
        for sources in readers:
            for source in sources:
                source.close()
    metric_seconds = time.monotonic() - start
    summary_info = summaries(output, args.bootstrap_draws, args.seed)
    for path, digest in authenticated.items():
        if file_hash(path) != digest:
            raise ValueError(f"Input changed during analysis: {path}")
    if (file_hash(args.split) != provenance["split_sha256"]
            or file_hash(Path(__file__)) != provenance["code_sha256"]):
        raise ValueError("Split or analysis code changed during execution")
    provenance.update(status="completed", completed_at=datetime.now(timezone.utc).isoformat(),
        transcripts=completed, codon_positions=positions, cohorts=cohort_counts,
        validated_count_triplets=len(seen) * 51, input_hashes_unchanged=True,
        metric_seconds=metric_seconds, runtime_seconds=time.monotonic()-start,
        metric_rows=pq.ParquetFile(output / "per_transcript.parquet").metadata.num_rows, **summary_info)
    write_json(output / "manifest.json", provenance)
    print(json.dumps({key: provenance[key] for key in ("status", "transcripts", "cohorts", "metric_rows", "runtime_seconds")}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261012)
    parser.add_argument("--limit", type=int, help="First N transcripts, smoke check only")
    args = parser.parse_args()
    if min(args.workers, args.batch_size, args.bootstrap_draws) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Counts must be positive")
    run(args)


if __name__ == "__main__":
    main()
