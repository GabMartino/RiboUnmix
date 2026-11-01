#!/usr/bin/env python3
"""Test arithmetic pooling against q_bar in the TASEP/capture collection.

No model training, count generation, smoothing, or input mutation. Streams the
51 saved count tables in biological-reference order. Noise-free results use the
authenticated sequence-dependent capture functions, not the historical direct-K
oracle. Shapes are normalized only for evaluation, never in the source data.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Iterator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.signal import find_peaks
from scipy.stats import rankdata
import yaml

from Utils.synthetic_capture_features import capture_effects, fragment_features

DEFAULT_DATA = ROOT / "Datasets/Synthetic_tasep_capture_data"
DEFAULT_SPLIT = ROOT / "results/synthetic_controlled_server_seed42_fixedalpha/controlled_bias/transcript_split_manifest.json"
METRICS = ("pcc", "spearman", "rmse", "top10_recall", "top10_precision",
           "top10_f1", "top10_jaccard", "top5_recall", "local_peak_recall",
           "local_peak_precision", "local_peak_f1", "n_true_top10",
           "n_predicted_top10", "n_true_local_peaks", "n_predicted_local_peaks")


def file_hash(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2 ** 20), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class Pool:
    """Equal-copy-weight pool of library consensuses; each has two replicas."""
    key: str
    label: str
    level: str
    indices: tuple[int, ...]


def make_pools(design: dict) -> tuple[list[str], list[Pool]]:
    libraries = design["libraries"]
    mechanisms = design["mechanisms"]
    datasets = ["artificial_tasep_ground_truth"] + [
        f"artificial_tasep_{m['name']}_{lib['name']}"
        for m in mechanisms for lib in libraries]
    pools = [Pool("unbiased", "Unbiased control (two replicas)", "control", (0,))]
    for m, mechanism in enumerate(mechanisms):
        name = mechanism["name"]
        base = 1 + m * len(libraries)
        for d, lib in enumerate(libraries):
            pools.append(Pool(f"{name}/{lib['name']}", f"{name}: {lib['name']}",
                              "one_library", (base + d,)))
        for family in sorted({lib["family"] for lib in libraries}):
            ids = tuple(base + d for d, lib in enumerate(libraries) if lib["family"] == family)
            pools.append(Pool(f"{name}/family_{family}", f"{name}: family {family}",
                              "within_family", ids))
        pools.append(Pool(f"{name}/all4", f"{name}: all four libraries", "within_mechanism",
                          tuple(range(base, base + len(libraries)))))
    for family in sorted({lib["family"] for lib in libraries}):
        ids = tuple(1 + m * len(libraries) + d for m in range(len(mechanisms))
                    for d, lib in enumerate(libraries) if lib["family"] == family)
        pools.append(Pool(f"cross_bias/family_{family}", f"All four mechanisms: family {family}",
                          "cross_mechanism_family", ids))
    pools.append(Pool("cross_bias/all16", "All sixteen biased libraries", "cross_mechanism",
                      tuple(range(1, len(datasets)))))
    return datasets, pools


def pooling_matrix(pools: list[Pool], n_libraries: int) -> np.ndarray:
    weights = np.zeros((len(pools), n_libraries), dtype=np.float64)
    for row, pool in enumerate(pools):
        weights[row, list(pool.indices)] = 1 / len(pool.indices)
    return weights


def pool_profiles(consensuses: np.ndarray, pools: list[Pool], weights: np.ndarray
                  ) -> tuple[np.ndarray, list[tuple[Pool, str]]]:
    """Return [predictions, codons]; no depth fitting or truth-informed weights.

    raw: arithmetic mean of library means (therefore also of all replicas).
    equal_shape: normalize EACH library on full CDS before equal-weight pooling.
    An all-zero constituent makes equal_shape undefined, rather than silently
    changing the libraries included. Evaluation then normalizes the final pool
    on the chosen metric domain for RMSE only; correlations are scale-invariant.
    """
    if consensuses.ndim != 2 or weights.shape[1] != consensuses.shape[0]:
        raise ValueError("Expected consensuses [libraries, codons] and matching pools")
    raw = weights @ consensuses
    predictions, labels = [row for row in raw], [(pool, "raw_arithmetic") for pool in pools]
    means = consensuses.mean(axis=1)
    for pool in pools:
        if len(pool.indices) == 1:
            continue  # After final shape normalization these methods coincide.
        selected = np.asarray(pool.indices)
        if np.any(means[selected] <= 0):
            result = np.full(consensuses.shape[1], np.nan)
        else:
            result = (consensuses[selected] / means[selected, None]).mean(axis=0)
        predictions.append(result)
        labels.append((pool, "equal_shape_arithmetic"))
    return np.asarray(predictions), labels


def row_correlation(rows: np.ndarray, truth: np.ndarray) -> np.ndarray:
    centered = rows - rows.mean(axis=1, keepdims=True)
    target = truth - truth.mean()
    numerator = centered @ target
    denominator = np.linalg.norm(centered, axis=1) * np.linalg.norm(target)
    result = np.full(len(rows), np.nan)
    np.divide(numerator, denominator, out=result, where=denominator > 0)
    return np.clip(result, -1, 1)


def peak_matches(truth_peaks: np.ndarray, predicted_peaks: np.ndarray, tolerance: int) -> int:
    """Maximum one-to-one matches of sorted positions within a fixed distance.

    The ordered greedy interval matching is maximum-cardinality: skip a point
    only if it is already too far left to match any remaining point. One
    predicted peak cannot recover multiple true peaks.
    """
    a = b = matches = 0
    while a < len(truth_peaks) and b < len(predicted_peaks):
        if truth_peaks[a] < predicted_peaks[b] - tolerance:
            a += 1
        elif predicted_peaks[b] < truth_peaks[a] - tolerance:
            b += 1
        else:
            matches += 1
            a += 1
            b += 1
    return matches


def profile_metrics(predictions: np.ndarray, truth: np.ndarray, *, prominence: float = .5,
                    distance: int = 3, tolerance: int = 2) -> dict[str, np.ndarray]:
    """Metrics on one common contiguous domain, independently for each row.

    Top-decile sites use STRICT > 90th percentile, with no arbitrary tie break.
    They are not local maxima. A second, separately labelled local-peak score
    uses scipy.find_peaks on unit-mean shapes, prominence .5, distance 3 codons,
    and one-to-one matching within 2 codons. These fixed settings are heuristics,
    not a unique biological peak definition. Undefined correlations and shapes
    remain NaN. Zero predictions have peak recall 0 if true peaks exist.
    """
    n_rows, n_sites = predictions.shape
    if truth.shape != (n_sites,) or np.any(truth <= 0) or not np.isfinite(truth).all():
        raise ValueError("Positive q_bar and matching prediction support required")
    result = {name: np.full(n_rows, np.nan) for name in METRICS}
    if n_sites < 2:
        return result
    finite = np.isfinite(predictions).all(axis=1)
    pred = predictions[finite]
    result["pcc"][finite] = row_correlation(pred, truth)
    result["spearman"][finite] = row_correlation(rankdata(pred, axis=1, method="average"),
                                                 rankdata(truth, method="average"))
    means = pred.mean(axis=1)
    normalized = np.full_like(pred, np.nan)
    np.divide(pred, means[:, None], out=normalized, where=means[:, None] > 0)
    target = truth / truth.mean()
    result["rmse"][finite] = np.sqrt(np.mean((normalized - target) ** 2, axis=1))
    true_top = truth > np.quantile(truth, .9)
    pred_top = pred > np.quantile(pred, .9, axis=1)[:, None]
    n_true, n_pred = int(true_top.sum()), pred_top.sum(axis=1)
    correct = (pred_top & true_top[None, :]).sum(axis=1)
    result["n_true_top10"][finite] = n_true
    result["n_predicted_top10"][finite] = n_pred
    if n_true:
        result["top10_recall"][finite] = correct / n_true
        result["top10_precision"][finite] = np.divide(correct, n_pred,
            out=np.full(len(pred), np.nan), where=n_pred > 0)
        result["top10_f1"][finite] = 2 * correct / (n_true + n_pred)
        result["top10_jaccard"][finite] = correct / (n_true + n_pred - correct)
    true5 = truth > np.quantile(truth, .95)
    if true5.any():
        pred5 = pred > np.quantile(pred, .95, axis=1)[:, None]
        result["top5_recall"][finite] = (pred5 & true5).sum(axis=1) / true5.sum()
    true_local = find_peaks(target, prominence=prominence, distance=distance)[0]
    for local_row, global_row in enumerate(np.flatnonzero(finite)):
        # Constant/all-zero counts have no local maxima. No pseudocounts.
        predicted_local = (find_peaks(normalized[local_row], prominence=prominence,
                                      distance=distance)[0] if means[local_row] > 0 else np.array([], dtype=int))
        matched = peak_matches(true_local, predicted_local, tolerance)
        result["n_true_local_peaks"][global_row] = len(true_local)
        result["n_predicted_local_peaks"][global_row] = len(predicted_local)
        if len(true_local):
            result["local_peak_recall"][global_row] = matched / len(true_local)
            result["local_peak_f1"][global_row] = 2 * matched / (len(true_local) + len(predicted_local))
        if len(predicted_local):
            result["local_peak_precision"][global_row] = matched / len(predicted_local)
    return result


def triplet_rows(path: Path) -> Iterator[tuple[str, np.ndarray]]:
    """Read/validate rep1, rep2, mean triplets without loading a count table."""
    with pq.ParquetFile(path) as source:
        if source.metadata.num_rows % 3:
            raise ValueError(f"Count row count is not divisible by three: {path}")
        for batch in source.iter_batches(batch_size=192, columns=["transcript_id", "sample", "rib_profile"], use_threads=False):
            ids = batch.column(0).to_pylist()
            samples = batch.column(1).to_pylist()
            if len(ids) % 3:
                raise ValueError(f"Unexpected split triplet: {path}")
            for i in range(0, len(ids), 3):
                if len(set(ids[i:i+3])) != 1 or not samples[i].endswith("rep1") or not samples[i+1].endswith("rep2") or not samples[i+2].endswith("mean"):
                    raise ValueError(f"Invalid triplet at {ids[i]}: {path}")
                arrays = [batch.column(2)[j].values.to_numpy(zero_copy_only=False) for j in range(i, i+3)]
                a, b, mean = arrays
                if a.shape != b.shape or a.shape != mean.shape or not np.isfinite(a).all() or not np.isfinite(b).all() or np.any(a < 0) or np.any(b < 0) or np.any(a != np.floor(a)) or np.any(b != np.floor(b)):
                    raise ValueError(f"Invalid counts: {ids[i]} in {path}")
                np.testing.assert_array_equal(mean, (a + b) / 2)
                yield ids[i], mean


def load_sequences(path: Path) -> dict[str, str]:
    result = {}
    with pq.ParquetFile(path) as source:
        for batch in source.iter_batches(batch_size=64, columns=["transcript_id", "codons"], use_threads=False):
            for tid, codons in zip(*batch.columns):
                tid, codons = tid.as_py(), codons.as_py()
                if tid in result:
                    raise ValueError(f"Duplicate sequence: {tid}")
                terminal = codons[-1]
                if terminal not in {"TAA", "TAG", "TGA"} and not (len(terminal) in (1, 2) and not set(terminal) - set("ACGT")):
                    raise ValueError(f"Invalid terminal record: {tid}")
                result[tid] = "".join(codons[:-1])
    return result


def summarize(path: Path, destination: Path) -> dict:
    # Arrow dictionaries keep repeated group/method/domain strings categorical.
    frame = pd.read_parquet(path)
    keys = ["layer", "incoming_exposure", "domain", "group", "method"]
    summaries = []
    for cohort, subset in [("all", frame), ("existing_test", frame[frame.cohort == "test"])]:
        for key, group in subset.groupby(keys, observed=True, sort=True):
            base = dict(zip(keys, key))
            for metric in METRICS + ("retained_fraction",):
                values = group[metric].to_numpy()
                values = values[np.isfinite(values)]
                quantiles = np.quantile(values, [.25, .5, .75]) if len(values) else [np.nan] * 3
                summaries.append({**base, "cohort": cohort, "metric": metric,
                    "n_total": len(group), "n_defined": len(values),
                    "q25": quantiles[0], "median": quantiles[1], "q75": quantiles[2],
                    "mean": values.mean() if len(values) else np.nan})
    pd.DataFrame(summaries).to_csv(destination, index=False)
    all16 = frame[(frame.group == "cross_bias/all16") & (frame.domain == "complete_fragment")
                  & (frame.method == "raw_arithmetic") & (frame.layer == "expected")]
    return {"metric_records": len(frame), "transcripts_by_cohort": frame.drop_duplicates("transcript_id").cohort.value_counts().to_dict(),
            "all16_expected_primary_fraction_rmse_gt_0p1": float((all16.rmse > .1).mean()),
            "all16_expected_primary_fraction_top10_recall_below_0p8": float((all16.top10_recall < .8).mean()),
            "all16_expected_primary_fraction_pcc_below_0p95": float((all16.pcc < .95).mean())}


def analyze(data: Path, output: Path, split_path: Path | None, limit: int | None) -> dict:
    start = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ["per_transcript.parquet", "summary.csv", "checks.json"]):
        raise FileExistsError("Use a fresh analysis output directory")
    manifest = json.loads((data / "manifest.json").read_text())
    if not manifest["complete"] or manifest["smoke_only"] or manifest["post_capture_normalization"]:
        raise ValueError("Requires the complete unnormalized TASEP capture collection")
    design = yaml.safe_load((data / "design.yaml").read_text())
    if design["occupancy_scale"] != "mean_one_before_capture" or design["replica_exposures"] != [1., 1.]:
        raise ValueError("This contract uses normalized q and equal replica exposures")
    capture_design = yaml.safe_load((data / "capture_design.yaml").read_text())
    coefficients = json.loads((data / "bias_profile/coefficients.json").read_text())
    sequence_path = ROOT / capture_design["inputs"]["sequences"]
    if file_hash(sequence_path) != manifest["source_sha256"]["sequences"] or file_hash(ROOT / "Utils/synthetic_capture_features.py") != manifest["source_sha256"]["capture_functions"]:
        raise ValueError("Sequence source or capture functions differ from the generator")
    checked_files = 0
    # Authenticate every scientific input used, including all 51 saved tables.
    for name, digest in manifest["output_sha256"].items():
        if name.startswith("exposure_") or name in {"design.yaml", "capture_design.yaml", "bias_profile/coefficients.json", "biological_references.parquet"}:
            if file_hash(data / name) != digest:
                raise ValueError(f"Source hash mismatch: {name}")
            checked_files += 1
    datasets, pools = make_pools(capture_design)
    if datasets != manifest["datasets"]:
        raise ValueError("Dataset ordering changed")
    weights = pooling_matrix(pools, len(datasets))
    descriptions = [{"key": p.key, "label": p.label, "level": p.level,
                     "n_libraries": len(p.indices), "n_count_vectors": 2 * len(p.indices),
                     "datasets": [datasets[d] for d in p.indices]} for p in pools]
    write_json(output / "groups.json", descriptions)
    sequences = load_sequences(sequence_path)
    split = json.loads(split_path.read_text()) if split_path else {}
    test = set(split.get("common_test_ids", []))
    validation = set(split.get("common_validation_ids", []))
    training = set(next(iter(split.get("panel_train_eligible_ids", {"none": []}).values())))
    if test & validation or test & training or validation & training:
        raise ValueError("Split sets overlap")
    exposures = list(map(float, design["exposures"]))
    readers = {}
    for exposure in exposures:
        label = "exposure_" + format(exposure, ".12g").replace(".", "p")
        readers[exposure] = [iter(triplet_rows(data / label / f"{d}_psite_counts_{label}.parquet")) for d in datasets]
    fields = [("transcript_id", pa.string()), ("n_domain", pa.int32()), ("n_codons", pa.int32()),
              ("cohort", pa.dictionary(pa.int8(), pa.string())),
              ("layer", pa.dictionary(pa.int8(), pa.string())), ("incoming_exposure", pa.float64()),
              ("domain", pa.dictionary(pa.int8(), pa.string())),
              ("group", pa.dictionary(pa.int16(), pa.string())),
              ("method", pa.dictionary(pa.int8(), pa.string()))]
    schema = pa.schema(fields + [(name, pa.float64()) for name in METRICS + ("retained_fraction",)])
    buffer = {field.name: [] for field in schema}
    seen, example = set(), None
    minimum_interior = None
    writer = pq.ParquetWriter(output / "per_transcript.parquet", schema, compression="zstd")
    def flush() -> None:
        if buffer["transcript_id"]:
            writer.write_table(pa.Table.from_pydict(buffer, schema=schema))
            for column in buffer.values():
                column.clear()
    def add(tid: str, qbar: np.ndarray, mask: np.ndarray, predictions: np.ndarray,
            labels: list, layer: str, exposure: float, domain: str, retention: np.ndarray) -> None:
        values = profile_metrics(predictions[:, mask], qbar[mask])
        cohort = "test" if tid in test else "validation" if tid in validation else "train" if tid in training else "outside_existing_split"
        for j, (pool, method) in enumerate(labels):
            metadata = {"transcript_id": tid, "n_domain": int(mask.sum()), "n_codons": len(qbar),
                "cohort": cohort, "layer": layer, "incoming_exposure": exposure,
                "domain": domain, "group": pool.key, "method": method,
                "retained_fraction": retention[pools.index(pool)]}
            for name in buffer:
                buffer[name].append(metadata[name] if name in metadata else values[name][j])
        if len(buffer["transcript_id"]) >= 8192:
            flush()
    print(f"Authenticated {checked_files} files. Target=q_bar; {len(pools)} pools; exposures={exposures}", flush=True)
    try:
        with pq.ParquetFile(data / "biological_references.parquet") as source:
            for batch in source.iter_batches(batch_size=64, use_threads=False):
                for row in batch.to_pylist():
                    tid = row["transcript_id"]
                    if limit is not None and len(seen) >= limit:
                        break
                    if tid in seen:
                        raise ValueError(f"Duplicate reference: {tid}")
                    seen.add(tid)
                    q = np.asarray([row["q_rep1"], row["q_rep2"]], dtype=np.float64)
                    qbar = np.asarray(row["q_bar"], dtype=np.float64)
                    mask = np.asarray(row["complete_fragment_mask"], dtype=bool)
                    np.testing.assert_array_equal(q.mean(axis=0), qbar)
                    np.testing.assert_allclose(q.mean(axis=1), 1, atol=1e-12, rtol=0)
                    dna = sequences[tid]
                    if len(dna) != 3 * len(qbar) or q.shape != (2, len(qbar)) or mask.shape != qbar.shape:
                        raise ValueError(f"Reference/sequence coordinate mismatch: {tid}")
                    if np.any(q <= 0) or not np.isfinite(q).all():
                        raise ValueError(f"Nonpositive occupancy is outside this contract: {tid}")
                    features = fragment_features([dna[i:i+3] for i in range(0, len(dna), 3)], capture_design)
                    np.testing.assert_array_equal(mask, features["complete_fragment_mask"])
                    minimum_interior = int(mask.sum()) if minimum_interior is None else min(minimum_interior, int(mask.sum()))
                    capture = np.concatenate([np.ones((1, len(qbar)))] + [
                        capture_effects(features, m, capture_design, coefficients)[0] for m in capture_design["mechanisms"]])
                    expected = qbar[None, :] * capture
                    predictions, labels = pool_profiles(expected, pools, weights)
                    retention = (weights @ expected).mean(axis=1) / qbar.mean()
                    # Orthogonal identity: averaging the two unnormalized biological
                    # capture means equals capturing q_bar. Checked across every view.
                    np.testing.assert_allclose(expected, (q[0] * capture + q[1] * capture) / 2, atol=1e-14, rtol=2e-15)
                    np.testing.assert_allclose(predictions[len(pools)-1], qbar * capture[1:].mean(axis=0), atol=1e-14, rtol=2e-15)
                    add(tid, qbar, mask, predictions, labels, "expected", -1., "complete_fragment", retention)
                    add(tid, qbar, np.ones(len(qbar), dtype=bool), predictions, labels, "expected", -1., "full_cds", retention)
                    # Predefined, performance-independent illustrative transcript.
                    save_example = example is None and 300 <= len(qbar) <= 700
                    if save_example:
                        example = {"selection": "First reference-order transcript with 300–700 modeled codons; no metric-based selection",
                            "transcript_id": tid, "q_rep1": q[0].tolist(), "q_rep2": q[1].tolist(),
                            "q_bar": qbar.tolist(), "complete_fragment_mask": mask.tolist(), "profiles": {}}
                        for pool, predicted in zip(pools, predictions[:len(pools)]):
                            if pool.level in {"within_mechanism", "cross_mechanism"}:
                                example["profiles"][pool.key] = {"expected_raw": predicted.tolist()}
                    for exposure, sources in readers.items():
                        observed = []
                        for source_iter in sources:
                            count_tid, mean = next(source_iter)
                            if count_tid != tid or mean.shape != qbar.shape:
                                raise ValueError(f"Counts not aligned with {tid}: {count_tid}")
                            observed.append(mean)
                        observed = np.asarray(observed)
                        predicted_counts, count_labels = pool_profiles(observed, pools, weights)
                        count_retention = (weights @ observed).mean(axis=1) / (exposure * qbar.mean())
                        add(tid, qbar, mask, predicted_counts, count_labels, "counts", exposure, "complete_fragment", count_retention)
                        # Whole-CDS count sensitivity for main four-mechanism and
                        # all16 pools/control, rather than duplicate single-library rows.
                        keep = [j for j, (p, _) in enumerate(count_labels) if p.level in {"control", "within_mechanism", "cross_mechanism"}]
                        add(tid, qbar, np.ones(len(qbar), dtype=bool), predicted_counts[keep],
                            [count_labels[j] for j in keep], "counts", exposure, "full_cds", count_retention)
                        if save_example and exposure == max(exposures):
                            for pool, predicted in zip(pools, predicted_counts[:len(pools)]):
                                if pool.key in example["profiles"]:
                                    example["profiles"][pool.key]["counts_at_max_exposure"] = predicted.tolist()
                            example["incoming_exposure"] = exposure
                    if len(seen) % 500 == 0:
                        print(f"{len(seen):,}/{limit or manifest['transcripts']:,} transcripts; {time.monotonic()-start:.1f}s", flush=True)
                if limit is not None and len(seen) >= limit:
                    break
        flush()
    finally:
        writer.close()
        for sources in readers.values():
            for source_iter in sources:
                source_iter.close()
    if limit is None and len(seen) != manifest["transcripts"]:
        raise ValueError("Incomplete reference coverage")
    if example:
        write_json(output / "example.json", example)
    summary = summarize(output / "per_transcript.parquet", output / "summary.csv")
    checks = {"data_root": str(data), "target": "q_bar=(q_rep1+q_rep2)/2, not K",
        "transcripts": len(seen), "smoke_only": limit is not None,
        "authenticated_input_files": checked_files, "saved_count_tables": 51,
        "count_triplets_checked": len(seen) * len(datasets) * len(exposures),
        "pool_groups": len(pools), "minimum_complete_fragment_positions": minimum_interior,
        "interior_and_full_cds_expected_computed": True,
        "full_cds_counts_scope": "Control, four within-mechanism pools and all16; both arithmetic methods",
        "primary_domain": "Complete fragment mask; removes first five and last six modeled codons",
        "peak_settings": {"top_site_quantiles": [.9, .95], "strict_threshold": True,
            "local_prominence_in_mean_one_units": .5, "local_minimum_distance_codons": 3,
            "local_matching_tolerance_codons": 2, "local_matching": "Maximum one-to-one; endpoints not peaks"},
        "normalization": "Evaluation only: each final shape and q_bar have unit arithmetic mean on the selected domain; equal_shape additionally normalizes each library on full CDS before pooling",
        "randomness": "No new random draws; existing seed-42 counts only",
        "no_smoothing_no_pseudocounts": True, "runtime_seconds": time.monotonic()-start,
        "analysis_code_sha256": file_hash(Path(__file__)), "data_manifest_sha256": file_hash(data / "manifest.json"),
        "non_claims": ["Not a universal impossibility result for all averaging rules or weights",
            "Not evidence of neural disentanglement or a learned-gamma advantage",
            "Constructed, mutually dependent mechanisms reuse coefficients and the same biological pair",
            "No matched-read-budget comparison: number of count vectors and captured read yield vary",
            "Existing test split used descriptively; no pooling parameters were fitted",
            "Local-peak matching is heuristic; top-decile sites provide a separate threshold-based metric"], **summary}
    write_json(output / "checks.json", checks)
    print(json.dumps(checks, indent=2), flush=True)
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--limit", type=int, help="Smoke only: first N reference-order transcripts")
    arguments = parser.parse_args()
    if arguments.limit is not None and arguments.limit < 1:
        parser.error("--limit must be positive")
    analyze(arguments.data_root.resolve(), arguments.output_dir.resolve(),
            arguments.split.resolve() if arguments.split else None, arguments.limit)
