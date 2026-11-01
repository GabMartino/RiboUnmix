#!/usr/bin/env python3
"""Evaluate the requested replica -> setting -> bias-family hierarchy.

Inputs/model are read-only. Each incoming exposure is a separate condition.
Expected means separate capture distortion from saved NB2 count noise. All
profiles are evaluated against both the matched biological pair mean and K.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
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

from analyses.analyze_synthetic_tasep_capture_pooling import (
    DEFAULT_DATA, DEFAULT_SPLIT, file_hash, load_sequences, peak_matches,
    row_correlation, write_json,
)
from Utils.synthetic_capture_features import capture_effects, fragment_features

METRICS = ("pcc", "spearman", "rmse", "top10_recall", "top10_precision",
           "top10_f1", "local_peak_recall", "local_peak_precision",
           "local_peak_f1", "local_peak_recall_exact")
KINETICS = "artificial_ground_truth_kinetics_target_mean_one.parquet"
FAMILIES = {
    "proposal1_end_motifs": "Fragment-end motifs",
    "proposal2_variable_fragments": "Variable fragment lengths",
    "proposal3_length_gc_pair": "Length, GC and motif-pair effects",
    "proposal4_protocol_families": "Shared and protocol-specific effects",
}


def hierarchy_metadata(design: dict) -> list[dict]:
    """The order is part of the output contract: 34 singles, 17 pairs, 4+1."""
    settings = ["unbiased"] + [f"{m['name']}/{lib['name']}"
        for m in design["mechanisms"] for lib in design["libraries"]]
    if len(settings) != 17:
        raise ValueError("Expected four bias families with four settings each")
    singles = [dict(group=f"{key}/rep{r+1}", stage="single_replica", children=[])
               for key in settings for r in range(2)]
    pairs = [dict(group=key, stage="replica_pair", children=[2*j, 2*j+1])
             for j, key in enumerate(settings)]
    families = [dict(group=f"{m['name']}/all4", stage="family_mean",
                     children=list(range(35+4*j, 39+4*j)))
                for j, m in enumerate(design["mechanisms"])]
    return singles + pairs + families + [dict(group="cross_bias/all16",
        stage="all_families", children=list(range(51, 55)))]


def hierarchy_profiles(replicas: np.ndarray) -> np.ndarray:
    """[17 views, 2 biological replicas, n codons] -> [56 profiles, n].

    Arithmetic means only. The unbiased view at index 0 is excluded from
    within-family and cross-family means. No source-profile normalization.
    """
    if replicas.ndim != 3 or replicas.shape[:2] != (17, 2):
        raise ValueError("Expected replicas [17, 2, codons]")
    pairs = replicas.mean(axis=1)
    families = pairs[1:].reshape(4, 4, -1).mean(axis=1)
    grand = families.mean(axis=0, keepdims=True)
    return np.concatenate([replicas.reshape(34, -1), pairs, families, grand])


def metrics_for_targets(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Float64 metrics [target, prediction, metric] on one contiguous domain.

    Reuse prediction ranks, top-site masks and local maxima across targets.
    Strict >90th-percentile sites; average ranks for ties. Local peaks use
    unit-mean profiles, prominence .5 and distance 3 codons. Match at most once
    within +/-2 codons; also report exact-position recall as a sensitivity test.
    Undefined correlations/shapes remain NaN, not zero. No pseudocounts.
    """
    p = np.asarray(predictions, dtype=np.float64)
    t = np.asarray(targets, dtype=np.float64)
    if p.ndim != 2 or t.ndim != 2 or p.shape[1] != t.shape[1]:
        raise ValueError("Expected prediction and target matrices on matching sites")
    if not np.isfinite(p).all() or np.any(p < 0) or not np.isfinite(t).all() or np.any(t <= 0):
        raise ValueError("Finite nonnegative predictions and positive targets required")
    out = np.full((len(t), len(p), len(METRICS)), np.nan)
    if p.shape[1] < 2:
        return out
    means = p.mean(axis=1)
    norm = np.divide(p, means[:, None], out=np.full_like(p, np.nan), where=means[:, None] > 0)
    ranks = rankdata(p, axis=1, method="average")
    top = p > np.quantile(p, .9, axis=1)[:, None]
    n_top = top.sum(axis=1)
    peaks = [find_peaks(row, prominence=.5, distance=3)[0] if means[j] > 0
             else np.array([], dtype=int) for j, row in enumerate(norm)]
    for k, truth in enumerate(t):
        target = truth / truth.mean()
        out[k, :, 0] = row_correlation(p, truth)
        out[k, :, 1] = row_correlation(ranks, rankdata(truth, method="average"))
        out[k, :, 2] = np.sqrt(np.mean((norm - target) ** 2, axis=1))
        true_top = truth > np.quantile(truth, .9)
        matched = (top & true_top).sum(axis=1)
        if true_top.any():
            out[k, :, 3] = matched / true_top.sum()
            out[k, :, 4] = np.divide(matched, n_top, out=np.full(len(p), np.nan), where=n_top > 0)
            out[k, :, 5] = 2 * matched / (n_top + true_top.sum())
        true_peaks = find_peaks(target, prominence=.5, distance=3)[0]
        for j, predicted_peaks in enumerate(peaks):
            matches = peak_matches(true_peaks, predicted_peaks, 2)
            if len(true_peaks):
                out[k, j, 6] = matches / len(true_peaks)
                out[k, j, 8] = 2 * matches / (len(true_peaks) + len(predicted_peaks))
                out[k, j, 9] = np.intersect1d(true_peaks, predicted_peaks).size / len(true_peaks)
            if len(predicted_peaks):
                out[k, j, 7] = matches / len(predicted_peaks)
    return out


def replica_rows(path: Path) -> Iterator[tuple[str, np.ndarray]]:
    """Validate all saved triplets, retaining actual replicas, not just means."""
    with pq.ParquetFile(path) as source:
        if source.metadata.num_rows % 3:
            raise ValueError(f"Incomplete count triplets: {path}")
        for batch in source.iter_batches(batch_size=192, use_threads=False):
            ids = batch.column("transcript_id").to_pylist()
            roles = batch.column("sample").to_pylist()
            profiles = batch.column("rib_profile")
            if len(ids) % 3:
                raise ValueError("Unexpected split triplet")
            for j in range(0, len(ids), 3):
                if len(set(ids[j:j+3])) != 1 or not all(roles[j+k].endswith(role)
                        for k, role in enumerate(["rep1", "rep2", "mean"])):
                    raise ValueError(f"Misordered triplet: {path}: {ids[j]}")
                a, b, avg = [profiles[i].values.to_numpy(zero_copy_only=False) for i in range(j, j+3)]
                pair = np.stack([a, b])
                if not np.isfinite(pair).all() or np.any(pair < 0) or np.any(pair != np.floor(pair)):
                    raise ValueError("Invalid raw replica counts")
                np.testing.assert_array_equal(pair.mean(axis=0), avg)
                yield ids[j], pair


def load_kinetics(path: Path) -> dict[str, np.ndarray]:
    values = {}
    with pq.ParquetFile(path) as source:
        for batch in source.iter_batches(batch_size=128, use_threads=False):
            for j, tid in enumerate(batch.column("transcript_id").to_pylist()):
                value = batch.column("rib_profile")[j].values.to_numpy(zero_copy_only=False)
                if tid in values or np.any(value <= 0) or not np.isfinite(value).all():
                    raise ValueError(f"Invalid/duplicate kinetic reference: {tid}")
                values[tid] = value.copy()
    return values


def summary_rows(values: np.ndarray, groups: list[dict], ids: list[str], test: set[str],
                 layer: str, exposure: float, kind: str = "profile") -> list[dict]:
    """Summarize [transcript, target, group, metric], equal transcript weight."""
    rows = []
    for cohort, take in [("all", np.ones(len(ids), dtype=bool)),
                         ("existing_test", np.array([i in test for i in ids]))]:
        for k, target in enumerate(["q_hat", "K"]):
            for j, group in enumerate(groups):
                for m, metric in enumerate(METRICS):
                    v = values[take, k, j, m]
                    valid = v[np.isfinite(v)]
                    q = np.quantile(valid, [.25, .5, .75]) if len(valid) else [np.nan]*3
                    rows.append(dict(layer=layer, incoming_exposure=exposure, cohort=cohort,
                        target=target, group=group["group"], stage=group["stage"], kind=kind,
                        metric=metric, n_total=len(v), n_defined=len(valid),
                        q25=q[0], median=q[1], q75=q[2], mean=valid.mean() if len(valid) else np.nan,
                        fraction_positive=float(np.mean(valid > 1e-12)) if len(valid) else np.nan))
    return rows


def phase(data: Path, output: Path, split: Path, exposure: float, limit: int | None) -> dict:
    start = time.monotonic()
    label = "expected" if exposure < 0 else "exposure_" + format(exposure, ".12g").replace(".", "p")
    layer = "expected" if exposure < 0 else "counts"
    design = yaml.safe_load((data / "capture_design.yaml").read_text())
    manifest = json.loads((data / "manifest.json").read_text())
    metadata = hierarchy_metadata(design)
    if exposure < 0:
        metadata += [dict(group=f"biology/{r}", stage="biological_reference", children=[])
                     for r in ["q1", "q2", "q_hat"]]
    n = min(limit or manifest["transcripts"], manifest["transcripts"])
    values = np.empty((n, 2, len(metadata), len(METRICS)), dtype=np.float64)
    ids, domain_sizes = [], []
    kinetics = load_kinetics(data / KINETICS)
    test = set(json.loads(split.read_text())["common_test_ids"])
    readers = []
    if exposure < 0:
        sequences = load_sequences(ROOT / design["inputs"]["sequences"])
        coefficients = json.loads((data / "bias_profile/coefficients.json").read_text())
    else:
        readers = [iter(replica_rows(data / label / f"{d}_psite_counts_{label}.parquet"))
                   for d in manifest["datasets"]]
    schema = pa.schema([("transcript_id", pa.string()), ("n_domain", pa.int32()),
        ("target", pa.dictionary(pa.int8(), pa.string())),
        ("group", pa.dictionary(pa.int16(), pa.string())),
        ("stage", pa.dictionary(pa.int8(), pa.string())), ("profile_mean", pa.float64())]
        + [(m, pa.float64()) for m in METRICS])
    buffer = {field.name: [] for field in schema}
    writer = pq.ParquetWriter(output / f"metrics_{label}.parquet", schema, compression="zstd")
    def flush():
        if buffer["transcript_id"]:
            writer.write_table(pa.Table.from_pydict(buffer, schema=schema))
            for v in buffer.values():
                v.clear()
    example = None
    try:
        with pq.ParquetFile(data / "biological_references.parquet") as source:
            for batch in source.iter_batches(batch_size=64, use_threads=False):
                for row in batch.to_pylist():
                    if len(ids) >= n:
                        break
                    tid = row["transcript_id"]
                    q = np.asarray([row["q_rep1"], row["q_rep2"]])
                    qhat = np.asarray(row["q_bar"])
                    k = kinetics[tid]
                    mask = np.asarray(row["complete_fragment_mask"], dtype=bool)
                    np.testing.assert_array_equal(q.mean(axis=0), qhat)
                    np.testing.assert_allclose(q.mean(axis=1), 1, rtol=0, atol=1e-12)
                    if k.shape != qhat.shape or q.shape != (2, len(k)):
                        raise ValueError(f"Reference alignment failure: {tid}")
                    expected_mask = np.zeros(len(k), dtype=bool)
                    expected_mask[5:-6] = True
                    np.testing.assert_array_equal(mask, expected_mask)
                    if exposure < 0:
                        dna = sequences[tid]
                        if len(dna) != 3 * len(k):
                            raise ValueError(f"Sequence coordinate mismatch: {tid}")
                        features = fragment_features([dna[j:j+3] for j in range(0, len(dna), 3)], design)
                        np.testing.assert_array_equal(mask, features["complete_fragment_mask"])
                        capture = np.concatenate([np.ones((1, len(k)))] + [
                            capture_effects(features, m, design, coefficients)[0] for m in design["mechanisms"]])
                        replicas = capture[:, None, :] * q[None, :, :]
                    else:
                        replicas_list = [next(reader) for reader in readers]
                        if any(name != tid or pair.shape != q.shape for name, pair in replicas_list):
                            raise ValueError(f"Count/reference alignment failure: {tid}")
                        replicas = np.stack([pair for _, pair in replicas_list])
                    profiles = hierarchy_profiles(replicas)
                    # Load-bearing invariant: hierarchical mean is the flat mean
                    # of 32 biased vectors, never including the unbiased control.
                    np.testing.assert_allclose(profiles[55], replicas[1:].mean(axis=(0, 1)), rtol=2e-15, atol=1e-14)
                    if exposure < 0:
                        np.testing.assert_allclose(profiles[55], qhat * capture[1:].mean(axis=0), rtol=2e-15, atol=1e-14)
                        profiles = np.concatenate([profiles, q, qhat[None, :]])
                    scores = metrics_for_targets(profiles[:, mask], np.stack([qhat[mask], k[mask]]))
                    means = profiles[:, mask].mean(axis=1)
                    values[len(ids)] = scores
                    ids.append(tid); domain_sizes.append(int(mask.sum()))
                    for target_index, target_name in enumerate(["q_hat", "K"]):
                        count = len(metadata)
                        buffer["transcript_id"].extend([tid]*count)
                        buffer["n_domain"].extend([int(mask.sum())]*count)
                        buffer["target"].extend([target_name]*count)
                        buffer["group"].extend(g["group"] for g in metadata)
                        buffer["stage"].extend(g["stage"] for g in metadata)
                        buffer["profile_mean"].extend(means.tolist())
                        for j, metric in enumerate(METRICS):
                            buffer[metric].extend(scores[target_index, :, j].tolist())
                    if len(buffer["transcript_id"]) >= 8192:
                        flush()
                    if example is None and 300 <= len(k) <= 700:
                        example = dict(transcript_id=tid, selection="First reference-order transcript with 300-700 codons, not selected by metrics",
                            q_hat=qhat.tolist(), K=k.tolist(), complete_fragment_mask=mask.tolist(),
                            profiles={m["group"]: profiles[j].tolist() for j, m in enumerate(metadata)})
                    if len(ids) % 500 == 0:
                        progress = dict(phase=label, transcripts=len(ids), total=n,
                                        elapsed_seconds=time.monotonic()-start, status="running")
                        write_json(output / f"progress_{label}.json", progress)
                        print(f"{label}: {len(ids):,}/{n:,} transcripts", flush=True)
                if len(ids) >= n:
                    break
        flush()
        if len(ids) != n or len(set(ids)) != n:
            raise ValueError("Incomplete or duplicate biological transcript coverage")
        if limit is None:
            if len(kinetics) != n or set(kinetics) != set(ids):
                raise ValueError("K/transcript universe differs")
            for reader in readers:
                if next(reader, None) is not None:
                    raise ValueError("Unmatched extra count transcripts")
    finally:
        writer.close()
        for reader in readers:
            reader.close()
    rows = summary_rows(values, metadata, ids, test, layer, exposure)
    # Summaries of a hierarchy level are computed within transcript FIRST.
    # They are means of scores over its constituent profiles, not a new pool.
    stages = [[*range(2, 34)], [*range(35, 51)], [*range(51, 55)], [55]]
    stage_values = np.stack([values[:, :, select].mean(axis=2) for select in stages], axis=2)
    stage_meta = [dict(group=f"stage/{s}", stage=s) for s in
                  ["single_replica", "replica_pair", "family_mean", "all_families"]]
    rows += summary_rows(stage_values, stage_meta, ids, test, layer, exposure, "stage_average_score")
    # Strict paired changes: all child scores must be defined. Positive gain
    # means better for every metric (RMSE sign reversed).
    gain_meta = [g for g in metadata if g["children"]]
    gain_values = np.stack([values[:, :, metadata.index(g)] - values[:, :, g["children"]].mean(axis=2)
                            for g in gain_meta], axis=2)
    gain_values[:, :, :, METRICS.index("rmse")] *= -1
    rows += summary_rows(gain_values, gain_meta, ids, test, layer, exposure, "paired_gain")
    pd.DataFrame(rows).to_csv(output / f"summary_{label}.csv", index=False)
    if example is not None:
        write_json(output / f"example_{label}.json", example)
    status = dict(phase=label, transcripts=n, n_test=len(set(ids) & test),
                  metric_records=n*2*len(metadata), count_triplets_checked=0 if exposure < 0 else n*17,
                  min_domain=min(domain_sizes), elapsed_seconds=time.monotonic()-start, status="completed")
    write_json(output / f"progress_{label}.json", status)
    return status


def run(data: Path, output: Path, split: Path, workers: int, limit: int | None) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if list(output.glob("metrics_*.parquet")):
        raise FileExistsError("Use a fresh output directory")
    start = time.monotonic()
    manifest = json.loads((data / "manifest.json").read_text())
    design = yaml.safe_load((data / "design.yaml").read_text())
    capture_design = yaml.safe_load((data / "capture_design.yaml").read_text())
    if not manifest["complete"] or manifest["smoke_only"] or manifest["post_capture_normalization"]:
        raise ValueError("Requires the completed unnormalized capture collection")
    if design["occupancy_scale"] != "mean_one_before_capture" or design["replica_exposures"] != [1., 1.]:
        raise ValueError("Contract requires normalized q and equal replica exposures")
    checked = 0
    for name, digest in manifest["output_sha256"].items():
        if name.startswith("exposure_") or name in {KINETICS, "biological_references.parquet",
                "design.yaml", "capture_design.yaml", "bias_profile/coefficients.json"}:
            if file_hash(data / name) != digest:
                raise ValueError(f"Input changed since data generation: {name}")
            checked += 1
    for name, path in [("sequences", ROOT / capture_design["inputs"]["sequences"]),
                       ("capture_functions", ROOT / "Utils/synthetic_capture_features.py")]:
        if file_hash(path) != manifest["source_sha256"][name]:
            raise ValueError(f"Generator source changed: {name}")
    write_json(output / "groups.json", hierarchy_metadata(capture_design))
    print(f"Authenticated {checked} inputs; evaluating q_hat and K separately; {workers} workers", flush=True)
    exposures = [-1.] + list(map(float, design["exposures"]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(phase, data, output, split, e, limit) for e in exposures]
        results = [future.result() for future in futures]
    pd.concat([pd.read_csv(output / f"summary_{r['phase']}.csv") for r in results], ignore_index=True).to_csv(output / "summary.csv", index=False)
    write_json(output / "checks.json", dict(complete=True, smoke_only=limit is not None,
        authenticated_data_files=checked, phases=results,
        metric_records=sum(r["metric_records"] for r in results),
        count_triplets_checked=sum(r["count_triplets_checked"] for r in results),
        incoming_exposures=exposures[1:], targets=["q_hat", "K"],
        averaging="Two replicas -> four settings per bias family -> four bias families; all raw arithmetic means",
        domain="Complete-fragment interior: first 5 and last 6 modeled codons excluded",
        evaluation_normalization="Final prediction and target scaled separately to domain mean one for RMSE and local peaks only",
        input_hashes_match_generation_manifest=True, no_new_random_draws=True,
        runtime_seconds=time.monotonic()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.workers < 1 or args.limit is not None and args.limit < 1:
        parser.error("workers and limit must be positive")
    run(args.data.resolve(), args.output.resolve(), args.split.resolve(), args.workers, args.limit)
