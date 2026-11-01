#!/usr/bin/env python3
"""Bounded independent count replay and biological/yield summary; no training."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq

from analyses.analyze_synthetic_capture_pooling import triplet_rows
from run_synthetic_capture_bias import file_hash, load_K, write_json
from run_synthetic_tasep_capture_bias import DEFAULT_OUTPUT, iter_occupancy_pairs, load_design, load_sequences, verify
from Utils.synthetic_capture_features import capture_effects, fragment_features, stable_seed


def correlation(a: np.ndarray, b: np.ndarray) -> float | None:
    """PCC on an already selected common domain; constants are undefined."""
    a, b = a - a.mean(), b - b.mean()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denominator) if denominator > 0 else None


def audit(root: Path, output: Path, sample_transcripts: int) -> dict:
    """Verify the entire collection's hashes and replay a bounded ID-selected set."""
    if output.exists():
        raise FileExistsError(output)
    if sample_transcripts < 1:
        raise ValueError("sample_transcripts must be positive")
    manifest = verify(root, check_sources=False)
    design, capture, paths, coefficients = load_design(root / "design.yaml")
    kinetics = load_K(root / paths["kinetics"].name)
    selected, rows, biology, biological_ids = set(), {}, [], set()
    # Audit the full biological export, selecting replay IDs in file order,
    # not according to their model performance, yield or profile agreement.
    with pq.ParquetFile(root / "biological_references.parquet") as source:
        for batch in source.iter_batches(batch_size=64):
            for row in batch.to_pylist():
                tid = row["transcript_id"]
                if tid in biological_ids:
                    raise ValueError(f"Duplicated biological reference: {tid}")
                biological_ids.add(tid)
                q = np.array([row["q_rep1"], row["q_rep2"]])
                mask = np.asarray(row["complete_fragment_mask"], dtype=bool)
                k = kinetics[tid]
                if q.shape != (2, len(k)) or mask.shape != k.shape or not np.isfinite(q).all() or np.any(q < 0):
                    raise ValueError(f"Invalid biological reference: {tid}")
                np.testing.assert_array_equal(q.mean(0), row["q_bar"])
                if design["occupancy_scale"] == "mean_one_before_capture":
                    np.testing.assert_allclose(q.mean(1), 1, rtol=0, atol=1e-12)
                if len(selected) < sample_transcripts:
                    selected.add(tid)
                    rows[tid] = q
                if mask.sum() >= 2:
                    biology.append({"transcript_id": tid, "n_complete": int(mask.sum()),
                        "qbar_K_pcc": correlation(q.mean(0)[mask], k[mask]),
                        "q1_q2_pcc": correlation(q[0, mask], q[1, mask])})
    if len(biological_ids) != manifest["transcripts"]:
        raise ValueError("Unexpected biological reference row count")
    raw_seen = set()
    for tid, raw in iter_occupancy_pairs(root / paths["occupancy"].name):
        if tid not in selected:
            continue
        expected = raw if design["occupancy_scale"] == "raw_occupancy" else raw/raw.mean(1, keepdims=True)
        np.testing.assert_array_equal(rows[tid], expected)
        raw_seen.add(tid)
        if raw_seen == selected:
            break
    if raw_seen != selected:
        raise ValueError("Replay occupancy subset is incomplete")
    sequences, _ = load_sequences(paths["sequences"], selected, kinetics)
    captures = {}
    for tid, dna in sequences.items():
        f = fragment_features([dna[i:i+3] for i in range(0, len(dna), 3)], capture)
        captures[tid] = {m["name"]: capture_effects(f, m, capture, coefficients)[0] for m in capture["mechanisms"]}
    identities = {f"artificial_tasep_{m['name']}_{lib['name']}": (m["name"], j)
                  for m in capture["mechanisms"] for j, lib in enumerate(capture["libraries"])}
    summaries = json.loads((root / "yield_summary.json").read_text())
    count_vectors = 0
    for key, summary in summaries.items():
        label, dataset = key.split("/")
        path = root / label / f"{dataset}_psite_counts_{label}.parquet"
        seen = set()
        for tid, (a, b, consensus) in triplet_rows(path, "rib_profile"):
            if tid not in selected:
                continue
            np.testing.assert_array_equal(consensus, (a+b)/2)
            if dataset == "artificial_tasep_ground_truth":
                c = np.ones(rows[tid].shape[1])
            else:
                mechanism, library = identities[dataset]
                c = captures[tid][mechanism][library]
            for r, saved in enumerate((a, b)):
                exposure = summary["exposure"]
                # Independent of the generator's mean and count-sampling helpers.
                mu = exposure * design["replica_exposures"][r] * rows[tid][r] * c
                seed = stable_seed(design["count_seed"], manifest["study_id"], dataset,
                    capture["strength"], design["occupancy_scale"], exposure,
                    design["replica_exposures"][r], tid, r)
                size = 1/design["nb2_alpha"]
                replay = np.random.Generator(np.random.PCG64(seed)).negative_binomial(size, size/(size+mu))
                np.testing.assert_array_equal(saved, replay)
                count_vectors += 1
            seen.add(tid)
            if seen == selected:
                break
        if seen != selected:
            raise ValueError(f"Missing count audit cells: {dataset}")
    output.mkdir(parents=True)
    yield_rows = []
    for summary in summaries.values():
        expected = sum(summary["expected_total_reads_by_replica"])
        observed = sum(summary["observed_total_reads_by_replica"])
        yield_rows.append({"dataset": summary["dataset"], "incoming_exposure": summary["exposure"],
            "expected_output_reads_per_codon_per_replica": expected / (2*manifest["codon_positions"]),
            "expected_retained_fraction": summary["expected_retained_fraction"],
            "observed_over_expected_total": observed/expected if expected else None,
            "all_zero_pairs": summary["all_zero_pairs_retained"]})
    for name, records in [("yield_summary.csv", yield_rows), ("biological_agreement.csv", biology)]:
        if records:
            with (output / name).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
    medians = {}
    for key in ("qbar_K_pcc", "q1_q2_pcc"):
        values = [row[key] for row in biology if row[key] is not None]
        medians[key] = {"n_defined": len(values), "median": float(np.median(values)) if values else None}
    checks = {"data_root": str(root), "count_tables_hash_verified": manifest["count_files"],
        "biological_transcripts_with_at_least_two_complete_positions": len(biology),
        "replayed_transcripts": len(selected), "exactly_replayed_count_vectors": count_vectors,
        "biological_agreement_complete_support": medians,
        "data_manifest_sha256": file_hash(root / "manifest.json"),
        "audit_code_sha256": file_hash(Path(__file__)),
        "scope": "All output hashes and row counts; all exported biological means; count replay on the stated subset only. No neural-model claim."}
    write_json(output / "checks.json", checks)
    print(json.dumps(checks, indent=2), flush=True)
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-transcripts", type=int, default=100)
    args = parser.parse_args()
    audit(args.data_root.resolve(), args.output_dir.resolve(), args.sample_transcripts)
