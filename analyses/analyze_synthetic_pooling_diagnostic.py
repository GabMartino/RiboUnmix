#!/usr/bin/env python3
"""Measure intrinsic reference/pooling distortion and observed-count noise.

Oracle arithmetic pooling is a diagnostic, not a trained gamma=1 model.
Observed test counts are used only to describe observation noise, not to
construct a sequence-prediction baseline or select any model.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

from analyze_synthetic_rank_metrics import (
    centered_log, correlation, rank_correlation, vector, write_csv,
)


def normalize(x):
    return x / x.mean()


def test_rows(path, columns, test_ids, *, id_column):
    """Filter Arrow batches before decoding nested lists into Python objects."""
    selected_ids = pa.array(sorted(test_ids), type=pa.string())
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=columns):
        selected = pc.is_in(batch.column(batch.schema.get_field_index(id_column)), value_set=selected_ids)
        yield from batch.filter(selected).to_pylist()


def metrics(x, y, *, use_log=True):
    result = {
        "pcc": correlation(x, y), "spearman": rank_correlation(x, y),
        "rmse": float(np.sqrt(np.mean((x - y) ** 2))),
    }
    if use_log:
        if np.any(x <= 0) or np.any(y <= 0):
            raise ValueError("Log metrics require positive oracle profiles")
        result["clr_rmse"] = float(np.sqrt(np.mean((centered_log(x) - centered_log(y)) ** 2)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    source = args.source_root
    test_ids = set(map(str, json.loads((source / "transcript_split_manifest.json").read_text())["common_test_ids"]))
    if len(test_ids) != 1920:
        raise ValueError("This diagnostic targets the recorded 1920-transcript cohort")
    design_path = Path(__file__).resolve().parents[1] / "config/experiment_designs/synthetic_controlled_bias.yaml"
    manifest = json.loads((source / "experiment_manifest.json").read_text())
    if hashlib.sha256(design_path.read_bytes()).hexdigest() != manifest["design_sha256"]:
        raise ValueError("Current design does not match the prepared generator")
    design = yaml.safe_load(design_path.read_text())
    C, alpha, R = float(design["nominal_reads_per_codon"]), float(design["nb2_alpha"]), int(design["count_replicas"])
    records = []
    for regime in [str(r["name"]) for r in design["regimes"]]:
        observed = {}
        for d in ("controlled_A", "controlled_B"):
            counts = {}
            for row in test_rows(source / "data" / regime / f"{d}.parquet", ["id", "ribo", "ribo_cds_replicas"],
                                 test_ids, id_column="id"):
                tid = str(row["id"])
                if tid not in test_ids:
                    continue
                if tid in counts:
                    raise ValueError("Duplicate count row")
                raw = np.asarray(row["ribo_cds_replicas"], dtype=np.float64)
                consensus = np.asarray(row["ribo"], dtype=np.float64)
                if (raw.shape != (R, consensus.size) or np.any(raw[:, -1] != 0)
                        or not np.isfinite(raw).all() or np.any(raw < 0)
                        or not np.equal(raw, np.floor(raw)).all()
                        or not np.allclose(raw.mean(axis=0), consensus, atol=1e-5, rtol=0)):
                    raise ValueError("Invalid count replicate/consensus support")
                counts[tid] = (raw[:, :-1].sum(axis=0), int(np.sum(raw)))
            if set(counts) != test_ids:
                raise ValueError("Count cohort mismatch")
            observed[d] = counts
        seen = set()
        columns = ["transcript_id", "q_bar", "H", "log_b_A", "log_b_B"]
        for row in test_rows(source / "data" / regime / "oracle.parquet", columns,
                             test_ids, id_column="transcript_id"):
            tid = str(row["transcript_id"])
            if tid not in test_ids:
                continue
            if tid in seen:
                raise ValueError("Duplicate oracle")
            seen.add(tid)
            n = len(row["q_bar"])
            q, H = vector(row["q_bar"], n), vector(row["H"], n)
            logs = [np.asarray(row[k], dtype=np.float64) for k in ("log_b_A", "log_b_B")]
            if any(x.shape != (n,) or not np.isfinite(x).all() for x in logs):
                raise ValueError("Invalid log-bias vector")
            h = [normalize(q * np.exp(x)) for x in logs]
            reconstructed_H = normalize(np.sqrt(h[0] * h[1]))
            if not np.allclose(reconstructed_H, H, atol=2e-7, rtol=2e-7):
                raise ValueError("Saved H does not reconstruct from expected shapes")
            pooled = .5 * (h[0] + h[1])
            totals = [observed[d][tid][1] for d in ("controlled_A", "controlled_B")]
            obs_arrays = [observed[d][tid][0] for d in ("controlled_A", "controlled_B")]
            if any(x.shape != (n,) for x in obs_arrays):
                raise ValueError("Count and oracle positions differ")
            observed_pool = normalize(obs_arrays[0] + obs_arrays[1])
            mus = [C * x for x in h]
            expected_total = R * (mus[0] + mus[1])
            expected_var = R * sum(mu + alpha * mu ** 2 for mu in mus)
            rec = {"regime": regime, "transcript_id": tid, "n_codons": n,
                   "total_reads_per_codon": sum(totals) / n,
                   "A_reads_per_codon_per_replica": totals[0] / (n * R),
                   "B_reads_per_codon_per_replica": totals[1] / (n * R),
                   "pooled_zero_fraction": float(np.mean(observed_pool == 0)),
                   "median_expected_pooled_count_cv": float(np.median(np.sqrt(expected_var) / expected_total))}
            for label, x, y in [("H_q", H, q), ("expected_pool_q", pooled, q),
                                ("expected_pool_H", pooled, H), ("observed_pool_q", observed_pool, q)]:
                rec.update({label + "_" + k: v for k, v in metrics(x, y, use_log=label != "observed_pool_q").items()})
            records.append(rec)
        if seen != test_ids:
            raise ValueError("Oracle cohort mismatch")
        print(f"Scored {regime}: {len(seen)} held-out transcripts", flush=True)
    summaries = []
    for regime in sorted({r["regime"] for r in records}):
        group = [r for r in records if r["regime"] == regime]
        for metric in records[0]:
            if metric in ("regime", "transcript_id", "n_codons"):
                continue
            values = np.asarray([r[metric] for r in group])
            finite = values[np.isfinite(values)]
            summaries.append({"regime": regime, "metric": metric, "n_valid": len(finite),
                              "median": float(np.median(finite)), "q10": float(np.quantile(finite, .1)),
                              "q90": float(np.quantile(finite, .9))})
    with (args.snapshot / "task_summary.csv").open(newline="") as stream:
        fitted = [r for r in csv.DictReader(stream) if r["metric"] in
                  ("gamma_gstar_rmse", "gamma_gstar_pcc", "count_mean_ratio", "count_nb_nll_raw")]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in [("per_transcript.csv", records), ("summary.csv", summaries), ("fitted_correction_summary.csv", fitted)]:
        path = args.output_dir / name
        if path.exists():
            raise FileExistsError(path)
        write_csv(path, rows)
    diagnostic = {"depth_per_dataset_replica": C, "count_replicas_per_dataset": R,
                  "nb2_alpha": alpha, "expected_total_reads_per_codon": 2 * R * C,
                  "checks": ["Saved H reproduced from noiseless dataset shapes on every test transcript.",
                             "Raw count replicates, appended zero stop, and count consensus checked.",
                             "Same fixed 1920 test transcripts in all four generator regimes."],
                  "limitations": ["Oracle arithmetic pooling is not the exact trained gamma=1 optimum under the composite objective.",
                                  "Observed pooling uses held-out counts only as an observation-noise diagnostic.",
                                  "No depth intervention or training was performed.",
                                  "Fitted correction summaries are copied from the audited nine-arm snapshot; not recomputed here."]}
    (args.output_dir / "checks.json").write_text(json.dumps(diagnostic, indent=2) + "\n")
    print(json.dumps(diagnostic, indent=2))


if __name__ == "__main__":
    main()
