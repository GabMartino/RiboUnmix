#!/usr/bin/env python3
"""Independent bounded verification of saved pooling metrics and motif means.

Does not import the main analyzer, its pooling code or its metric code. Uses
SciPy's scalar correlations, raw replica vectors (not their saved mean), and
an independent fixed-fragment/end-motif formula for mechanism 1.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.special import expit
from scipy.stats import pearsonr, spearmanr
import yaml


def verify(data: Path, analysis: Path, destination: Path, n: int) -> dict:
    if destination.exists():
        raise FileExistsError(destination)
    references = {}
    for batch in pq.ParquetFile(data / "biological_references.parquet").iter_batches(batch_size=32):
        for row in batch.to_pylist():
            if len(references) == n:
                break
            references[row["transcript_id"]] = row
        if len(references) == n:
            break
    datasets = json.loads((data / "manifest.json").read_text())["datasets"]
    incoming = max(json.loads((data / "manifest.json").read_text())["exposures"])
    label = "exposure_" + format(incoming, ".12g").replace(".", "p")
    observed = {tid: [] for tid in references}
    for dataset in datasets:
        path = data / label / f"{dataset}_psite_counts_{label}.parquet"
        found = set()
        for batch in pq.ParquetFile(path).iter_batches(batch_size=96):
            rows = batch.to_pylist()
            for j in range(0, len(rows), 3):
                a, b, saved = rows[j:j+3]
                tid = a["transcript_id"]
                if tid not in references:
                    continue
                assert a["transcript_id"] == b["transcript_id"] == saved["transcript_id"]
                means = (np.array(a["rib_profile"]) + np.array(b["rib_profile"])) / 2
                np.testing.assert_array_equal(means, saved["rib_profile"])
                observed[tid].append(means)
                found.add(tid)
            if found == set(references):
                break
        assert found == set(references)
    cd = yaml.safe_load((data / "capture_design.yaml").read_text())
    coefficients = json.loads((data / "bias_profile/coefficients.json").read_text())
    sequence_path = Path.cwd() / cd["inputs"]["sequences"]
    sequences = {}
    for batch in pq.ParquetFile(sequence_path).iter_batches(batch_size=64):
        for row in batch.to_pylist():
            if row["transcript_id"] in references:
                sequences[row["transcript_id"]] = "".join(row["codons"][:-1])
        if len(sequences) == len(references):
            break
    memberships = {"unbiased": [0], "proposal1_end_motifs/family_A": [1, 2],
                   "proposal1_end_motifs/all4": [1, 2, 3, 4],
                   "cross_bias/all16": list(range(1, 17))}
    frame = pq.read_table(analysis / "per_transcript.parquet", filters=[
        ("transcript_id", "in", list(references)), ("domain", "=", "complete_fragment"),
        ("group", "in", list(memberships)), ("method", "=", "raw_arithmetic")]).to_pandas()
    max_errors = {name: 0. for name in ["pcc", "spearman", "rmse", "top10_recall"]}
    comparisons = expected_comparisons = 0
    for tid, row in references.items():
        q = np.array([row["q_rep1"], row["q_rep2"]])
        qbar = (q[0] + q[1]) / 2
        np.testing.assert_array_equal(qbar, row["q_bar"])
        mask = np.asarray(row["complete_fragment_mask"])
        dna = sequences[tid]
        u, v = cd["fixed_boundary"]
        m5 = np.asarray(coefficients["theta5"])
        m3 = np.asarray(coefficients["theta3"])
        symbols = {base: index for index, base in enumerate("ACGT")}
        def encode(text):
            answer = 0
            for base in text:
                answer = 4 * answer + symbols[base]
            return answer
        baseline = expit(cd["retention"]["eta_5prime"]) * expit(cd["retention"]["eta_3prime"])
        capture = np.full((4, len(qbar)), baseline)
        for position in np.flatnonzero(mask):
            fragment = dna[3*position-u:3*position+3+v]
            assert len(fragment) == u+3+v
            k = cd["motif_length"]
            left, right = encode(fragment[:k]), encode(fragment[-k:])
            for d in range(4):
                capture[d, position] = expit(cd["retention"]["eta_5prime"] + cd["strength"]*m5[d, left]) * expit(cd["retention"]["eta_3prime"] + cd["strength"]*m3[d, right])
        for group, layer in itertools.product(memberships, ["counts", "expected"]):
            selected = frame[(frame.transcript_id == tid) & (frame.group == group) & (frame.layer == layer)]
            if layer == "counts":
                selected = selected[selected.incoming_exposure == incoming]
                prediction = np.stack(observed[tid])[memberships[group]].sum(axis=0) / len(memberships[group])
            elif group == "cross_bias/all16":
                continue  # Independent formula covers the fixed-end construction.
            elif group == "unbiased":
                prediction = qbar
            else:
                ds = [d-1 for d in memberships[group]]
                # Average the two biological captured means explicitly, not by
                # assuming the pooling identity implemented in the analyzer.
                prediction = (q[0][None, :] * capture[ds] + q[1][None, :] * capture[ds]).sum(axis=0) / (2*len(ds))
                expected_comparisons += 1
            assert len(selected) == 1
            predicted, truth = prediction[mask], qbar[mask]
            if len(truth) < 2:
                continue
            true_sites = truth > np.quantile(truth, .9)
            pred_sites = predicted > np.quantile(predicted, .9)
            values = {"pcc": pearsonr(predicted, truth).statistic,
                      "spearman": spearmanr(predicted, truth).statistic,
                      "rmse": np.sqrt(np.mean((predicted/predicted.mean() - truth/truth.mean()) ** 2)),
                      "top10_recall": (pred_sites & true_sites).sum()/true_sites.sum() if true_sites.any() else np.nan}
            for metric, value in values.items():
                np.testing.assert_allclose(selected.iloc[0][metric], value, atol=1e-12, rtol=0, equal_nan=True)
                if np.isfinite(value):
                    max_errors[metric] = max(max_errors[metric], abs(float(selected.iloc[0][metric])-float(value)))
            comparisons += 1
    result = {"scope": "First N biological-reference IDs; independent scalar metrics and mechanism-1 end-motif means only",
              "transcripts": len(references), "saved_high_exposure_tables_checked": len(datasets),
              "metric_profile_comparisons": comparisons,
              "independently_reconstructed_capture_mean_profiles": expected_comparisons,
              "maximum_absolute_metric_differences": max_errors, "tolerance": 1e-12,
              "non_claims": "Not an independent reimplementation of the other three capture mechanisms or all 19,290 transcripts"}
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("Datasets/Synthetic_tasep_capture_data"))
    parser.add_argument("--analysis-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transcripts", type=int, default=100)
    args = parser.parse_args()
    if args.transcripts < 1:
        parser.error("--transcripts must be positive")
    verify(args.data_root.resolve(), args.analysis_dir.resolve(), args.output.resolve(), args.transcripts)
