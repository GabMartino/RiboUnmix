#!/usr/bin/env python3
"""Recompute sampled kinetic scores from raw files and check prior occupancy results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]


def reference_ranks(values: np.ndarray) -> np.ndarray:
    """Independent scalar implementation of the documented numerical tie rule."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    result = np.empty(len(values))
    start = 0
    while start < len(order):
        end = start+1
        while end < len(order) and values[order[end]]-values[order[end-1]] <= 1e-12:
            end += 1
        result[order[start:end]] = (start+end-1)/2+1
        start = end
    return result


def verify(output: Path) -> None:
    manifest = json.loads((output / "manifest.json").read_text())
    if manifest["status"] != "completed" or manifest["smoke_only"]:
        raise ValueError("Requires a completed full analysis")
    data = Path(manifest["data_root"])
    all_ids = pq.read_table(data / "biological_references.parquet", columns=["transcript_id"]).column(0).to_pylist()
    ids = sorted(np.random.default_rng(20261012).choice(all_ids, size=12, replace=False).tolist())
    selection = [("transcript_id", "in", ids)]
    references = {row["transcript_id"]: row for row in pq.read_table(data / "biological_references.parquet", filters=selection).to_pylist()}
    kinetics = {row["transcript_id"]: np.asarray(row["rib_profile"]) for row in pq.read_table(
        data / "artificial_ground_truth_kinetics_target_mean_one.parquet", filters=selection).to_pylist()}
    saved = pd.read_parquet(output / "per_transcript.parquet", filters=selection)
    pools = json.loads((output / "pools.json").read_text())
    sources = json.loads((data / "manifest.json").read_text())["datasets"]
    max_error = 0.
    checked = 0
    for exposure in (0.25, 2., 20.):
        label = "exposure_" + f"{exposure:g}".replace(".", "p")
        raw = {}
        for name in sources:
            rows = pq.read_table(data / label / f"{name}_psite_counts_{label}.parquet", filters=selection).to_pylist()
            raw[name] = {}
            for row in rows:
                if row["sample"].endswith("rep1") or row["sample"].endswith("rep2"):
                    raw[name].setdefault(row["transcript_id"], []).append(np.asarray(row["rib_profile"]))
        for tid in ids:
            mask = np.asarray(references[tid]["complete_fragment_mask"], dtype=bool)
            truth = kinetics[tid][mask]
            truth /= truth.mean()
            for pool in pools:
                library_means = np.stack([np.stack(raw[sources[j]][tid]).sum(axis=0)/2 for j in pool["indices"]])
                arithmetic = library_means.sum(axis=0)/len(pool["indices"])
                # Alternate log1p expression verifies the pseudocount units.
                geometric = .5 * np.exp(np.log1p(2*library_means).sum(axis=0)/len(pool["indices"]))
                for name, prediction in [("arithmetic", arithmetic), ("arithmetic_pc0.5", arithmetic+.5),
                                         ("geometric_pc0.5", geometric)]:
                    prediction = prediction[mask]
                    prediction = prediction/prediction.mean() if prediction.mean() > 0 else np.ones_like(prediction)
                    values = {"k_rmse": np.sqrt(np.mean((prediction-truth)**2)),
                              "k_pcc": pearsonr(prediction, truth).statistic,
                              "k_spearman": pearsonr(reference_ranks(prediction), reference_ranks(truth)).statistic}
                    match = saved[(saved.transcript_id == tid) & (saved.exposure == exposure)
                                  & (saved.pool == pool["key"]) & (saved.domain == "interior") & (saved.method == name)]
                    if len(match) != 1:
                        raise ValueError("Missing or duplicated estimator record")
                    for metric, value in values.items():
                        recorded = float(match.iloc[0][metric])
                        np.testing.assert_allclose(recorded, value, atol=2e-12, rtol=0, equal_nan=True,
                            err_msg=f"{tid}, exposure={exposure}, pool={pool['key']}, method={name}, metric={metric}")
                        if np.isfinite(value):
                            max_error = max(max_error, abs(recorded-value))
                        checked += 1
    # Orthogonal regression check: previous analysis targets q, not K. Its
    # independently implemented raw arithmetic correlations must still agree.
    historical = ROOT / "results/synthetic_tasep_capture_pooling_20261010"
    historical_cells = 0
    if (historical / "summary.csv").exists():
        old_checks = json.loads((historical / "checks.json").read_text())
        if old_checks["data_manifest_sha256"] != manifest["data_manifest_sha256"]:
            raise ValueError("Historical comparison uses a different dataset manifest")
        old = pd.read_csv(historical / "summary.csv")
        new = pd.read_csv(output / "summary.csv")
        subset = new[(new.cohort == "all") & (new.domain == "interior") & (new.method == "arithmetic")
                     & new.metric.isin(["q_pcc", "q_spearman"])]
        for _, row in subset.iterrows():
            match = old[(old.cohort == "all") & (old.domain == "complete_fragment")
                        & (old.method == "raw_arithmetic") & (old.group == row.pool)
                        & (old.layer == row.layer) & (old.incoming_exposure == row.exposure)
                        & (old.metric == row.metric.removeprefix("q_"))]
            if len(match) != 1:
                raise ValueError("Historical summary alignment failed")
            for statistic in ("mean", "median", "n_total", "n_defined"):
                np.testing.assert_allclose(float(match.iloc[0][statistic]), float(row[statistic]), atol=2e-12, rtol=0)
                historical_cells += 1
    result = {"passed": True, "sampled_transcript_ids": ids, "independent_raw_data_metric_checks": checked,
              "maximum_absolute_metric_difference": max_error, "historical_occupancy_summary_cells_checked": historical_cells}
    (output / "verification.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", type=Path, required=True)
    verify(parser.parse_args().analysis_dir.resolve())
