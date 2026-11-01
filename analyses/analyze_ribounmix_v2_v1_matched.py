#!/usr/bin/env python3
"""Predeclared K/q recovery comparisons for the scale-only LUMI campaign.

Evaluator-only ground truth. No retraining, threshold tuning or best-readout
selection. N and every shape comparison use the historical interior mask.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from analyses.analyze_ribounmix_v2_offline_diagnostics import (
    metric_values, normalize, paired_interval, readouts)
from Utils.ribounmix_v2_source_counts import iter_selected_source_triplets
from run_ribounmix_v2_v1_matched import count_path, digest, resolve, verify, write_json

METRICS = ("pcc", "spearman", "rmse", "top10_site_recall", "local_peak_recall")
READOUT_NAMES = {"A_raw": "raw_arithmetic", "A_shape": "shape_balanced_arithmetic", "G": "geometric"}


def metric_rows(profile: np.ndarray, tid: str, truth: dict, *, depth: float, seed: int,
                arm: str, reference: str, readout: str) -> list[dict]:
    """Profile is already restricted to the common interior."""
    row = truth[tid]
    mask = np.asarray(row["profile_mask"], bool)
    result = []
    for target, column in (("K", "K"), ("q_bar", "q_bar")):
        result.append({"transcript_id": tid, "gene_id": row["gene_id"], "depth": depth,
            "seed": seed, "arm": arm, "reference": reference, "readout": readout, "target": target,
            **metric_values(profile, np.asarray(row[column], float)[mask])})
    return result


def pooling_rows(manifest: dict, truth: dict) -> list[dict]:
    result = []
    ids = set(truth)
    names = manifest["datasets"]
    lengths = {tid: len(r["K"]) for tid, r in truth.items()}
    capture = resolve(manifest["design"]["inputs"]["capture_root"])
    for depth in manifest["design"]["depths"]:
        panel = {tid: np.empty((len(names), int(np.sum(r["profile_mask"])))) for tid, r in truth.items()}
        for j, name in enumerate(names):
            for tid, _, _, consensus in iter_selected_source_triplets(count_path(capture, depth, name), ids, lengths):
                panel[tid][j] = consensus[np.asarray(truth[tid]["profile_mask"], bool)]
        for reference in ("equal", "score"):
            w = np.array([manifest["reference_weights"][str(float(depth))][reference][n] for n in names])
            for tid in sorted(truth):
                for label, profile in readouts(panel[tid], w).items():
                    if label == "G":
                        continue
                    result += metric_rows(profile, tid, truth, depth=depth, seed=-1, arm="observed_pool",
                                          reference=reference, readout=READOUT_NAMES[label])
        print(f"[analysis] observed pooling depth={depth}", flush=True)
    return result


def model_rows(root: Path, manifest: dict, task: dict, truth: dict) -> tuple[list[dict], dict]:
    path = root / "runs" / task["task_id"] / "predictions/test_predictions.parquet"
    names = manifest["datasets"]
    expected = set(names)
    # At most one fit's predictions in memory, never all fits simultaneously.
    predictions = defaultdict(dict)
    for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
        for row in batch.to_pylist():
            tid, name = row["transcript_id"], row["dataset"]
            if tid not in truth or name not in expected or name in predictions[tid]:
                raise ValueError("Unexpected/duplicate prediction row")
            predictions[tid][name] = row
    if set(predictions) != set(truth) or any(set(v) != expected for v in predictions.values()):
        raise ValueError("Incomplete prediction cohort/panel")
    weights = manifest["reference_weights"][str(task["depth"])][task["reference"]]
    w = np.array([weights[n] for n in names])
    rows, largest_geo_error, largest_product_error = [], 0.0, 0.0
    for tid in sorted(truth):
        mask = np.asarray(truth[tid]["profile_mask"], bool)
        current = [predictions[tid][name] for name in names]
        Ls, gammas, means = (np.asarray([row[key] for row in current], float) for key in ("L", "gamma", "mu"))
        if Ls.shape != (16, len(mask)) or not np.allclose(Ls, Ls[0], rtol=2e-5, atol=2e-6):
            raise ValueError("Shared output L differs across datasets or has wrong support")
        amplitudes = np.array([row["amplitude"] for row in current])[:, None]
        error = np.max(np.abs(means - amplitudes * Ls * gammas) / np.maximum(means, 1e-12))
        largest_product_error = max(largest_product_error, float(error))
        if error > 2e-5:
            raise ValueError("Exported means do not reconstruct from A*L*gamma")
        outputs = {"L": normalize(Ls[0, mask])}
        outputs.update({READOUT_NAMES[k]: v for k, v in readouts(means[:, mask], w).items()})
        largest_geo_error = max(largest_geo_error, float(np.max(np.abs(outputs["L"] - outputs["geometric"]))))
        for readout, profile in outputs.items():
            rows += metric_rows(profile, tid, truth, depth=task["depth"], seed=task["seed"],
                                arm=task["arm"], reference=task["reference"], readout=readout)
    if largest_geo_error > 2e-4:
        raise ValueError(f"Geometric readout does not agree with L: {largest_geo_error}")
    return rows, {"task_id": task["task_id"], "prediction_sha256": digest(path),
                  "max_relative_mu_reconstruction_error": largest_product_error,
                  "max_geometric_minus_L": largest_geo_error,
                  "inference_uses_observed_scale": task["scale_mode"] == "observed"}


def paired_tables(frame: pd.DataFrame, manifest: dict) -> pd.DataFrame:
    """Paired transcript differences per seed, not pseudo-independent seeds."""
    results = []
    for depth in manifest["design"]["depths"]:
        for seed in manifest["design"]["seeds"]:
            subset = frame[(frame.depth == depth) & frame.seed.isin([-1, seed])]
            for target in ("K", "q_bar"):
                data = subset[subset.target == target]

                def vector(arm, reference, readout):
                    return data[(data.arm == arm) & (data.reference == reference) & (data.readout == readout)].set_index("transcript_id")

                contrasts = []
                for ref in ("equal", "score"):
                    learned = f"v2_gamma_{ref}"
                    # Raw is predeclared primary; shape-balanced is a sensitivity,
                    # not an oracle-selected alternative to rescue a failure.
                    for readout in ("L", "raw_arithmetic", "shape_balanced_arithmetic"):
                        for pool in ("raw_arithmetic", "shape_balanced_arithmetic"):
                            contrasts.append(((learned, ref, readout), ("observed_pool", ref, pool)))
                        contrasts.append(((learned, ref, readout), ("v2_unity", "equal", "L")))
                        contrasts.append(((learned, ref, readout), (f"v1_gamma_{ref}", ref, readout)))
                    contrasts.append(((learned, ref, "raw_arithmetic"), (learned, ref, "L")))
                contrasts += [(("v2_unity", "equal", "L"), ("observed_pool", "equal", p))
                              for p in ("raw_arithmetic", "shape_balanced_arithmetic")]
                contrasts.append((("v2_unity", "equal", "L"), ("v1_unity", "equal", "L")))
                for first, second in contrasts:
                    a, b = vector(*first), vector(*second)
                    joined = a.join(b, lsuffix="_a", rsuffix="_b", how="inner").sort_index()
                    if not len(joined):
                        continue
                    if len(joined) != len(a) or len(joined) != len(b):
                        raise ValueError("Paired contrast uses mismatched cohorts")
                    if joined.gene_id_a.nunique() != len(joined) or not (joined.gene_id_a == joined.gene_id_b).all():
                        raise ValueError("Expected one matched transcript per gene")
                    for metric in METRICS:
                        delta = (joined[f"{metric}_a"] - joined[f"{metric}_b"]).to_numpy()
                        estimate, low, high, n = paired_interval(delta, draws=1000)
                        finite = delta[np.isfinite(delta)]
                        signed = -finite if metric == "rmse" else finite
                        results.append({"depth": depth, "seed": seed, "target": target,
                            "first": "/".join(first), "second": "/".join(second), "metric": metric,
                            "median_paired_difference": estimate, "ci_low": low, "ci_high": high,
                            "n_valid": n, "n_total": len(delta),
                            "fraction_first_better": float(np.mean(signed > 0)) if n else np.nan})
            print(f"[analysis] paired comparisons depth={depth} seed={seed}", flush=True)
    return pd.DataFrame(results)


def decision_rows(paired: pd.DataFrame, manifest: dict) -> pd.DataFrame:
    """Declared primary contrasts only; no selection over readouts/targets."""
    rows = []
    for depth in manifest["design"]["depths"]:
        for baseline in ("observed_pool/equal/raw_arithmetic", "v2_unity/equal/L",
                         "observed_pool/equal/shape_balanced_arithmetic"):
            selected = paired[(paired.depth == depth) & (paired.target == "K") &
                (paired.metric == "pcc") & (paired["first"] == "v2_gamma_equal/equal/raw_arithmetic") &
                (paired.second == baseline)]
            complete = selected.seed.nunique() == len(manifest["design"]["seeds"])
            supported = complete and bool((selected.ci_low > 0).all())
            rows.append({"depth": depth, "candidate": "v2_gamma_equal/equal/raw_arithmetic",
                "baseline": baseline, "endpoint": "K/Pearson", "all_seeds_present": complete,
                "positive_gene_interval_every_seed": supported,
                "interpretation": "conditional support in this saved simulator" if supported else
                    "predeclared superiority criterion not established",
                "universal_or_architecture_exclusive_claim": False})
    return pd.DataFrame(rows)


def analyze(root: Path) -> None:
    manifest = verify(root)
    missing = []
    for task in manifest["tasks"]:
        folder = root / "runs" / task["task_id"]
        path = folder / "status.json"
        if not path.exists() or json.loads(path.read_text()).get("status") != "complete":
            missing.append(task["task_id"])
            continue
        for file, expected in json.loads(path.read_text())["outputs"].items():
            if digest(folder / file) != expected:
                raise ValueError(f"Completed output changed: {folder / file}")
    if missing:
        raise RuntimeError(f"{len(missing)} unfinished fits; no complete-study claim. Resubmit the campaign. First: {missing[0]}")
    truth_path = Path(manifest["evaluation_only"]["truth_path"])
    if digest(truth_path) != manifest["evaluation_only"]["sha256"]:
        raise ValueError("Evaluator truth changed")
    test_ids = json.loads((root / "folds.json").read_text())["test"]
    truth = {r["transcript_id"]: r for r in pq.read_table(truth_path).to_pylist() if r["transcript_id"] in set(test_ids)}
    if set(truth) != set(test_ids):
        raise ValueError("Missing evaluator truth")
    for row in truth.values():
        expected = np.zeros(len(row["K"]), bool)
        expected[5:len(expected)-6] = True
        if not expected.any() or not np.array_equal(expected, row["profile_mask"]):
            raise ValueError("Evaluator mask is not the frozen [5:n-6] support")
    output = root / ("analysis_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    output.mkdir()
    rows = pooling_rows(manifest, truth)
    audits = []
    for task in manifest["tasks"]:
        current, audit = model_rows(root, manifest, task, truth)
        rows.extend(current)
        audits.append(audit)
        print(f"[analysis] {task['task_id']}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_parquet(output / "per_transcript_metrics.parquet", index=False)
    keys = ["depth", "seed", "arm", "reference", "readout", "target"]
    summaries = []
    for values, group in frame.groupby(keys, sort=True):
        for metric in METRICS:
            finite = group[metric].dropna()
            summaries.append({**dict(zip(keys, values, strict=True)), "metric": metric,
                "median": float(finite.median()), "mean": float(finite.mean()),
                "n_valid": len(finite), "n_total": len(group)})
    summary = pd.DataFrame(summaries)
    summary.to_csv(output / "summary.csv", index=False)
    paired = paired_tables(frame, manifest)
    paired.to_csv(output / "paired_differences.csv", index=False)
    decision_rows(paired, manifest).to_csv(output / "primary_decisions.csv", index=False)
    # Across-seed ranges describe initialization uncertainty without pretending
    # that three fitted predictions of the same gene are three independent genes.
    seed_summary = paired.groupby(["depth", "target", "first", "second", "metric"], sort=True).agg(
        seed_count=("seed", "nunique"), mean_seed_delta=("median_paired_difference", "mean"),
        min_seed_delta=("median_paired_difference", "min"), max_seed_delta=("median_paired_difference", "max"))
    seed_summary.to_csv(output / "across_seed_differences.csv")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    focus = summary[(summary.target == "K") & (summary.metric == "pcc") & (
        ((summary.arm.isin(["v2_unity", "v1_unity"])) & (summary.readout == "L")) |
        ((summary.arm == "v2_gamma_equal") & summary.readout.isin(["L", "raw_arithmetic", "shape_balanced_arithmetic"])) |
        ((summary.arm == "observed_pool") & (summary.reference == "equal")))]
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    labels = sorted({f"{r.arm}/{r.readout}" for r in focus.itertuples()})
    for r in focus.itertuples():
        ax.scatter(r.median, labels.index(f"{r.arm}/{r.readout}"), label=f"depth {r.depth}; seed {r.seed}", alpha=.7)
    ax.set(yticks=range(len(labels)), yticklabels=labels, xlabel="Median per-transcript Pearson with K",
           title="Matched study: all seeds shown; pooling has no training seed")
    fig.savefig(output / "K_pearson_comparison.png", dpi=160)
    plt.close(fig)
    write_json(output / "evaluation_manifest.json", {"campaign": str(root), "smoke_only": manifest["smoke_only"],
        "source_manifest_sha256": digest(root / "experiment_manifest.json"), "export_audits": audits,
        "outputs_sha256": {p.name: digest(p) for p in output.iterdir() if p.is_file()},
        "interpretation": manifest["contract"],
        "seed_summary": "Range of within-seed median paired differences; not a seed confidence interval",
        "gene_intervals": "Conditional on each fit and saved simulator; exclude seed/simulator uncertainty"})
    print(f"[analysis complete] {output}", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    analyze(parser.parse_args().run_root.resolve())
