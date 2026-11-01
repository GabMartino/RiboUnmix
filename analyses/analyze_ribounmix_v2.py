#!/usr/bin/env python3
"""Summarize completed v2 fits and paired biological/technical recovery."""
from __future__ import annotations

import argparse
from collections import defaultdict
import html
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def pcc(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def normalized(a):
    a = np.asarray(a, dtype=float)
    if not np.isfinite(a).all() or np.any(a <= 0):
        raise ValueError("Expected positive finite profile")
    return a / a.mean()


def recovery(task, root, encoding):
    oracle = {r["transcript_id"]: r for r in pq.read_table(root / "oracles" / f"{task['panel']}.parquet").to_pylist()}
    groups = defaultdict(list)
    prediction = Path(task["root"]) / "predictions/test_predictions.parquet"
    for batch in pq.ParquetFile(prediction).iter_batches(batch_size=64):
        for row in batch.to_pylist():
            if row.get("formulation") == "relative_only_v2_20261010":
                raise ValueError("This analyzer is for historical v2 outputs. Use "
                                 "analyses/analyze_ribounmix_v2_tasep_quality.py for the "
                                 "new relative-only TASEP quality-score campaign.")
            groups[row["transcript_id"]].append(row)
    if set(groups) != set(oracle):
        raise ValueError("V2 prediction cohort differs from its prepared oracle")
    rows = []
    inverse = {int(v): k for k, v in encoding.items()}
    for tid, cells in groups.items():
        truth = oracle[tid]
        mask = np.asarray(truth["profile_mask"], dtype=bool)
        k, h = normalized(np.asarray(truth["K"])[mask]), normalized(np.asarray(truth["H"])[mask])
        if sorted(inverse[c["dataset_id"]] for c in cells) != sorted(task["datasets"]):
            raise ValueError("Missing/duplicated test library")
        l = None
        relative_errors, shared_errors, total_errors = [], [], []
        for cell in cells:
            if cell["profile_mask"] != truth["profile_mask"] or cell["codon_ids"] != truth["codon_ids"]:
                raise ValueError("Prediction/oracle coordinates differ")
            current = normalized(np.asarray(cell["L_bio"])[mask])
            if l is not None and not np.allclose(l, current, rtol=2e-5, atol=2e-5):
                raise ValueError("Biological output depends on library")
            l = current
            # Entry j predicts replica 1-j after calibration on replica j.
            totals = np.asarray(cell["predicted_totals_crossreplica"], dtype=float)
            observed = np.asarray(cell["observed_totals"], dtype=float)[::-1]
            total_errors.extend((totals - observed) ** 2)
            library = task["datasets"].index(inverse[cell["dataset_id"]])
            if task["arm"] != "known_capture":
                relative = np.asarray(cell["log_gamma_relative"])[mask]
                reference = np.asarray(truth["log_gamma_relative"])[library, mask]
                relative_errors.append(np.mean((relative - reference) ** 2))
                shared_errors.append(np.mean((np.asarray(cell["log_gamma_shared"])[mask] - np.asarray(truth["log_gamma_shared"])[mask]) ** 2))
        rows.append({"task_id": task["task_id"], "stage": task["stage"], "panel": task["panel"], "arm": task["arm"], "depth": task["depth"],
                     "transcript_id": tid, "gene_id": truth["gene_id"], "pcc_L_K": pcc(l, k), "rmse_L_K": float(np.sqrt(np.mean((l-k)**2))),
                     "pcc_L_H": pcc(l, h), "rmse_L_H": float(np.sqrt(np.mean((l-h)**2))),
                     "rmse_log_gamma_relative": float(np.sqrt(np.mean(relative_errors))) if relative_errors else np.nan,
                     "rmse_log_gamma_shared": float(np.sqrt(np.mean(shared_errors))) if shared_errors else np.nan,
                     "rmse_crossreplica_total": float(np.sqrt(np.mean(total_errors))),
                     "nb_reconstruction": np.mean([c["nb_reconstruction"] for c in cells]),
                     "nb_crossreplica": np.mean([c["nb_crossreplica"] for c in cells])})
    return pd.DataFrame(rows)


def paired_gene_interval(a, b, metric, draws=1000):
    joined = a[["transcript_id", "gene_id", metric]].merge(b[["transcript_id", metric]], on="transcript_id", suffixes=("_a", "_b"), validate="one_to_one")
    difference = joined[f"{metric}_a"].to_numpy() - joined[f"{metric}_b"].to_numpy()
    keep = np.isfinite(difference)
    joined, difference = joined.loc[keep], difference[keep]
    genes = list(dict.fromkeys(joined["gene_id"]))
    if not genes:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(42)
    n_genes = len(genes)
    if n_genes == len(difference):
        bootstrap = [np.median(difference[rng.integers(n_genes, size=n_genes)]) for _ in range(draws)]
    else:
        gene_arr = joined["gene_id"].to_numpy()
        values = [difference[gene_arr == gene] for gene in genes]
        bootstrap = [np.median(np.concatenate([values[i] for i in rng.integers(n_genes, size=n_genes)])) for _ in range(draws)]
    lo, hi = np.quantile(bootstrap, [.025, .975])
    return float(np.median(difference)), float(lo), float(hi)


def paired_comparisons(combined: pd.DataFrame, design: dict) -> pd.DataFrame:
    """Compare matched arms, including loss arms against reused NB-only fits."""
    contrasts = []
    loss_baselines = design["stages"].get("loss", {}).get("nb_only_baselines", {})
    for (panel, depth), group in combined.groupby(["panel", "depth"]):
        pairs = [("relative_gamma", "gamma_unity"),
                 ("relative_gamma", "normalized_reference"),
                 ("shared_gamma", "gamma_unity"),
                 ("shared_gamma", "relative_gamma"),
                 ("predicted_gamma", "predicted_unity")]
        if panel in loss_baselines:
            pairs.extend((arm, loss_baselines[panel])
                         for arm in design["stages"]["loss"]["arms"])
        for learned, baseline in pairs:
            a, b = group[group.arm == learned], group[group.arm == baseline]
            if a.empty or b.empty:
                continue
            for metric in ("pcc_L_K", "rmse_L_K", "rmse_log_gamma_relative",
                           "rmse_log_gamma_shared", "nb_crossreplica"):
                estimate, lo, hi = paired_gene_interval(a, b, metric)
                contrasts.append({"panel": panel, "depth": depth,
                                  "comparison": f"{learned} - {baseline}", "metric": metric,
                                  "median_paired_difference": estimate,
                                  "ci95_lower": lo, "ci95_upper": hi})
    return pd.DataFrame(contrasts)


def analyze(root: Path):
    plan = json.loads((root / "experiment_manifest.json").read_text())
    destination = root / "analysis"
    destination.mkdir(exist_ok=True)
    frames, status = [], []
    for task in plan["tasks"]:
        path = Path(task["root"]) / "execution_status.json"
        state = json.loads(path.read_text()) if path.exists() else {"status": "not_started"}
        status.append({"index": task["index"], "stage": task["stage"], "panel": task["panel"], "arm": task["arm"], "depth": task["depth"], "status": state["status"]})
        if state["status"] == "complete":
            frames.append(recovery(task, root, plan["encoding"]))
    status_frame = pd.DataFrame(status)
    status_frame.to_csv(destination / "status.csv", index=False)
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not combined.empty:
        combined.to_csv(destination / "per_transcript_metrics.csv", index=False)
        keys = ["task_id", "stage", "panel", "arm", "depth"]
        metrics = [c for c in combined if c.startswith(("pcc_", "rmse_", "nb_"))]
        summary = combined.groupby(keys, sort=False)[metrics].median().reset_index()
        summary.to_csv(destination / "summary.csv", index=False)
        contrast_frame = paired_comparisons(combined, plan["design"])
    else:
        summary = pd.DataFrame()
        contrast_frame = pd.DataFrame()
    contrast_frame.to_csv(destination / "paired_contrasts.csv", index=False)
    style = "body{font:16px/1.6 system-ui;background:#f2f5f8;color:#182b40;margin:0}main{max-width:1450px;margin:35px auto;background:white;padding:30px;border-radius:14px}h1{color:#163a57}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:9px;border-bottom:1px solid #dbe4ec;text-align:left}th{background:#eaf1f5}.scroll{overflow:auto}.note{padding:15px;background:#eaf5f1;border-left:4px solid #188675}"
    table = lambda frame: '<div class="scroll">' + (frame.to_html(index=False, float_format=lambda v: f"{v:.4f}", na_rep="—") if not frame.empty else "<p>No completed fits.</p>") + "</div>"
    audit = html.escape(json.dumps(plan["feature_audits"], indent=2))
    document = f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RiboUnmix v2 results</title><style>{style}</style><main><h1>RiboUnmix v2 experiment report</h1>'
    document += f'<p class="note">{"SMOKE VERIFICATION ONLY: these fits are not scientific results." if plan["smoke_only"] else "Single seed 42; fixed gene-disjoint folds. Counts are scored against the other replica when amplitude is calibrated."}</p>'
    document += '<h2>Recovery and observation results</h2><p>Values are medians across transcripts. RMSE compares profiles normalized on the same valid positions. Known capture is supplied, so technical-recovery columns are omitted for that oracle.</p>' + table(summary)
    document += '<h2>Paired comparisons</h2><p>Differences follow the displayed arm-minus-baseline order. Positive PCC and negative error/NB differences favor the first arm. Loss and dispersion arms use their matched NB-only baseline, without duplicate training. The 95% percentile intervals resample genes, conditional on these fitted models.</p>' + table(contrast_frame)
    document += '<h2>Experiment status</h2>' + table(status_frame)
    document += '<h2>Training-feature audits</h2><p>Separated controls require joint rank four. The overlap control deliberately repeats a biological feature in the technical family. Rank is checked on training sequences.</p><pre>' + audit + '</pre></main></html>'
    (destination / "report.html").write_text(document)
    print(f"[v2 report] {len(frames)}/{len(plan['tasks'])} completed fits -> {destination / 'report.html'}", flush=True)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.run_root.resolve())
