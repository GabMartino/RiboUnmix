#!/usr/bin/env python3
"""Finish the diagnostic interpretation and investigate historical pooling ties.

This second offline stage preserves numerical results, reconstructs the original
sequential pooling calculation for the worst discrepant example of each metric
group, and records its command/input/output hashes in the provenance manifest.
No fitted prediction or historical campaign artifact is written.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from analyses.analyze_ribounmix_v2_offline_diagnostics import digest, local_path, paired_interval, readouts
from analyses.analyze_ribounmix_v2_tasep_quality import profile_metrics
from analyses.report_ribounmix_v2_offline_diagnostics import LABELS, pretty, render, table
from Utils.ribounmix_v2_source_counts import iter_selected_source_triplets


def investigate_roundoff(out: Path, snapshot: Path) -> pd.DataFrame:
    """Trace discrepant secondary metrics to ulp-scale changes without retieing."""
    manifest = json.loads((snapshot / "experiment_manifest.json").read_text())
    tasks = [t for t in manifest["tasks"] if t["depth"] == 20 and t["kind"] == "pooling"]
    references = pd.read_parquet(out / "reference_recovery.parquet")
    probes = []
    for task in tasks:
        historical = pd.read_csv(snapshot / "runs" / task["task_id"] / "pooling_metrics.csv")
        weight = "uniform" if task["arm"] == "pool_equal" else "score"
        for suffix, method in (("", "A_raw"), ("_shape_balanced", "A_shape")):
            old = historical[historical.arm == task["arm"]+suffix].set_index("transcript_id")
            for target, old_target in (("K", "K"), ("q_bar", "qhat")):
                new = references[(references.panel == task["panel"]) & (references.source == "observed")
                                 & (references.weighting == weight) & (references.readout == method)
                                 & (references.target == target)].set_index("transcript_id").reindex(old.index)
                for metric in ("pcc", "spearman", "rmse", "top10_site_recall", "local_peak_recall"):
                    error = (new[metric]-old[f"{metric}_L_{old_target}"]).abs()
                    if error.max() <= 1e-10:
                        continue
                    tid = error.idxmax()
                    probes.append({"task_id": task["task_id"], "transcript_id": tid, "panel": task["panel"],
                                   "weighting": weight, "readout": method, "target": target, "metric": metric,
                                   "historical_metric": float(old.loc[tid, f"{metric}_L_{old_target}"]),
                                   "diagnostic_metric": float(new.loc[tid, metric]),
                                   "affected_transcripts_in_group": int((error > 1e-10).sum())})
    if not probes:
        return pd.DataFrame()
    ids = {r["transcript_id"] for r in probes}
    truth = {r["transcript_id"]: r for r in pq.read_table(snapshot / "evaluation_truth.parquet",
             filters=[("transcript_id", "in", sorted(ids))]).to_pylist()}
    full_task = next(t for t in tasks if t["panel"] == "all_sixteen")
    config = yaml.safe_load((snapshot / "runs" / full_task["task_id"] / "config.yaml").read_text())
    means = {tid: {} for tid in ids}
    for name, path in config["dataset_config"]["dataset_path"].items():
        for tid, _, _, value in iter_selected_source_triplets(local_path(path), ids, {t: len(truth[t]["K"]) for t in ids}):
            means[tid][name] = np.asarray(value, dtype=float)
    for probe in probes:
        task = next(t for t in tasks if t["task_id"] == probe["task_id"])
        tid = probe["transcript_id"]
        mask = np.asarray(truth[tid]["profile_mask"], bool)
        raw = np.zeros(len(mask))
        shape = np.zeros(len(mask))
        for name in task["datasets"]:
            value = means[tid][name]
            weight = task["reference_weights"][name]
            raw += weight * value
            mean = value[mask].mean()
            shape += weight * (value/mean if mean > 0 else np.zeros_like(value))
        historical_profile = (raw if probe["readout"] == "A_raw" else shape)[mask]
        diagnostic_profile = readouts(np.stack([means[tid][name][mask] for name in task["datasets"]]),
                                     np.array([task["reference_weights"][name] for name in task["datasets"]]))[probe["readout"]]
        target = np.asarray(truth[tid][probe["target"]])[mask]
        historical_metric = profile_metrics(historical_profile, target)[probe["metric"]]
        diagnostic_metric = profile_metrics(diagnostic_profile, target)[probe["metric"]]
        x = historical_profile/historical_profile.mean()
        y = diagnostic_profile/diagnostic_profile.mean()
        probe.update(historical_reproduced=historical_metric, diagnostic_reproduced=diagnostic_metric,
                     historical_reproduction_abs_error=abs(historical_metric-probe["historical_metric"]),
                     diagnostic_reproduction_abs_error=abs(diagnostic_metric-probe["diagnostic_metric"]),
                     normalized_profile_max_abs_change=float(np.max(abs(x-y))),
                     historical_unique_values=len(np.unique(x)), diagnostic_unique_values=len(np.unique(y)),
                     interior_positions=len(x),
                     explanation="float64 summation/normalization rounding changes exact ties; historical ordered sum reproduced; no retieing or pseudocount correction")
    result = pd.DataFrame(probes)
    if (result.historical_reproduction_abs_error.max() > 1e-12
            or result.diagnostic_reproduction_abs_error.max() > 1e-12
            or result.normalized_profile_max_abs_change.max() > 1e-12):
        raise ValueError("Historical disagreement is not fully explained by summation/normalization roundoff")
    result.to_csv(out / "historical_roundoff_investigation.csv", index=False)
    return result


def reviewed_findings(out: Path, roundoff: pd.DataFrame) -> str:
    pairs = pd.read_csv(out / "paired_recovery_differences.csv")
    summary = pd.read_csv(out / "recovery_summary.csv")
    contrasts = pd.read_csv(out / "paired_contrast_differences.csv")
    agreement = pd.read_csv(out / "fitted_noiseless_summary.csv")
    source = pd.read_csv(out / "execution_code_verification.csv")
    models = pairs[(pairs.source == "fitted") & (pairs.target == "K") & (pairs.metric == "pcc")]
    reference = models[(models.readout == "L") & (models.baseline == "learned_equal_L")]
    gamma = models[(models.readout == "L") & (models.baseline == "matched_unity")]
    arithmetic = models[(models.weighting == "native") & models.readout.isin(["A_shape", "A_raw"])
                        & (models.baseline == "original_L")]
    unity = models[(models.weighting == "native") & models.readout.isin(["A_shape", "A_raw"])
                  & (models.baseline == "matched_unity")]
    unity_rmse = pairs[(pairs.source == "fitted") & (pairs.target == "K") & (pairs.metric == "rmse")
                       & (pairs.weighting == "native") & pairs.readout.isin(["A_shape", "A_raw"])
                       & (pairs.baseline == "matched_unity")]
    oracle = pairs[(pairs.source == "noiseless") & (pairs.baseline == "same_weights_G")]
    noise_pcc = oracle[oracle.metric == "pcc"]
    noise_rmse = oracle[oracle.metric == "rmse"]
    technical = contrasts[(contrasts.stratum == "all") & (contrasts.arm != "predicted_unity")]
    all16_reference = reference[reference.panel == "all_sixteen"].iloc[0]
    # Keep normalization and target explicit; no test-optimized reference choice.
    selected = summary[(summary.panel == "all_sixteen") & (summary.metric == "pcc") &
                       (((summary.source == "fitted") & ((summary.weighting == "native") | (summary.readout == "L")))
                        | (summary.source == "noiseless"))]
    selected = selected[["source", "arm", "weighting", "readout", "target", "median"]]
    lines = ["## Scientific review of the completed diagnostics\n",
             "These answers use paired gene differences; marginal medians below are descriptive landmarks, not substitutes for the paired estimates.\n",
             "**1. Does reference weighting explain the negative gamma ablation?**\n",
             table(pretty(reference), ["panel", "median_paired_difference", "ci_low", "ci_high"]),
             "The preceding rows are learned score-reference minus learned equal-reference, holding the configured objective and architecture fixed. "
             f"Both reference conventions remain below gamma = 1 in {int((gamma.ci_high < 0).sum())}/{len(gamma)} available learned-versus-unity comparisons. "
             "Weighting explains the part measured by the equal/score contrast; the residual equal-reference/unity deficit cannot be attributed to score weighting. "
             "A statistically resolved but small weighting effect should not be confused with explanation of the full negative ablation.\n",
             (f"For All 16, score weighting changes learned K Pearson by a median paired **{all16_reference.median_paired_difference:+.6f}** "
              f"[{all16_reference.ci_low:+.6f}, {all16_reference.ci_high:+.6f}]. "
              + ("It mitigates the negative gamma ablation; it does not create it.\n" if all16_reference.ci_low > 0
                 else "Its direction and residual unity gap should be read separately.\n")),
             "**2. Does arithmetic post-processing improve the already fitted shared output?**\n",
             f"At native weights, arithmetic improves K Pearson in {int((arithmetic.ci_low > 0).sum())}/{len(arithmetic)} comparisons "
             f"and worsens it in {int((arithmetic.ci_high < 0).sum())}/{len(arithmetic)}. "
             f"Against gamma = 1, {int((unity.ci_low > 0).sum())}/{len(unity)} are better and {int((unity.ci_high < 0).sum())}/{len(unity)} are worse "
             "with intervals wholly away from zero. These outcomes refer to the already fitted means; they say nothing by themselves about training with an arithmetic constraint.\n",
             "Amplitude is a multiplicative count scale: A is not constrained to equal the profile mean or total, because L gamma need not have arithmetic mean one. "
             "Mass conservation is disabled. A_raw retains fitted relative amplitudes across settings; A_shape removes each setting's scalar amplitude "
             "before combining shapes. Both average predicted replica means before dataset aggregation.\n",
             table(pretty(unity), ["panel", "arm", "readout", "median_paired_difference", "ci_low", "ci_high"]),
             f"Shape RMSE must be assessed separately: {int((unity_rmse.ci_high < 0).sum())}/{len(unity_rmse)} native arithmetic readouts "
             f"improve over unity and {int((unity_rmse.ci_low > 0).sum())}/{len(unity_rmse)} worsen it with intervals wholly away from zero. "
             "A Pearson deficit can coexist with a shape-RMSE gain because mean-one RMSE also penalizes shape variance mismatch. "
             "The following are paired RMSE differences (negative favors arithmetic):\n",
             table(pretty(unity_rmse), ["panel", "arm", "readout", "median_paired_difference", "ci_low", "ci_high"]),
             "**3. Is arithmetic superior with noiseless profiles?**\n",
             f"Pearson favors arithmetic in {int((noise_pcc.ci_low > 0).sum())}/{len(noise_pcc)} comparisons; "
             f"shape RMSE favors arithmetic in {int((noise_rmse.ci_high < 0).sum())}/{len(noise_rmse)}. "
             "Both normalize on the same interior mask. The size of the gain depends on weighting, panel, biological target, "
             "and whether normalization occurs before or after dataset pooling. These finite findings do not establish an arithmetic-mean theorem.\n",
             table(selected),
             "**4. Does learned gamma recover relative technical effects?**\n",
             f"Yes for {int((technical.ci_high < 0).sum())}/{len(technical)} verified fits: their within-transcript mean pairwise "
             "log-RMSE is lower than the zero-contrast baseline, with intervals wholly below zero. This removes common biology and scalar amplitudes; "
             "it cannot certify recovery of their absolute levels or of a dataset-shared positional bias.\n",
             "**5. Supported explanation and remaining alternatives.**\n",
             "The noiseless calculation measures distortion due to the aggregation convention, while the fitted/noiseless agreement table measures additional "
             "profile-fitting discrepancy. Relative-effect recovery and count-loss improvement can coexist with poor recovery of the shared target, "
             "because dataset-shared capture survives all pairwise contrasts. Conversely, a learned shared output may be closer to K than its noiseless reference "
             "because sequence prediction need not reproduce each saved biological realization. This is why those references must not be called ceilings. "
             "Reference weighting, normalization order, and fitted-profile error must be assessed separately, as above. "
             "The smallest next control is the frozen-profile oracle capture correction described in the main report, on validation data; "
             "a fixed-true-relative-capture training control would then distinguish joint-fitting tradeoffs from unavoidable shared-capture ambiguity. "
             "No such new experiment was run.\n",
             "### Historical metric discrepancy investigation\n"]
    if len(roundoff):
        lines.append(f"All {len(roundoff)} discrepant secondary-metric groups were probed at their largest-error transcript. "
                     f"The original ordered pooling calculation reproduces their stored metrics to a maximum absolute error of "
                     f"{roundoff.historical_reproduction_abs_error.max():.3g}. The alternative matrix-sum calculation reproduces the "
                     f"new values, while the normalized profiles differ by at most {roundoff.normalized_profile_max_abs_change.max():.3g}. "
                     "This is floating-point summation/normalization sensitivity at exact or near ties, affecting average ranks, cutoff membership, "
                     "and local-maximum identity. It is not a cohort/mask change. Pearson and shape RMSE remain equal to numerical precision. "
                     "No historical metric was repaired, no tolerant ranking convention was introduced, and both versions remain available. "
                     "See historical_roundoff_investigation.csv for the reproduced values, affected counts, and profile residuals.\n")
    changed = source.loc[~source.matches, ["path", "recorded_sha256", "current_sha256"]].drop_duplicates()
    lines.extend(["### Implementation provenance limitation\n",
                  "Every arm records the same execution hash for each code file, so there is no recorded between-arm code-version difference. "
                  "The current core v2 model, parent centering implementation, fixed-alpha arithmetic and direct source-count reader match their execution hashes. "
                  "Four local files have changed since execution (listed below). Frozen configurations, model-export identities and reconstructed NB losses "
                  "support the conventions used here, but an exact historical source checkout for these changed files was not recovered. "
                  "This limits claims of byte-for-byte historical software reproduction; it does not convert the analysis into a different campaign.\n",
                  table(changed, ["path", "recorded_sha256", "current_sha256"])])
    return "\n".join(lines)


def compare_reweighting_with_refit(out: Path) -> pd.DataFrame:
    """Use the already declared B readouts to separate reweighting from refitting."""
    frame = pd.read_parquet(out / "per_transcript_recovery.parquet")
    frame = frame[frame.source == "fitted"]
    records = []
    for panel, values in frame.groupby("panel"):
        for fitted_arm, weighting, comparison_arm in (
                ("predicted_gamma_equal", "score", "predicted_gamma_score"),
                ("predicted_gamma_score", "uniform", "predicted_gamma_equal")):
            a = values[(values.arm == fitted_arm) & (values.weighting == weighting) & (values.readout == "G")]
            b = values[(values.arm == comparison_arm) & (values.readout == "L")]
            if a.empty or b.empty:
                continue
            for target in ("K", "q_bar"):
                left = a[a.target == target].set_index("transcript_id").sort_index()
                right = b[b.target == target].set_index("transcript_id").reindex(left.index)
                if not np.array_equal(left.gene_id, right.gene_id) or not left.gene_id.is_unique:
                    raise ValueError("Reweighting/refit cohort mismatch")
                for metric in ("pcc", "rmse"):
                    estimate, low, high, count = paired_interval((left[metric]-right[metric]).to_numpy())
                    records.append({"panel": panel, "fitted_arm": fitted_arm, "readout_weights": weighting,
                                    "refitted_reference_arm": comparison_arm, "target": target, "metric": metric,
                                    "median_paired_difference": estimate, "ci_low": low, "ci_high": high, "n_paired": count})
    result = pd.DataFrame(records)
    result.to_csv(out / "reference_reweighting_vs_refit.csv", index=False)
    return result


def historical_bootstrap_order(out: Path) -> tuple[pd.DataFrame, str]:
    """Audit historical interval endpoints as well as their paired point estimate."""
    recovery = pd.read_parquet(out / "per_transcript_recovery.parquet")
    reference = {"all_sixteen": (.022569, .022228, .022800),
                 "proposal3_length_gc_pair": (.007922, .007823, .008032)}
    records = []
    for panel, reported in reference.items():
        values = recovery[(recovery.panel == panel) & (recovery.target == "K") & (recovery.readout == "L")]
        unity = values[values.arm == "predicted_unity"]
        learned = values[values.arm == "predicted_gamma_score"].set_index("transcript_id")
        for ordering in ("transcript_id", "gene_id", "export_order"):
            left = (unity if ordering == "export_order" else unity.sort_values(ordering)).set_index("transcript_id")
            right = learned.reindex(left.index)
            estimate, low, high, count = paired_interval((left.pcc-right.pcc).to_numpy())
            records.append({"panel": panel, "gene_order": ordering, "n_genes": count,
                            "reported_point": reported[0], "reported_ci_low": reported[1], "reported_ci_high": reported[2],
                            "recomputed_point": estimate, "recomputed_ci_low": low, "recomputed_ci_high": high,
                            "point_matches_report_precision": abs(estimate-reported[0]) <= 5e-7,
                            "interval_matches_report_precision": abs(low-reported[1]) <= 5e-7 and abs(high-reported[2]) <= 5e-7,
                            "max_endpoint_abs_difference": max(abs(low-reported[1]), abs(high-reported[2]))})
    result = pd.DataFrame(records)
    result.to_csv(out / "historical_bootstrap_order_check.csv", index=False)
    canonical = result[result.gene_order == "transcript_id"]
    text = ("\n### Historical bootstrap endpoints\n\n"
            "Paired point estimates were also checked against the two reported gamma-ablation intervals. "
            "The All-16 canonical-order interval agrees at the reported precision. The length/GC report gives "
            "[0.007823, 0.008032] for unity minus learned score; the current common, transcript-ID-sorted resampling gives "
            "[0.007821, 0.008033]. The point estimate agrees. We tested transcript-ID, gene-ID and export ordering with the same "
            "1,000 PCG64(42) resamples; ordering changes finite-bootstrap endpoints. The original resample-index list is not saved, "
            "so we do not claim exact reproduction of that historical length/GC interval or silently replace it. "
            "All new comparisons use the declared common transcript-ID order and the independently tested existing bootstrap statistic. "
            "This small endpoint discrepancy does not change any interval's direction. Details:\n\n"
            + table(pretty(result), ["panel", "gene_order", "recomputed_point", "recomputed_ci_low", "recomputed_ci_high", "interval_matches_report_precision"]))
    return canonical, text


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--refresh", action="store_true", help="Rebuild this working report after an additional historical audit")
    args = p.parse_args()
    out = args.output.resolve()
    manifest_path = out / "provenance_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("review_run") and not args.refresh:
        raise FileExistsError("Review already recorded; rerun the full pipeline into a fresh output directory")
    start, clock = datetime.now(timezone.utc).isoformat(), time.monotonic()
    script_hash = digest(Path(__file__))
    snapshot = next(ROOT / a["path"] for a in manifest["input_artifacts"] if a["role"] == "immutable availability inventory").parent
    for item in manifest["outputs"]:
        if digest(ROOT / item["path"]) != item["sha256"]:
            raise ValueError("Generated analysis output changed before scientific review: " + item["path"])
    if args.refresh:
        render(out, snapshot, json.loads((out / "analysis_contract.json").read_text()))
    roundoff = investigate_roundoff(out, snapshot)
    findings = reviewed_findings(out, roundoff)
    reweighting = compare_reweighting_with_refit(out)
    findings += ("\n### Frozen reweighting versus a separate reference fit\n\n"
                 "This control uses only the predefined uniform/score geometric readouts from Diagnostic B. "
                 "It compares an equal-reference model reweighted to score with the separately fitted score-reference L, and vice versa. "
                 "Thus a small difference here, relative to the native equal/score L difference, attributes most of the reference effect "
                 "to the readout convention rather than different fitted count profiles. It is not a new model or an optimized weight vector.\n\n"
                 + table(pretty(reweighting[(reweighting.target == "K") & (reweighting.metric == "pcc")]),
                         ["panel", "fitted_arm", "readout_weights", "refitted_reference_arm", "median_paired_difference", "ci_low", "ci_high"]))
    _, bootstrap_note = historical_bootstrap_order(out)
    findings += bootstrap_note
    (out / "scientific_review.md").write_text(findings)
    report = (out / "report.md").read_text()
    review_command = ("OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python "
                      "analyses/review_ribounmix_v2_offline_diagnostics.py "
                      "analyses/artifacts/synthetic/ribounmix_v2_offline_diagnostics_rerun")
    # Lead with the reviewed answers, then retain the full contract/methods/data.
    prefix = report[:report.index("## Findings")]
    details = report[report.index("## Contract, provenance and available arms"):]
    (out / "report.md").write_text(prefix + findings + "\n" + details
                                  + "\nComplete the rerun with its scientific review and roundoff audit:\n\n```bash\n"
                                  + review_command + "\n```\n")
    rerun = out / "rerun.sh"
    rerun.write_text(rerun.read_text() + review_command + "\n")
    if manifest.get("review_run"):
        manifest.setdefault("prior_review_runs", []).append(manifest["review_run"])
    manifest["review_run"] = {"started_at": start, "runtime_seconds": time.monotonic()-clock, "exit_status": 0,
                              "command": shlex.join([str(Path(sys.executable).relative_to(ROOT)), *sys.argv]),
                              "script_sha256": script_hash,
                              "purpose": "Interpret completed comparisons and reproduce worst historical secondary-metric discrepancies; no numerical result table overwritten"}
    review_path = str(Path(__file__).resolve().relative_to(ROOT))
    manifest["input_artifacts"] = [r for r in manifest["input_artifacts"] if r["path"] != review_path]
    manifest["input_artifacts"].append({"path": review_path, "sha256": script_hash,
                                         "sha256_after": digest(Path(__file__)), "bytes": Path(__file__).stat().st_size,
                                         "role": "scientific review and historical roundoff audit", "recorded_sha256": None,
                                         "recorded_hash_matches": None})
    manifest["outputs"] = [{"path": str(path.relative_to(ROOT)), "sha256": digest(path)}
                           for path in sorted(out.rglob("*")) if path.is_file() and path != manifest_path]
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"roundoff_groups_investigated": len(roundoff), "review": str(out / 'scientific_review.md')}, indent=2))


if __name__ == "__main__":
    main()
