#!/usr/bin/env python3
"""Render the offline diagnostic tables without accessing or modifying training."""
from __future__ import annotations

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PANELS = ["all_sixteen", "proposal4_protocol_families", "proposal3_length_gc_pair", "proposal2_variable_fragments", "proposal1_end_motifs"]
LABELS = {"all_sixteen": "All 16", "proposal4_protocol_families": "Protocol families",
          "proposal3_length_gc_pair": "Length/GC", "proposal2_variable_fragments": "Variable fragments",
          "proposal1_end_motifs": "End motifs"}
ARMS = {"predicted_unity": "gamma = 1", "predicted_gamma_equal": "learned, equal reference",
        "predicted_gamma_score": "learned, score reference"}


def table(frame: pd.DataFrame, columns: list[str] | None = None) -> str:
    if columns is not None:
        frame = frame[columns]
    if frame.empty:
        return "No available matched observations.\n"
    def value(x):
        if isinstance(x, (float, np.floating)):
            return "undefined" if not np.isfinite(x) else f"{x:.6f}"
        return str(x).replace("|", "/").replace("\n", " ")
    return "| " + " | ".join(frame.columns) + " |\n| " + " | ".join(["---"]*len(frame.columns)) + " |\n" + "\n".join(
        "| " + " | ".join(value(x) for x in row) + " |" for row in frame.itertuples(index=False, name=None)) + "\n"


def pretty(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.replace({"panel": LABELS, "arm": ARMS})


def curves(summary: pd.DataFrame, metric: str, output: Path) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(19, 7), squeeze=False)
    styles = [("fitted", "predicted_gamma_equal", "native", "#176d9c", "o", "Learned/equal"),
              ("fitted", "predicted_gamma_score", "native", "#bd5917", "s", "Learned/score"),
              ("noiseless", "reference", "uniform", "#61a6cb", "^", "Noiseless/uniform"),
              ("noiseless", "reference", "score", "#e9a66f", "v", "Noiseless/score")]
    for r, target in enumerate(("K", "q_bar")):
        for col, panel in enumerate(PANELS):
            ax = axes[r, col]
            subset = summary[(summary.panel == panel) & (summary.target == target) & (summary.metric == metric)]
            for source, arm, weighting, color, marker, label in styles:
                values = subset[(subset.source == source) & (subset.arm == arm) & (subset.weighting == weighting)]
                if values.empty:
                    continue
                y = [values.loc[values.readout == method, "median"].iloc[0] for method in ("G", "A_shape", "A_raw")]
                ax.plot(range(3), y, color=color, marker=marker, linestyle="--" if source == "noiseless" else "-", label=label)
            unity = subset[(subset.arm == "predicted_unity") & (subset.readout == "L")]
            if not unity.empty:
                ax.axhline(unity["median"].iloc[0], color="#343434", linestyle=":", label="gamma = 1 L")
            ax.set_xticks(range(3), ["Geometric", "Arithmetic\nshape", "Arithmetic\nraw"])
            ax.tick_params(axis="x", labelsize=8)
            ax.set_title(LABELS[panel] + " → " + target)
            ax.grid(axis="y", alpha=.2)
            if col == 0:
                ax.set_ylabel("Median Pearson (higher better)" if metric == "pcc" else "Median shape RMSE (lower better)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
    fig.suptitle("Frozen fitted readouts and matching noiseless references; exposure 20, seed 42")
    fig.tight_layout(rect=(0, .06, 1, .95))
    fig.savefig(output.with_suffix(".png"), dpi=180)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)


def plots(out: Path, summary: pd.DataFrame, paired: pd.DataFrame, contrasts: pd.DataFrame) -> None:
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    curves(summary, "pcc", figures / "fitted_noiseless_pearson")
    curves(summary, "rmse", figures / "fitted_noiseless_shape_rmse")
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    for ax, panel in zip(axes, PANELS[:4]):
        values = paired[(paired.panel == panel) & (paired.source == "fitted") & (paired.target == "K")
                        & (paired.metric == "pcc") & (paired.weighting == "native")
                        & (paired.baseline == "matched_unity")]
        for j, arm in enumerate(("predicted_gamma_equal", "predicted_gamma_score")):
            part = values[values.arm == arm].set_index("readout").reindex(["L", "A_shape", "A_raw"])
            if part.median_paired_difference.isna().all():
                continue
            y, lo, hi = [part[k].to_numpy() for k in ("median_paired_difference", "ci_low", "ci_high")]
            ax.errorbar(np.arange(3)+(.08 if j else -.08), y, yerr=[y-lo, hi-y], fmt="o", capsize=3,
                        label="equal reference" if j == 0 else "score reference")
        ax.axhline(0, color="black", linewidth=1)
        ax.set_xticks(range(3), ["Exported L", "Arithmetic\nshape", "Arithmetic\nraw"])
        ax.set_title(LABELS[panel])
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Median paired Δ Pearson to K\nreadout − gamma = 1; 95% gene interval")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "paired_shared_target.png", dpi=180)
    fig.savefig(figures / "paired_shared_target.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    strata = ["all", "protocol_family_relation:within", "protocol_family_relation:between"]
    for ax, panel in zip(axes, PANELS[:4]):
        values = contrasts[(contrasts.panel == panel) & (contrasts.arm != "predicted_unity")]
        for j, arm in enumerate(("predicted_gamma_equal", "predicted_gamma_score")):
            part = values[values.arm == arm].set_index("stratum").reindex(strata)
            if part.median_paired_difference.isna().all():
                continue
            y, lo, hi = [part[k].to_numpy() for k in ("median_paired_difference", "ci_low", "ci_high")]
            ax.errorbar(np.arange(3)+(.08 if j else -.08), y, yerr=[y-lo, hi-y], fmt="o", capsize=3,
                        label="equal reference" if j == 0 else "score reference")
        ax.axhline(0, color="black", linewidth=1)
        ax.set_xticks(range(3), ["All pairs", "Within A/B\nfamily", "Between A/B\nfamilies"])
        ax.set_title(LABELS[panel])
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Median paired Δ centered log-RMSE\nlearned − zero contrast; lower better")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "relative_effect_recovery.png", dpi=180)
    fig.savefig(figures / "relative_effect_recovery.pdf")
    plt.close(fig)


def render(out: Path, snapshot: Path, contract: dict) -> None:
    summary = pd.read_csv(out / "recovery_summary.csv")
    paired = pd.read_csv(out / "paired_recovery_differences.csv")
    contrast_summary = pd.read_csv(out / "contrast_summary.csv")
    contrast_paired = pd.read_csv(out / "paired_contrast_differences.csv")
    artifacts = pd.read_csv(out / "artifact_verification.csv")
    nb = pd.read_csv(out / "nb_summary.csv")
    agreement = pd.read_csv(out / "fitted_noiseless_summary.csv")
    plots(out, summary, paired, contrast_paired)
    ablation = paired[(paired.readout == "L") & (paired.metric == "pcc")
                      & paired.baseline.isin(["matched_unity", "learned_equal_L"])]
    native = paired[(paired.source == "fitted") & (paired.weighting == "native")
                    & paired.readout.isin(["A_shape", "A_raw"]) & (paired.metric == "pcc")
                    & paired.baseline.isin(["original_L", "matched_unity"])]
    oracle = paired[(paired.source == "noiseless") & (paired.metric == "pcc")
                    & (paired.baseline == "same_weights_G")]
    fittedK = native[(native.target == "K") & (native.baseline == "original_L")]
    gapK = native[(native.target == "K") & (native.baseline == "matched_unity")]
    refK = ablation[(ablation.target == "K") & (ablation.baseline == "learned_equal_L")]
    bias = contrast_paired[(contrast_paired.stratum == "all") & (contrast_paired.arm != "predicted_unity")]
    qK = summary[(summary.source == "biology") & (summary.target == "K") & summary.metric.isin(["pcc", "rmse", "spearman"])]
    identity = artifacts[artifacts.kind == "training"]
    pool_history = pd.read_csv(out / "historical_pooling_recalculation.csv")
    report_history = pd.read_csv(out / "historical_report_recalculation.csv")
    config_diff = pd.read_csv(out / "configuration_differences.csv")
    code_diff = pd.read_csv(out / "execution_code_verification.csv")
    disagree = pool_history[pool_history.max_abs_difference > 1e-10]
    source_path = Path(__file__).resolve().parents[1]
    rerun = ("OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python "
             "analyses/analyze_ribounmix_v2_offline_diagnostics.py \\\n  --snapshot " + str(snapshot.relative_to(source_path)) +
             " \\\n  --output analyses/artifacts/synthetic/ribounmix_v2_offline_diagnostics_rerun")
    lines = ["# RiboUnmix v2: four offline diagnostics of K recovery\n",
             "This analysis conditions on nominal exposure 20, training seed 42, the 1,920 frozen test genes, "
             "and the same two saved TASEP trajectories per gene. No training, count sampling, checkpoint reselection, "
             "or inference regeneration was performed. Historical campaign files were preserved.\n",
             "## Findings\n",
             f"1. **Reference weighting.** Matched equal/score exports are available in {len(refK)} panels. "
             "The table below separates the score-minus-equal effect from each learned-minus-unity effect; "
             "a score/unity comparison alone cannot attribute a change to learning gamma.\n",
             f"2. **Frozen arithmetic readouts.** Of {len(fittedK)} native-weight arithmetic/model combinations, "
             f"{int((fittedK.ci_low > 0).sum())} improve K Pearson relative to their exported L with an interval wholly above zero, "
             f"{int((fittedK.ci_high < 0).sum())} worsen it, and {int(((fittedK.ci_low <= 0) & (fittedK.ci_high >= 0)).sum())} have intervals crossing zero. "
             f"{int((gapK.ci_low > 0).sum())}/{len(gapK)} outperform matched gamma = 1; "
             f"{int((gapK.ci_high < 0).sum())}/{len(gapK)} remain below it. These are readout changes, not refitted models.\n",
             f"3. **Noiseless arithmetic versus geometric.** Across the {len(oracle)} predefined panel/weight/normalization/target comparisons, "
             f"{int((oracle.ci_low > 0).sum())} favor arithmetic in Pearson and {int((oracle.ci_high < 0).sum())} favor geometric, "
             "with intervals wholly away from zero. Results are separated by target and by normalizing each dataset before pooling versus normalizing only the pooled counts.\n",
             f"4. **Relative technical effects.** {int((bias.ci_high < 0).sum())}/{len(bias)} verified learned fits reduce "
             "the within-transcript mean pairwise centered log-RMSE relative to gamma = 1 with an interval wholly below zero. "
             "This outcome is logically separate from recovery of the common biological profile.\n",
             "5. **Interpretation.** A geometric reference imposes a shared capture component on the noiseless aggregation target. "
             "Agreement with that target diagnoses fitted-profile accuracy; agreement with K or q_bar diagnoses biological-target recovery. "
             "A reduction in relative-effect error or NB loss does not imply that the shared capture component has been removed. "
             "The detailed tables distinguish this structural ambiguity from empirical fitting errors. "
             "Training variability, sequence-model approximation, and optimization effects remain unresolved by a single fitted seed.\n",
             "## Contract, provenance and available arms\n",
             f"Availability was frozen at `{contract['bounds']['availability_frozen_at']}`. All four exports listed as unusable "
             "in the earlier report are now readable local mirrors and match their recorded execution SHA-256 hashes. "
             "They were copied into the dedicated input snapshot. This authenticates their bytes against the recorded outputs; "
             "it does not claim a new remote transfer or regeneration. The variable-fragment equal-reference export is an additional completed arm. "
             "Runs without completed predictions and a final selected-checkpoint record remain unavailable, even though intermediate checkpoints exist.\n",
             table(pretty(artifacts), ["panel", "arm", "status_at_snapshot", "available", "rows", "hash_matches", "previously_unusable", "regenerated"]),
             "Configuration assertions verify seed 42; logical batch size 32 distinct transcripts; workers 0; predicted scalar amplitude; "
             "mass_conservation false; fixed NB2 dispersion 0.1; replica NB weight 1; auxiliary losses and gamma regularization zero. "
             "The objective averages both replicas and interior positions within each dataset row, datasets within transcript with unit input loss weights, "
             "then transcripts. Validation selects val_nb_crossreplica. The scalar amplitude is predicted from sequence and dataset identity, "
             "without counts, and is identical for both replicas. Consequently cross-replica prediction does not recalibrate amplitude from an observed replica.\n",
             f"Unexpected frozen-configuration differences: **{int((~config_diff.intended_or_bookkeeping).sum())}**. "
             "Only correction mode, reference weights, policy labels, and output paths/names differ within a panel. "
             "Validation-selected epochs can differ because each arm was fit separately; this is a fitted ablation, not a common-checkpoint intervention. "
             "Execution-code comparisons, including historical/current differences, are in execution_code_verification.csv.\n",
             "Reference weights, direct-pooling weights, and observation-loss weights are separately recorded in weights.csv. "
             "Score weights are proportional to 1/quality_rank_score, where that score is the sum of training-only ranks of depth, transcript support, "
             "and replica agreement. They are renormalized within each panel and are neither inverse-variance estimates nor loss weights. "
             "Native reference is the model's frozen vector; uniform and score are predefined sensitivity readouts. No weight is fit to test truth.\n",
             "All transcripts are distinct genes; prediction (transcript, dataset) keys are unique; masks and sequences match truth. "
             "Every exported shared profile is dataset invariant within the stated numerical tolerance; unity gamma is exactly one. "
             "Finite values, source-count integer replicas, replica means/totals, source hashes, and both K/q_bar source identities were checked. "
             "Full verification and per-transcript numerical residuals are saved alongside this report.\n",
             "## A. Matched learned-reference comparison\n",
             "Differences below are medians of within-gene differences. Positive Pearson differences favor the named arm.\n",
             table(pretty(ablation), ["panel", "arm", "target", "baseline", "median_paired_difference", "ci_low", "ci_high", "n_paired"]),
             "Native shared-profile marginal medians (these are not paired differences):\n",
             table(pretty(summary[(summary.source == "fitted") & (summary.readout == "L") & summary.metric.isin(["pcc", "rmse"])]),
                   ["panel", "arm", "target", "metric", "median", "n_valid", "n_undefined"]),
             "Observed equal/score pooling baselines are in recovery_summary.csv and per_transcript_recovery.parquet. "
             "paired_recovery_differences.csv compares each exported neural L with both raw-count pooling baselines. "
             "Shape-balanced and geometric observed readouts are also retained as controls.\n",
             "Comparable held-out NB losses below are means across transcript–dataset observations, retaining the original fitted gamma and amplitude. "
             "Float64 reconstruction is a numerical audit of the same exported predictions; arithmetic readouts have no new observation loss.\n",
             table(pretty(nb[nb.metric == "nb_export"]), ["panel", "arm", "mean", "median", "n_valid"]),
             f"Largest absolute per-row float64/export NB residual: {identity.nb_float64_max_abs_residual.max():.3g}. "
             "The exporter reduces stable log-space NB in float32; the audit uses float64 and exported rounded parameters.\n",
             "## B. Change the shared readout, hold all count predictions fixed\n",
             "For each transcript, let mu_d be the arithmetic mean of the two predicted count profiles and h_d=N(mu_d), "
             "where N(v)=v/mean(v) on the common interior. We calculate A_shape=sum_d v_d h_d, "
             "A_raw=N(sum_d v_d mu_d), and G=N(exp(sum_d v_d log(h_d))). "
             "Weights are identical within each arithmetic/geometric comparison. Since amplitude is a positional scalar, "
             "h_d=N(L gamma_d). The native constraint sum_d pi_d log gamma_d=0 gives G_native=N(L): "
             "normalizing individual profiles changes their logarithms only by positional constants, which the final N removes.\n",
             f"Maximum native geometric/shared-profile absolute residual: **{identity.native_G_L_max_abs_maximum.max():.3g}**. "
             f"Maximum h_d versus N(L gamma_d) absolute residual: **{identity.h_equivalence_max_abs_maximum.max():.3g}**. "
             "The checks passed without redefining the mask or reference membership. Small rank changes from export rounding can affect tied Spearman values; "
             "the primary Pearson and shape RMSE identities are checked numerically.\n",
             "![Fitted and noiseless Pearson](figures/fitted_noiseless_pearson.png)\n",
             "![Fitted and noiseless shape RMSE](figures/fitted_noiseless_shape_rmse.png)\n",
             "![Paired recovery against unity](figures/paired_shared_target.png)\n",
             table(pretty(native), ["panel", "arm", "target", "readout", "baseline", "median_paired_difference", "ci_low", "ci_high"]),
             "The complete paired tables additionally include uniform/score sensitivity readouts, shape RMSE, Spearman, "
             "top-10% site recall, local-peak recall, paired sample counts, fractions improved, and differences of marginal medians. "
             "Native and uniform or score can be identical vectors; these labels do not imply independent experiments.\n",
             "## C. Conditional noiseless reference profiles\n",
             "The actual generator applies lambda_dr=20 e_r q_r c_d with e_1=e_2=1, then NB2 count sampling, "
             "without post-capture normalization. The saved q replicas were normalized before capture over their original full biological support. "
             "We use those saved arrays, frozen capture coefficients and exact sequence fragment features; counts are never used to estimate lambda. "
             "After replica averaging lambda_d=20 q_bar c_d. The same two q trajectories are paired across all 16 settings. "
             "Count RNG addresses include dataset and replica, so conditional count noise uses distinct streams; dataset settings do not supply independent biological realizations.\n",
             "For any positive panel, G_star=N(q_bar exp(sum_d v_d log c_d)); A_raw_star=N(q_bar sum_d v_d c_d); "
             "A_shape_star=sum_d v_d N(q_bar c_d). There is no general ordering of their distance to K or q_bar. "
             "Their disagreement with a biological target is reference distortion; fitted/noiseless disagreement measures fitted dataset-profile/readout error. "
             "These are aggregation targets, not ceilings for a sequence model that may denoise or learn a different shared component.\n",
             "Discrepancy before capture and count sampling, q_bar versus K:\n",
             table(qK, ["metric", "median", "mean", "n_valid", "n_undefined"]),
             "Noiseless paired Pearson differences, arithmetic minus geometric:\n",
             table(pretty(oracle), ["panel", "weighting", "target", "readout", "median_paired_difference", "ci_low", "ci_high"]),
             "Matching fitted/noiseless agreement, native reference weights:\n",
             table(pretty(agreement[(agreement.weighting == "native") & agreement.metric.isin(["pcc", "rmse"])]),
                   ["panel", "arm", "readout", "metric", "median", "n_valid"]),
             "## D. Relative technical effects, independent of the shared reference\n",
             "For every unordered setting pair we compare C(log gamma_d − log gamma_e) with "
             "C(log lambda_d − log lambda_e), with C subtracting the positional mean on common positive interior support. "
             "The shared q_bar cancels exactly, so the true contrast also equals C(log c_d − log c_e). "
             "The shared L and scalar amplitude cancel after centering predicted log means. These identities are audited numerically. "
             "Thus technical-bias recovery is justified for this simulator, for positional contrasts only; scalar capture efficiency and amplitude are deliberately removed.\n",
             f"Excluded transcript–pair positions across verified models: **{int(identity.contrast_excluded_positions.sum())}**. "
             f"Maximum predicted-mean contrast residual: {identity.contrast_mu_max_abs_residual.max():.3g}; "
             f"maximum true-capture contrast residual: {identity.contrast_capture_max_abs_residual.max():.3g}. "
             "No pseudocounts were used. Unity contrasts are exactly zero, with undefined Pearson and a valid nonzero log-RMSE baseline.\n",
             "![Relative-effect recovery](figures/relative_effect_recovery.png)\n",
             table(pretty(contrast_summary[contrast_summary.stratum == "all"]), ["panel", "arm", "metric", "median", "n_valid", "n_undefined"]),
             table(pretty(contrast_paired[contrast_paired.stratum == "all"]), ["panel", "arm", "median_paired_difference", "ci_low", "ci_high", "n_paired_genes", "fraction_genes_improved"]),
             "The pairwise files retain within/between capture-mechanism and within/between A/B protocol-family labels separately. "
             "The latter means both settings belong to library family A or both to B, versus one of each. "
             "For each stratum, pairwise RMSEs are averaged within each transcript before gene resampling. "
             "This is the mean of pairwise RMSEs, not the square root of pooled errors. Correlations are averaged over defined pairs and valid counts are retained. "
             "The same shared trajectories make transcript–pair rows dependent; they are never resampled as independent observations.\n",
             "## Metrics, uncertainty and historical consistency\n",
             "The existing evaluator supplies Pearson, average-tie Spearman and mean-one shape RMSE. Top-site recall selects exactly ceil(0.1 n) "
             "positions with stable coordinate tie-breaking. Peak recall uses local maxima above the respective 90th percentile with a ±2-codon tolerance. "
             "All full-shape recovery metrics use the original interior mask. Undefined correlations remain NaN and valid/undefined counts are reported. "
             "Nonnegative geometric means use the zero-limit convention; zero products at every position are explicitly non-normalizable. "
             "No ad hoc small constants are added. Pairwise log support coverage is reported separately.\n",
             "Intervals use 1,000 paired gene-bootstrap resamples with NumPy PCG64 seed 42, reproducing the existing median-of-paired-differences procedure. "
             "Genes are ordered by transcript ID; one transcript represents each gene. Pair differences are formed before summarizing. "
             "The bootstrap implementation was checked against the existing evaluator. These descriptive intervals are conditional on fitted models "
             "and saved biological realizations; they do not capture training-seed or simulator-realization uncertainty and have no multiplicity adjustment.\n",
             f"Published neural values agreeing at their six-decimal precision: **{int(report_history.agrees_at_report_precision.sum())}/{len(report_history)}**. "
             f"Historical pooling metric groups with a per-transcript absolute difference above 1e-10: **{len(disagree)}/{len(pool_history)}**. "
             "The discrepancy tables retain every comparison; historical tables were not altered.\n",
             table(report_history, ["panel", "arm", "target", "metric", "reported_rounded", "recomputed", "difference", "agrees_at_report_precision"]),
             "Historical pooling discrepancies (if any):\n", table(disagree, ["task_id", "target", "readout", "metric", "max_abs_difference", "median_recomputed", "median_historical"]),
             "## Supported explanation, unresolved alternatives and next experiment\n",
             "The model's native shared readout is determined by its relative-gamma reference constraint. "
             "The diagnostics directly test whether reweighting that constraint, changing the frozen mean-profile readout, or errors in fitted profiles account for poor K recovery. "
             "They cannot establish a causal effect of training the biological encoder under another constraint, because post-processing leaves all fitted parameters fixed. "
             "Better held-out NB is evidence about observed-count fit, not evidence that the common capture component is biological.\n",
             "A small subsequent control is to use a predefined true-capture correction of the already fitted dataset means, "
             "N(sum_d v_d mu_hat_d/c_d), with the matching noiseless control N(sum_d v_d lambda_d/c_d)=N(q_bar), "
             "on a validation cohort reserved for this diagnostic. This requires no training and separates residual shared capture distortion "
             "from mean-profile fitting error; its difference from K also retains the biological-realization discrepancy. "
             "It is an oracle diagnostic, not a deployable method. To distinguish a training tradeoff from post-processing failure after that control, "
             "the next fitted experiment is the same seed/data/loss with the true relative capture contrast fixed and the shared profile/amplitude learned, "
             "followed by independent training seeds. Neither experiment was run here. Any reference or architecture chosen after this report needs a fresh evaluation; "
             "the current test data provide retrospective diagnosis only.\n",
             "## Reproduction and files\n",
             "Run from the repository root; the output path must not already exist:\n\n```bash\n" + rerun + "\n```\n",
             "The snapshot contains authenticated copies of all completed prediction exports and frozen metadata; four formerly unusable arms required "
             "no regeneration. Source count/biological files remain in their original dataset location and are checked by hash. "
             "provenance_manifest.json records code revision/dirty status, all relevant code and input hashes before and after execution, "
             "software versions, configurations, weights, masks, seeds, artifact provenance and output hashes. analysis_contract.json states the finite scope.\n",
             "Primary files: artifact_verification.csv; weights.csv; configuration_differences.csv; cohort_and_masks.csv; "
             "per_transcript_recovery.parquet; recovery_summary.csv; paired_recovery_differences.csv; fitted_noiseless_agreement.parquet; "
             "fitted_noiseless_summary.csv; pairwise_contrasts/*.parquet; transcript_contrast_summary.parquet; contrast_summary.csv; "
             "paired_contrast_differences.csv; per_transcript_nb.parquet; nb_summary.csv; paired_nb_differences.csv; "
             "historical_pooling_recalculation.csv; historical_report_recalculation.csv; checks.json; figures/*.png and *.pdf.\n"]
    (out / "report.md").write_text("\n".join(lines))
    (out / "rerun.sh").write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + rerun + "\n")
