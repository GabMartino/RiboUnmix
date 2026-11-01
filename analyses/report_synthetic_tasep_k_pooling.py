#!/usr/bin/env python3
"""Render the completed K-pooling comparison as Markdown, offline HTML and plots."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import markdown
import numpy as np
import pandas as pd

POOL_NAMES = {
    "unbiased": "Unbiased control (1 library)",
    "proposal1_end_motifs/all4": "End motifs (4 libraries)",
    "proposal2_variable_fragments/all4": "Variable fragments (4 libraries)",
    "proposal3_length_gc_pair/all4": "Length / GC / pairs (4 libraries)",
    "proposal4_protocol_families/all4": "Protocol families (4 libraries)",
    "cross_bias/all16": "All 16 capture libraries",
}
SHORT_NAMES = ["End motifs", "Variable\nfragments", "Length / GC /\npairs", "Protocol\nfamilies", "All 16"]
METHOD_NAMES = {
    "arithmetic": "Arithmetic", "arithmetic_pc0.5": "Arithmetic + 0.5",
    "arithmetic_equal_shape": "Arithmetic, equal library shapes",
    "geometric_strict": "Strict geometric", "geometric_pc0.5": "Geometric + 0.5",
    "geometric_replicas_strict": "Strict geometric across replicas", "uniform": "Uniform baseline",
}


def table(headers: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"]*len(headers)) + " |"]
                     + ["| " + " | ".join(row) + " |" for row in rows])


def build(folder: Path) -> None:
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["status"] != "completed" or manifest["smoke_only"]:
        raise ValueError("A completed full-population analysis is required")
    summary = pd.read_csv(folder / "summary.csv")
    pairs = pd.read_csv(folder / "paired_test.csv")
    selected = pd.read_csv(folder / "validation_selection.csv")
    pools = list(POOL_NAMES)
    biased = pools[1:]
    exposures = [0.25, 2., 20.]

    def cell(pool: str, method: str, metric: str, *, exposure: float = -1.,
             cohort: str = "all", domain: str = "interior") -> pd.Series:
        selection = summary[(summary.pool == pool) & (summary.method == method) & (summary.metric == metric)
                            & (summary.exposure == exposure) & (summary.cohort == cohort) & (summary.domain == domain)]
        if len(selection) != 1:
            raise ValueError(f"Missing/ambiguous cell: {pool, method, metric, exposure, cohort, domain}")
        return selection.iloc[0]

    def num(pool: str, method: str, metric: str, *, stat: str = "median", **kwargs: object) -> float:
        return float(cell(pool, method, metric, **kwargs)[stat])

    def fmt(value: float, places: int = 3) -> str:
        return f"{value:.{places}f}" if np.isfinite(value) else "undefined"

    def paired(pool: str, exposure: float, metric: str, *, comparison: str = "fixed",
               candidate: str = "geometric_pc0.5", domain: str = "interior") -> pd.Series:
        selection = pairs[(pairs.pool == pool) & (pairs.exposure == exposure) & (pairs.metric == metric)
                          & (pairs.comparison == comparison) & (pairs.domain == domain)]
        if comparison != "validation_selected":
            selection = selection[selection.candidate == candidate]
        if len(selection) != 1:
            raise ValueError("Missing/ambiguous paired comparison")
        return selection.iloc[0]

    def penalty(row: pd.Series) -> str:
        # Saved delta is baseline-candidate. Display a positive RMSE penalty
        # when geometric is worse than arithmetic.
        return f"{-row.mean_difference:.4f} [{-row.ci_high:.4f}, {-row.ci_low:.4f}]"

    figures = folder / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    colors = {"arithmetic": "#0072B2", "arithmetic_pc0.5": "#009E73", "geometric_pc0.5": "#D55E00",
              "geometric_strict": "#CC79A7", "uniform": "#666666"}

    def save(fig: plt.Figure, name: str) -> None:
        for extension in ("png", "pdf", "svg"):
            fig.savefig(figures / f"{name}.{extension}", dpi=180, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    for j, exposure in enumerate(exposures):
        for i, metric in enumerate(["k_pcc", "k_rmse"]):
            ax = axes[i, j]
            methods = ["arithmetic", "geometric_pc0.5"] if i == 0 else ["arithmetic", "arithmetic_pc0.5", "geometric_pc0.5", "uniform"]
            for method in methods:
                values = [num(pool, method, metric, exposure=exposure) for pool in biased]
                ax.plot(range(len(biased)), values, marker="o", lw=1.7, color=colors[method], label=METHOD_NAMES[method])
            ax.set_xticks(range(len(biased)), SHORT_NAMES, fontsize=9)
            ax.set_ylabel("Median PCC with K (higher is better)" if i == 0 else "Median shape RMSE with K (lower is better)")
            ax.set_title(f"Incoming exposure {exposure:g}")
            ax.grid(alpha=.2)
            if i == 0:
                ax.set_ylim(0, 1)
            else:
                ax.set_ylim(bottom=0)
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4)
    fig.suptitle(f"Recovering programmed kinetics from the saved counts · {manifest['transcripts']:,} transcripts", fontsize=14)
    save(fig, "count_recovery")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for ax, metric in zip(axes, ["k_pcc", "k_rmse"]):
        x = np.arange(len(pools))
        for offset, method in [(-.18, "arithmetic"), (.18, "geometric_strict")]:
            ax.bar(x+offset, [num(pool, method, metric) for pool in pools], width=.34,
                   color=colors[method], label=METHOD_NAMES[method])
        ax.set_xticks(x, ["Unbiased"]+SHORT_NAMES, fontsize=9)
        ax.set_ylabel("Median PCC with K" if metric == "k_pcc" else "Median shape RMSE with K")
        ax.grid(axis="y", alpha=.2)
        if metric == "k_pcc":
            ax.set_ylim(0, 1)
    axes[0].legend(loc="lower left")
    fig.suptitle("Pool the conditional generating means: capture and finite-TASEP distortion without NB draws", fontsize=12)
    save(fig, "conditional_mean_recovery")

    fig, axes = plt.subplots(1, 2, figsize=(12, 6.5), layout="constrained", sharey=True)
    comparison_names = ["matched_offset", "validation_selected"]
    labels = [f"{POOL_NAMES[pool].split(' (')[0]} · {e:g}" for e in exposures for pool in biased]
    for ax, comparison in zip(axes, comparison_names):
        for y, (exposure, pool) in enumerate((e, p) for e in exposures for p in biased):
            row = paired(pool, exposure, "k_rmse", comparison=comparison)
            estimate, low, high = -row.mean_difference, -row.ci_high, -row.ci_low
            ax.errorbar(estimate, y, xerr=[[max(0, estimate-low)], [max(0, high-estimate)]], fmt="o",
                        color="#0072B2" if low > 0 else "#D55E00", ms=4)
        ax.axvline(0, color="#555555", ls="--", lw=1)
        ax.grid(axis="x", alpha=.2)
        ax.set_xlabel("Mean RMSE(geometric) − RMSE(arithmetic)\nPositive favors arithmetic")
        ax.set_title("Both use pseudocount 0.5" if comparison == "matched_offset" else "Offsets selected on validation")
    axes[0].set_yticks(range(len(labels)), labels, fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle(f"Paired test-set differences · {manifest['cohorts']['test']:,} transcripts · 95% transcript bootstrap intervals", fontsize=12)
    save(fig, "paired_test_effects")

    example = json.loads((folder / "example.json").read_text())
    mask = np.asarray(example["mask"], dtype=bool)
    x = np.arange(len(mask))
    def shape(values: list[float]) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        mean = values[mask].mean()
        return values/mean if mean > 0 else np.ones_like(values)
    fig, axes = plt.subplots(3, 1, figsize=(13, 8), layout="constrained", sharex=True)
    for ax, exposure in zip(axes, exposures):
        ax.plot(x, shape(example["k"]), color="#172b3b", lw=1.4, label="K")
        for method in ["arithmetic", "arithmetic_pc0.5", "geometric_pc0.5"]:
            ax.plot(x, shape(example["profiles"][f"counts_{exposure:g}"][method]),
                    color=colors[method], lw=.8, alpha=.85, label=METHOD_NAMES[method])
        ax.set_ylabel("Unit-mean shape")
        ax.set_title(f"Incoming exposure {exposure:g}", loc="left", fontsize=11)
        ax.grid(alpha=.2)
    start = int(np.flatnonzero(mask)[0])
    axes[-1].set_xlim(start, min(start+200, int(np.flatnonzero(mask)[-1])))
    axes[-1].set_xlabel("Modeled P-site codon index (first 200 interior positions shown)")
    axes[0].legend(ncol=4, fontsize=9)
    fig.suptitle(f"Example {example['transcript_id']} · selected without examining performance", fontsize=12)
    save(fig, "example_profiles")

    all16 = "cross_bias/all16"
    headline_rows = []
    for exposure in exposures:
        headline_rows.append([f"{exposure:g}"] + [fmt(num(all16, method, metric, exposure=exposure))
            for metric, method in [("k_pcc", "arithmetic"), ("k_pcc", "geometric_pc0.5"),
                                   ("k_rmse", "arithmetic"), ("k_rmse", "geometric_pc0.5"),
                                   ("k_rmse", "arithmetic_pc0.5")]])
    expected_rows = [[POOL_NAMES[pool]] + [fmt(num(pool, method, metric)) for metric in ["k_pcc", "k_rmse"]
                     for method in ["arithmetic", "geometric_strict"]] for pool in pools]
    ci_rows = []
    for exposure in exposures:
        row = paired(all16, exposure, "k_rmse", comparison="matched_offset")
        corr = paired(all16, exposure, "k_pcc")
        tuned = paired(all16, exposure, "k_rmse", comparison="validation_selected")
        ci_rows.append([f"{exposure:g}", penalty(row), penalty(tuned),
                       f"{corr.mean_difference:.4f} [{corr.ci_low:.4f}, {corr.ci_high:.4f}]",
                       f"{100*row.fraction_negative:.1f}%"])
    zero_rows = []
    for exposure in exposures:
        for method in ["geometric_strict", "geometric_replicas_strict"]:
            shape = cell(all16, method, "shape_defined", exposure=exposure)
            corr = cell(all16, method, "k_pcc", exposure=exposure)
            zero_rows.append([f"{exposure:g}", METHOD_NAMES[method], f"{100*(1-shape['mean']):.2f}%",
                              f"{int(corr.n_defined):,}/{int(corr.n_total):,}", fmt(float(corr['median']))])
    selection_table = []
    for exposure in exposures:
        rows = selected[(selected.pool == all16) & (selected.exposure == exposure)]
        selection_table.append([f"{exposure:g}"] + [str(rows[rows.family == family].iloc[0].selected_method)
                                                    for family in ["arithmetic", "geometric"]])
    full_rows = []
    for exposure in exposures:
        full_rows.append([f"{exposure:g}"] + [penalty(paired(all16, exposure, "k_rmse",
            comparison="validation_selected", domain=domain)) for domain in ["interior", "full_cds"]])
    balanced_rows = [["Conditional means" if exposure < 0 else f"Counts, exposure {exposure:g}"]
        + [fmt(num(all16, method, metric, exposure=exposure)) for metric in ["k_pcc", "k_rmse"]
           for method in ["arithmetic", "arithmetic_equal_shape", "geometric_strict"]]
        for exposure in [-1.] + exposures]

    fixed = pairs[(pairs.layer == "counts") & (pairs.domain == "interior") & (pairs.pool != "unbiased")
                  & (pairs.metric == "k_rmse") & (pairs.comparison == "matched_offset")]
    tuned = pairs[(pairs.layer == "counts") & (pairs.domain == "interior") & (pairs.pool != "unbiased")
                  & (pairs.metric == "k_rmse") & (pairs.comparison == "validation_selected")]
    arithmetic_fixed_wins = int((fixed.mean_difference < 0).sum())
    arithmetic_tuned_wins = int((tuned.mean_difference < 0).sum())
    decisive_tuned = int((tuned.ci_high < 0).sum())
    exceptions = []
    for _, row in tuned[tuned.mean_difference > 1e-12].iterrows():
        exceptions.append(f"{POOL_NAMES[row.pool]}, exposure {row.exposure:g}: geometric lowers mean test RMSE "
            f"by {row.mean_difference:.6f} [95% CI {row.ci_low:.6f}, {row.ci_high:.6f}].")
    exception_text = " ".join(exceptions) if exceptions else "There are no geometric RMSE wins among these comparisons."
    # Wording is determined from completed results, rather than assumed before running.
    recommendation = ("Use arithmetic pooling as the default for this collection."
                      if arithmetic_tuned_wins > len(tuned)/2 else
                      "The preferred pooling method depends on the capture mechanism and exposure; use the paired tables below.")
    lines = ["# Arithmetic versus geometric pooling for recovery of K", "",
        f"**{recommendation}** With validation-selected offsets, arithmetic has lower mean test RMSE in "
        f"**{arithmetic_tuned_wins}/{len(tuned)}** biased pool/exposure comparisons; the pointwise 95% interval "
        f"favors arithmetic in **{decisive_tuned}/{len(tuned)}**. The same-offset comparison favors arithmetic in "
        f"**{arithmetic_fixed_wins}/{len(fixed)}** comparisons. This is an empirical conclusion about these saved data, not a theorem about multiplicative noise.", "",
        "**Exceptions:** " + exception_text, "",
        "## Main measured-count results", "",
        f"All {manifest['transcripts']:,} transcripts and {manifest['codon_positions']:,} modeled codons were processed. "
        "These are medians of per-transcript metrics on the complete-fragment interior, pooling all 16 biased libraries. "
        "Each method sees exactly the same 32 count vectors. K is the saved **dimensionless residence-time profile**, not an elongation-rate profile.", "",
        table(["Incoming exposure", "Arithmetic PCC", "Geometric +0.5 PCC", "Arithmetic RMSE", "Geometric +0.5 RMSE", "Arithmetic +0.5 RMSE"], headline_rows), "",
        "A pseudocount is retained before final normalization. Comparing only raw arithmetic with smoothed geometry "
        "confounds pooling with shrinkage. Adding the same constant to arithmetic leaves its PCC and Spearman unchanged, "
        "but changes amplitude error. At low exposure, the uniform baseline also outperforms very noisy unregularized estimates on RMSE; "
        "that does not constitute positional recovery.", "",
        "The arithmetic smoothing has an exact interpretation: S(A+a)=w*S(A)+(1−w)*1, "
        "where w=mean(A)/(mean(A)+a). A fixed count pseudocount therefore shrinks low-yield transcripts more strongly.", "",
        "![Count recovery by mechanism and exposure](figures/count_recovery.png)", "",
        "## Paired test comparisons and uncertainty", "",
        f"The pre-existing split contains {manifest['cohorts']['validation']:,} validation and {manifest['cohorts']['test']:,} test transcripts. "
        f"Offsets were selected only using validation K RMSE, then evaluated on the same test transcripts. Each interval uses "
        f"{manifest['bootstrap_draws']:,} paired transcript bootstrap draws with seed {manifest['bootstrap_seed']}. "
        "Positive numbers below favor arithmetic. PCC comparisons use common defined pairs; the strict-geometric failures are reported separately. "
        "Intervals are pointwise, conditional on the fixed capture coefficients and saved count seed; they are not uncertainty over new experimental libraries.", "",
        table(["Exposure", "RMSE penalty, both +0.5 [95% CI]", "RMSE penalty, selected offsets [95% CI]", "Arithmetic − geometric +0.5 PCC [95% CI]", "Arithmetic +0.5 RMSE wins"], ci_rows), "",
        "![Paired test differences](figures/paired_test_effects.png)", "",
        "Selected offsets for the all-16 pool:", "",
        table(["Exposure", "Arithmetic selected on validation", "Geometric selected on validation"], selection_table), "",
        "The geometric grid is {0.1, 0.5, 1}; the arithmetic grid is {0, 0.1, 0.5, 1}. "
        "This is a limited regularization check, not a search for the best possible estimator. "
        "Validation requires synthetic K labels; transferring these offsets to real data needs a separate calibration argument.", "",
        "## Does library yield explain the difference?", "",
        "Normalizing each library to unit mean before arithmetic pooling removes its implicit yield weight. "
        "This is a useful sensitivity because the 16-library pool mixes mechanisms with very different retention. "
        "The following all-transcript medians use all 16 libraries:", "",
        table(["Input", "Raw A PCC", "Balanced A PCC", "Strict G PCC", "Raw A RMSE", "Balanced A RMSE", "Strict G RMSE"], balanced_rows), "",
        "Without pseudocounts, multiplying each library by any positive scalar changes the geometric pool only by an overall "
        "scalar, which final shape normalization cancels. The same is not true for arithmetic pooling. Thus raw arithmetic "
        "and geometry differ in both their aggregation rule and their treatment of library yield. The equal-shape arithmetic "
        "control shows how much the weighting matters. It uses only observed library means, with no truth-informed weights.", "",
        "## Is the result only caused by zero counts?", "",
        "Noiseless conditional-mean profiles provide a separate diagnostic. Here the estimator is applied to the generating means, "
        "so no pseudocount is needed. These are not the expectations of the nonlinear geometric estimators.", "",
        table(["Pool", "Arithmetic PCC", "Geometric PCC", "Arithmetic RMSE", "Geometric RMSE"], expected_rows), "",
        "![Conditional mean recovery](figures/conditional_mean_recovery.png)", "",
        f"The unbiased two-trajectory occupancy consensus itself has median PCC **{num('unbiased', 'arithmetic', 'k_pcc'):.4f}** "
        f"and shape RMSE **{num('unbiased', 'arithmetic', 'k_rmse'):.4f}** with K on the interior. "
        "This residual contains both finite-trajectory variation and possible traffic/boundary effects; two trajectories cannot identify those components separately. "
        "It is not a universal accuracy ceiling for a sequence model.", "",
        "Strict geometric pooling is additionally vulnerable to zeros:", "",
        table(["Exposure", "Pooling order", "Entire pooled shape zero", "Defined PCC / all transcripts", "PCC median when defined"], zero_rows), "",
        "A zero at any constituent makes the strict product zero at that position. All-zero predictions are explicitly scored "
        "as the uniform baseline for RMSE and remain undefined for correlation and log error. They are never silently dropped "
        "from the RMSE comparison. Correlation conditional on the few surviving profiles must not be interpreted as cohort-wide recovery.", "",
        "## Exact definitions and interpretation", "",
        "For transcript t, position i, library d and replica r, the saved generator uses", "",
        "```text\nK_i = programmed_residence_time_i / mean_i(programmed_residence_time_i)\nq_ri = normalized finite-trajectory TASEP occupancy\nY_dri | q,c ~ NB2(mu_dri = e q_ri c_di, alpha = 0.1)\nVar(Y_dri | q,c) = mu_dri + 0.1 mu_dri^2\nX_di = (Y_d1i + Y_d2i) / 2\nA_i = mean_d X_di\nG_i(a) = exp(mean_d log(X_di + a))\nA_i(a) = A_i + a\nS_i(v) = v_i / mean_{j in evaluation domain}(v_j)\nRMSE = sqrt(mean_i (S_i(estimate) - S_i(K))^2)\n```", "",
        "Offsets a are in counts per replica; a=0.5 is one read in a two-replica sum. "
        "The main G pools the library replica means. A separate sensitivity takes the geometric mean across the original 2D replicas. "
        "We also retain an offset-subtracted G(0.5)−0.5 and equal-shape arithmetic pooling. "
        "All normalizations use only the profile being normalized, with no regression or truth-fitted scale. "
        "The K profile is not used to compute any count-based estimate.", "",
        "For noiseless inputs, the following identities are exact:", "",
        "```text\nA(mu)_i / e = q_bar_i * mean_d c_di\nG(mu)_i / e = q_bar_i * exp(mean_d log(c_di))\nG_over_all_replicas(mu)_i / e = sqrt(q_1i q_2i) * exp(mean_d log(c_di))\n```", "",
        "Thus neither pooling operation generally removes position-dependent capture. Geometry removes capture from the normalized "
        "shape only when the geometric capture factor is spatially constant; arithmetic has the analogous condition for the arithmetic "
        "capture factor. Recovering K additionally requires that the resulting occupancy shape matches K. The AM–GM inequality "
        "does not order errors after normalization.", "",
        "A concrete counterexample prevents a universal claim: take K=(0.5,1,1.5), c1=(0.1,0.2,0.4), "
        "c2=(0.8,0.4,0.2), and q=K. The product c1*c2=0.08 is constant, so geometric pooling recovers K exactly; "
        "the arithmetic capture factor (0.45,0.30,0.30) is not constant, so arithmetic does not. These valid probabilities "
        "are different from the saved collection, and this counterexample is included in the tests.", "",
        "From the negative-binomial parameterization n=1/alpha and p=1/(1+alpha*mu), "
        "P(Y=0)=(1+alpha*mu)^(-1/alpha). Conditional independence of the saved count draws implies "
        "P(G_strict(X)>0)=product_d[1−P(Y_d1=0)P(Y_d2=0)]. Requiring every original replica to be positive "
        "is stricter still. Adding more sparse views can therefore destroy the strict geometric support. "
        "The distribution parameterization is documented in the [SciPy negative-binomial reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.nbinom.html).", "",
        "Increasing incoming exposure does not remove all NB2 variation: Var(Y/e)=q*c/e+0.1*(q*c)^2. "
        "Consequently the conditional-mean diagnostic is not an exact infinite-depth limit at fixed library count and dispersion. "
        "The theoretical distinction between occupancy and intrinsic rates also underlies "
        "[TASEP-based inference of translation initiation and elongation](https://academic.oup.com/nar/article/48/17/9478/5895331); "
        "the numerical conclusions here come exclusively from the local synthetic files.", "",
        "## Sensitivity, limitations and reproducibility", "",
        "The primary mask excludes the first five and last six modeled codons. Full-CDS evaluation on every test transcript "
        "checks whether that choice reverses the all-16 validation-selected comparison:", "",
        table(["Exposure", "Interior RMSE penalty [95% CI]", "Full CDS RMSE penalty [95% CI]"], full_rows), "",
        "All per-transcript metrics also score the proximal occupancy target q_bar, using identical masks and normalization. "
        "Centered log RMSE is available only for positive, defined profiles and is a secondary diagnostic. "
        "Spearman uses average ranks with adjacent unit-mean values separated by at most 1e-12 tied transitively; "
        "this prevents floating-point evaluation of equal geometric products from generating spurious rank differences. "
        "Bootstrap differences within 1e-12 are also treated as exact numerical ties. "
        "The single transcript with only one interior position is retained, with recovery metrics undefined. "
        "Method-specific defined counts appear in summary.csv.", "",
        "![Performance-independent transcript example](figures/example_profiles.png)", "",
        "The four capture mechanisms reuse coefficients and the same two TASEP trajectories. They are constructed stress settings, "
        "not independent biological experiments or calibrated protocol efficiencies. Pool size and retained yield change across pool groups; "
        "only arithmetic versus geometric comparisons within a group have identical measurements and read budget. "
        "In particular, combining all 16 mechanisms is a synthetic joint-view diagnostic. "
        "No fitted neural model, inverse traffic model, new simulations, or causal claim is evaluated.", "",
        "The strongest supported recommendation is arithmetic pooling, with validation-calibrated shrinkage if minimizing shape RMSE "
        "at sparse depth is the goal. The data do not support choosing geometry solely because capture is multiplicative. "
        "To generalize beyond this collection, repeat coefficient generation and count sampling across independent seeds, "
        "compare at matched retained-read budgets, and then test a capture-aware count likelihood. "
        "Such a model still needs independent evidence that it recovers K rather than only occupancy.", "",
        "Reproduce from the repository root:", "",
        "```bash\n.venv/bin/python -m unittest Tests.test_synthetic_tasep_k_pooling -v\n"
        ".venv/bin/python analyses/analyze_synthetic_tasep_k_pooling.py \\\n  --output-dir analyses/artifacts/synthetic/tasep_k_pooling_reproduction \\\n  --workers 4 --bootstrap-draws 2000 --seed 20261012\n"
        ".venv/bin/python analyses/report_synthetic_tasep_k_pooling.py \\\n  --analysis-dir analyses/artifacts/synthetic/tasep_k_pooling_reproduction\n```", "",
        "For independent raw-file and historical-occupancy verification, also run "
        "`.venv/bin/python analyses/verify_synthetic_tasep_k_pooling.py --analysis-dir analyses/artifacts/synthetic/tasep_k_pooling_reproduction` "
        "after the analysis. This creates verification.json.", "",
        f"The executed run authenticated **{len(manifest['source_sha256'])} scientific inputs**, checked "
        f"**{manifest['validated_count_triplets']:,} count triplets**, and confirmed their hashes were unchanged afterwards. "
        f"It wrote **{manifest['metric_rows']:,} per-transcript estimator records**. "
        "The manifest records the split hash, code hashes, package versions, exact command and elapsed time.", "",
        "Artifacts: [summary.csv](summary.csv), [paired_test.csv](paired_test.csv), "
        "[validation_selection.csv](validation_selection.csv), [per_transcript.parquet](per_transcript.parquet), "
        "[manifest.json](manifest.json), [pools.json](pools.json), [run.log](run.log), "
        "[independent verification](verification.json), [unit-test log](tests.log). "
        "Every figure is exported as PNG, PDF and SVG. See [count_recovery.pdf](figures/count_recovery.pdf) "
        "and [paired_test_effects.pdf](figures/paired_test_effects.pdf).", ""]
    report = "\n".join(lines)
    (folder / "report.md").write_text(report, encoding="utf-8")
    body = markdown.markdown(report, extensions=["tables", "fenced_code"])
    style = """body{font:16px/1.65 system-ui,sans-serif;color:#183044;background:#eef2f4;margin:0}
main{max-width:1180px;margin:26px auto;background:white;padding:38px;border-radius:10px}
h1{font-size:32px;line-height:1.25}h2{border-top:1px solid #d8e0e5;padding-top:24px;margin-top:36px;font-size:24px}
a{color:#0072b2}table{border-collapse:collapse;font-size:13px;width:100%;display:block;overflow-x:auto}
th,td{border-bottom:1px solid #d8e0e5;padding:9px;text-align:left}th{background:#edf3f7}
img{max-width:100%;height:auto}pre{background:#f2f5f7;padding:18px;overflow-x:auto;font-size:13px}
code{font-size:13px}strong{color:#153c54}@media print{body{background:white}main{padding:0;margin:0}}
@media(max-width:700px){main{padding:18px;margin:6px}h1{font-size:26px}}"""
    (folder / "report.html").write_text("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<title>K recovery: arithmetic versus geometric pooling</title><style>" + style + "</style></head><body><main>"
        + body + "</main></body></html>", encoding="utf-8")
    metadata = {"created_at": datetime.now(timezone.utc).isoformat(),
                "report_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "arithmetic_wins_validation_selected": arithmetic_tuned_wins,
                "validation_selected_comparisons": len(tuned), "pointwise_intervals_favoring_arithmetic": decisive_tuned,
                "arithmetic_wins_matched_offset": arithmetic_fixed_wins}
    (folder / "report_metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(json.dumps(metadata, indent=2))
    print(folder / "report.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", type=Path, required=True)
    args = parser.parse_args()
    build(args.analysis_dir.resolve())
