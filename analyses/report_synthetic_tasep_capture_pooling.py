#!/usr/bin/env python3
"""Build an offline HTML report and SVG/PNG figures from completed pooling data.

Reads only derived outputs. No mathematical inference depends on this renderer;
the underlying per-transcript metrics, definitions and provenance stay separate.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

MECHANISMS = {
    "proposal1_end_motifs": "1. Fragment-end motifs",
    "proposal2_variable_fragments": "2. Variable fragment lengths",
    "proposal3_length_gc_pair": "3. Length / GC / motif-pair effects",
    "proposal4_protocol_families": "4. Shared and protocol-family effects",
}
METRIC_LABELS = {"pcc": "PCC", "spearman": "Spearman", "rmse": "RMSE",
    "top10_recall": "Top-10% site recall", "top10_precision": "Top-10% site precision",
    "local_peak_recall": "Local-peak recall", "local_peak_precision": "Local-peak precision",
    "local_peak_f1": "Local-peak F1", "retained_fraction": "Retained yield"}
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#4b5364"]
STYLE = """
:root{--ink:#172b3b;--muted:#546877;--line:#dce5e9;--teal:#087b78;--paper:#f2f5f5}
*{box-sizing:border-box}body{margin:0;font:16px/1.65 system-ui,sans-serif;color:var(--ink);background:var(--paper)}
header{padding:38px max(22px,calc((100vw - 1220px)/2));background:#152d42;color:white}
header p{max-width:1000px;color:#d9e9f2}header small{color:#95ded2;letter-spacing:.06em}
h1{font-size:clamp(28px,3vw,42px);line-height:1.2}main{max-width:1220px;margin:22px auto;padding:28px;background:white;border-radius:12px}
h2{padding-top:28px;margin-top:30px;border-top:1px solid var(--line);font-size:24px}h3{font-size:20px}
a{color:#006999;text-underline-offset:3px}.callout{padding:17px 22px;background:#eaf5f1;border-left:4px solid var(--teal);border-radius:5px}
.caution{background:#fff5e8;border-left:4px solid #c97624}.table-scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:9px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}th{background:#edf3f6;position:sticky;top:0}
tbody tr:nth-child(even){background:#fbfcfd}.metrics th:not(:first-child),.metrics td:not(:first-child){text-align:right;white-space:nowrap}
pre{padding:18px;background:#f0f4f6;border:1px solid var(--line);border-radius:8px;overflow:auto;font:14px/1.7 ui-monospace,monospace}
code{font:14px ui-monospace,monospace;overflow-wrap:anywhere}img{width:100%;height:auto}.caption{font-size:14px;color:var(--muted)}
nav{display:flex;gap:16px;flex-wrap:wrap;padding:12px 0}ul{padding-left:24px}li{margin:7px 0}.footer{font-size:13px;color:var(--muted);margin-top:40px}
@media(max-width:650px){main{padding:20px 15px;margin:12px 5px}header{padding:26px 20px}table{font-size:12px}}
@media print{body{background:white}main{padding:0}header{background:white;color:var(--ink);padding:0}header p,header small{color:var(--muted)}nav{display:none}}
"""


def group_label(key: str) -> str:
    if key == "unbiased":
        return "Unbiased control (1 view)"
    mechanism, suffix = key.split("/")
    if mechanism == "cross_bias":
        return {"all16": "All four mechanisms: all 16 views",
                "family_A": "All four mechanisms: A1 + A2 (8 views)",
                "family_B": "All four mechanisms: B1 + B2 (8 views)"}[suffix]
    suffix = {"all4": "all 4 views", "family_A": "A1 + A2 (2 views)",
              "family_B": "B1 + B2 (2 views)"}.get(suffix, suffix.replace("capture_", ""))
    return MECHANISMS[mechanism] + ": " + suffix


def build(analysis: Path, output: Path | None = None) -> dict:
    output = analysis if output is None else output
    output.mkdir(parents=True, exist_ok=True)
    if (output / "report.html").exists():
        raise FileExistsError("Use a fresh report directory")
    checks = json.loads((analysis / "checks.json").read_text())
    if checks["smoke_only"]:
        raise ValueError("A population report requires the full run, not smoke outputs")
    if (analysis / "manifest.json").exists():
        provenance = json.loads((analysis / "manifest.json").read_text())
        if provenance["run"]["status"] != "completed":
            raise ValueError("The audit runner did not complete")
    summaries = pd.read_csv(analysis / "summary.csv")
    groups = json.loads((analysis / "groups.json").read_text())
    details = {g["key"]: g for g in groups}
    primary = [g["key"] for g in groups if g["level"] not in {"control", "one_library"}]
    mechanics = [key + "/all4" for key in MECHANISMS]
    cross = ["cross_bias/family_A", "cross_bias/family_B", "cross_bias/all16"]
    headline_groups = ["unbiased"] + mechanics + cross

    def cell(group: str, metric: str, method: str = "raw_arithmetic", layer: str = "expected",
             exposure: float = -1., domain: str = "complete_fragment", cohort: str = "all") -> pd.Series:
        selection = summaries[(summaries.group == group) & (summaries.metric == metric)
            & (summaries.method == method) & (summaries.layer == layer)
            & (summaries.incoming_exposure == exposure) & (summaries.domain == domain)
            & (summaries.cohort == cohort)]
        if len(selection) != 1:
            raise ValueError(f"Missing/ambiguous summary: {group, metric, method, layer, exposure, domain, cohort}")
        return selection.iloc[0]

    def value(group: str, metric: str, **kwargs) -> float:
        return float(cell(group, metric, **kwargs)["median"])

    def formatted(group: str, metric: str, *, iqr: bool = False, **kwargs) -> str:
        row = cell(group, metric, **kwargs)
        if not np.isfinite(row["median"]):
            return "undefined"
        percentage = "recall" in metric or "precision" in metric or metric == "retained_fraction"
        scale = 100 if percentage else 1
        number = f"{scale*row['median']:.1f}%" if percentage else f"{row['median']:.3f}"
        if iqr:
            number += f" <small>[{scale*row['q25']:.3f}, {scale*row['q75']:.3f}]</small>"
        return number

    def table(keys: list[str], metrics: list[str], *, method: str = "raw_arithmetic", layer: str = "expected",
              exposure: float = -1., cohort: str = "all", include_n: bool = True) -> str:
        heading = "<tr><th>Pool</th>" + "".join(f"<th>{METRIC_LABELS[m]}</th>" for m in metrics)
        heading += "<th>PCC N</th>" if include_n else ""
        rows = []
        for key in keys:
            kwargs = dict(method=method, layer=layer, exposure=exposure, cohort=cohort)
            rows.append("<tr><td>" + html.escape(group_label(key)) + "</td>" + "".join(
                "<td>" + formatted(key, m, **kwargs) + "</td>" for m in metrics)
                + (f"<td>{int(cell(key, 'pcc', **kwargs)['n_defined']):,}</td>" if include_n else "") + "</tr>")
        return '<div class="table-scroll"><table class="metrics"><thead>' + heading + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"

    figure_dir = output / "figures"
    figure_dir.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "font.family": "DejaVu Sans"})
    def save(fig, name):
        fig.savefig(figure_dir / (name + ".svg"), bbox_inches="tight")
        fig.savefig(figure_dir / (name + ".png"), dpi=165, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(18, 10), sharey=True, layout="constrained")
    y = np.arange(len(primary))
    for ax, metric in zip(axes, ["pcc", "spearman", "top10_recall", "rmse"]):
        for offset, method, color, label in [(-.13, "raw_arithmetic", COLORS[0], "Pool raw counts/means"),
                                           (.13, "equal_shape_arithmetic", COLORS[1], "Equal per-library shapes")]:
            med, lo, hi = [], [], []
            for key in primary:
                row = cell(key, metric, method=method)
                med.append(row["median"]); lo.append(row["median"]-row["q25"]); hi.append(row["q75"]-row["median"])
            ax.errorbar(med, y+offset, xerr=[lo, hi], fmt="o", ms=4.5, lw=1.2, color=color, label=label)
        ax.grid(axis="x", alpha=.25); ax.set_xlabel(METRIC_LABELS[metric])
        ax.set_title(METRIC_LABELS[metric] + (" ↑" if metric != "rmse" else " ↓"))
        if metric != "rmse":
            ax.axvline(1, color="#6b7382", lw=1, ls=":"); ax.set_xlim(0, 1.03)
        else:
            ax.set_xlim(left=0)
    axes[0].set_yticks(y, labels=[group_label(k) for k in primary], fontsize=9)
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower left", fontsize=9)
    fig.suptitle("Noise-free generating means versus the biological pair mean", fontsize=16)
    save(fig, "expected_pooling")

    exposures = sorted(summaries.loc[summaries.layer == "counts", "incoming_exposure"].unique())
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.8), layout="constrained")
    for ax, metric in zip(axes, ["pcc", "spearman", "top10_recall", "rmse"]):
        for index, key in enumerate(mechanics + ["cross_bias/all16"]):
            ys = [value(key, metric, layer="counts", exposure=e) for e in exposures]
            label = MECHANISMS[key.split("/")[0]] if key not in cross else "All 16 views"
            ax.plot(exposures, ys, marker="o", color=COLORS[index], label=label)
            ax.axhline(value(key, metric), color=COLORS[index], ls=":", lw=1, alpha=.7)
        ax.set_xscale("log"); ax.set_xticks(exposures, labels=[f"{e:g}" for e in exposures])
        ax.set_xlabel("Incoming exposure per view and replica")
        ax.set_title(METRIC_LABELS[metric]); ax.grid(alpha=.25)
        if metric != "rmse":
            ax.set_ylim(0, 1.02)
        else:
            ax.set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=9)
    fig.suptitle("Saved counts: depth reduces sampling error, not capture distortion", fontsize=15)
    save(fig, "saved_counts_by_exposure")

    example = json.loads((analysis / "example.json").read_text())
    truth = np.asarray(example["q_bar"])
    mask = np.asarray(example["complete_fragment_mask"], dtype=bool)
    def unit_profile(x):
        x = np.asarray(x)
        return x / x[mask].mean()
    fig, axes = plt.subplots(5, 1, figsize=(16, 12), sharex=True, layout="constrained")
    for index, (key, profiles) in enumerate(example["profiles"].items()):
        ax = axes[index]
        ax.plot(unit_profile(truth), color="#172b3b", lw=1.3, label=r"Biological pair mean $\hat{q}$")
        ax.plot(unit_profile(profiles["expected_raw"]), color=COLORS[index], lw=1, alpha=.9, label="Noise-free pooled captured means")
        ax.plot(unit_profile(profiles["counts_at_max_exposure"]), color=COLORS[index], lw=.55, alpha=.35, label=f"Pooled counts, incoming exposure {example['incoming_exposure']:g}")
        valid = np.flatnonzero(mask)
        ax.axvspan(0, valid[0]-.5, color="#edf1f4"); ax.axvspan(valid[-1]+.5, len(mask)-1, color="#edf1f4")
        ax.set_ylabel("Unit-mean shape"); ax.set_title(group_label(key), fontsize=11, loc="left")
        ax.grid(alpha=.2)
    axes[0].legend(loc="upper right", ncol=3, fontsize=9)
    axes[-1].set_xlabel("Modeled P-site codon index (zero-based)")
    fig.suptitle(f"Illustration: {example['transcript_id']} · first eligible length, not selected by performance", fontsize=14)
    save(fig, "example_profiles")

    key = "cross_bias/all16"
    expected = {metric: value(key, metric) for metric in ["pcc", "spearman", "top10_recall", "rmse"]}
    high = {metric: value(key, metric, layer="counts", exposure=max(exposures)) for metric in expected}
    rows_boundary = []
    for k in mechanics + [key]:
        rows_boundary.append("<tr><td>" + html.escape(group_label(k)) + "</td>" + "".join(
            "<td>" + formatted(k, metric, domain=domain) + "</td>"
            for metric in ["pcc", "top10_recall", "rmse"] for domain in ["complete_fragment", "full_cds"]) + "</tr>")
    boundary = '<div class="table-scroll"><table class="metrics"><thead><tr><th>Noise-free raw pool</th><th>PCC interior</th><th>PCC full</th><th>Recall interior</th><th>Recall full</th><th>RMSE interior</th><th>RMSE full</th></tr></thead><tbody>' + "".join(rows_boundary) + "</tbody></table></div>"
    chosen_metrics = ["pcc", "spearman", "top10_recall", "top10_precision", "rmse", "retained_fraction"]
    count_tables = "".join(f"<h3>Incoming exposure {e:g}</h3>" + table(headline_groups, chosen_metrics, layer="counts", exposure=e) for e in exposures)
    ledger = "<ul>" + "".join(f"<li><a href='{name}'>{label}</a></li>" for name, label in [
        ("summary.csv", "Complete median, IQR, mean and defined-N table"),
        ("per_transcript.parquet", "Every per-transcript metric, including undefined results"),
        ("groups.json", "Exact dataset membership of each pool"), ("checks.json", "Domain, conventions, bounds and implementation checks"),
        ("manifest.json", "Bounded run: command, environment, hashes before/after, declared outputs"),
        ("example.json", "Numerical profiles used in the illustration"), ("stdout.txt", "Analysis progress and completion log"),
        ("stderr.txt", "Regression-test output and warnings")]) + "</ul>"
    single_library_keys = [g["key"] for g in groups if g["level"] == "one_library"]
    full_body = f"""<nav><a href="#conclusion">Conclusion</a><a href="#meaning">Dataset meaning</a><a href="#math">Pooling logic</a><a href="#metrics">Metrics</a><a href="#expected">Noise-free results</a><a href="#counts">Saved counts</a><a href="#boundaries">Boundaries</a><a href="#example">Example</a><a href="#scope">Limitations</a></nav>
<section id="conclusion"><h2>1. What these results establish</h2>
<p class="callout">Across {checks['transcripts']:,} transcripts, averaging all 16 biased views gives median <b>PCC {expected['pcc']:.3f}</b>, <b>Spearman {expected['spearman']:.3f}</b>, <b>top-10% site recall {100*expected['top10_recall']:.1f}%</b>, and <b>RMSE {expected['rmse']:.3f}</b> against q̂, even <b>without count noise</b>. The target is the actual mean of the two finite TASEP biological replicas, not the kinetic target K.</p>
<p>For that pool, {100*checks['all16_expected_primary_fraction_rmse_gt_0p1']:.1f}% of transcripts have noise-free shape RMSE &gt; 0.1; {100*checks['all16_expected_primary_fraction_top10_recall_below_0p8']:.1f}% have site recall &lt; 80%; and {100*checks['all16_expected_primary_fraction_pcc_below_0p95']:.1f}% have PCC &lt; 0.95. These thresholds summarize this collection; they are not universal definitions of acceptable recovery.</p>
<p class="caption">Those proportions use the entire prepared cohort as the denominator. The one transcript with a single interior position is unclassified; metric medians and IQRs use only defined values, with their N reported separately.</p>
<p>At incoming exposure {max(exposures):g}, the saved all16 count pool has median PCC {high['pcc']:.3f}, Spearman {high['spearman']:.3f}, site recall {100*high['top10_recall']:.1f}%, RMSE {high['rmse']:.3f}. More observations help, but averaging does not exactly remove the tested positional capture effects. <b>This does not prove a learned correction can identify the biological signal, or that every possible weighted estimator must fail.</b> Judge how substantial the residual is from the full metric table, not from a binary success label.</p>
</section>
<section id="meaning"><h2>2. What is being averaged?</h2>
<ul><li><b>Two biological replicas:</b> q₁ and q₂ are separately recorded TASEP trajectories, each normalized before capture to mean one over the modeled CDS. Every capture view sees this same pair.</li>
<li><b>Four mechanisms:</b> fragment-end motifs; variable fragment lengths; length/GC/motif-pair effects; and additional common/protocol-family effects.</li>
<li><b>A1, A2, B1, B2:</b> four capture libraries per mechanism. A1/A2 belong to family A; B1/B2 to family B. They do not label the TASEP replicas. Only mechanism 4 adds an explicit shared family effect; A/B labels in mechanisms 1–3 are grouping labels, not guaranteed within-family similarity.</li>
<li><b>One-library consensus:</b> (rep1 counts + rep2 counts)/2. Two libraries in a family provide four count vectors; one mechanism supplies eight; all16 supplies 32. There are still only <b>two underlying biological realizations</b>.</li>
<li><b>Equal raw weights:</b> all copies contribute equally. Mechanisms with greater capture efficiency contribute more of the outgoing reads. The alternative <b>equal-shape mean</b> first divides each library consensus by its own full-CDS mean, then averages these shapes; no weights are optimized against q̂.</li></ul>
</section>
<section id="math"><h2>3. Why averaging need not recover the biological profile</h2>
<p>Fix one transcript. Let i denote its modeled codon position, d a capture library, and r one of the two biological replicas. E is the incoming exposure; c[d,i] is that library's capture probability. Current replica exposure multipliers are both one.</p>
<pre>q_hat[i] = (q[1,i] + q[2,i]) / 2

mu[d,r,i] = E * q[r,i] * c[d,i]

mean_r mu[d,r,i] = E * q_hat[i] * c[d,i]

P_group[i] = mean_d mean_r mu[d,r,i]
           = E * q_hat[i] * mean_d c[d,i]</pre>
<p>The biological-replica averaging and library averaging commute because every library contains the same two replicas with equal exposure. Within-family averaging, averaging all four libraries, and then averaging four mechanisms are just differently grouped arithmetic sums. They cannot eliminate a positional component that remains in the average capture probability.</p>
<pre>N_D(v)[i] = v[i] / mean_{{j in D}} v[j]

N_D(P_group) = N_D(q_hat)
if and only if mean_d c[d,i] is constant over the positive-q_hat domain D.</pre>
<p>D is the same domain for prediction and truth: primarily the complete-fragment interior. This statement concerns exact shape equality, <b>not PCC = 1</b>; an additive offset can preserve PCC while changing the shape. Uniform capture loss changes yield but not these scale-invariant shape metrics. Positional capture changes can affect both.</p>
<p>For the equal-shape alternative, the corresponding effective capture is mean_d {{c[d,i] / mean_j(q_hat[j] * c[d,j])}}, with the denominator taken over the full CDS before pooling. The same constant-effective-capture condition applies. Normalization removes a scalar, not an arbitrary positional distortion.</p>
<p>The expected layer is a direct structural diagnostic, not the claim that a single high-exposure NB2 draw becomes noiseless: Var(Y) = mu + alpha*mu² with alpha = 0.1. Increasing E reduces the Poisson component of relative noise, while fixed-alpha overdispersion remains at a fixed number of independent count vectors.</p>
</section>
<section id="metrics"><h2>4. Precisely defined metrics and exclusions</h2>
<div class="table-scroll"><table><thead><tr><th>Metric</th><th>Meaning and convention</th></tr></thead><tbody>
<tr><td>PCC</td><td>Pearson correlation across codons within a transcript. Undefined for a constant prediction or target; no concatenation across transcripts.</td></tr>
<tr><td>Spearman</td><td>PCC of average ranks. Equal count values receive equal average ranks; no artificial ordering of tied zeros.</td></tr>
<tr><td>RMSE</td><td>Root-mean-square error between prediction and q̂ after separately setting their arithmetic means to one on the selected domain. This is a shape error, not an error in absolute counts or yield.</td></tr>
<tr><td>Top-10% and top-5% sites</td><td>Values strictly greater than each profile's own 90th or 95th percentile. Truth and prediction thresholds are separate. Recall = recovered true high-occupancy sites / true high-occupancy sites. Precision = correct predicted sites / predicted sites. Ties can make the set smaller than nominal 10% or 5%.</td></tr>
<tr><td>Local peaks</td><td>Actual local maxima of unit-mean profiles, minimum prominence 0.5, minimum distance 3 codons; matched one-to-one within ±2 codons. Endpoints are not detected as local maxima. Both recall and precision/F1 are needed: predicting many maxima can inflate recall. This is a heuristic, separate from top-decile site overlap.</td></tr>
<tr><td>Retained yield</td><td>Mean unnormalized pooled profile / (E * mean q̂) over the full modeled CDS. For expected profiles, use E = 1. The equal-shape method shares the raw group's yield annotation; its renormalized profiles do not estimate physical yield.</td></tr>
<tr><td>Domains and invalid values</td><td>Primary mask excludes the first 5 and final 6 modeled codons where complete candidate fragments are unavailable. Full-CDS sensitivity is separate. Domains with fewer than 2 positions have undefined scores. All-zero count profiles remain recorded: undefined correlation/RMSE but zero recall when true peaks exist. An all-zero constituent makes equal-shape pooling undefined; no silent dropping, smoothing or pseudocounts.</td></tr>
<tr><td>Aggregation</td><td>Median over transcripts, with IQR and defined-N saved for each metric. Defined-N can differ between metrics. One very short transcript has only one interior position. All-transcript results are descriptive; existing common test IDs are also reported separately. No new random draws or training.</td></tr>
</tbody></table></div>
</section>
<section id="expected"><h2>5. Noise-free means: residual capture distortion</h2>
<p>These profiles are generated means E*q[r]*c averaged across the exact saved biological pair, with no NB2 sampling noise. Tables show transcript medians on the interior mask. This isolates the average capture effect, even if the sampled count pool is very sparse.</p>
<h3>All raw arithmetic pools: within families and across mechanisms</h3>
{table(['unbiased']+primary, chosen_metrics)}
<h3>Normalize each library before pooling</h3>
<p>This is an alternative analysis, not a change to data generation. It gives equal weight to outgoing shapes rather than outgoing read mass. It is not guaranteed to improve any metric.</p>
{table(primary, chosen_metrics, method='equal_shape_arithmetic')}
<figure><img src="figures/expected_pooling.svg" alt="Median and IQR of PCC, Spearman, high-site recall and RMSE for family and cross-mechanism pools"><figcaption class="caption">Points: transcript medians. Horizontal ranges: 25th–75th percentiles, not confidence intervals. Blue: raw arithmetic mean. Orange: individually normalized library shapes. Target: q̂, not K.</figcaption></figure>
<h3>True local maxima, not just high-valued sites</h3>
{table(headline_groups, ['local_peak_recall','local_peak_precision','local_peak_f1'])}
<details><summary>Individual libraries, each already averaging two biological replicas</summary>{table(single_library_keys, chosen_metrics)}</details>
<h3>Same noise-free comparison on the existing test IDs</h3>
{table(headline_groups, chosen_metrics, cohort='existing_test')}
</section>
<section id="counts"><h2>6. Actual saved counts at all three exposures</h2>
<p>These rows include count noise. Exposure is <b>before capture</b>, per library and replica, not fixed outgoing reads. Larger pools use more count observations and different yields; comparison with the one-view unbiased control is <b>not a matched-read-budget test</b>.</p>
{count_tables}
<h3>Within-family count pooling at highest exposure</h3>
{table([g['key'] for g in groups if g['level']=='within_family'], chosen_metrics, layer='counts', exposure=max(exposures))}
<h3>Local maxima in the highest-exposure count pools</h3>
{table(headline_groups, ['local_peak_recall','local_peak_precision','local_peak_f1'], layer='counts', exposure=max(exposures))}
<figure><img src="figures/saved_counts_by_exposure.svg" alt="Recovery metrics for saved counts versus incoming exposure"><figcaption class="caption">Solid curves: raw arithmetic count pooling; dotted horizontal lines: noise-free medians for the same groups. The curves need not approach the dotted lines exactly at a fixed number of NB2 draws.</figcaption></figure>
<h3>Existing held-out transcript IDs at highest exposure</h3>
{table(headline_groups, chosen_metrics, layer='counts', exposure=max(exposures), cohort='existing_test')}
<p>Full equal-shape count results, top-5% recall, F1/Jaccard, means, IQR and defined-N are in <a href="summary.csv">summary.csv</a>; individual scores are in the Parquet file.</p>
</section>
<section id="boundaries"><h2>7. Does including the CDS ends cause the finding?</h2>
<p>Noise-free means, raw pooling, same transcripts. Interior and whole-CDS metrics each use their own explicitly stated support for normalization, ranks and peak thresholds. Full-CDS count sensitivities for these groups are also saved. Interior results establish whether distortion remains away from incomplete-fragment boundaries; they do not test a trained network's boundary behavior.</p>
{boundary}
</section>
<section id="example"><h2>8. What the pooled profiles look like</h2>
<p>Transcript <code>{html.escape(example['transcript_id'])}</code>: {html.escape(example['selection'])}. Each curve is rescaled to mean one on the interior domain for shape comparison; this does not alter the stored captured means or counts. Gray edge areas are excluded from the primary metrics. This single example is illustrative; the population tables above determine the conclusion.</p>
<figure><img src="figures/example_profiles.svg" alt="Biological pair mean compared with pooled generating means and sampled counts for all four mechanisms and the all16 pool"></figure>
</section>
<section id="scope"><h2>9. Interpretation, limits, and what a model must beat</h2>
<ul><li><b>Supported:</b> in this particular constructed collection, equal-copy and equal-shape arithmetic pooling can leave positional capture distortion relative to the actual biological pair mean. Its magnitude is measured, not assumed.</li>
<li><b>Not supported:</b> a trained learned-γ model must outperform these baselines, or biological/technical factorization is identifiable from the biased profiles alone. A common positional technical component can still be indistinguishable from a shared biological component without a justified structural assumption.</li>
<li><b>Not independent mechanisms:</b> the four constructions reuse saved motif coefficients and the same two biological trajectories. More views can reduce independent count noise without giving equivalent new information about a common capture component.</li>
<li><b>Generator realism:</b> these are constructed sequence-dependent retention stress settings, not estimates of wet-lab capture probabilities. Recovering q̂ here is not the same task as recovering the pre-traffic kinetic target K.</li>
<li><b>Next fair model comparison:</b> use the same q̂, transcript test IDs, mask, peak settings and exposures for γ=1 and learned-γ models. Include raw and equal-shape means. Compare observation fitting separately from latent recovery, and do not interpret better count likelihood as automatically better biological recovery.</li></ul>
</section>
<section id="reproduce"><h2>10. Files, verification and reproducible execution</h2>
<p>All {checks['saved_count_tables']} count tables were authenticated against the saved data manifest; {checks['count_triplets_checked']:,} replica/replica/mean triplets checked. Biological q̂ is checked against its two component profiles, and sequence/capture masks are reconstructed for every transcript. Twelve regression tests cover independent SciPy correlations, ties, zero counts, shape/yield cases and exhaustive small-domain one-to-one peak matching.</p>
<pre>.venv/bin/python -m unittest Tests.test_synthetic_tasep_capture_pooling -v
.venv/bin/python -u analyses/analyze_synthetic_tasep_capture_pooling.py \\
  --output-dir results/synthetic_tasep_capture_pooling_new_run
.venv/bin/python analyses/report_synthetic_tasep_capture_pooling.py \\
  --analysis-dir results/synthetic_tasep_capture_pooling_new_run</pre>
<p>The numerical run is bounded and hash-pinned through the computation-audit runner; its exact invocation is stored in the manifest. The renderer operates only on derived outputs. No model, synthetic counts, generator settings or original documentation are modified.</p>
{ledger}
</section>""".replace("\n+", "\n")
    report = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>TASEP capture pooling versus biological replicas</title><style>{STYLE}</style></head>
<body><header><small>RiboUnmix · empirical pooling audit · {datetime.now(timezone.utc).date().isoformat()}</small><h1>Does averaging recover the biological pair mean?</h1><p>New unnormalized TASEP capture collection · 19,290 transcripts · 16 biased views · three incoming exposures · target q̂ rather than K</p></header>
<main>{full_body}<p class="footer">Offline HTML; linked SVGs, tables and provenance use relative paths. No model training was performed.</p></main></body></html>"""
    document = BeautifulSoup(report, "html.parser")
    for link in document.find_all("a", href=True):
        href = link["href"]
        if not href.startswith("#"):
            link["href"] = os.path.relpath(analysis / href, output)
    (output / "report.html").write_text(str(document), encoding="utf-8")
    metadata = {"report": str(output / "report.html"), "all16_expected_interior_raw": expected,
                "all16_count_high_exposure_raw": high, "figures": 3}
    print(json.dumps(metadata, indent=2))
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="Optional separate fresh report directory")
    args = parser.parse_args()
    build(args.analysis_dir.resolve(), args.output_dir.resolve() if args.output_dir else None)
