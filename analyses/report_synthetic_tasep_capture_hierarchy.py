#!/usr/bin/env python3
"""Readable offline HTML and figures for the requested averaging hierarchy."""
from __future__ import annotations
import argparse
import html
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyses.analyze_synthetic_tasep_capture_hierarchy import FAMILIES

LABELS = {"pcc":"PCC", "spearman":"Spearman", "rmse":"RMSE",
    "top10_recall":"Top-10% site recall", "top10_precision":"Top-10% site precision",
    "local_peak_recall":"Local-peak recall (±2)", "local_peak_precision":"Local-peak precision (±2)",
    "local_peak_recall_exact":"Local-peak recall (exact)"}
STAGES = ["single_replica", "replica_pair", "family_mean", "all_families"]
STAGE_LABELS = ["Individual\nreplicas", "Two-replica\nmean", "Four-setting\nfamily mean", "Four-family\ngrand mean"]
COLORS = ["#20536e", "#17857e", "#a96524", "#86549c"]
CSS = """
:root{--ink:#193446;--muted:#506574;--line:#d6e2e8;--accent:#0c7976}*{box-sizing:border-box}
body{margin:0;background:#eef3f5;color:var(--ink);font:16px/1.65 system-ui,sans-serif}
main{max-width:1220px;margin:25px auto;padding:30px 40px;background:white;border-radius:14px}
header{background:#173d52;color:white;border-radius:10px;padding:30px}header p{color:#dceaf0}
h1{line-height:1.2;font-size:32px}h2{margin-top:42px;border-bottom:1px solid var(--line);padding-bottom:9px}
h3{margin-top:26px}a{color:var(--accent)}nav{display:flex;flex-wrap:wrap;gap:18px;margin:18px 0}
.callout{padding:18px 22px;border-left:4px solid var(--accent);background:#eaf5f2}
.warning{border-color:#ae702c;background:#faf3e8}.small,.caption{font-size:14px;color:var(--muted)}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;margin:16px 0}
th,td{text-align:right;padding:9px;border-bottom:1px solid var(--line);vertical-align:top}th{background:#edf3f6}
th:first-child,td:first-child{text-align:left}td:first-child{min-width:190px}details{border:1px solid var(--line);padding:12px 16px;border-radius:8px;margin:12px 0}
summary{cursor:pointer;font-weight:600}pre{background:#f1f5f7;padding:20px;overflow:auto;line-height:1.8;border-radius:8px}
img{width:100%;height:auto}code{overflow-wrap:anywhere}li{margin:7px 0}.grid{display:grid;grid-template-columns:1fr 1fr;gap:22px}
@media(max-width:700px){main{padding:16px;margin:5px}.grid{display:block}header{padding:20px}h1{font-size:25px}}
@media print{body,main{background:white;margin:0;padding:0}nav{display:none}details{break-inside:avoid}}
"""


def name(group: str) -> str:
    if group.startswith("biology/"):
        return {"q1":"Biological replica q₁", "q2":"Biological replica q₂", "q_hat":"Biological pair mean q̂"}[group.split("/")[1]]
    if group == "unbiased":
        return "Unbiased control: two-replica mean"
    if group == "cross_bias/all16":
        return "All four bias families (16 settings)"
    family, setting = group.split("/")[:2]
    return FAMILIES[family] + (": mean of four settings" if setting == "all4" else ": " + setting.replace("capture_", ""))


def build(analysis: Path, output: Path) -> None:
    checks = json.loads((analysis / "checks.json").read_text())
    if checks["smoke_only"] or not checks["complete"]:
        raise ValueError("A complete population analysis is required")
    if json.loads((analysis / "manifest.json").read_text())["run"]["status"] != "completed":
        raise ValueError("Bounded computation did not complete")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "report.html").exists():
        raise FileExistsError("Use a new report directory")
    frame = pd.read_csv(analysis / "summary.csv")
    table_index = frame.set_index(["kind","cohort","layer","incoming_exposure","target","group","metric"])
    def row(group, metric, *, target="q_hat", exposure=-1., kind="profile", cohort="all"):
        result = table_index.loc[(kind,cohort,"expected" if exposure < 0 else "counts",exposure,target,group,metric)]
        if not isinstance(result, pd.Series):
            raise ValueError("Ambiguous summary row")
        return result
    def value(group, metric, **kw):
        return float(row(group, metric, **kw)["median"])
    def fmt(group, metric, **kw):
        r = row(group, metric, **kw)
        if not np.isfinite(r["median"]):
            return "undefined"
        return f"{100*r['median']:.1f}%" if "recall" in metric or "precision" in metric else f"{r['median']:.3f}"
    def table(groups, metrics, **kw):
        text = '<div class="scroll"><table><thead><tr><th>Profile</th>' + ''.join(f'<th>{LABELS[m]}</th>' for m in metrics) + '<th>PCC N</th></tr></thead><tbody>'
        for g in groups:
            text += '<tr><td>'+html.escape(name(g))+'</td>'+''.join('<td>'+fmt(g,m,**kw)+'</td>' for m in metrics)+f'<td>{int(row(g,"pcc",**kw)["n_defined"]):,}</td></tr>'
        return text+'</tbody></table></div>'
    def gain_table(groups, target, exposure):
        text='<div class="scroll"><table><thead><tr><th>Parent average</th><th>Paired PCC gain</th><th>PCC improved</th><th>Paired site-recall gain</th><th>Paired RMSE reduction</th><th>Paired PCC N</th></tr></thead><tbody>'
        for g in groups:
            r=row(g,"pcc",target=target,exposure=exposure,kind="paired_gain")
            recall=value(g,"top10_recall",target=target,exposure=exposure,kind="paired_gain")
            rmse=value(g,"rmse",target=target,exposure=exposure,kind="paired_gain")
            text+=f'<tr><td>{html.escape(name(g))}</td><td>{r["median"]:+.3f}</td><td>{100*r["fraction_positive"]:.1f}%</td><td>{100*recall:+.1f} pp</td><td>{rmse:+.3f}</td><td>{int(r["n_defined"]):,}</td></tr>'
        return text+'</tbody></table></div>'
    family_groups = [f+"/all4" for f in FAMILIES]
    grand = "cross_bias/all16"
    settings = [f+"/capture_"+s for f in FAMILIES for s in ["A1","A2","B1","B2"]]
    main_metrics = ["pcc","spearman","top10_recall","rmse"]
    exposures = checks["incoming_exposures"]
    figure_dir = output / "figures"
    figure_dir.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "svg.fonttype":"none",
                         "axes.spines.top":False, "axes.spines.right":False})
    def save(fig, key):
        fig.savefig(figure_dir/(key+".svg"), bbox_inches="tight")
        fig.savefig(figure_dir/(key+".png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
    fig, axes = plt.subplots(2,4,figsize=(17,9),layout="constrained")
    for i, target in enumerate(["q_hat","K"]):
        for j, metric in enumerate(main_metrics):
            ax = axes[i,j]
            for c, e in enumerate(exposures+[-1.]):
                vals=[value("stage/"+s,metric,target=target,exposure=e,kind="stage_average_score") for s in STAGES]
                ax.plot(range(4),vals,marker="o",color=COLORS[c],ls="--" if e < 0 else "-",
                        label="No count noise" if e<0 else f"Exposure {e:g}")
            ax.set_xticks(range(4),STAGE_LABELS,fontsize=9)
            ax.set_title(("Target q̂ · " if target=="q_hat" else "Target K · ")+LABELS[metric])
            ax.grid(alpha=.2)
            if metric != "rmse":
                ax.set_ylim(0,1.02)
            else:
                ax.set_ylim(bottom=0)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=4)
    fig.suptitle("The requested hierarchy, keeping the three exposures separate",fontsize=16)
    save(fig,"hierarchy")

    fig, axes=plt.subplots(2,2,figsize=(13,10),layout="constrained")
    y=np.arange(5)
    for i,target in enumerate(["q_hat","K"]):
        for j,metric in enumerate(["pcc","top10_recall"]):
            ax=axes[i,j]
            for index,g in enumerate(family_groups+[grand]):
                r=row(g,metric,target=target)
                med=r["median"]
                ax.errorbar(med,index,xerr=[[med-r["q25"]],[r["q75"]-med]],fmt="o",color=COLORS[0],capsize=3)
            ax.set_yticks(y,[FAMILIES[f] for f in FAMILIES]+["All four bias families"],fontsize=9)
            ax.invert_yaxis();ax.set_xlim(0,1.02);ax.grid(axis="x",alpha=.2)
            ax.set_title(("q̂" if target=="q_hat" else "K")+" · "+LABELS[metric])
    fig.suptitle("No count noise: family means and the grand mean\nPoints = transcript medians; bars = transcript IQR (not confidence intervals)",fontsize=14)
    save(fig,"expected_families")

    # The four family means and grand mean for a preselected transcript.
    example=json.loads((analysis/"example_exposure_20.json").read_text())
    expected=json.loads((analysis/"example_expected.json").read_text())
    if example["transcript_id"] != expected["transcript_id"]:
        raise ValueError("Example transcript differs across phases")
    mask=np.asarray(example["complete_fragment_mask"],dtype=bool)
    q=np.asarray(example["q_hat"]);k=np.asarray(example["K"])
    def shape(x):
        a=np.asarray(x);return a/a[mask].mean()
    fig,axes=plt.subplots(5,1,figsize=(16,12),layout="constrained",sharex=True)
    for i,g in enumerate(family_groups+[grand]):
        ax=axes[i]
        ax.plot(shape(q),color="#173d52",lw=1.2,label=r"Biological pair mean $\hat{q}$")
        ax.plot(shape(k),color="#747b85",lw=.8,alpha=.8,label="Kinetic reference K")
        ax.plot(shape(expected["profiles"][g]),color="#b05f20",lw=1,label="No count noise")
        ax.plot(shape(example["profiles"][g]),color="#18887e",lw=.7,alpha=.6,label="Saved counts, exposure 20")
        ax.axvspan(0,4.5,color="#e8eef1");ax.axvspan(len(q)-6.5,len(q)-1,color="#e8eef1")
        ax.set_title(name(g),loc="left",fontsize=10);ax.set_ylabel("Mean-one shape");ax.grid(alpha=.2)
    axes[0].legend(ncol=4,fontsize=9,loc="upper right")
    axes[-1].set_xlabel("Modeled P-site codon index (zero-based)")
    fig.suptitle(f"Illustration: {example['transcript_id']} · selected by length/order, not by recovery score",fontsize=14)
    save(fig,"profiles")

    count_sections=""
    for e in exposures:
        count_sections+=f'<h3>Incoming exposure E = {e:g}</h3><div class="grid">'
        for target in ["q_hat","K"]:
            count_sections+=f'<div><h4>Target {"q̂" if target=="q_hat" else "K"}</h4>'+table(family_groups+[grand],main_metrics,target=target,exposure=e)+"</div>"
        count_sections+='</div><details><summary>All 16 settings after averaging their two replicas</summary>'
        for target in ["q_hat","K"]:
            count_sections+=f'<h4>Target {"q̂" if target=="q_hat" else "K"}</h4>'+table(settings,main_metrics,target=target,exposure=e)
        count_sections+='</details>'
        count_sections+='<details><summary>Paired changes: two replicas → setting mean, then four settings → family mean</summary><p>Parent minus the mean score of its children, calculated within each transcript before summarizing. Positive values indicate improvement; pp = percentage points.</p>'
        for target in ["q_hat","K"]:
            count_sections+=f'<h4>Target {"q̂" if target=="q_hat" else "K"}</h4>'+gain_table(settings+family_groups,target,e)
        count_sections+='</details>'

    paired='<div class="scroll"><table><thead><tr><th>Noise layer / target</th><th>Gain: average four families, PCC</th><th>Transcripts improved</th><th>Gain: average four families, site recall</th></tr></thead><tbody>'
    for e in [-1.]+exposures:
        for target in ["q_hat","K"]:
            r=row(grand,"pcc",target=target,exposure=e,kind="paired_gain")
            paired+=f'<tr><td>{"No count noise" if e<0 else f"E = {e:g}"} / {"q̂" if target=="q_hat" else "K"}</td><td>{r["median"]:+.3f}</td><td>{100*r["fraction_positive"]:.1f}%</td><td>{100*value(grand,"top10_recall",target=target,exposure=e,kind="paired_gain"):+.1f} percentage points</td></tr>'
    paired+='</tbody></table></div>'
    peaks=""
    for target in ["q_hat","K"]:
        peaks+=f'<h3>Target {"q̂" if target=="q_hat" else "K"}: no count noise</h3>'+table(family_groups+[grand],["pcc","top10_recall","top10_precision","local_peak_recall","local_peak_precision","local_peak_recall_exact"],target=target)

    biological=table(["biology/q1","biology/q2","biology/q_hat"],main_metrics,target="K")
    expected_tables=''.join(f'<h3>Target {"q̂" if target=="q_hat" else "K"}</h3>'+table(family_groups+[grand],main_metrics,target=target) for target in ["q_hat","K"])
    expected_tables+='<details><summary>All 16 settings without count noise</summary>'+''.join(f'<h4>Target {"q̂" if t=="q_hat" else "K"}</h4>'+table(settings,main_metrics,target=t) for t in ["q_hat","K"])+"</details>"
    controls=''.join(f'<h3>{"No count noise" if e<0 else f"E = {e:g}"}</h3>'+table(["unbiased"],main_metrics,exposure=e,target=t)+f'<p class="caption">Target {"q̂" if t=="q_hat" else "K"}.</p>' for e in [-1.]+exposures for t in ["q_hat","K"])
    # These comparisons reuse the same deterministic definitions, not fitted weights.
    qs={m:value(grand,m) for m in main_metrics}
    ks={m:value(grand,m,target="K") for m in main_metrics}
    high={m:value(grand,m,exposure=max(exposures)) for m in main_metrics}
    best_family=max(family_groups,key=lambda g:value(g,"pcc"))
    body=f'''<header><p>SYNTHETIC TASEP CAPTURE · HIERARCHICAL AVERAGING AUDIT</p>
<h1>Replicas → settings → bias families</h1>
<p>48 experimental cells × two replicas. Three separate incoming exposures. Two explicitly different recovery targets.</p></header>
<nav><a href="#design">Design</a><a href="#biology">Biological variation</a><a href="#counts">Saved counts</a><a href="#expected">Residual bias</a><a href="#peaks">Peaks</a><a href="#article">Article Section 2</a><a href="#reproduce">Evidence</a></nav>
<section><h2>What this calculation answers</h2>
<p class="callout">Without count noise, the mean across all four bias families has median <b>PCC {qs['pcc']:.3f}, Spearman {qs['spearman']:.3f}, top-10% site recall {100*qs['top10_recall']:.1f}%, RMSE {qs['rmse']:.3f}</b> against q̂. Against K the corresponding scores are <b>{ks['pcc']:.3f}, {ks['spearman']:.3f}, {100*ks['top10_recall']:.1f}%, {ks['rmse']:.3f}</b>. These are finite, measured residuals after exactly the requested averaging hierarchy.</p>
<p>At exposure 20, the saved-count grand mean has PCC {high['pcc']:.3f} and top-site recall {100*high['top10_recall']:.1f}% against q̂. The distinction between these count results and the no-count-noise results separates sampling limitations from persistent capture distortion. None of these comparisons establishes that a learned correction is superior or that arbitrary averaging estimators must fail.</p>
<p>The previous results were saved completely. Their raw two-replica, four-setting and all-16 means are algebraically the same as the corresponding means here. This report removes the extra A/B subgrouping from the main hierarchy, adds individual-replica baselines and the K target, and keeps exposures separate. The earlier normalize-each-setting-first alternative is <b>not</b> used here.</p></section>

<section id="design"><h2>1. Exactly what is averaged</h2>
<pre>For each incoming exposure E ∈ {{0.25, 2, 20}}, independently:

4 bias families
  × 4 settings per family: A1, A2, B1, B2
      × 2 count profiles: biological replica 1 and biological replica 2

Stage 0: individual replicas                     32 biased count profiles
Stage 1: mean(replica 1, replica 2), per setting  16 setting means
Stage 2: mean(A1, A2, B1, B2), per family         4 family means
Stage 3: mean(the four family means)              1 grand mean
</pre>
<p>Here “bias family” means one of the four mechanisms: fragment-end motifs; variable fragment lengths; length/GC/motif-pair effects; or shared/protocol-specific effects. A1/A2/B1/B2 are <b>four bias settings, not biological replicas</b>. The A/B labels matter structurally only in the fourth mechanism, where an extra shared A- or B-group effect is generated. The remaining mechanisms do not guarantee A1 and A2 are especially similar.</p>
<p>The same two biological TASEP profiles q₁ and q₂ are reused for all 16 settings and all three exposures. Thus 32 count vectors do <b>not</b> mean 32 independent biological replicas. Every level uses equal arithmetic weights on raw counts or raw generating means. The unbiased control is evaluated separately and never included in a biased pool.</p>
<p>The three exposure levels are independent sampling conditions, not observations to average together. E is incoming exposure before capture, so the actual observed depth also depends on each setting’s retention probability. Comparing families does not hold the outgoing read budget fixed.</p>
<img src="figures/hierarchy.svg" alt="Scores at individual-replica, setting-mean, family-mean and grand-mean levels, separately for q hat and K">
<p class="caption">At stages containing multiple profiles, first compute each profile’s score, average those scores within the same transcript, then show the median across transcripts. These are not correlations of concatenated positions. A “stage-average score” is not itself another pooled profile. Undefined constituents make that transcript’s stage score undefined; no silent renormalization of weights. At low exposure this can change the set of defined transcripts between stages, so the lines are descriptive distributions, not paired effect estimates. Use the separately reported paired gains for within-transcript comparisons.</p></section>

<section id="biology"><h2>2. Biological stochasticity is a separate comparison</h2>
<p>q̂ = (q₁ + q₂)/2 is the mean of the two finite TASEP recordings, each normalized to full-CDS mean one <em>before</em> applying capture. K is the positive, mean-one programmed kinetic reference. TASEP exclusion/traffic and finite recording can make the occupancy differ from K. The exact source profiles, without any capture or count sampling, give:</p>
{biological}
<p>This table measures the effect of averaging the two available biological realizations relative to K. The q̂-to-K score is a reference comparison, <b>not a universal upper bound</b>: a biased transformation or a learned estimator could accidentally or deliberately move a noisy q̂ closer to K.</p>
<p>When a setting’s two count replicas are averaged and compared with q̂, the target contains precisely the same underlying biological pair. This is the intended matched-pair recovery experiment, not a test of recovery of an independent future biological sample.</p>
<details><summary>Unbiased count controls, against both targets at every exposure</summary>{controls}</details></section>

<section id="counts"><h2>3. Results from the saved noisy counts</h2>
<p>All tables report median per-transcript scores on the complete-fragment interior. Click a setting table to see all 16 two-replica means. Every setting, family mean and grand mean is compared against both q̂ and K. Detailed individual-replica scores, quartiles and counts of defined metrics are in the downloadable results.</p>
{count_sections}
<h3>Does the next averaging step actually help?</h3>
<p>For each transcript, compute the parent score minus the mean score of its children. For RMSE the sign is reversed, so positive always means improvement. The table below is the final 4-family step. The CSV also includes all 16 two-replica gains and all four within-family gains. These are paired changes, not differences between unrelated medians.</p>{paired}
<p class="caption">The percentage improved uses transcripts with a defined paired change. A difference greater than 10⁻¹² counts as positive. A family can benefit from pooling noisy observations while retaining substantial systematic distortion.</p></section>

<section id="expected"><h2>4. What remains when count noise is removed?</h2>
<p>The no-count-noise profiles are the known conditional generating means, recomputed from the authenticated capture functions and the saved TASEP pair. They are not smoothed counts or fitted oracle weights.</p>
<pre>c[f,s,i] = retention probability at codon i for family f, setting s
μ[f,s,r,i] = E × q[r,i] × c[f,s,i]

Expected setting mean / E = q̂[i] × c[f,s,i]
Expected family mean / E  = q̂[i] × mean_s(c[f,s,i])
Expected grand mean / E   = q̂[i] × mean_f(mean_s(c[f,s,i]))
</pre>
<p>Since all settings use the same two biological profiles and equal replica exposure multipliers, this identity is exact. At every transcript the code checks the hierarchical grand mean against the flat mean over all 32 biased profiles. The common scalar E cancels from the reported shape metrics, so one expected-profile analysis applies to all three exposures.</p>
<p>Let c̄[i] denote the effective averaged capture probability. On a positive common domain, the pooled expected profile has exactly the same mean-one shape as q̂ if and only if c̄[i] is constant across positions. Agreement with K instead requires q̂[i] × c̄[i] to be proportional to K[i]. Neither condition follows merely from using four different bias mechanisms.</p>
<img src="figures/expected_families.svg" alt="Noise-free family and grand-mean recovery against q hat and K">
{expected_tables}
<p>The best of the four family means by median no-count-noise PCC against q̂ is <b>{html.escape(FAMILIES[best_family.split('/')[0]])}</b> ({value(best_family,'pcc'):.3f}); the grand mean is {qs['pcc']:.3f}. More varied settings are therefore not automatically a better bias-cancelling ensemble. Count-noise reduction and changing the average bias are different effects.</p>
<p class="warning callout">NB2 dispersion is fixed at α = 0.1. Increasing E reduces relative Poisson noise, but the variance term αμ² persists. The “no count noise” layer is a conditional expectation, <b>not the literal infinite-depth limit of two NB2 samples</b>.</p>
<pre>Conditional on the saved q₁, q₂ and capture functions:
Var(Y | μ) = μ + αμ²
Var((Y₁ + Y₂)/2 | q₁,q₂,c) = (Var(Y₁) + Var(Y₂))/4

For M independent count draws, Var(their mean | q,c) = Σ Var(Yⱼ) / M².
</pre>
<p>The last expression describes count sampling conditional on fixed biology. It must not be used to claim a 1/M decrease in biological variability here: that biological pair is shared across settings.</p></section>

<section id="peaks"><h2>5. What “peak recall” means here</h2>
<p><b>Top-10% site recall:</b> fraction of target sites strictly above its 90th percentile that also lie strictly above the prediction’s 90th percentile. Precision uses the prediction’s selected sites as denominator. Ties are not broken arbitrarily, so the selected fraction may be below 10%, especially at low count depth. These are high-occupancy sites, not necessarily local maxima.</p>
<p>At E = 0.25, even the aggregate site-recall score need not increase at the first averaging step: changing the count distribution can move its discrete 90th-percentile threshold and exclude a tied block of sites. This score is deliberately shown together with PCC, Spearman, RMSE and local-peak measures rather than being treated as a smooth measure of sampling variance.</p>
<p><b>Local-peak recall and precision:</b> local maxima after final mean-one scaling, with prominence ≥ 0.5 and at least three codons between peaks. The primary match permits ±2 codons with one-to-one matching. Exact-position recall is shown alongside it because dense peaks can make the ±2 score appear high. Endpoints are not local maxima. These are fixed analysis definitions, not a unique biological definition of a pause.</p>
{peaks}
<p>PCC and Spearman assess shape association, not exact recovery; PCC = 1 alone does not establish equality of normalized profiles. RMSE compares the final prediction and target after scaling each to its own mean over the evaluation domain. This scoring normalization changes no saved count or generating mean and prevents a uniform capture yield reduction from being mislabelled positional distortion.</p>
<p>All metrics use the same complete-fragment mask (first 5 and last 6 modeled codons excluded). Of 19,290 transcripts, one has only one interior codon, so correlation is undefined. Undefined cases remain in the saved records and each summary reports its defined N. No smoothing, count regeneration, pseudocounts or truth-optimized weights were used.</p></section>

<section><h2>6. A concrete profile example</h2>
<img src="figures/profiles.svg" alt="Biological pair mean, K, expected captured means and noisy pooled counts for one preselected transcript">
<p class="caption">The first reference-order transcript with 300–700 modeled codons was selected before scoring. Shaded boundary regions are excluded from metrics. Display scaling is solely for comparing shape; the full numeric profiles are retained in example_*.json.</p></section>

<section id="article"><h2>7. What this supports in “Limits of Ribo-seq profile reconstruction”</h2>
<p>The local PDF’s Section 2 (pp. 2–4) distinguishes a dataset-specific expected measurement, systematic deviation from an intended shared signal, and realization-specific variation. The measurements here support that distinction in the following precise sense.</p>
<div class="scroll"><table><thead><tr><th>Section 2 statement</th><th>Relevant comparison</th><th>Scope of evidence</th></tr></thead><tbody>
<tr><td>Replicate averaging reduces realization-specific variation.</td><td>Individual-replica scores versus paired means, at each fixed setting and exposure; unbiased controls; conditional variance formula.</td><td>Two saved biological realizations and their count samples. Correlation/peak metrics need not improve for every transcript, even when variance decreases.</td></tr>
<tr><td>Systematic experimental distortion remains in the expected measurement.</td><td>Expected captured setting, family and grand means versus q̂.</td><td>Residual shape errors persist without count noise for these capture settings. This is the most direct empirical illustration of that claim.</td></tr>
<tr><td>Learning the experimental mean is not equivalent to recovering the intended biological signal.</td><td>The generating mean is the exact conditional mean of captured counts, but differs from q̂ and K.</td><td>Illustrates a mismatch of supervision target and recovery target. It does not measure the generalization or capacity of an actual trained sequence model.</td></tr>
<tr><td>Choosing a shared component does not identify it from the decomposition alone.</td><td>q̂ and K are explicitly separate references; the averaged capture function can remain position-dependent.</td><td>Neither this pooling audit nor a high PCC supplies the missing identifiability assumptions.</td></tr>
</tbody></table></div>
<p class="callout">Supported wording: “In this constructed TASEP/capture benchmark, replica and cross-setting averaging reduce sampling effects but do not generally remove positional capture distortion. Residual error remains even for conditional generating means, showing that an accurately reconstructed measurement target need not equal the pre-capture biological profile.”</p>
<p>Do not describe this finite experiment as a proof that every possible average fails, or as evidence that RiboUnmix necessarily recovers the missing signal. Section 2’s population expectation conditions on sequence and dataset; this audit’s noise-free means additionally condition on the <em>two realized TASEP profiles</em>. With only this pair, population biological variance and a universal reconstruction ceiling are not estimated. The same two trajectories and some capture coefficients are reused across families, which limits independence. Increased pool size also increases the number of count measurements and can change total yield.</p></section>

<section id="reproduce"><h2>8. Saved evidence and reproducibility</h2>
<p>The earlier analysis is preserved at <a href="../../synthetic_tasep_capture_pooling_20261010/report/report.html">the previous pooling report</a>. No model, count data, generation settings, or article text was changed for this analysis.</p>
<ul><li><a href="../summary.csv">All summaries, stage-average scores and paired gains (CSV)</a></li>
<li><a href="../metrics_expected.parquet">No-count-noise per-transcript metrics, including biological references</a></li>
<li><a href="../metrics_exposure_0p25.parquet">Exposure 0.25 per-transcript metrics</a> · <a href="../metrics_exposure_2.parquet">Exposure 2</a> · <a href="../metrics_exposure_20.parquet">Exposure 20</a></li>
<li><a href="../groups.json">Exact hierarchy and children</a> · <a href="../checks.json">Coverage checks</a> · <a href="../manifest.json">Bounded computation manifest, input/output hashes and command</a></li>
<li><a href="independent_checks.json">Independent checks and reconciliation with the earlier results</a></li>
<li><a href="../../../ICLR_draft/main.pdf#page=2">Article PDF, Section 2</a> · <a href="../../../ICLR_draft/sections/2_problem.tex">Section 2 source</a></li></ul>
<p class="small">All-transcript summaries are primary. The same CSV also supplies the pre-existing 1,920-transcript test cohort separately; no pooling parameter was selected using that cohort. Quantile intervals are empirical transcript variation, not uncertainty across newly simulated experiments.</p>
<pre>.venv/bin/python analyses/analyze_synthetic_tasep_capture_hierarchy.py \\
  --output results/synthetic_tasep_capture_hierarchy_NEW --workers 4
.venv/bin/python -m unittest Tests.test_synthetic_tasep_capture_hierarchy -v
</pre>
<p class="small">Use a fresh output directory. The recorded run also authenticates all data against the generator manifest and pins the current implementation and software. Computation: {checks['metric_records']:,} metric records; {checks['count_triplets_checked']:,} saved count triplets validated.</p></section>'''
    (output/"report.html").write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TASEP capture: replica, setting and family averaging</title><style>'+CSS+'</style></head><body><main>'+body+'</main></body></html>')


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    build(args.analysis.resolve(),args.output.resolve())
