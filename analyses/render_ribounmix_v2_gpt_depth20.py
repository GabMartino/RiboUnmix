#!/usr/bin/env python3
"""Render the GPT Depth=20 audit from its verified, saved analysis tables.

Run after analyze_ribounmix_v2_gpt_depth20.py. No model training or network.
The HTML embeds figures, styles and a pinned MathJax SVG bundle for offline use.
"""
from pathlib import Path
import hashlib
import html
import json
import os
import re

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ribounmix-gpt-depth20-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup, Comment

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "Docs/assets/ribounmix_v2_gpt_depth20_20261029"
REPORT = ROOT / "Docs/RiboUnmixv2_gpt_depth20_remaining_flaws.html"
PREFIX = "assets/ribounmix_v2_gpt_depth20_20261029/"
PANELS = {
    "all_sixteen": "All 16 libraries",
    "proposal1_end_motifs": "P1 · end motifs",
    "proposal2_variable_fragments": "P2 · variable fragments",
    "proposal3_length_gc_pair": "P3 · length / GC",
    "proposal4_protocol_families": "P4 · protocol families",
}
S = pd.read_csv(ASSET / "depth20_summary.csv")
ALL = pd.read_csv(ASSET / "all_depth_summary.csv")
PAIRED = pd.read_csv(ASSET / "paired_depth20_vs_pool.csv")
STRATA = pd.read_csv(ASSET / "stratified_depth20.csv")
READOUT = pd.read_csv(ASSET / "arithmetic_readouts_summary.csv")
BEST = pd.read_csv(ASSET / "retrospective_best_native_arm.csv")
YIELDS = pd.read_csv(ASSET / "depth20_capture_yields.csv")
MANIFEST = json.loads((ASSET / "computation_manifest.json").read_text())
MATHJAX = ASSET / "mathjax-3.2.2"


def inline_notation(document):
    """Typeset short prose notation, preserving explicit TeX and plot/code text."""
    soup = BeautifulSoup(document, "html.parser")
    greek = {"α": r"\alpha", "β": r"\beta", "γ": r"\gamma", "δ": r"\delta",
             "τ": r"\tau", "π": r"\pi", "λ": r"\lambda", "η": r"\eta", "κ": r"\kappa"}
    pattern = re.compile(r"q̄|[αβγδτπληκ](?:\s*=\s*[+-]?\d+(?:\.\d+)?)?|\b[LKYPH]\b")
    def wrap(match):
        value = match.group(0)
        if value == "q̄": tex = r"\bar q"
        elif value[0] in greek: tex = greek[value[0]] + value[1:]
        else: tex = value
        return r"\(" + tex + r"\)"
    for node in list(soup.body.find_all(string=True)):
        if isinstance(node, Comment) or any(p.name in {"script", "style", "code", "pre", "svg", "textarea"} for p in node.parents):
            continue
        chunks = re.split(r"(\\\([\s\S]*?\\\)|\\\[[\s\S]*?\\\])", str(node))
        replaced = "".join(chunk if index % 2 else pattern.sub(wrap, chunk) for index, chunk in enumerate(chunks))
        if replaced != str(node): node.replace_with(replaced)
    return str(soup)


def f(x, digits=4):
    return f"{x:.{digits}f}"


def signed(x):
    return f"{x:+.4f}".replace("-", "−")


def score(campaign, arm, panel="all_sixteen", metric="pcc_L_K"):
    return float(S[(S.campaign == campaign) & (S.arm == arm) & (S.panel == panel)][metric].iloc[0])


def table(head, rows, caption):
    return '<div class="table-wrap"><table><caption>' + caption + '</caption><thead><tr>' + ''.join(
        '<th scope="col">' + c + '</th>' for c in head) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join(('<th scope="row">' if i == 0 else '<td>') + str(c) + ('</th>' if i == 0 else '</td>')
                       for i, c in enumerate(row)) + '</tr>' for row in rows) + '</tbody></table></div>'


def fig(name, figure, caption):
    figure.savefig(ASSET / (name + ".svg"), bbox_inches="tight")
    figure.savefig(ASSET / (name + ".png"), dpi=180, bbox_inches="tight")
    figure.savefig(ASSET / (name + ".pdf"), bbox_inches="tight")
    plt.close(figure)
    svg = (ASSET / (name + ".svg")).read_text()
    svg = svg[svg.index("<svg"):]
    # Inline matplotlib SVGs otherwise repeat IDs such as figure_1/axes_1.
    for identifier in set(re.findall(r'\bid="([^"]+)"', svg)):
        unique = name + "_" + identifier
        svg = svg.replace('id="' + identifier + '"', 'id="' + unique + '"')
        svg = svg.replace('href="#' + identifier + '"', 'href="#' + unique + '"')
        svg = svg.replace('url(#' + identifier + ')', 'url(#' + unique + ')')
    svg = svg.replace("<svg ", '<svg role="img" aria-label="' + html.escape(caption, quote=True) + '" ', 1)
    return '<figure>' + svg + '<figcaption>' + caption + ' <a href="' + PREFIX + name + '.pdf">PDF</a> · <a href="' + PREFIX + name + '.svg">SVG</a></figcaption></figure>'


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "svg.fonttype": "none", "svg.hashsalt": "gpt-depth20-20261029",
                     "axes.titleweight": "bold", "axes.labelcolor": "#26364a", "text.color": "#26364a"})

parts = {}
rows = []
for panel, title in PANELS.items():
    b = BEST[BEST.panel == panel].iloc[0]
    rows.append([title, f(score("fixed", "pool_equal", panel)), f(score("fixed", "predicted_gamma_score", panel)),
                 f(score("learned", "predicted_gamma_score", panel)), f(score("dnso", "predicted_gamma_score_beta0p4", panel)),
                 f(b.pcc_L_K)])
parts["MAIN_TABLE"] = table(["Panel", "Equal pooling", "Fixed α, NB", "Learned α, β=0", "DNSO, β=0.4", "Best native learned-γ arm*"], rows,
    "Depth=20 · median per-gene PCC with intrinsic K · 1,920 held-out genes · full CDS. Higher is better.")

rows = []
for panel, title in PANELS.items():
    r = PAIRED[(PAIRED.campaign == "dnso") & (PAIRED.panel == panel) & (PAIRED.metric == "pcc_L_K")].iloc[0]
    rows.append([title, signed(r.median_delta), f"[{signed(r.ci_low)}, {signed(r.ci_high)}]", f"{100*r.fraction_positive:.1f}%"])
parts["PAIRED_TABLE"] = table(["Panel", "Median paired ΔPCC", "95% bootstrap interval", "Genes where model wins"], rows,
    "DNSO β=0.4 minus equal pooling. Intervals resample genes, conditional on the saved seed-42 fit.")

fig1, ax = plt.subplots(figsize=(10, 4.6))
x = np.arange(5)
for offset, tag, arm, label, color in [(-.25, "fixed", "pool_equal", "Equal pooling", "#127b76"),
                                    (0, "fixed", "predicted_gamma_score", "Fixed α · NB", "#526ea8"),
                                    (.25, "dnso", "predicted_gamma_score_beta0p4", "DNSO · β=0.4", "#b45b31")]:
    vals = [score(tag, arm, p) for p in PANELS]
    ax.bar(x + offset, vals, .23, color=color, label=label)
    for xi, yi in zip(x + offset, vals):
        ax.text(xi, yi + .005, f"{yi:.3f}", ha="center", va="bottom", fontsize=8)
ax.set(ylim=(.65, .96), xticks=x, xticklabels=["All 16", "P1", "P2", "P3", "P4"], ylabel="Median per-gene PCC with K")
ax.grid(axis="y", alpha=.18); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.13), ncol=3)
parts["MAIN_FIG"] = fig("depth20_panel_recovery", fig1,
    "The main learned-γ arms lose to pooling in every panel at Depth=20. The vertical axis starts at 0.65; exact values appear above each bar.")

stratum_order = ["dilute", "moderate_traffic", "high_queueing"]
stratum_labels = ["Dilute · n=966", "Moderate traffic · n=783", "High queueing · n=171"]
q = STRATA[(STRATA.campaign == "dnso") & (STRATA.panel == "all_sixteen") & (STRATA.stratum_type == "traffic_regime")]
rows = []
for st, label in zip(stratum_order, stratum_labels):
    r = q[(q.stratum == st) & (q.metric == "pcc_L_K")].iloc[0]
    qr = q[(q.stratum == st) & (q.metric == "pcc_L_qhat")].iloc[0]
    rows.append([label, f(r.model_median), f(r.pool_median), signed(r.median_delta),
                 f"{100*r.fraction_positive:.1f}%", f(qr.model_median) + " / " + f(qr.pool_median)])
parts["STRATA_TABLE"] = table(["Traffic regime", "Model K-PCC", "Pool K-PCC", "Paired ΔK-PCC", "Model K wins", "q̄-PCC: model / pool"], rows,
    "All 16 libraries, Depth=20, DNSO β=0.4. Traffic regimes are simulator labels, not deployable gating inputs.")

fig2, ax = plt.subplots(figsize=(10, 3.7))
for off, metric, color, label in [(-.13, "pcc_L_K", "#526ea8", "Intrinsic K"), (.13, "pcc_L_qhat", "#b45b31", "Realized occupancy q̄")]:
    rr = [q[(q.stratum == st) & (q.metric == metric)].iloc[0] for st in stratum_order]
    vals = np.array([r.median_delta for r in rr])
    ax.errorbar(vals, np.arange(3)+off, xerr=np.array([[r.median_delta-r.ci_low for r in rr], [r.ci_high-r.median_delta for r in rr]]),
                fmt="o", capsize=4, color=color, label=label, markersize=6)
ax.axvline(0, color="#7e8790", lw=1)
ax.set(yticks=np.arange(3), yticklabels=stratum_labels, xlabel="Median paired ΔPCC: DNSO β=0.4 minus equal pooling", xlim=(-.32,.26))
ax.invert_yaxis(); ax.grid(axis="x", alpha=.18)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5,1.2), ncol=2)
parts["STRATA_FIG"] = fig("depth20_traffic_target_contrast", fig2,
    "The K advantage changes sign with traffic; the occupancy advantage does not. Error bars are 95% gene-bootstrap intervals, not uncertainty across training seeds.")

rows = []
for tag, name in [("fixed", "Fixed α"), ("dnso", "DNSO β=0.4")]:
    for ro, title in [("L","Native L"), ("raw_equal","Arithmetic predicted means · equal"),
                      ("raw_score","Arithmetic predicted means · QC"), ("shape_equal","Mean-one shapes · equal"), ("shape_score","Mean-one shapes · QC")]:
        r = READOUT[(READOUT.campaign == tag) & (READOUT.readout == ro)].iloc[0]
        rows.append([name, title, f(r.pcc_L_K), f(r.pcc_L_qhat), f(r.local_peak_recall_L_K), f(r.rmse_L_K)])
parts["READOUT_TABLE"] = table(["Fit", "Frozen readout", "K-PCC ↑", "q̄-PCC ↑", "K peak recall ↑", "K RMSE ↓"], rows,
    "New full-CDS rescoring of two complete all-16, Depth=20 prediction exports. No parameters were fitted.")

fig3, ax = plt.subplots(figsize=(9, 4.2))
rows = []
for tag, arm, label, color, marker in [("fixed","pool_equal","Equal pooling","#127b76","o"),
    ("fixed","predicted_gamma_score","Fixed α · NB","#526ea8","s"),
    ("learned","predicted_gamma_score","Learned α · β=0","#8a6b98","^"),
    ("dnso","predicted_gamma_score_beta0p4","DNSO · β=0.4","#b45b31","D")]:
    d = ALL[(ALL.campaign == tag)&(ALL.arm == arm)].groupby("depth").local_peak_recall_L_K.mean().sort_index()
    ax.plot(d.index, d.values, marker=marker, color=color, label=label, lw=1.8)
    rows.append([label] + [f(v) for v in d.values])
ax.set_xscale("log"); ax.set(xticks=[.25,2,20],xticklabels=["0.25","2","20"],ylim=(.67,.795),
    xlabel="Pre-capture exposure (Depth)",ylabel="Mean of five panel medians: K peak recall")
ax.grid(alpha=.18); ax.legend(frameon=False, loc="lower right",fontsize=9)
parts["DEPTH_FIG"] = fig("peak_recall_by_depth",fig3,
    "Averaging across depths hides the Depth=20 result. These are descriptive panel averages over the same genes, not 15 independent experiments.")
parts["DEPTH_TABLE"] = table(["Method", "Depth 0.25", "Depth 2", "Depth 20"],rows,"Peak-recall values underlying the depth comparison.")

rows = []
for n, title in enumerate(list(PANELS.values())[1:],1):
    vals=YIELDS[YIELDS.dataset.str.contains(f"proposal{n}_")].expected_reads_per_codon_per_replica
    rows.append([title, f"{vals.min():.2f}–{vals.max():.2f}", f"{2*vals.sum():.2f}"])
parts["YIELD_TABLE"] = table(["Panel", "Captured reads / codon / replica", "Sum over 4 libraries × 2 replicas"],rows,
    "Expected capture yields at nominal Depth=20, averaged over the whole generated corpus; test-only yields were not recomputed.")

DOC_REVIEW = [
 ("RiboUnmix_v1_v2_reformulations_side_by_side.html", "Comparison framework", "Useful map of formulations. Separate count-conditioned shape estimation from count-free prediction; a v2 control named normalized_gamma_equal is not every historical v1 configuration."),
 ("RiboUnmix_v2_narrative_identifiability_and_loss_weighting_analysis.md", "Identifiability / weights", "The common-bias ambiguity is substantive. Keep reference-gauge weights, training weights and readout weights distinct; spatial restrictions are assumptions, not an identification proof."),
 ("RiboUnmixv2_arithmetic_readout_and_validation.html", "Historical readout / validation", "Arithmetic readout is a worthwhile diagnostic. Its older result cannot be transferred across simulator, gauge and support changes; two realistic exports are rescored here."),
 ("RiboUnmixv2_gemini_arithmetic_gauge_partial_results.html", "Early arithmetic gauge", "A gauge selects a representative. Reconcile formulas with per-library spatial centering before interpreting the biological target."),
 ("RiboUnmixv2_gemini_mathematical_analysis_and_reformulation.html", "Proposed R1–R3", "Normalizing totals is valid; full NB scale–shape orthogonality and automatic biological identification do not follow."),
 ("RiboUnmixv2_gemini_reformulations_123_partial_results.html", "Partial reformulation results", "Treat as an intermediate campaign snapshot. Complete saved results and frozen run settings take precedence for the present comparison."),
 ("RiboUnmixv2_gemini_reformulations_123_vs_v1_analysis.html", "v1 comparison", "Performance claims are conditional on the selected controls, support, generator and metric. Avoid a universal v2-over-v1 conclusion."),
 ("RiboUnmixv2_identifiability_and_nb_loss_analysis.html", "NB / identification", "NB weighting and structural ambiguity remain relevant. The current implementation already includes several fixes discussed as proposals."),
 ("RiboUnmixv2_K_recovery_results_20261012.md", "Early recovery results", "Retain as dated evidence. It does not establish performance for the later realistic simulator with latent random pauses."),
 ("RiboUnmixv2_learned_alpha_peak_attenuation_and_beta_analysis.html", "Dispersion / peaks", "The NB denominator gives a plausible attenuation mechanism; detached α features do not remove it. The old ignored-β code path is not the current implementation."),
 ("RiboUnmixv2_model_and_experiments.html", "Model overview", "Check equations against saved run configurations. Defaults, legacy formulation labels and frozen experiments differ."),
 ("RiboUnmixv2_model_and_experiments.md", "Model overview source", "Same conceptual role as the HTML; do not count duplicate prose as independent evidence. Training and validation objectives differ in β sweeps."),
 ("RiboUnmixv2_model_and_experiments_20261009_historical.md", "Historical architecture", "The shared technical head belongs to the older formulation. Current v2 rejects that head; it is not an active cause of this campaign’s gap."),
 ("RiboUnmixv2_narrative_and_loss_weighting_proposals.html", "Proposals / semantics", "Good motivation for clarifying the target. Data-dependent weights and restricted technical windows need controlled tests before being called fixes."),
 ("RiboUnmixv2_realistic_tasep_reformulations_123_results.html", "Main realistic results", "Most relevant empirical base, but combines campaign stages and unsupported stronger claims. Correct pre/post-capture depth, bounds, masks, β aggregation and the unverified EB result."),
 ("RiboUnmixv2_recovery_breakdown.html", "Failure decomposition", "Useful separation of biological and technical recovery. Decompositions and PCC ratios are descriptive, not additive causal error budgets or certified ceilings."),
 ("RiboUnmixv2_recovery_breakdown.md", "Failure decomposition source", "Use together with its HTML version; interpret simulation oracles under their own mask and information assumptions."),
 ("RiboUnmixv2_replica_depth_imbalance_analysis.html", "Replica offsets", "A real extension needed for heterogeneous replicas. Main realistic Depth=20 data have exposure multipliers [1,1], so imbalance is not the explanation for these results."),
]
parts["DOC_TABLE"] = table(["Starting document", "Role", "Assessment for this report"],
    [[f'<a href="{name}">{html.escape(name)}</a>', role, assessment] for name,role,assessment in DOC_REVIEW],
    "All 18 requested documents were included. Historical statements are assessed against the relevant saved campaign, not silently treated as current code.")

campaign_names = {"legacy":"Earlier TASEP generator", "composite":"Realistic · NB + raw/VST PCC", "fixed":"Realistic · NB only · fixed α",
                  "learned":"Realistic · NB only · learned α", "coupled":"Realistic · coupled β weighting",
                  "decoupled":"Realistic · separate α gradients", "dnso":"Realistic · normalized shape-only β"}
rows=[]
for tag,title in campaign_names.items():
    # Derive the actual campaign path from the audited input list.
    path=next(p for p in MANIFEST["mathematics"]["inputs"] if p.endswith("/experiment_manifest.json") and
              p.split('/')[1] == {
                  "legacy":"ribounmix_v2_tasep_reformulations_123_b32_seed42",
                  "composite":"ribounmix_v2_realistic_tasep_reformulations_123_b32_seed42",
                  "fixed":"ribounmix_v2_realistic_tasep_reformulations_123_nb_only_b32_seed42",
                  "learned":"ribounmix_v2_realistic_tasep_reformulations_123_nb_only_learned_alpha_b32_seed42",
                  "coupled":"ribounmix_v2_realistic_tasep_reformulations_123_nb_only_learned_alpha_beta_sweep_b32_seed42",
                  "decoupled":"ribounmix_v2_realistic_tasep_reformulations_123_nb_only_learned_alpha_beta_sweep_decoupled_b32_seed42",
                  "dnso":"ribounmix_v2_realistic_tasep_reformulations_123_nb_only_learned_alpha_beta_sweep_dnso_b32_seed42"}[tag])
    group=ALL[ALL.campaign==tag]
    rows.append([f'<a href="../{path}">{title}</a>', len(group), " / ".join(f"{v:g}" for v in sorted(group.depth.unique())), "Seed 42"])
parts["CAMPAIGN_TABLE"]=table(["Campaign manifest", "Panel × depth × arm summaries*", "Depths", "Training seed"],rows,
    "Seven saved campaigns audited. *Includes derived pooling readouts; this is not the number of independent training runs.")

parts["INPUT_COUNT"]=str(len(MANIFEST["input_artifacts"]))
parts["AUDIT_SECONDS"]=f"{MANIFEST['run']['runtime_seconds']:.1f}"
parts["HASH"]=hashlib.sha256((ASSET / "computation_manifest.json").read_bytes()).hexdigest()

TEMPLATE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="Independent GPT audit of RiboUnmix v2 at Depth=20, reconciling documents, current code and saved per-gene results.">
<title>RiboUnmix v2 · GPT analysis of remaining flaws at Depth=20</title>
<script id="mathjax-config">
window.MathJax = {
  tex: {inlineMath: [['\\(', '\\)']], displayMath: [['\\[', '\\]']],
        packages: ['base', 'ams', 'newcommand'], processEscapes: true},
  svg: {fontCache: 'local'},
  options: {enableMenu: false},
  startup: {pageReady: function () {
    return MathJax.startup.defaultPageReady().then(function () {
      document.documentElement.dataset.mathjaxStatus = 'ready';
      if (location.hash) {
        const target = document.getElementById(decodeURIComponent(location.hash.slice(1)));
        if (target) target.scrollIntoView({behavior: 'instant'});
      }
    });
  }}
};
</script>
<!-- @@MATHJAX_LICENSE@@ -->
<script id="MathJax-script">@@MATHJAX_BUNDLE@@</script>
<style>
:root{--ink:#18283b;--muted:#526477;--line:#dbe2e9;--paper:#fff;--bg:#f4f6f9;--teal:#086e68;--blue:#355b95;--amber:#9e4b24}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:4rem}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.65 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{max-width:1170px;margin:auto;background:var(--paper);padding:2.7rem 4.2rem 3.5rem}a{color:var(--blue);text-underline-offset:.18em}a:hover{color:var(--teal)}
header{padding:0 0 1.7rem;border-bottom:1px solid var(--line)}.eyebrow{font-size:.8rem;letter-spacing:.13em;text-transform:uppercase;font-weight:700;color:var(--teal)}h1{font-size:clamp(1.8rem,4.5vw,2.7rem);line-height:1.14;letter-spacing:-.035em;margin:.8rem 0 1rem;max-width:900px}h2{font-size:1.65rem;line-height:1.25;letter-spacing:-.02em;margin:0 0 1.2rem}h3{font-size:1.15rem;line-height:1.4;margin:1.8rem 0 .7rem}p{margin:.85rem 0}li{margin:.5rem 0}section{padding:2.3rem 0;border-bottom:1px solid var(--line)}section:last-of-type{border-bottom:0}.lede{font-size:1.15rem;line-height:1.6;max-width:920px}.muted,.note{color:var(--muted)}.note{font-size:.9rem}.meta{display:flex;flex-wrap:wrap;gap:.4rem 1.3rem;font-size:.85rem;color:var(--muted)}
nav{background:#edf2f7;padding:.7rem 1rem;display:flex;flex-wrap:wrap;gap:.35rem 1rem;border-radius:.35rem;margin:1.5rem 0 0;font-size:.88rem}nav a{text-decoration:none}
.callout{padding:1.05rem 1.3rem;border-left:4px solid var(--teal);background:#eef7f5;margin:1.3rem 0;border-radius:0 .35rem .35rem 0}.callout p:first-child{margin-top:0}.callout p:last-child{margin-bottom:0}.caution{border-color:var(--amber);background:#fcf3eb}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:1rem;margin:1.3rem 0}.card{border:1px solid var(--line);border-radius:.4rem;padding:1rem}.card strong{font-size:1.7rem;display:block;line-height:1.2;color:var(--teal)}.card span{display:block;font-size:.9rem;margin-top:.5rem}
.table-wrap{overflow-x:auto;margin:1.3rem 0;border:1px solid var(--line);border-radius:.4rem}table{border-collapse:collapse;width:100%;font-size:.88rem;line-height:1.5}caption{text-align:left;font-size:.86rem;padding:.85rem 1rem;background:#edf2f7;color:var(--muted)}th,td{padding:.7rem .8rem;text-align:left;vertical-align:top;border-bottom:1px solid var(--line)}thead th{background:#f7f9fb;font-weight:650}tbody th{font-weight:600}tbody tr:last-child>*{border-bottom:0}tbody tr:nth-child(even){background:#fbfcfd}td{font-variant-numeric:tabular-nums}#documents table{font-size:.82rem}#documents th:first-child{width:34%;overflow-wrap:anywhere}
figure{margin:1.5rem 0}figure svg{display:block;width:100%;height:auto}figcaption{font-size:.86rem;color:var(--muted);line-height:1.5;padding:.6rem .4rem}code{font-size:.87em;background:#eef2f6;padding:.1em .3em;border-radius:.2rem;overflow-wrap:anywhere}.equation{padding:1rem 1.2rem;background:#f3f6fa;border-left:3px solid #a8b6c9;font:1.02rem/1.85 "DejaVu Sans",system-ui,sans-serif;overflow-x:auto;margin:1rem 0}.equation small{font: .85rem/1.5 system-ui,sans-serif;color:var(--muted)}.tag{font-size:.72rem;border-radius:.2rem;padding:.2rem .45rem;background:#e7eff9;color:#355b95;white-space:nowrap;vertical-align:middle;margin-left:.3rem}.tag.math{background:#e3f2ec;color:#276149}.tag.hyp{background:#faeee2;color:#92542a}.flow{display:grid;grid-template-columns:repeat(4,1fr);gap:.8rem;margin:1.2rem 0}.flow div{padding:.9rem;background:#f1f5f9;border:1px solid var(--line);font-size:.86rem}.flow strong{display:block;margin-bottom:.3rem}details{border:1px solid var(--line);border-radius:.35rem;padding:.8rem 1rem;margin:1rem 0}summary{font-weight:650;cursor:pointer}.sources{font-size:.88rem;overflow-wrap:anywhere}.small{font-size:.85rem}.nowrap{white-space:nowrap}footer{font-size:.83rem;color:var(--muted);border-top:1px solid var(--line);padding-top:1.4rem}ol.actions>li{padding:.4rem 0 1rem}.actions p{margin:.5rem 0}.hash{word-break:break-all;font-family:monospace;font-size:.75rem}
@media(max-width:760px){main{padding:1.4rem 1rem}section{padding:1.8rem 0}.cards{grid-template-columns:1fr}.card{display:flex;gap:1rem;align-items:center}.card strong{min-width:5.8rem}.card span{margin:0}.flow{grid-template-columns:1fr 1fr}h2{font-size:1.4rem}.table-wrap{max-width:100%}table{min-width:620px}figure{margin-left:-.3rem;margin-right:-.3rem}.equation{font-size:.9rem}nav{font-size:.83rem}}
@media print{body,main{background:white}main{max-width:none;padding:0;font-size:10pt}nav{display:none}section{padding:1.1rem 0}h2,h3{break-after:avoid}.table-wrap{overflow:visible}table{font-size:8pt;min-width:0}thead{display:table-header-group}tr,figure,.callout,.card{break-inside:avoid}a{color:inherit}details{display:block}details>*{display:block}figure svg{max-height:16cm}.cards{grid-template-columns:repeat(3,1fr)}footer{font-size:8pt}}
.equation mjx-container[jax="SVG"][display="true"]{text-align:left!important;margin:.35em 0!important}.equation mjx-container{min-width:max-content}.command{padding:1rem;background:#f3f6fa;overflow:auto}.solution{border-top:1px solid var(--line);margin-top:1.8rem;padding-top:.2rem}.solution-meta{color:var(--muted);font-size:.88rem}.license-text{white-space:pre-wrap;overflow-wrap:anywhere;font-size:.72rem}
</style>
</head>
<body><main>
<header>
<div class="eyebrow">RiboUnmix v2 · independent GPT audit</div>
<h1>Why average pooling still wins at Depth=20</h1>
<p class="lede">The strongest explanation is an information mismatch: pooling sees the held-out gene’s counts, whereas the native model does not. Ambiguous technical correction, traffic and NB fitting add further limitations. Loss reweighting changes optimization, but cannot resolve these issues by itself.</p>
<div class="meta"><span>29 October 2026</span><span>18 starting documents</span><span>7 saved campaigns</span><span>1,920 held-out genes</span><span>No new training</span></div>
<nav aria-label="Report contents"><a href="#answer">Answer</a><a href="#evidence">Depth=20 results</a><a href="#targets">Targets &amp; traffic</a><a href="#pipeline">Code &amp; data</a><a href="#flaws">Remaining flaws</a><a href="#readouts">Readout check</a><a href="#corrections">Document corrections</a><a href="#next">Recommended solutions</a><a href="#methods">Verification</a><a href="#documents">Sources</a></nav>
</header>

<section id="answer">
<h2>1. The answer for this project</h2>
<p><strong>At Depth=20, the main realistic RiboUnmix v2 arms lose to equal pooling on median intrinsic-dwell correlation in all five panels.</strong> This persists after removing the PCC losses, learning dispersion, and applying the domain-normalized, shape-only β correction (DNSO). Even selecting the best native learned-γ arm retrospectively across six realistic campaigns only reverses the comparison in the low-yield P4 panel.</p>
<div class="cards"><div class="card"><strong>0.9069</strong><span>Equal pooling K-PCC<br>All 16 libraries, Depth=20</span></div><div class="card"><strong>0.8414</strong><span>Fixed-α NB model K-PCC<br>Same genes and support</span></div><div class="card"><strong>0.8350</strong><span>DNSO β=0.4 K-PCC<br>Same genes and support</span></div></div>
<p>Pooling is a strong baseline here because it sees the test gene’s realized counts. Those counts contain transcript-specific random pauses that the sequence-only output cannot observe. Pooling also combines multiple technical measurements, so its sampling error decreases as depth increases. The model’s structural and approximation biases remain.</p>
<p>However, <strong>this is not a uniform failure of biological recovery</strong>. On the 171 highly queued test genes, DNSO’s median K-PCC is 0.8366 versus 0.6034 for pooling. For realized occupancy q̄, pooling remains better. A sequence prior can suppress queues while also suppressing genuine, unobserved pauses; the desired target determines which suppression is helpful.</p>
<div class="callout"><p><strong>Practical conclusion:</strong> treat count-free forecasting and reconstruction from observed counts as two explicit tasks. If the intended output should improve on averaging measured profiles, add and validate a count-conditioned estimator. If the intended output is intrinsic K, count conditioning also needs a way to distinguish traffic from dwell time. Neither another β value nor a different reference gauge supplies that missing information.</p></div>
<p><strong>What I would do first:</strong> freeze the fixed-α checkpoint and test a validation-calibrated blend of its sequence prediction with the observed count average. If that helps, move to regularized NB reconstruction; in parallel, run a small known-capture and profiled-amplitude diagnostic. <a href="#next">Section 8 gives the formulas, implementation steps and acceptance criteria.</a></p>
<p class="note">Throughout this report, “model” means the stated saved arm, not every possible RiboUnmix formulation. Empirical conclusions are conditional on one simulator realization and training seed. Statements marked <span class="tag math">algebra</span> are structural identities or counterexamples; <span class="tag">saved evidence</span> denotes measurements; <span class="tag hyp">hypothesis</span> denotes an explanation whose effect size remains unisolated.</p>
</section>

<section id="evidence">
<h2>2. What the saved Depth=20 results actually show</h2>
<p>The principal comparison uses <code>pool_equal</code>, <code>predicted_gamma_score</code> with fixed or learned α, and <code>predicted_gamma_score_beta0p4</code> in the DNSO campaign. These neural arms use <strong>τ=2, a power-mean reference gauge, normalized shapes and predicted amplitudes</strong>. The current default YAML uses τ=1; that default is not the configuration of these saved fits.</p>
@@MAIN_TABLE@@
<p class="note">*The last column is the maximum median K-PCC among native <code>predicted_gamma*</code> arms in the six realistic campaigns. It selects different settings per panel using test results and is only a descriptive envelope. The winners are decoupled β=0.8 (all 16, P4), learned-α τ=3 (P1), and composite-loss τ=3 (P2, P3). It is not a validated model-selection procedure. Fixed-γ-unity controls are excluded from this column; on all 16, fixed-α unity scores 0.8444 and still loses to pooling.</p>
@@MAIN_FIG@@
<h3>The result is paired by gene, not just a difference between two medians</h3>
@@PAIRED_TABLE@@
<p>A median of per-gene differences is not the difference of two marginal medians. For example, DNSO’s all-16 marginal gap is about −0.0719, while its median paired gap is −0.0570. Both indicate a broad loss. The intervals describe variability across these genes under the saved fit; they do not measure training-seed variance or establish generalization to real data.</p>
<h3>A good average across depths can hide the requested failure</h3>
@@DEPTH_FIG@@
@@DEPTH_TABLE@@
<p>DNSO β=0.4 has mean panel-median peak recall 0.7643 across all 15 depth/panel cells, versus 0.7404 for pooling. At Depth=20, the order reverses: 0.7602 versus 0.7786. Fixed-α NB also exceeds DNSO at this depth. Reusing the same genes and their true peaks across panels and depths does not create independent biological evidence.</p>
<p><strong>Metric-specific exceptions matter.</strong> On P4, fixed-α NB has K peak recall 0.7401 versus pooling’s 0.7105 even though its K-PCC is lower. Peak recall, peak height, full-profile RMSE, rank recovery and occupancy recovery answer different questions. The goal should specify which ones a proposed fix must improve.</p>
</section>

<section id="targets">
<h2>3. The target changes the verdict</h2>
<p>In the simulator, <strong>K</strong> is normalized intrinsic dwell time before traffic; <strong>q̄</strong> is the normalized average occupancy profile from two biological trajectories; <strong>Y</strong> is a captured, noisy count profile. Traffic, finite trajectories and capture separate these quantities. A model trained to explain Y is not automatically an estimator of K.</p>
@@STRATA_TABLE@@
@@STRATA_FIG@@
<p>Dilute genes account for 966/1,920 = 50.3% of the cohort, moderate-traffic genes for 40.8%, and high-queueing genes for 8.9%. Pooling is therefore rewarded on many genes where occupancy is already close to dwell time. For the heavily queued minority, pooling faithfully reproduces a profile that is a poorer proxy for K. DNSO wins K-PCC on 91.8% of that group, but pooling wins q̄-PCC on every gene in all three groups.</p>
<p>The fixed-α model exhibits the same qualitative pattern: its median paired K advantage over pooling is −0.0801 in dilute genes and +0.2091 in highly queued genes. This supports a useful biological prior, but does not prove that the network has learned a correct inverse TASEP mechanism. The current shared profile model has no explicit traffic inversion layer.</p>
<div class="callout caution"><p><strong>Do not deploy an oracle traffic gate.</strong> These strata come from simulator truth. A practical gate must use observables available at inference and must be calibrated on validation genes. Choosing the better method from true K or a hidden traffic label would invalidate the comparison.</p></div>
</section>

<section id="pipeline">
<h2>4. The implemented information flow and the meaning of depth</h2>
<div class="flow"><div><strong>1 · Biology</strong>Sequence effects + hidden random pauses → dwell K → two traffic trajectories \(q_1,q_2\).</div><div><strong>2 · Measurement</strong>16 capture functions × 2 replicas → NB counts Y. Exposure is applied before capture.</div><div><strong>3 · Network</strong>Sequence → L; sequence + dataset identity → relative γ, amplitude \(A\) and optional α.</div><div><strong>4 · Comparison</strong>Native L uses no Y from the test gene. Pooling directly averages that gene’s measured counts.</div></div>
<p>For a transcript with \(n\) evaluated codons, write \(N(x)_i=x_i/\bigl(n^{-1}\sum_{j=1}^{n}x_j\bigr)\). The current normalized model is</p>
<div class="equation">\[
\begin{aligned}
L&=N(e^b), & P_d&=N(L\gamma_d),\\
\mu_{d,r,i}&=A_dP_{d,i}, & Y_{d,r,i}&\sim\operatorname{NB2}(\mu_{d,r,i},\alpha_{d,i}),\\
\operatorname{Var}(Y\mid\mu,\alpha)&=\mu+\alpha\mu^2.
\end{aligned}
\]</div>
<p>The predicted amplitude head uses mean-pooled sequence features and a dataset embedding. It does not receive the test counts, expression measurements or a separate offset per replica. The technical and biological encoders both have broad sequence context. Learned α comes from a dataset-bias dispersion head fed detached features; the detachment blocks its feature-learning gradient, not the effect of α on the mean loss. See <a href="../Models/RiboUnmixv2Model/RiboUnmixv2Model.py">model, lines 345–524</a> and <a href="../Models/RiboUnmixModel/DatasetBiasSubmodel.py">bias head, lines 361–370</a>. The NB2 convention agrees with <a href="https://www.statsmodels.org/stable/generated/statsmodels.genmod.families.family.NegativeBinomial.html">the standard NB2 mean–variance definition</a>.</p>
<h3>Depth=20 is not 20 observed reads in every library</h3>
@@YIELD_TABLE@@
<p>The expected total over all 16 libraries and two replicas is about <strong>169.90 captured reads per codon</strong>, averaged over the generated corpus. The often-used 640 = 20×16×2 is the <em>pre-capture</em> budget. P4 retains roughly 1 read per codon per replica; P3 retains roughly 9–10.5. Therefore P4 is still comparatively noisy at nominal Depth=20.</p>
<p>There are two biological trajectories reused across the capture protocols, not 32 independent biological realizations. Conditional count noise can average down across measurements, while shared traffic, random biological pauses and common capture effects remain. Even independent NB counts have variance beyond Poisson shot noise: for a sum, \(\operatorname{CV}^{2}=(\sum_j\mu_j+\sum_j\alpha_j\mu_j^2)/(\sum_j\mu_j)^2\). At fixed α, increasing depth alone leaves an overdispersion floor. A universal “4% noise” calculation based on 640 Poisson reads is not justified here.</p>
<h3>What “classical average pooling” means in these results</h3>
<div class="equation">\[\operatorname{pool\_equal}=N\!\left(\frac{1}{D}\sum_{d=1}^{D}\frac{Y_{d,1}+Y_{d,2}}{2}\right).\]</div>
<p>This averages raw counts before the final shape normalization. High-yield libraries therefore contribute more profile mass. The separate <code>pool_equal_shape_balanced</code> baseline normalizes each library’s shape before averaging. On all 16 at Depth=20, raw pooling scores 0.9069, QC raw pooling 0.9073, equal shape-balanced pooling 0.8861, and QC shape-balanced pooling 0.8975. The baseline definition affects the size of the gap, but does not eliminate it.</p>
</section>

<section id="flaws">
<h2>5. Remaining flaws, ordered by their relevance</h2>

<h3>5.1 The predictor cannot use test-gene biological variation <span class="tag">saved evidence</span></h3>
<p>The realistic generator adds a transcript-specific stochastic residual δ to deterministic sequence effects. It contains a smoothed random field and sparse random pauses, seeded by the transcript identity. That identity-derived realization is not an input to the biological predictor. On fresh genes under the intended random-generation model, a sequence-only prediction cannot reconstruct the particular δ realization. Counts can carry it.</p>
<p>This explains why improved training coverage need not remove the high-depth gap: lower observation noise benefits a count-based estimator, while missing test-time information stays missing. It also explains why the model can preserve deterministic dwell structure yet miss true sharp pauses. This is a property of the synthetic information setup, not proof that experimental folding pauses are intrinsically unpredictable from all possible biological covariates.</p>
<p>The architecture can also underfit deterministic effects: the generator uses local codon interactions, upstream tunnel effects and downstream GC effects. The observed gap cannot currently be divided exactly into missing-information loss, function-approximation loss and optimization loss. A matched generator with δ disabled is needed to isolate those components. Comparing the older and newer simulator alone changes too many things at once.</p>

<h3>5.2 A relative gauge does not identify absolute biological truth <span class="tag math">algebra</span></h3>
<p>Let \(c_{d,i}>0\) be capture efficiency and \(q_i>0\) a common noiseless occupancy profile. Define \(\operatorname{GM}(c_d)\) as the geometric mean over evaluated codons and let \(\pi_d>0\) sum to one. Because the implementation centers each library’s log-bias across positions before applying its reference gauge, the relevant common factor is</p>
<div class="equation">\[
\begin{aligned}
u_{d,i}&=\log c_{d,i}-\frac1n\sum_{j=1}^{n}\log c_{d,j},\\
C_{\tau,i}&=\left[\sum_{d=1}^{D}\pi_d\exp(\tau u_{d,i})\right]^{1/\tau},\\
\gamma_{d,i}&=\frac{\exp(u_{d,i})}{C_{\tau,i}},\qquad L=N(qC_\tau).
\end{aligned}
\]</div>
<p>Then \(\sum_d\pi_d\gamma_{d,i}^{\tau}=1\) pointwise and \(N(L\gamma_d)=N(qc_d)\). This is an exact representable decomposition in the stated positive, common-profile setting; it is not a claim that an imperfect trained network exactly reaches it. Crucially, <strong>L contains a common capture factor</strong>. For τ=1, the factor uses \(c_d/\operatorname{GM}(c_d)\), not raw \(c_d\). Omitting those library normalizers changes the proposed target.</p>
<p>A decisive special case is \(c_{d,i}=k_dh_i\). All technical profiles share \(h\). Relative library contrasts then contain no information that can distinguish \(h\) from biology: the fitted shared shape is \(N(qh)\), while relative γ can be one. More depth reduces uncertainty about this biased shape; it does not remove \(h\).</p>
<p>Raising τ changes the common factor toward an upper envelope of <em>rescaled</em> capture profiles. That can help a particular panel, but it is not guaranteed to bring L closer to K. Adding another unrestricted shared technical head merely moves the same ambiguity. A hollow sequence window can be a useful inductive constraint, but shared sequence context, correlated GC and genuine upstream/downstream biology prevent it from being an identification proof.</p>
<p>Finally, normalized P uses an effective correction \(\gamma_d/[n^{-1}\sum_iL_i\gamma_{d,i}]\). The reference constraint on raw γ does not automatically hold for that effective correction. Claims about correction accuracy must specify which object is being assessed.</p>

<h3>5.3 The observation model does not invert traffic <span class="tag">saved evidence</span></h3>
<p>NB reconstruction rewards explaining captured occupancy. K is an upstream kinetic quantity; initiation, exclusion and finite trajectory variation intervene before counts are produced. Sequence-only fitting can average away some traffic effects, which is consistent with the high-queueing advantage, but the loss does not require the resulting latent L to be K. A more accurate observed-profile model can even improve q̄ while moving away from K.</p>
<p>This creates a design choice. For occupancy reconstruction, the missing ingredient is count-conditioned inference with technical correction. For intrinsic dwell estimation, a credible identification argument additionally requires traffic information or a suitable physical/experimental constraint. The benchmark should not use “biological recovery” interchangeably for both.</p>

<h3>5.4 Shape normalization fixes totals, but not NB amplitude–shape coupling <span class="tag math">counterexample</span></h3>
<p>With \(P=N(e^s)\), \(n^{-1}\sum_iP_i=1\) and \(\sum_i\mu_i=nA\) exactly. This is a useful improvement: changing shape cannot silently change total expected counts. It does <strong>not</strong> make the NB loss statistically orthogonal in amplitude and shape.</p>
<div class="equation">\[
\begin{aligned}
g_i&=\frac{\partial\ell}{\partial\log\mu_i}=\frac{\mu_i-Y_i}{1+\alpha_i\mu_i},\\
\frac{\partial\ell}{\partial s_j}&=g_j-\frac{P_j}{n}\sum_{i=1}^{n}g_i.
\end{aligned}
\]<small>Displayed for a summed single-replica loss. A mean loss adds the overall averaging factor. The factor \(1/n\) inside the projection is essential.</small></div>
<p>The projected gradient sums to zero, but wrong amplitude can still produce a nonzero shape gradient. A two-codon witness is \(P=(0.5,1.5)\), \(A=20\), \(\alpha=0.1\), with a valid shape tangent \(v=(0.75,-0.25)\). Here \(\sum_iP_iv_i=0\), yet the NB scale–shape Fisher cross term is</p>
<div class="equation">\[
\begin{aligned}
\sum_i\frac{\mu_i}{1+\alpha\mu_i}v_i
&=5\times0.75+7.5\times(-0.25)\\
&=1.875\ne0.
\end{aligned}
\]</div>
<p>The corresponding Poisson cross term is zero. If the true amplitude is 40 while the model uses 20 and the correct P, the expected projected NB shape gradient is \((-1.875,+1.875)\). Thus amplitude errors can distort shape despite exact total normalization. These values are independently checked in <a href="@@ASSET@@mathematical_checks.json">the numerical witness</a>.</p>
<p>The amplitude head’s pooled sequence features cannot express every capture- or expression-dependent total. Whether this coupling accounts for a large share of the measured gap remains a <span class="tag hyp">hypothesis</span>; the right control is known or profiled amplitude under the same gauge, support and objective. The current <code>profiled_nb</code> machinery provides a starting point. Calling normalization “complete decoupling” hides this remaining test.</p>

<h3>5.5 Learned dispersion can weaken mean fitting, but elevated α is not automatically wrong <span class="tag math">mechanism</span></h3>
<p>For NB2, information about \(\log\mu\) is \(\mu/(1+\alpha\mu)\), which saturates at \(1/\alpha\) as depth increases. Larger α suppresses the mean gradient at large residuals. Detaching the dispersion head’s input does not remove this denominator. Flexible α can therefore coexist with flatter predictions and a better likelihood.</p>
<p>However, the generator’s conditional α=0.1 is not necessarily the correct dispersion for a sequence-only model that omits random biological effects. If a hidden random mean \(M\) has expectation \(\mu\) and conditional variance \(M+\alpha_0M^2\), the marginal variance is</p>
<div class="equation">\[
\begin{aligned}
\operatorname{Var}(Y\mid\mathrm{sequence})
&=\mu+\alpha_0\mu^2+(1+\alpha_0)\operatorname{Var}(M\mid\mathrm{sequence}),\\
\alpha_{\mathrm{effective,moment}}
&=\alpha_0+(1+\alpha_0)\operatorname{CV}^2(M\mid\mathrm{sequence}).
\end{aligned}
\]</div>
<p>This moment identity does not make the mixture exactly NB or determine the fitted maximum-likelihood α. It shows why α above 0.1 may represent omitted heterogeneity rather than a defective loss. Conversely, an overly flexible dispersion head can absorb systematic mean errors. Those explanations need an ablation that holds model information and capacity fixed.</p>
<p>The current β multiplier is a detached \((1+\alpha\mu)^\beta\). The coupled version also reweights dispersion learning; the decoupled version separates its gradients; DNSO normalizes the weights and applies their effect only to shape gradients. These are meaningful optimization choices, but none adds test counts or identifies common capture bias. Unit-average weights also do not equalize Fisher information or actual parameter gradients across libraries. The related <a href="https://arxiv.org/abs/2203.09168">heteroscedastic β-NLL literature</a> motivates studying such behavior, but its Gaussian results do not establish an NB optimum here.</p>
<p>The saved ablations reject the simple explanation that “PCC loss alone caused the gap”: fixed-α NB improves all-16 K-PCC from 0.8399 to 0.8414, far below pooling’s 0.9069. Learning α and DNSO β=0.4 do not close it. Peak attenuation is a relevant symptom; it is not yet an isolated causal account of the whole failure.</p>

<h3>5.6 The selection objective and evaluation target are not aligned <span class="tag">code evidence</span></h3>
<p>Training balances transcripts and may temper by length; β-weighted gradients apply in training. Checkpoint selection uses unweighted cross-replica NB on held-out validation genes. For <code>amplitude_mode: predicted</code>, both validation directions reuse the same count-free predicted \(A\) and P. Averaging the two directions is therefore the ordinary two-replica likelihood assessment; there is no inference from one replica’s counts to the other. Observed or profiled amplitude modes have a different information flow.</p>
<p>A better validation likelihood can result from better α or amplitude while K recovery or pause height worsens. That is a target mismatch, not evidence that validation is meaningless. The all-16 primary realistic runs inspected here select epoch 13; the existing evidence does not establish that checkpoint choice is “random.” A checkpoint-trajectory analysis would be needed to show how strongly selection contributes to the gap.</p>
<p>Maintain three separate weights: π selects the relative-bias gauge, w weights the training objective, and v weights a final readout. Quality rankings based on depth, support and replica agreement need not rank biological bias accuracy or inverse variance. Because the reference scores are depth-dependent, changing depth can also change the target representative. Freeze π across depths in a diagnostic before assigning an effect to noise alone. A common transcript weight cancels inside a normalized within-transcript dataset average; its location in the reduction matters.</p>

<h3>5.7 Some infrastructure limitations matter later, but do not explain this balanced experiment</h3>
<p>The model currently shares amplitude across replicas, and cross-replica validation expects two valid replicas. Supporting arbitrary replicas and known per-replica exposure offsets is an important real-data extension. The main realistic simulator has exposure multipliers [1,1], so deliberate replica depth imbalance is not the cause of this Depth=20 comparison. Pure multiplicative imbalance also does not universally force shape bias when a free common amplitude and a correct common shape can absorb its average.</p>
<p>The exported normalization and gauge constraints pass direct checks: across the two rescored full-panel exports, mean-one shape error is below \(1.6\times10^{-6}\) and τ=2 gauge error below \(5.3\times10^{-7}\). These rounding-scale deviations do not explain a PCC gap around 0.06–0.07. This does not certify every training path, but it makes a simple normalization failure a poor leading explanation.</p>
</section>

<section id="readouts">
<h2>6. Does the proposed arithmetic readout rescue the current model?</h2>
<p>I recomputed the previously proposed readouts from every saved codon in two all-16 Depth=20 exports: fixed-α NB and DNSO β=0.4. Each export contains 30,720 library/transcript rows covering all 1,920 genes. Native metrics reproduce the existing cache within \(3.6\times10^{-15}\).</p>
<div class="equation">\[
\begin{aligned}
R_v&=N\!\left(\sum_dv_dA_dP_d\right)&&\text{(predicted means)},\\
S_v&=\sum_dv_dP_d,\qquad \sum_dv_d=1&&\text{(normalized shapes)}.
\end{aligned}
\]</div>
<p>The first is an arithmetic mixture of predicted counts; its normalized shape weights are proportional to \(v_dA_d\). The second gives each mean-one shape its specified weight. Both remain count-free at test time. Neither automatically removes common bias.</p>
@@READOUT_TABLE@@
<p><strong>The improvement is real but insufficient.</strong> QC arithmetic readout raises fixed-α K-PCC from 0.8414 to 0.8517, leaving a marginal gap of 0.0552 to equal pooling. It raises DNSO from 0.8350 to 0.8453. Equal shape averaging actually lowers K-PCC in both cases. The historical arithmetic-readout score near 0.9344 belongs to an older setup; it cannot establish recovery in this realistic, full-CDS experiment.</p>
<p class="note">These are frozen diagnostic formulas, with no newly fitted mixing parameter. They reuse the same test set and are exploratory. The comparison does not justify selecting a new readout on test genes and then reporting it as independently validated.</p>
</section>

<section id="corrections">
<h2>7. Claims in the documents that need correction or qualification</h2>
<div class="table-wrap"><table><caption>Corrections that materially change the interpretation of the Depth=20 gap.</caption><thead><tr><th scope="col">Claim or implication</th><th scope="col">Assessment</th></tr></thead><tbody>
<tr><th scope="row">“0.9327 / 0.8746 is the theoretical correlation ceiling.”</th><td>These are scores of particular proxy or reference profiles, not proven maxima over all predictors. Conditional expectations minimize squared error under stated assumptions; that does not automatically maximize median within-gene PCC. The proxy \(K\exp(-\delta)\) can also retain residual dependence because the simulator clips dwell times. Ratios of correlations are not fractions of explainable variance.</td></tr>
<tr><th scope="row">“The oracle and model scores use the same support.”</th><td>The cached biological-reference metadata use the interior complete-fragment mask. Every one of the 1,920 primary full-CDS masks contains 11 more codons. Its 0.9327 sequence-proxy score and 0.9597 K–q̄ score therefore cannot be used directly as full-CDS bounds or denominators. Traffic labels can still define the strata used here.</td></tr>
<tr><th scope="row">“An empirical-Bayes readout reaches 0.9112.”</th><td><strong>Unverified in this audit.</strong> The value appears literally in <a href="../analyses/analyze_and_render_realistic_tasep_results.py">the renderer, including lines 3067 and 3099</a>. I did not locate a corresponding EB estimation function and per-gene result artifact in the inspected analysis chain. A numerical claim needs the exact estimator, calibration split, input files and per-gene outputs before it can be treated as reproduced evidence. This report does not count it as an achieved result.</td></tr>
<tr><th scope="row">“Depth=20 provides 640 observed reads per codon.”</th><td>640 is the pre-capture budget. Expected captured total is about 169.90 across the whole corpus, with substantial protocol and position variation. The count law is NB, and biological trajectories are shared across capture protocols.</td></tr>
<tr><th scope="row">“R2 makes amplitude and shape fully independent.”</th><td>It fixes the total exactly. NB Fisher orthogonality and zero shape gradients under amplitude error do not follow; §5.4 gives a counterexample.</td></tr>
<tr><th scope="row">“The β setting is ignored in current v2.”</th><td>That describes an older implementation. The present objective reads <code>nb_mean_gradient_beta</code> and the saved coupled, decoupled and DNSO campaigns exercise it. Reimplementing that already-present path is not the next fix.</td></tr>
<tr><th scope="row">“β=0.4 is universally best and resolves peaks.”</th><td>Aggregation across depths hides its Depth=20 weakness. DNSO β=0.4 loses to pooling and fixed-α NB in mean panel-median peak recall at this depth. A sweep-selected winner is exploratory without fresh validation.</td></tr>
<tr><th scope="row">“Observed totals are necessarily target leakage; v2 is strictly superior to v1.”</th><td>Using a held-out gene’s totals is legitimate when the declared task conditions on its measured counts. It changes the task relative to sequence-only forecasting. The normalized v2 control is useful, but does not establish dominance over every original v1 configuration or inference regime.</td></tr>
<tr><th scope="row">“Peak recall proves correct peak amplitudes.”</th><td>The evaluator detects local maxima above each profile’s own 90th percentile, with ±2-codon tolerance and no one-to-one matching. Recall omits false positives and can stay unchanged under affine peak attenuation. Report peak-height calibration and precision as well.</td></tr>
<tr><th scope="row">“Sequence fitting memorizes the exact unseen test-gene noise.”</th><td>It can overfit training targets, but unseen per-gene random pauses are not observed at inference. A causal overfitting diagnosis requires matched training/validation trajectories or controlled generator ablations; it cannot be inferred solely from a lower test PCC.</td></tr>
</tbody></table></div>
<p>These qualifications leave the central empirical observation intact: the realistic model has a substantial Depth=20 gap. They change which fixes are logically justified and prevent a speculative explanation from becoming a claimed result.</p>
</section>

<section id="next">
<h2>8. What I would do: six concrete solutions</h2>
<div class="callout"><p><strong>My recommendation:</strong> keep the fixed-α, NB-only checkpoint as the starting prior and add a count-conditioned output. First try the one-parameter blend below; then try a regularized NB reconstruction using the same frozen checkpoint. Run a small amplitude/capture diagnostic alongside them. This directly tests the dominant information mismatch with much less work than another broad architecture or β sweep.</p><p>These are <strong>proposed implementations, not measured improvements</strong>. In particular, this section does not establish that an empirical-Bayes estimator reaches 0.9112 or that any method will beat pooling on every gene.</p></div>
<div class="table-wrap"><table><caption>Implementation order and what each solution addresses.</caption><thead><tr><th scope="col">Priority / solution</th><th scope="col">Main change</th><th scope="col">Work needed</th><th scope="col">Remaining limitation</th></tr></thead><tbody>
<tr><th scope="row"><a href="#solution-blend">1 · Calibrated blend</a></th><td>Combine observed counts with the sequence prior.</td><td>Small readout script; validation predictions; no network retraining.</td><td>Cannot identify common capture bias or separate queues from pauses.</td></tr>
<tr><th scope="row"><a href="#solution-nb">2 · NB reconstruction</a></th><td>Estimate a gene-specific residual from counts with a prior penalty.</td><td>Per-gene optimization using frozen model outputs.</td><td>Recovers a reference-dependent shared profile unless capture is anchored.</td></tr>
<tr><th scope="row"><a href="#solution-amplitude">3 · Profile amplitude</a></th><td>Fit scale from available counts and represent replica offsets.</td><td>Use existing solver; extend replica handling where needed; controlled retraining for training effects.</td><td>Scale correction alone does not reveal hidden biology.</td></tr>
<tr><th scope="row"><a href="#solution-anchor">4 · Anchor capture</a></th><td>Use known capture in simulation, then calibrated controls where available.</td><td>Small oracle experiment first; external calibration for real data.</td><td>Unbiased occupancy is still not intrinsic dwell time under traffic.</td></tr>
<tr><th scope="row"><a href="#solution-alpha">5 · Constrain dispersion</a></th><td>Compare fixed, dataset-level and regularized flexible α; align validation.</td><td>Small matched training ablation.</td><td>Does not supply the missing test-gene counts.</td></tr>
<tr><th scope="row"><a href="#solution-traffic">6 · Count-aware dwell predictor</a></th><td>Train a residual predictor that sees counts and is supervised on simulator K.</td><td>New model route; fresh simulator seeds and transfer validation.</td><td>Simulation supervision does not identify K in real data by itself.</td></tr>
</tbody></table></div>

<div class="solution" id="solution-blend">
<h3>Solution 1 — Start with a calibrated mixture of pooling and the sequence prior</h3>
<p class="solution-meta">First implementation · cheap · no new network fit</p>
<p>Let \(B_t\) be the existing mean-one <code>pool_equal</code> profile and \(L_t\) the frozen fixed-α, τ=2 sequence prediction for gene \(t\). Use the same full-CDS support for both. Define</p>
<div class="equation">\[
\widehat H_t(\eta)=(1-\eta)L_t+\eta B_t,\qquad 0\le\eta\le1.
\]</div>
<p>The output already has mean one. At \(\eta=0\) it is the current model; at \(\eta=1\) it is exactly pooling. Intermediate values can retain part of the sequence prior while restoring biological variation present in the counts. <strong>This is the first thing I would implement for the Depth=20 comparison.</strong></p>
<ol>
<li>Export validation predictions from the selected checkpoint if they are not already saved. Reconstruct pooling from the same observed counts and masks; do not use true capture or hidden traffic labels.</li>
<li>For each predeclared panel, choose one scalar from \(\mathcal G=\{0,0.25,0.5,0.75,1\}\) using the 1,920 validation genes. Because this question concerns K-PCC, use that as the primary selection metric in simulation:</li>
</ol>
<div class="equation">\[
\widehat\eta=\underset{\eta\in\mathcal G}{\arg\max}\;
\operatorname{median}_{t\in\mathcal V}
\operatorname{PCC}\!\left(\widehat H_t(\eta),K_t\right).
\]</div>
<p>Lock a deterministic tie rule, for example choosing the larger \(\eta\). Then evaluate that fixed choice on test genes and on a fresh simulator realization. Keep the existing pooling, native and arithmetic-readout results as comparators. Ground-truth K enters <em>validation selection only</em>, never the test-gene predictor.</p>
<p><strong>Why it might work:</strong> the two estimators have different errors. <strong>Why it might fail:</strong> the same counts also contain queues and common capture bias. If validation selects pure pooling, accept that result. Merely including pooling in the candidate set guarantees only that the best <em>validation</em> score is at least its validation score, not improved test performance.</p>
<p>Only if the scalar mixture helps would I add a small gate \(\eta_t\) based on available quantities such as captured depth, replica agreement and disagreement between pooling and L. Train it on held-out genes, using no test K or simulator traffic labels. A gene-level or local gate can overfit; it is a later extension, not the first comparison. With real data and no measured K, replica prediction is an occupancy surrogate and cannot certify dwell recovery.</p>
</div>

<div class="solution" id="solution-nb">
<h3>Solution 2 — Turn the network into a prior for NB reconstruction</h3>
<p class="solution-meta">Second implementation · counts plus a frozen prior · no encoder retraining initially</p>
<p>The blend ignores protocol-specific capture differences. A more coherent next step is to keep the learned relative γ fixed and infer a positive shared profile from all observed counts. Suppressing the gene index, parameterize a residual \(z\) around the native prediction:</p>
<div class="equation">\[
\begin{aligned}
H(z)&=N(L\exp z),\qquad \sum_{i=1}^{n}z_i=0,\\
P_d(z)&=N\!\left(H(z)\gamma_d\right),\\
\mu_{d,r,i}(z,A)&=A_{d,r}P_{d,i}(z).
\end{aligned}
\]</div>
<p>Here H means a <strong>shared profile in the fitted technical reference</strong>; it is not automatically unbiased occupancy or intrinsic K. Use raw exported γ inside the normalization above. Do not freeze an old effective correction that already contains a normalizer depending on the old L.</p>
<p>Start with fixed α=0.1, β=0 and a quadratic penalty on the log residual:</p>
<div class="equation">\[
\begin{aligned}
(\widehat z,\widehat A)
&=\underset{\substack{\sum_i z_i=0\\A_{d,r}\ge A_{\min}>0}}{\arg\min}\;
\mathcal J(z,A),\\
\mathcal J(z,A)
&=\frac{1}{DRn}\sum_{d,r,i}
\ell_{\mathrm{NB}}\!\left(Y_{d,r,i};A_{d,r}P_{d,i}(z),\alpha_{d,i}\right)
 +\frac{\lambda}{2n}\sum_i z_i^2,\quad \lambda>0.
\end{aligned}
\]</div>
<p>For the complete current panels, \(R=2\). With missing observations, replace the displayed average by an explicitly masked reduction. Initialize \(z=0\), profile amplitude with the existing NB solver, and optimize the residual. Center z after each update. Tune λ on validation genes, keeping a strong-shrinkage baseline close to L. Check finite values and objective decrease; this is a nonconvex fit, so optimizer convergence is not a global-optimum certificate.</p>
<p><strong>Why this is preferable to dividing counts by γ:</strong> it respects the count likelihood and the shape normalizers, and the prior limits amplification where capture is weak. Direct inverse correction can explode at poorly observed sites. Do not add a spatial smoothing penalty initially: smoothness could erase precisely the narrow pauses being recovered.</p>
<p><strong>Boundary cases:</strong> retain zero counts as likelihood observations. An all-zero gene provides no identifiable count shape, so return the prior and mark its reconstruction as uninformative. Keep dispersion frozen during per-gene inference; otherwise a flexible α can absorb the residual the method is trying to estimate.</p>
<p><strong>Limitation:</strong> neither the residual nor more depth resolves common capture bias or traffic. This method should first be evaluated as reference-profile reconstruction; a K claim needs the controls in Solutions 4 and 6.</p>
</div>

<div class="solution" id="solution-amplitude">
<h3>Solution 3 — Profile amplitude and make replica exposure explicit</h3>
<p class="solution-meta">Small diagnostic before expensive retraining · existing implementation available</p>
<p>Use <code>amplitude_mode: profiled_nb</code> as a controlled alternative to the sequence-predicted amplitude. For fixed positive shape P and frozen dispersion, an interior optimum for one library/replica solves</p>
<div class="equation">\[
\sum_i\frac{A_{d,r}P_{d,i}-Y_{d,r,i}}
{1+\alpha_{d,i}A_{d,r}P_{d,i}}=0.
\]</div>
<p>All-zero counts put the solution at the allowed lower boundary. The solver in <a href="../Models/RiboUnmixv2Model/amplitude.py">amplitude.py</a> currently profiles one common amplitude over its supplied replicas; separate \(A_{d,r}\) requires deliberate replica handling, not just a renamed tensor. If known exposure multipliers \(e_{d,r}\) are available, a simpler design is \(A_{d,r}=a_d e_{d,r}\) with one fitted \(a_d\).</p>
<p>Compare predicted, profiled and known simulator amplitude under the same shape model, γ, α and support. A frozen readout comparison tests inference; a matched retraining comparison tests whether amplitude error was distorting learned shapes through the NB gradients. Do not interpret a post-hoc amplitude change alone as repairing the already-trained L.</p>
<p>For reconstruction against independent simulator K, using both measured replicas is allowed. For <em>held-out count prediction</em>, infer the shape and scale from the calibration replica only, then transfer scale using known exposure ratios. Re-estimating the held-out amplitude or residual from the held-out counts would change the validation task. The balanced current data allow the simple ratio-one control; heterogeneous real replicas need explicit offsets.</p>
</div>

<div class="solution" id="solution-anchor">
<h3>Solution 4 — Remove the common-bias ambiguity with an actual anchor</h3>
<p class="solution-meta">Necessary for an absolute biological interpretation · first test with simulator truth</p>
<p>Run a small diagnostic using the existing <code>correction_mode: known_capture</code>, supplying the simulator’s capture curves, and compare it with learned γ and γ=1. Cross this with random biological residuals present/absent while holding the rest of the realistic simulator fixed. This distinguishes inaccessible biological variation from technical-decomposition error much more cleanly than changing the whole generator.</p>
<p>For real data, an anchor must come from information the current relative model lacks: a calibrated capture function on relevant sequence contexts, a justified spatially unbiased reference protocol, or suitably matched controls with known expected profiles. Adding another unconstrained shared head is not an anchor. Controls that do not match the capture mechanism may simply introduce a different bias.</p>
<p><strong>Decision rule:</strong> if known capture substantially improves reconstruction, invest in calibration or constraints justified by controls. If a large gap remains with known capture and δ=0, investigate traffic, model approximation and optimization. Even perfectly known capture identifies occupancy only under the observation assumptions; it does not by itself invert traffic to recover K.</p>
</div>

<div class="solution" id="solution-alpha">
<h3>Solution 5 — Simplify dispersion and select for the declared target</h3>
<p class="solution-meta">Targeted training ablation · after testing the missing-count information</p>
<p>Retain fixed α=0.1 as the initial reference. Then compare a learned scalar \(\alpha_d\) per dataset with the current position-dependent head. A regularized flexible head can use</p>
<div class="equation">\[
\mathcal L_{\mathrm{total}}=\mathcal L_{\mathrm{NB}}+
\lambda_\alpha\,\operatorname{mean}_{d,t,i}
\left(\log\alpha_{d,t,i}-\log\alpha_d\right)^2.
\]</div>
<p>Estimate the dataset-level reference using training data only, and choose the penalty on validation genes. This discourages local dispersion from explaining every hard peak while allowing dispersion above the generator’s conditional value. Start with β=0 so this ablation changes one mechanism at a time. A smaller α is not inherently more correct; inspect calibration as well as peak heights.</p>
<p>For the synthetic K task, select checkpoints on validation K-PCC with predeclared peak/RMSE checks, and keep unweighted NB as a separate predictive-fit metric. Re-selecting an epoch needs saved checkpoints or matched retraining; it cannot be inferred from the single exported checkpoint. For real data, true K is unavailable, so likelihood selection remains useful but must be described as a surrogate.</p>
<p>Freeze reference weights π across depths in an accompanying diagnostic. Keep gauge choice separate from loss weights and readout weights. I would postpone another broad β or τ search until these controls show which limitation is actually reducible.</p>
</div>

<div class="solution" id="solution-traffic">
<h3>Solution 6 — If K is the goal, train a count-aware dwell residual</h3>
<p class="solution-meta">Longer-term model change · requires simulation supervision and transfer testing</p>
<p>If Solutions 1–2 improve occupancy but lose the high-queueing K advantage, a better count likelihood alone is not enough. A concrete synthetic-benchmark route is a residual predictor that sees the sequence, frozen prior, observed count profiles, technical estimates, exposure and masks:</p>
<div class="equation">\[
\widehat K_t=N\!\left[L_t\exp\!\left(f_\theta(\mathrm{sequence}_t,L_t,Y_t,\gamma_t,e_t,\mathrm{mask}_t)\right)\right].
\]</div>
<p>Train this small residual model on <em>training</em> simulator K, including all traffic regimes, multiple depths and capture families. K is a training label, not an inference input. Use a normalized-profile error and peak-height diagnostics, rather than peak recall alone; validate on unseen genes and simulator seeds. Preserve a pure-pooling control and the sequence-only output so that improvement is attributable to count-aware inference.</p>
<p>To claim physical kinetic recovery beyond simulation, couple dwell predictions to an appropriate traffic observation model or add independent initiation/traffic measurements. A flexible count encoder can otherwise learn simulator-specific shortcuts. Prediction of K and prediction of q̄ should remain separately reported outputs; an improvement in one must not be relabeled as improvement in the other.</p>
</div>

<h3 id="solution-protocol">The first experiment package I would run</h3>
<ol class="actions">
<li><strong>Freeze the current comparison.</strong> Use the fixed-α NB τ=2 checkpoint, the existing full-CDS support and the same count realizations. Export validation outputs. Keep pooling, native L and the frozen QC arithmetic readout.</li>
<li><strong>Implement Solution 1, then Solution 2.</strong> Calibrate their scalar hyperparameters on validation genes. Report K-PCC, paired K-RMSE, peak heights and precision/recall, plus q̄ metrics. Use realized captured depth in diagnostics, not the nominal pre-capture budget.</li>
<li><strong>Run the small diagnostic matrix.</strong> Compare learned versus known capture, predicted versus profiled/known amplitude, and δ present versus absent. Hold the remaining simulator and training settings fixed. Treat truth-assisted arms as oracles, not deployable methods.</li>
<li><strong>Confirm before replacing the incumbent.</strong> Lock the method and evaluate fresh genes or a fresh simulator seed, with repeated training seeds for any retrained model. Require a positive paired K-PCC improvement over pooling whose gene-bootstrap interval excludes zero, and report whether peak height and high-queueing recovery deteriorate. If the gain is only in q̄, call it an occupancy improvement. No empirical procedure here guarantees a win on every gene.</li>
</ol>
<p><strong>If inference must remain sequence-only:</strong> skip Solutions 1–2 and 6 at deployment, and concentrate on capture anchoring, amplitude/dispersion controls and missing biological covariates. Under the simulator’s fresh-gene random residual design, architecture changes alone cannot recover the particular unobserved δ realization. The defensible objective is better sequence-based prediction, not unconditional superiority over an estimator allowed to see the gene’s counts.</p>
<details><summary>Why the simple “empirical-Bayes weighted average” is only a starting point</summary>
<p>A coherent conditional Poisson toy model is \(Y_{j,i}\mid q_i\sim\operatorname{Poisson}(a_{j,i}q_i)\), with independent counts and known \(a\), and \(q_i\sim\operatorname{Gamma}(\mathrm{shape}=\lambda L_i,\mathrm{rate}=\lambda)\). Its posterior <em>mean</em> is</p>
<div class="equation">\[\mathbb E[q_i\mid Y]=\frac{\sum_jY_{j,i}+\lambda L_i}{\sum_ja_{j,i}+\lambda}.\]</div>
<p>This is not the posterior mode, which has a minus-one numerator term when the posterior shape exceeds one. NB observations, normalized shape constraints, estimated corrections and shared biological trajectories do not generally preserve this conjugacy. A regularized NB optimization is a more faithful candidate, but its prior strength and calibration must be validated. Normalizing the resulting vector also changes its interpretation as a posterior mean. No formula here guarantees dominance over pooling.</p>
</details>
</section>

<section id="methods">
<h2>9. Verification, scope and reproducibility</h2>
<p>This is a review of the RiboUnmix v1→v2 line, realistic simulation, training/data pipeline and associated evaluation needed to explain the requested discrepancy. It is not an execution audit of every unrelated benchmark or cluster submission script in the repository. No model, simulator, original document or saved training result was changed.</p>
@@CAMPAIGN_TABLE@@
<ul>
<li><strong>Document/code review:</strong> all 18 requested documents, current model and loss implementations, amplitude solver, data preparation, simulator, evaluation scripts, default configuration and frozen per-run configurations. Historical source snapshots differ from the current working tree; current code alone cannot establish every past run’s behavior.</li>
<li><strong>Cached evidence:</strong> aggregated all seven campaigns at depths 0.25, 2 and 20; checked complete 1,920-gene cohorts, duplicate keys, identical transcript IDs, and median agreement with saved summaries. All six realistic campaigns have identical Depth=20 per-gene pooling scores. Saved manifests specify 15,364 training, 1,920 validation and 1,920 test genes.</li>
<li><strong>Independent rescoring:</strong> two complete all-16 Depth=20 prediction exports, 61,440 rows in total; recomputed K/q̄ PCC, RMSE and peak metrics, checked shapes and gauges, and evaluated four frozen arithmetic readouts per fit. Most other comparisons still depend on existing per-transcript caches.</li>
<li><strong>Paired uncertainty:</strong> 1,000 percentile-bootstrap resamples of distinct genes, NumPy PCG64 seed 42. Pairing is by transcript and verified unique gene. Intervals are conditional on the fixed fit and are not corrected for the many exploratory comparisons. No training-seed uncertainty is claimed.</li>
<li><strong>Support audit:</strong> primary scores use full CDS. The historical biological metadata use an interior mask with 11 fewer codons for every test gene. No proxy score is treated as a universal ceiling.</li>
<li><strong>Provenance:</strong> @@INPUT_COUNT@@ input artifacts were SHA-256 hashed before and after the bounded analysis; all were unchanged. The numerical pass took about @@AUDIT_SECONDS@@ seconds on CPU. This records today’s evidence without reconstructing the complete legacy training environment.</li>
</ul>
<p>Full-CDS per-gene metrics use mean-one profiles. Local peaks are maxima above the profile’s own 90th percentile, with a ±2-codon recovery tolerance; multiple true peaks can match the same predicted peak. Top-10% site recall is a separate rank metric. Primary comparison tables and figures were generated from the audit tables rather than copied from chart labels.</p>
<details><summary>Commands and downloadable evidence</summary>
<div class="command"><code>.venv/bin/python analyses/analyze_ribounmix_v2_gpt_depth20.py</code><br><code>.venv/bin/python analyses/render_ribounmix_v2_gpt_depth20.py</code></div>
<p><a href="../analyses/analyze_ribounmix_v2_gpt_depth20.py">Analysis script</a> · <a href="../analyses/render_ribounmix_v2_gpt_depth20.py">Report renderer</a> · <a href="@@ASSET@@computation_manifest.json">Computation manifest</a> · <a href="@@ASSET@@depth20_run_settings.csv">Frozen Depth=20 settings</a></p>
<p><a href="@@ASSET@@depth20_summary.csv">Depth=20 medians</a> · <a href="@@ASSET@@all_depth_summary.csv">All-depth medians</a> · <a href="@@ASSET@@paired_depth20_vs_pool.csv">Paired bootstrap results</a> · <a href="@@ASSET@@stratified_depth20.csv">Stratified results</a> · <a href="@@ASSET@@retrospective_best_native_arm.csv">Retrospective best native arms</a></p>
<p><a href="@@ASSET@@arithmetic_readouts_per_gene.csv">Readout scores per gene</a> · <a href="@@ASSET@@arithmetic_readouts_summary.csv">Readout medians</a> · <a href="@@ASSET@@prediction_checks.json">Prediction checks</a> · <a href="@@ASSET@@mathematical_checks.json">NB counterexample</a> · <a href="@@ASSET@@biological_metadata_summary.json">Biological metadata and support</a> · <a href="@@ASSET@@depth20_capture_yields.csv">Capture yields</a></p>
<p class="small">Numerical manifest SHA-256:</p><p class="hash">@@HASH@@</p>
<p class="small">Mathematical self-review covered this report’s notation, displayed equations, normalization domains, proposed estimators and numerical cross-references. The MathJax conversion preserves the earlier equations; Section 8 adds explicitly proposed estimators rather than new empirical results. The original 18 starting documents were left unchanged.</p>
</details>
</section>

<section id="documents">
<h2>10. Starting documents and source map</h2>
@@DOC_TABLE@@
<h3>Code that determines the interpretation</h3>
<ul class="sources">
<li><a href="../run_synthetic_realistic_tasep_capture_bias.py">Realistic simulator</a>, especially <code>compute_biophysical_dwell_and_K</code> (line 406 onward), random biological residuals, trajectory construction and capture; <a href="../Datasets/Synthetic_realistic_tasep_capture_data/design.yaml">frozen simulator design</a>; <a href="../Datasets/Synthetic_realistic_tasep_capture_data/yield_summary.json">capture yield summary</a>.</li>
<li><a href="../Models/RiboUnmixv2Model/RiboUnmixv2Model.py">v2 model</a>, reference gauge, shape normalization, predicted/observed/profiled amplitudes; <a href="../Models/RiboUnmixv2Model/amplitude.py">NB amplitude solver</a>; <a href="../Models/RiboUnmixModel/SharedProfileModel.py">biological encoder</a>; <a href="../Models/RiboUnmixModel/DatasetBiasSubmodel.py">bias and dispersion encoder</a>.</li>
<li><a href="../Models/RiboUnmixv2LightningModule.py">v2 objective and validation</a>, <code>replica_nb_scores</code> at line 15, objective at line 190 onward, cross-replica evaluation at line 264; <a href="../config/config_ribounmix_v2_synthetic.yaml">current defaults</a>; <a href="@@ASSET@@depth20_run_settings.csv">actual frozen run settings</a>.</li>
<li><a href="../Utils/ribounmix_v2_tasep_data.py">TASEP data preparation</a>, complete panels and grouped genes; <a href="../analyses/analyze_ribounmix_v2_tasep_quality.py">per-transcript evaluator</a>, pooling definitions, metric support and gauge-matched technical truth; <a href="../analyses/analyze_and_render_realistic_tasep_results.py">realistic report renderer</a>, biological metadata support and later interpretive claims.</li>
</ul>
</section>
<footer><p>Prepared with the mathbox computation-audit and proof-audit workflows, followed by mathematical proofreading. Evidence supports the stated saved-run comparisons and the explicit algebraic claims; proposed fixes remain experiments. The report embeds its plots and MathJax renderer for offline reading. Linked source files and CSV/PDF artifacts remain in the project.</p><p>Equations use the pinned MathJax 3.2.2 TeX-to-SVG component, configured according to the <a href="https://docs.mathjax.org/en/v3.2/web/configuration.html">MathJax documentation</a>. <a href="@@ASSET@@mathjax-3.2.2/LICENSE.txt">Apache 2.0 license</a> · <a href="@@ASSET@@mathjax-3.2.2/provenance.json">Renderer provenance</a>. A license copy is also embedded in the HTML source.</p></footer>
</main></body></html>
'''


def main():
    output = TEMPLATE.replace("@@ASSET@@", PREFIX)
    for key, value in parts.items():
        output = output.replace("@@" + key + "@@", value)
    output = inline_notation(output)
    bundle = (MATHJAX / "tex-svg.js").read_text()
    provenance = json.loads((MATHJAX / "provenance.json").read_text())
    assert hashlib.sha256(bundle.encode()).hexdigest() == provenance["sha256"]
    assert "</script" not in bundle.lower()
    license_text = (MATHJAX / "LICENSE.txt").read_text()
    assert "--" not in license_text
    output = output.replace("@@MATHJAX_LICENSE@@", "MathJax 3.2.2, Apache License 2.0. Unmodified bundled component.\n" + license_text)
    output = output.replace("@@MATHJAX_BUNDLE@@", bundle)
    assert not re.search(r"@@[A-Z_]+@@", output)
    REPORT.write_text(output, encoding="utf-8")
    artifacts = [REPORT, Path(__file__).resolve()] + sorted(ASSET.glob("*.svg")) + sorted(ASSET.glob("*.png")) + sorted(ASSET.glob("*.pdf")) + sorted(MATHJAX.iterdir())
    data = {"report": str(REPORT.relative_to(ROOT)), "numerical_manifest_sha256": parts["HASH"],
            "mathjax": provenance,
            "artifacts": [{"path": str(p.relative_to(ROOT)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in artifacts]}
    (ASSET / "report_artifacts.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps({"report": str(REPORT), "bytes": REPORT.stat().st_size,
                      "figures": 3, "starting_documents": len(DOC_REVIEW)}, indent=2))


if __name__ == "__main__":
    main()
