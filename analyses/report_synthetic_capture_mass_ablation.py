#!/usr/bin/env python3
"""Report an already finalized capture mass-ablation analysis.

Reads only scalar metrics, configuration files, and provenance. Does not load
models or position-level predictions. Run after analyze_synthetic_capture_mass_ablation.py.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
import shlex
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ribounmix_capture_mass_report_mpl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import yaml

from prepare_synthetic_capture_massfree import relocate, scientific_config
from analyses.review_synthetic_capture_results import read_json, sha256, write_json
from Utils.publication_plot_style import publication_rc

LABELS = {
    "proposal1_end_motifs": "Fixed fragment ends",
    "proposal2_variable_fragments": "Variable fragment boundaries",
    "proposal3_length_gc_pair": "Length, GC and end interactions",
    "proposal4_protocol_families": "Shared and protocol-family effects",
}
SHORT_LABELS = ["Fixed fragment\nends", "Variable fragment\nboundaries",
                "Length, GC and\nend interactions", "Shared and\nfamily effects"]
STYLES = {
    (False, "learned"): ("#D55E00", "-", "o", r"Learned $\gamma$: $L\gamma$"),
    (True, "learned"): ("#0072B2", "-", "s", r"Learned $\gamma$: $L\gamma/\langle L\gamma\rangle$"),
    (False, "unity"): ("#222222", "--", "^", r"$\gamma=1$: mass conservation off"),
    (True, "unity"): ("#8B8B8B", ":", "v", r"$\gamma=1$: mass conservation on"),
}
TOLERANCES = {
    "oracle_H": 2e-12, "oracle_mean": 2e-12, "L_mean_one": 2e-4,
    "decoder_equation": 2e-4, "positional_gamma_gauge": 2e-5,
    "shared_L_library_invariance": 1e-6, "cross_library_gamma_gauge": 2e-5,
}


def config_audit(source: Path, reference: Path) -> dict:
    """Verify the one-setting intervention, including saved runtime settings."""
    plans = {r: read_json(r / "experiment_manifest.json") for r in (source, reference)}
    records = []
    for task in plans[source]["tasks"]:
        prior = next(t for t in plans[reference]["tasks"]
                     if t["task_id"] == task["paired_reference_task_id"])
        configs = []
        for root, item in ((source, task), (reference, prior)):
            plan = plans[root]
            folder = root / "runs" / item["task_id"]
            prepared = yaml.safe_load((folder / "config.yaml").read_text())
            runtime = yaml.safe_load((folder / "hydra/.hydra/config.yaml").read_text())
            for section in ("model", "loss", "train", "sampling", "callbacks"):
                if prepared.get(section) != runtime.get(section):
                    raise ValueError(f"Runtime mismatch: {folder}, {section}")
            state = read_json(folder / "execution_status.json")
            if state["status"] != "complete" or state["exit_code"] != 0:
                raise ValueError(f"Unsuccessful fit: {folder}")
            if prepared["callbacks"]["best_validation_monitor"] != "val_nb_nll_raw":
                raise ValueError(f"Different checkpoint selection: {folder}")
            configs.append(relocate(prepared, Path(plan["output_root"]), source,
                                    Path(plan["tasks"][0]["command"][2]).parent))
            records.append({
                "task_id": item["task_id"], "campaign": root.name,
                "mass_conservation": prepared["model"]["mass_conservation"],
                "mean_correction": prepared["model"]["mean_correction"],
                "status": state["status"], "ended_at": state["ended_at"],
                "checkpoint": state["best_val_checkpoint"],
                "runtime_config_sha256": sha256(folder / "hydra/.hydra/config.yaml"),
            })
        configs[1]["model"]["mass_conservation"] = False
        if scientific_config(configs[0]) != scientific_config(configs[1]):
            raise ValueError(f"Unmatched scientific settings: {task['task_id']}")
    return {"matched_pairs": len(records) // 2, "runtime_configs_checked": len(records),
            "only_scientific_change": "model.mass_conservation: true -> false",
            "selection": "val_nb_nll_raw", "records": records}


def parity_audit(summary: pd.DataFrame, reference: Path) -> dict:
    """Independent reproduction of the previously reported normalized results."""
    path = reference / "analyses/scientific_review_20261005/key_results.csv"
    previous = pd.read_csv(path).set_index(["panel", "depth"])
    differences = {}
    metrics = {"L_K_pcc": "K_pearson", "L_K_rmse": "K_rmse",
               "L_H_pcc": "H_pearson", "L_H_rmse": "H_rmse",
               "count_nb_nll_raw": "count_nb_nll_raw"}
    for correction, arm in (("learned", "full_normalized"), ("unity", "gamma_unity")):
        for metric, old_name in metrics.items():
            selected = summary[(summary.mass_conservation)
                               & (summary.mean_correction == correction)
                               & (summary.metric == metric)].set_index(["panel", "depth"])
            delta = selected["median"] - previous.loc[selected.index, arm + "_" + old_name]
            if len(delta) != 12 or not np.isfinite(delta).all() or abs(delta).max() > 1e-10:
                raise ValueError(f"Previously reported result changed: {arm}, {metric}")
            differences[arm + "_" + old_name] = float(abs(delta).max())
    return {"source": str(path), "source_sha256": sha256(path),
            "tolerance": 1e-10, "maximum_absolute_differences": differences}


def save_figure(fig: plt.Figure, output: Path, name: str) -> None:
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(output / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def decorate_axes(axes: np.ndarray) -> None:
    for i, ax in enumerate(axes.flat):
        ax.set_xscale("log")
        ax.set_xticks([.25, 2, 20], [".25", "2", "20"])
        ax.tick_params(width=1.1)
        ax.text(0, 1.035, chr(65 + i), transform=ax.transAxes,
                fontweight="bold", fontsize=14)
        ax.grid(False)
    for ax in axes[-1]:
        ax.set_xlabel("Nominal reads/codon")


def figures(summary: pd.DataFrame, contrasts: pd.DataFrame, output: Path) -> None:
    style = publication_rc()
    style.update({"font.size": 12, "axes.labelsize": 13, "axes.titlesize": 13,
                  "axes.titleweight": "bold", "axes.labelweight": "bold",
                  "axes.linewidth": 1.1, "legend.fontsize": 12})
    with matplotlib.rc_context(style):
        metrics = [("L_K_pcc", r"Median PCC$(L,K)$"),
                   ("library_shape_rmse", "Median library RMSE")]
        fig, axes = plt.subplots(2, 4, figsize=(15, 7.8), sharex=True, sharey="row")
        for col, (panel, title) in enumerate(zip(LABELS, SHORT_LABELS)):
            axes[0, col].set_title(title, pad=12)
            for row, (metric, ylabel) in enumerate(metrics):
                for (mass, correction), (color, ls, marker, label) in STYLES.items():
                    selected = summary[(summary.panel == panel) & (summary.metric == metric)
                                       & (summary.mass_conservation == mass)
                                       & (summary.mean_correction == correction)].sort_values("depth")
                    axes[row, col].plot(selected.depth, selected["median"], color=color,
                                        ls=ls, marker=marker, lw=2, ms=6, label=label)
                if col == 0:
                    axes[row, col].set_ylabel(ylabel)
        decorate_axes(axes)
        axes[0, 0].set_ylim(.67, 1.0)
        axes[1, 0].set_ylim(0, .66)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center",
                   ncol=2, bbox_to_anchor=(.51, -.015))
        fig.subplots_adjust(left=.075, right=.99, bottom=.19, top=.9, hspace=.3, wspace=.12)
        save_figure(fig, output, "recovery_and_reconstruction")

        fig, axes = plt.subplots(2, 4, figsize=(15, 7.8), sharex=True, sharey="row")
        for col, (panel, title) in enumerate(zip(LABELS, SHORT_LABELS)):
            axes[0, col].set_title(title, pad=12)
            for row, metric in enumerate(("L_K_pcc", "L_K_rmse")):
                ax = axes[row, col]
                ax.axhline(0, color="#888888", linewidth=1)
                for mass in (False, True):
                    color, _, marker, _ = STYLES[mass, "learned"]
                    comp = f"learned_minus_unity_mass_{str(mass).lower()}"
                    selected = contrasts[(contrasts.panel == panel) & (contrasts.metric == metric)
                                         & (contrasts.comparison == comp)].sort_values("depth")
                    middle = selected.median_paired_difference.to_numpy()
                    lo, hi = selected.ci95_low.to_numpy(), selected.ci95_high.to_numpy()
                    # Vertical intervals retain the exact percentile endpoints.
                    ax.vlines(selected.depth, lo, hi, color=color, linewidth=2.8)
                    ax.plot(selected.depth, middle, color=color, marker=marker, lw=2, ms=6)
                if col == 0:
                    ax.set_ylabel(r"Paired $\Delta$PCC$(L,K)$" if row == 0
                                  else r"Paired $\Delta$RMSE$(L,K)$")
        decorate_axes(axes)
        fig.legend([Line2D([], [], color=STYLES[m, "learned"][0], lw=2, marker=STYLES[m, "learned"][2])
                    for m in (False, True)], ["Mass conservation off", "Mass conservation on"],
                   ncol=2, loc="lower center", bbox_to_anchor=(.51, .01))
        fig.subplots_adjust(left=.075, right=.99, bottom=.18, top=.9, hspace=.3, wspace=.12)
        save_figure(fig, output, "paired_intrinsic_recovery")


def table_html(table: pd.DataFrame) -> str:
    return '<div class="scroll">' + table.to_html(index=False, border=0, escape=True,
                                                 float_format=lambda x: f"{x:.4f}") + "</div>"


def make_report(metrics: Path, output: Path, *, refresh: bool = False) -> None:
    if output.exists() and not (refresh and (output / "report_manifest.json").is_file()):
        raise FileExistsError("Use a fresh directory, or --refresh for this script's report.")
    manifest = read_json(metrics / "analysis_manifest.json")
    bounded = read_json(metrics.parent / "manifest.json")
    if bounded["run"]["status"] != "completed":
        raise ValueError("The metric computation has not completed successfully.")
    summary = pd.read_csv(metrics / "summary.csv")
    contrasts = pd.read_csv(metrics / "paired_contrasts.csv")
    source, reference = Path(manifest["source_root"]), Path(manifest["reference_root"])
    audit = config_audit(source, reference)
    parity = parity_audit(summary, reference)
    if len(summary) != 624 or len(contrasts) != 624 or manifest["scalar_rows"] != 92160:
        raise ValueError("The expected full 48-fit/13-metric analysis is incomplete.")
    scalar_ids = pd.read_parquet(metrics / "per_transcript.parquet",
                                 columns=["transcript_id", "gene_id"])
    unit_count = scalar_ids.drop_duplicates()
    if len(unit_count) != 1920 or unit_count.gene_id.nunique() != 1920:
        raise ValueError("Revisit the report's one-transcript-per-gene statement.")
    undefined = int((summary.n_total - summary.n_valid).sum())
    audit.update({"old_summary_reproduction": parity, "invalid_metric_values": undefined,
                  "transcripts": 1920, "genes": 1920,
                  "tolerances": TOLERANCES, "maximum_deviations": manifest["maximum_deviations"]})
    output.mkdir(parents=True, exist_ok=refresh)
    write_json(output / "additional_validation.json", audit)
    pd.DataFrame(audit["records"]).to_csv(output / "fit_status.csv", index=False)
    wide = summary.pivot(index=["panel", "depth", "mass_conservation", "mean_correction"],
                         columns="metric", values="median").reset_index()
    high = wide[wide.depth == 20].copy()
    high["mechanism"] = high.panel.map(LABELS)
    high[["mechanism", "mass_conservation", "mean_correction", "L_K_pcc", "L_K_rmse",
          "L_H_pcc", "library_shape_rmse", "count_nb_nll_raw", "mean_mass_ratio",
          "gamma_log_rms"]].to_csv(output / "depth20_key_results.csv", index=False)
    short = high.pivot(index="mechanism", columns=["mass_conservation", "mean_correction"],
                       values="L_K_pcc").reindex(LABELS.values())
    short = short.loc[:, [(False, "unity"), (False, "learned"), (True, "learned")]]
    short.columns = ["γ=1, mass off", "Learned γ, mass off", "Learned γ, mass on"]
    short = short.reset_index().rename(columns={"mechanism": "Capture mechanism"})
    shapes = high[high.mean_correction == "learned"].pivot(
        index="mechanism", columns="mass_conservation",
        values=["library_shape_rmse", "mean_mass_ratio"]).reindex(LABELS.values())
    shapes = shapes.loc[:, [("library_shape_rmse", False), ("library_shape_rmse", True),
                            ("mean_mass_ratio", False)]]
    shapes.columns = ["Library RMSE, mass off", "Library RMSE, mass on", "Mean mass ratio, mass off"]
    shapes = shapes.reset_index().rename(columns={"mechanism": "Capture mechanism"})
    selected = contrasts[(contrasts.comparison == "learned_minus_unity_mass_false")
                         & contrasts.metric.isin(["L_K_pcc", "L_K_rmse", "library_shape_rmse",
                                                  "count_nb_nll_raw"])]
    selected.to_csv(output / "massfree_gamma_effects.csv", index=False)
    # Counts describe fixed experimental conditions, not independent population samples.
    def sign_count(comparison: str, metric: str, sign: str) -> int:
        block = contrasts[(contrasts.comparison == comparison) & (contrasts.metric == metric)]
        return int((block.ci95_high < 0).sum() if sign == "negative" else (block.ci95_low > 0).sum())
    comp = "learned_minus_unity_mass_false"
    lower_pcc = sign_count(comp, "L_K_pcc", "negative")
    higher_rmse = sign_count(comp, "L_K_rmse", "positive")
    better_shape = sign_count(comp, "library_shape_rmse", "negative")
    better_count = sign_count(comp, "count_nb_nll_raw", "negative")
    worse_norm = sign_count("mass_false_minus_true_learned", "library_shape_rmse", "positive")
    unity = contrasts[(contrasts.comparison == "mass_false_minus_true_unity") & (contrasts.metric == "L_K_pcc")]
    toggle = float(unity.median_paired_difference.abs().max())
    memory = float(pd.read_csv(metrics / "memory_log.csv").rss_gib.max())
    figures(summary, contrasts, output)
    def rel(path: Path) -> str:
        return html.escape(os.path.relpath(path, output), quote=True)
    verdict = ("Removing output mass normalization does not establish better recovery of K."
               if lower_pcc == 12 else "Intrinsic-profile recovery depends on the tested condition.")
    summary_text = f"""# Capture mass-ablation results

All 24 mass-free fits completed, and were compared with the 24 normalized fits
on the same 1,920 held-out transcripts/genes. Only model.mass_conservation changes
between paired settings; all fits select by raw validation NB2 NLL.

{verdict}
With mass conservation off, learned gamma has lower PCC(L,K) in {lower_pcc}/12
conditions and higher RMSE(L,K) in {higher_rmse}/12, with the corresponding paired
95% intervals excluding zero. Its library-profile RMSE is lower in {better_shape}/12
and raw count NB2 NLL is lower in {better_count}/12 than the retrained gamma=1 model.
Turning normalization off worsens learned-gamma library-profile RMSE in {worse_norm}/12.

The gamma branch is active and useful for relative observation effects.
These data do not demonstrate more accurate recovery of intrinsic kinetics.
All intervals condition on the fitted seed-42 models and this partition;
they are not initialization uncertainty or simultaneous multiple-comparison intervals.

All metrics were valid: {undefined} undefined scalar entries. Earlier normalized
PCC/RMSE/NLL summaries reproduce within 1e-10. Sampled peak RSS was {memory:.3f} GiB.
See analysis_report.html, depth20_key_results.csv, massfree_gamma_effects.csv,
additional_validation.json and the unchanged ../metrics tables.
"""
    (output / "conclusions.md").write_text(summary_text)
    deviations = pd.DataFrame([{"Check": key, "Maximum deviation": value,
                                "Tolerance": TOLERANCES[key]}
                               for key, value in manifest["maximum_deviations"].items()])
    command = "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 " + shlex.join([
        ".venv/bin/python", "analyses/analyze_synthetic_capture_mass_ablation.py",
        "--source-root", str(source.relative_to(ROOT)), "--reference-root", str(reference.relative_to(ROOT)),
        "--output-dir", str(metrics.relative_to(ROOT)), "--bootstrap-draws", "2000",
        "--bootstrap-seed", "42", "--max-rss-gb", "4.0"])
    body = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Synthetic capture: completed mass-conservation ablation</title>
<style>body{{margin:0;background:#f0f4f6;color:#20333d;font:16px/1.65 system-ui,sans-serif}}
main{{max-width:1240px;margin:auto;padding:32px;background:white}}h1{{font-size:32px;line-height:1.2}}
h2{{margin-top:36px}}.note{{padding:16px;border-left:5px solid #0072B2;background:#eef7fc}}
.warning{{border-color:#D55E00;background:#fff4ea}}.scroll{{overflow-x:auto}}
table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{text-align:left;padding:9px;border-bottom:1px solid #dce3e6}}
th{{background:#eff5f7}}img{{width:100%;height:auto}}a{{color:#006a87}}pre{{overflow:auto;background:#f2f5f6;padding:16px}}
figure{{margin:24px 0}}figcaption{{color:#495f6a;font-size:14px}}.formula{{background:#f3f6f7;padding:16px}}
details{{margin:20px 0}}code{{font-size:.9em}}</style></head><body><main>
<p>7 October 2026 · Completed saved-prediction analysis · One training seed (42)</p>
<h1>Does removing output normalization improve intrinsic-profile recovery?</h1>
<p class="note warning"><strong>{verdict}</strong> Learned γ improves the reconstruction
of the four distinct libraries, but this is different from recovering the intrinsic kinetic profile.</p>
<p><strong>24/24 new fits complete; 48 fits analyzed; 1,920 matched test transcripts.</strong>
No training, checkpoint loading, smoothing, clipping, additional mean normalization or data modification
was performed. This report is separate from the manuscript.</p>

<h2>1. What was compared?</h2>
<p>Each fit jointly uses four capture libraries (A1, A2, B1, B2), each with two independent count
replicas. Those four names are library identities, <em>not</em> four replicas. The twelve conditions
are four capture mechanisms × three nominal depths (0.25, 2, 20).</p>
<div class="formula">Mass conservation off: s<sub>tdi</sub> = L<sub>ti</sub>γ<sub>tdi</sub><br>
Mass conservation on: s<sub>tdi</sub> = L<sub>ti</sub>γ<sub>tdi</sub> /
mean<sub>j</sub>(L<sub>tj</sub>γ<sub>tdj</sub>)</div>
<p>Both equations were fitted with learned γ and separately with γ fixed to one. L has positional mean one.
The count prediction is μ̂<sub>tdri</sub> = mean<sub>j</sub>(Y<sub>tdrj</sub>)s<sub>tdi</sub>.
The observed replica mean is the scale; it is not another learned abundance parameter.</p>
<p>All 24 pairs match in counts, folds, support, loss, fixed dispersion α=0.1, unit example weights,
equal four-library reference, seed, optimizer and checkpoint selection. All 48 runtime configurations
agree with their prepared model/loss/training/sampling/callback settings. Best checkpoints use
<code>val_nb_nll_raw</code>. The split is 15,364 training / 1,920 validation / 1,920 test transcripts.</p>
<p>Importantly, these capture counts were generated directly from K, not from the TASEP trajectories:
h<sub>td</sub> = K<sub>t</sub>c<sub>td</sub> / mean(K<sub>t</sub>c<sub>td</sub>),
and Y<sub>tdr</sub> ∼ NB2(C h<sub>td</sub>, 0.1).
All library expectations h are mean-one.</p>

<h2>2. Intrinsic recovery and observation reconstruction give different answers</h2>
<p>At C=20, median transcript-level PCC(L,K) is:</p>{table_html(short)}
<p>Across all depths, learned γ with mass conservation off reduces PCC(L,K) in
<strong>{lower_pcc}/12</strong> conditions. RMSE(L,K) increases in <strong>{higher_rmse}/12</strong>;
the exception is variable fragment boundaries at C=0.25, where RMSE improves despite a small PCC decline.
All these directional paired intervals exclude zero. They are unadjusted conditional 95% intervals,
not a claim about training-seed variability.</p>
<figure><img src="recovery_and_reconstruction.png" alt="Intrinsic K recovery and library reconstruction across depths">
<figcaption>Top: median PCC(L,K), higher is better. Bottom: median library-profile RMSE, lower is better.
The four fitted variants are shown separately. Lines join the three tested depths, not an interpolation
model. <a href="recovery_and_reconstruction.pdf">Vector PDF</a>.</figcaption></figure>
<figure><img src="paired_intrinsic_recovery.png" alt="Within-transcript learned-minus-unity changes in PCC and RMSE">
<figcaption>Learned γ minus separately trained γ=1. Top: positive favors learned γ.
Bottom: negative favors learned γ. Vertical bars are exact 2.5–97.5 percentile bootstrap endpoints
for the median paired difference; some are narrower than the markers.
There are 2,000 seeded whole-transcript/gene resamples, with all compared variants kept paired.
The effect is not obtained by subtracting two independently summarized medians.
<a href="paired_intrinsic_recovery.pdf">Vector PDF</a>.</figcaption></figure>
<p>At the same time, learned γ improves library-profile RMSE in <strong>{better_shape}/12</strong>
and raw test NB2 NLL in <strong>{better_count}/12</strong> conditions relative to γ=1.
Thus γ is not inactive: it models reproducible differences among libraries that a shared-only predictor
cannot express. Better observation fit does not imply better identification of K.</p>

<h2>3. Removing normalization introduces a measurable mass tradeoff</h2>
<p>For learned γ at C=20:</p>{table_html(shapes)}
<p>These are medians over transcripts. “Mean mass ratio” first averages predicted shape over positions
and the four libraries <em>within</em> a transcript; the correct expectation is one.
Compared with the normalized learned-γ fit, the unnormalized fit has larger library-profile RMSE
in <strong>{worse_norm}/12</strong> conditions. Raw test NB2 NLL and nominal-depth expected NB2 excess
NLL also worsen in all twelve. At C=20 intrinsic PCC worsens for all four mechanisms as well.</p>
<p>The mass penalty is structural, not merely an optimization explanation. Equal-reference centering
imposes mean<sub>d</sub>(log γ<sub>tdi</sub>)=0. The arithmetic–geometric mean inequality and positive,
mean-one L then imply:</p>
<div class="formula">mean<sub>d,i</sub>(L<sub>ti</sub>γ<sub>tdi</sub>) ≥ 1,<br>
with equality only when γ<sub>tdi</sub>=1 at every library and position.</div>
<p>Consequently, the mass-free model cannot exactly fit all four different mean-one h profiles under
the unchanged centering constraints. It trades shape fit against mass error. This does not imply that
every individual library has excess mass. H remains a useful comparison, not a guaranteed optimizer
target for the mass-free composite loss.</p>
<p>At lower depths some K metrics improve slightly relative to the normalized learned-γ fit, but
they do not reverse the comparison against γ=1. There is no monotonic “more depth always gives
better K” conclusion here.</p>

<h2>4. Why the original bias-disentanglement claim needs qualification</h2>
<p>With output normalization, the reference-defined profile is
H<sub>ti</sub> = [∏<sub>d</sub>h<sub>tdi</sub>]<sup>1/4</sup> /
mean<sub>j</sub>[∏<sub>d</sub>h<sub>tdj</sub>]<sup>1/4</sup>.
Since h is proportional to K times capture efficiency, H equals K only when the
geometric mean capture effect is position-independent. Shared capture effects otherwise remain in H.</p>
<p class="note"><strong>Supported conclusion:</strong> the constrained γ branch improves relative
library-effect reconstruction and count prediction. <strong>Not demonstrated:</strong> superior
recovery of unbiased K over the independently trained shared-only model in these capture experiments.
Switching off output normalization does not solve that identification problem.</p>
<p><strong>Next decisive comparison:</strong> retain these experiments as a realistic negative/stress
control. In a separately prespecified positive control, enforce H=K while making the arithmetic
mean of library expectations visibly different from K, then compare the same learned-γ and γ=1
models on held-out transcripts. That would test whether the method recovers what its reference
actually identifies. It would not justify universal removal of shared technical bias.</p>
<p>For this mean-one capture generator, the normalized observation equation is better matched to
the known data construction. Selecting the mass-free model because it is hoped to improve K is not
supported by these results. Do not retune on these test-set results and then call them a fresh test.</p>

<h2>5. Numerical control, validation and limitations</h2>
<p>With γ=1, the mass toggle is algebraically redundant because mean(L)=1.
The largest absolute median paired change in PCC(L,K) is {toggle:.6f}.
The fitted outputs are close but not bitwise identical; floating-point/training/checkpoint trajectory
differences are plausible, but their exact cause was not replayed. Tiny effects cannot be interpreted
as biological evidence merely because a transcript bootstrap excludes zero.</p>
<p>All 92,160 transcript–fit rows were scored; every one of the 13 metrics has 1,920 valid observations
per fit, with <strong>{undefined} undefined entries</strong>. There is one gene per test transcript.
No additional boundary crop or transcript exclusion was introduced. Exact saved IDs, codon IDs,
lengths and masks agree; all positive predictions are finite; γ=1 is exact in the unity arms.
Existing input/output hashes agree with the frozen manifests.</p>
<details><summary>Maximum deviations and explicit tolerances</summary>
{deviations.to_html(index=False, border=0, float_format=lambda x: f"{x:.3e}")}</details>
<p>Previous normalized PCC/RMSE/NLL summaries reproduce to at most
{max(parity['maximum_absolute_differences'].values()):.2e} absolute error (tolerance 1e-10).
The 13 targeted mass-ablation/gamma-diagnostic tests passed. The streaming computation logged a
maximum RSS of {memory:.3f} GiB before scalar bootstrap; this is sampled RSS, not an OS high-water measurement.
No GPU was used for this analysis.</p>
<p>Uncertainty is conditional on these fitted models, the single generator draw and this partition.
Twelve mechanism/depth cells are fixed designed conditions, not twelve independent random experiments.
No confidence interval across mechanisms was constructed. K is simulator truth, not experimental
biological truth. Error in log γ is evaluated against the relative, centered oracle, not against
uncentered raw capture probabilities.</p>
<details><summary>Metric definitions</summary><ul>
<li>PCC and linear-scale RMSE: unchanged modeled positions, one score per transcript.</li>
<li>Library-profile RMSE: square root of mean squared error across four libraries and positions
within a transcript, followed by a median over transcripts.</li>
<li>Raw NB2 NLL: integer saved count replicas, fixed α=0.1, observed replica-mean scale, averaged
across positions, libraries and replicas within a transcript. It is not solely a shape correlation.</li>
<li>Expected excess NLL: analytic NB2 KL at means C h and C s with the same α; this avoids sampled
count fluctuations and is distinct from observed-scale test NLL.</li>
<li>Correction magnitude: RMS(log γ). Oracle error: RMSE(log γ, centered log γ*).</li>
<li>Mass ratio: mean of s over libraries and positions. No normalization is applied before evaluating it.</li>
</ul></details>

<h2>6. Source files and regeneration</h2>
<p><a href="../metrics/summary.csv">All 48-fit summaries</a> ·
<a href="../metrics/paired_contrasts.csv">All paired differences and intervals</a> ·
<a href="../metrics/per_transcript.parquet">Compact scalar results</a> ·
<a href="fit_status.csv">Fit status / checkpoint audit</a> ·
<a href="additional_validation.json">Additional validation</a> ·
<a href="../metrics/analysis_manifest.json">Array/hash provenance</a> ·
<a href="../manifest.json">Bounded execution manifest</a> ·
<a href="depth20_key_results.csv">Depth-20 source table</a> ·
<a href="massfree_gamma_effects.csv">Mass-free learned-γ effects</a> ·
<a href="conclusions.md">Short Markdown conclusion</a></p>
<p><a href="{rel(ROOT / 'analyses/analyze_synthetic_capture_mass_ablation.py')}">Metric script</a> ·
<a href="{rel(Path(__file__))}">Report script</a>. No more training is needed for this comparison.
The command below is the analyzed command; for a repeat, choose a new output directory.</p>
<pre>{html.escape(command)}</pre>
<p>The enclosing bounded runner's exact argv, code/input hashes, runtime and exit status are recorded
in the linked execution manifest. The report itself reads only finalized scalar results and metadata.</p>
</main></body></html>"""
    (output / "analysis_report.html").write_text(body)
    write_json(output / "report_manifest.json", {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv], "script_sha256": sha256(Path(__file__)),
        "analysis_manifest_sha256": sha256(metrics / "analysis_manifest.json"),
        "input_sha256": {str(metrics / n): sha256(metrics / n)
                         for n in ("summary.csv", "paired_contrasts.csv", "per_transcript.parquet")},
        "bounded_execution_status": bounded["run"]["status"],
        "output_sha256": {p.name: sha256(p) for p in output.iterdir()
                          if p.is_file() and p.name != "report_manifest.json"},
    })
    print(summary_text)
    print(f"Report: {output / 'analysis_report.html'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--refresh", action="store_true", help="Replace only this report's generated files.")
    args = parser.parse_args()
    make_report(args.metrics_dir.resolve(), args.output_dir.resolve(), refresh=args.refresh)
