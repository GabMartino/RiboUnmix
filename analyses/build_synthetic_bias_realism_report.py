#!/usr/bin/env python3
"""Render the frozen realism diagnostics and an explicitly unrun study proposal."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import re

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ribounmix_bias_realism_matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "analyses/artifacts/synthetic/bias_realism_20260930"
R = ROOT / "analyses/artifacts/synthetic/rank_metric_audit_20260930"
P = ROOT / "analyses/artifacts/synthetic/pooling_diagnostic_20260930_cohort"
OUT = ROOT / "analyses/artifacts/synthetic/bias_realism_report_20260930"
REPORT = ROOT / "Docs/TODO/RiboUnmix_synthetic_bias_realism_analysis_20260930.html"
TEMPLATE = ROOT / "analyses/templates/synthetic_bias_realism_20260930.html"
SOURCES = ROOT / "analyses/configs/synthetic_bias_realism_sources_20260930.json"


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def median(data, metric, **match):
    found = [r for r in data if r["metric"] == metric and all(r[k] == v for k, v in match.items())]
    if len(found) != 1 or int(found[0].get("n_valid", 1920)) != 1920:
        raise ValueError((metric, match, len(found)))
    return float(found[0]["median"])


def table(headers, body):
    return '<div class="scroll"><table><thead><tr>' + ''.join(f'<th>{html.escape(x)}</th>' for x in headers) + \
        '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{x}</td>' for x in row) + '</tr>' for row in body) + \
        '</tbody></table></div>'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replace-report", action="store_true", help="Re-render this task's generated report after a reviewed edit")
    args = parser.parse_args()
    inputs = [Path(__file__), TEMPLATE, SOURCES, A / "manifest.json", A / "checks.json", A / "kinetic_oracle_summary.csv",
              A / "fitted_kinetic_alignment_summary.csv", A / "original_bias_summary.csv", R / "task_summary.csv",
              P / "summary.csv", ROOT / "Docs/TODO/RiboUnmix_experiment_roadmap.html",
              ROOT / "Docs/TODO/RiboUnmix_detailed_experimental_protocols.md",
              ROOT / "ICLR_draft/sections/appendix/3_synthetic_creation.tex",
              ROOT / "ICLR_draft/tables/synthetic_biases.tex", ROOT / "Models/RiboUnmixModel/RiboUnmixModel.py"]
    input_hashes = [{"path": str(p.relative_to(ROOT)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in inputs]
    for d in [A, R, P]:
        m = json.loads((d / "manifest.json").read_text())
        if m["run"]["status"] != "completed" or m["run"]["exit_status"] != 0:
            raise ValueError(f"Incomplete evidence: {d}")
    kin, fitted, old, rank, pool = [rows(p) for p in [A / "kinetic_oracle_summary.csv", A / "fitted_kinetic_alignment_summary.csv",
                                                   A / "original_bias_summary.csv", R / "task_summary.csv", P / "summary.csv"]]
    sources = json.loads(SOURCES.read_text())
    by_id = {s["id"]: s for s in sources["records"]}
    def cite(id, label):
        return f'<a href="{html.escape(by_id[id]["url"], quote=True)}">{html.escape(label)}</a>'
    def local(path, label):
        return f'<a href="../../{html.escape(str(path), quote=True)}">{html.escape(label)}</a>'
    def f(value):
        return f"{value:.3f}"
    arm_labels = {
        "full_original": "Original full model",
        "full_normalized": "Full model with normalized count means",
        "gamma_unity": r"Retrained model with \(\gamma=1\)",
    }
    regime_labels = {
        "no_bias": "No injected bias",
        "complementary": "Equal-strength opposite effects",
        "partial_cancellation": "Half-strength opposing effect",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.replace_report and (REPORT.exists() or (OUT / "report_build_manifest.json").exists()):
        raise FileExistsError("Report already exists: use a new version rather than silently overwriting")
    labels = ["Programmed K versus occupancy q", "No bias: full model versus q", "Opposite effects: full model versus q", "No bias: full model versus K"]
    rmse = [median(kin, "rmse", comparison="K_q"),
            median(fitted, "L_q_rmse", regime="no_bias", arm="full_original"),
            median(fitted, "L_q_rmse", regime="complementary", arm="full_original"),
            median(fitted, "L_K_rmse", regime="no_bias", arm="full_original")]
    fig, axs = plt.subplots(1, 2, figsize=(12.4, 4.4), layout="constrained")
    plt.rcParams["svg.fonttype"] = "none"
    axs[0].barh(range(4), rmse, color=["#a8adb7", "#206b76", "#206b76", "#b26836"])
    axs[0].set_yticks(range(4), labels=labels)
    axs[0].invert_yaxis()
    axs[0].set_xlim(0, .19)
    axs[0].set_xlabel("Median mean-one profile RMSE (lower is better)")
    axs[0].set_title("Most remaining q error is also present in K")
    for i, x in enumerate(rmse):
        axs[0].text(x + .003, i, f(x), va="center", fontsize=10)
    panels = ["One codon-ending rule", "Original ten bias rules"]
    pcc_pool = [median(pool, "expected_pool_q_pcc", regime="complementary"), median(old, "pcc", panel="all_ten_equal_budget_pool")]
    pcc_H = [median(pool, "H_q_pcc", regime="complementary"), median(old, "pcc", panel="all_ten_geometric_reference")]
    for i in range(2):
        axs[1].plot([pcc_pool[i], pcc_H[i]], [i, i], color="#a8adb7", linewidth=4, zorder=1)
    axs[1].scatter(pcc_pool, range(2), marker="o", s=65, color="#b26836", label="Average expected library shapes", zorder=2)
    axs[1].scatter(pcc_H, range(2), marker="D", s=55, color="#206b76", label="Geometric reference H", zorder=2)
    axs[1].set_yticks(range(2), labels=panels)
    axs[1].invert_yaxis()
    axs[1].set_xlim(.87, 1.01)
    axs[1].set_ylim(1.65, -.45)
    axs[1].set_xlabel("Median Pearson with occupancy q (higher is better)")
    axs[1].set_title("Error left after averaging depends on the bias rules")
    axs[1].legend(loc="lower left", frameon=False, fontsize=9)
    for i in range(2):
        axs[1].annotate(f(pcc_pool[i]), (pcc_pool[i], i), xytext=(0, -20), textcoords="offset points", ha="center", fontsize=10)
        axs[1].annotate(f(pcc_H[i]), (pcc_H[i], i), xytext=(0, 12), textcoords="offset points", ha="center", fontsize=10)
    for ax in axs:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=.15)
        ax.set_axisbelow(True)
    plot = OUT / "overview.svg"
    fig.savefig(plot, metadata={"Date": "2026-09-30", "Description": "Descriptive diagnostics; no trained-model result for the original ten-field panel."})
    plt.close(fig)
    svg = plot.read_text()
    svg = svg[svg.index("<svg"):]
    kinetic_table = table(["Comparison", "Pearson", "Spearman", "RMSE", "Centered-log RMSE"], [
        [r"Programmed \(K\) versus simulated occupancy \(q\)", *[f(median(kin, key, comparison="K_q")) for key in ["pcc", "spearman", "rmse", "clr_rmse"]]],
        *[[f"No bias: {arm_labels[arm]} versus occupancy", *[f(median(fitted, "L_q_" + key, regime="no_bias", arm=arm)) for key in ["pcc", "spearman", "rmse", "clr_rmse"]]]
          for arm in ["full_original", "gamma_unity"]],
        [r"No bias: original full model versus programmed \(K\)", *[f(median(fitted, "L_K_" + key, regime="no_bias", arm="full_original")) for key in ["pcc", "spearman", "rmse", "clr_rmse"]]]])
    fitted_table = table(["Injected bias", "Trained model", "Occupancy Pearson", "Occupancy Spearman", "Occupancy RMSE", "Programmed-signal RMSE"], [
        [regime_labels[reg], arm_labels[arm],
         f(median(fitted, "L_q_pcc", regime=reg, arm=arm)), f(median(fitted, "L_q_spearman", regime=reg, arm=arm)),
         f(median(fitted, "L_q_rmse", regime=reg, arm=arm)), f(median(fitted, "L_K_rmse", regime=reg, arm=arm))]
        for reg in ["no_bias", "complementary", "partial_cancellation"] for arm in ["full_original", "full_normalized", "gamma_unity"]])
    bias_panels = ["3prime_aa", "3prime_cc", "5prime_uu", "au_fraction_gt_0p7", "gc_fraction_gt_0p7",
                   "all_ten_equal_budget_pool", "all_ten_original_mass_pool", "all_ten_geometric_reference"]
    bias_labels = {
        "3prime_aa": "Favor AA at the 3′ end",
        "3prime_cc": "Favor CC at the 3′ end",
        "5prime_uu": "Favor UU at the 5′ end",
        "au_fraction_gt_0p7": "Favor footprints with AU fraction above 0.7",
        "gc_fraction_gt_0p7": "Favor footprints with GC fraction above 0.7",
        "all_ten_equal_budget_pool": "Average all ten with equal read budgets",
        "all_ten_original_mass_pool": "Pool all ten preserving amplification totals",
        "all_ten_geometric_reference": "Geometric reference of all ten, equal log weights",
    }
    bias_table = table(["Bias rule or aggregation", "Pearson with occupancy", "Spearman with occupancy", "Occupancy RMSE"], [
        [bias_labels[p], *[f(median(old, k, panel=p)) for k in ["pcc", "spearman", "rmse"]]] for p in bias_panels])
    mechanisms = table(["Extension", "What it adds beyond the original ten", "Evidence and use"], [
        ["Several end motifs and capture losses", "Several three- or four-nucleotide preferences act at both ends; some fragments are poorly retained.",
         "Fixed-linker experiments show underrepresentation of TGC/GTG and particular four-mers. " + cite("lecanda2016", "Lecanda et al. 2016") + ". Strong first candidate; estimate magnitudes rather than adopt arbitrary multipliers."],
        ["Variable digestion lengths and fragment boundaries", "A site can generate multiple fragment sequences, each with a different end motif. Protocols have different mixtures.",
         "Nuclease experiments support different cleavage preferences and lengths. " + cite("gerashchenko2017", "Gerashchenko & Gladyshev 2017") + ". Use their distributions as protocol templates; preserve the true P-site coordinate."],
        ["Motif effects that depend on fragment length", "The same end sequence can have a different effect at different digestion lengths.",
         cite("choros2023", "choros (2023 preprint)") + " includes these terms. A continuous mixture produces a richer effective bias than one fixed-window indicator."],
        ["Smooth GC-dependent capture", "Replace a yes/no composition threshold with a gradual response, potentially depending on length or end motif.",
         cite("choros2023", "choros") + " uses a GC covariate as a structure proxy. Treat an actual RNA folding term as a hypothesis needing calibration, and distinguish footprint capture from elongation biology."],
        ["Related protocols and batch variation", "Each library combines multiple mechanisms; related protocols share some effects and differ in others.",
         cite("lecanda2016", "Fixed/randomized adapters") + " and " + cite("ferguson2023", "P1/OTTR protocols") + " motivate related protocols. Test shared effects separately, because they can remain in H."],
        ["Low-input duplicates / sequence-dependent amplification", "A random molecular library is amplified, creating correlated counts and replicate-specific hotspots.",
         cite("lecanda2016", "UMI and input-dilution evidence") + ". Separate robustness test: arbitrary spikes do not reproduce a measured amplification process, and random jackpots may be unpredictable from sequence."],
        ["Incorrect offsets and inhibitor-induced redistribution", "Reads or ribosomes move to other coordinates; this can require a mixing kernel or changed kinetics.",
         cite("hussmann2015", "Hussmann et al. 2015") + " supports CHX-dependent changes in yeast. A boundary test of model scope, with an appropriate positional model; not a primary multiplier-recovery demonstration."],
        ["Structure-dependent biological dwell times", "Adds sequence-dependent folding effects to the biological target.",
         cite("seq2ribo2026", "seq2ribo (July 2026)") + " provides a recent example. Useful second-stage biological stress test. A model fitted to observed profiles is not certified unbiased synthetic truth."]])
    tools_table = table(["Method/source", "Useful capability", "Limit for this project"], [
        [cite("simRiboSeq_code", "simRiboSeq"), "The inspected simulate_profiles function accepts per-position pis. digest, ligate, and circularize generate fragments and apply sequence-dependent retention.",
         "Can reuse the current simulated occupancy. Adapt P-site/A-site coordinates, UTR context, read budgets and sampling. The inspected code was not run."],
        [cite("choros2023", "choros"), "Models technical terms with NB regression and offers an external correction baseline.",
         "Needs footprint-level information. Report counts-only comparisons separately from comparisons receiving additional fragment information."],
        [cite("riboba2026_code", "RiboBA (2026 author repository)"), "Its documented learn_bias_parameters function estimates cleavage and ligation parameters from BAM-derived reads.",
         "Potential calibration tool. Author code/docs verified; full preprint inaccessible. No paper-level performance claim or simulator superiority is inferred."],
        [cite("seq2ribo2026", "seq2ribo"), "Recent structure-aware biological simulation and learned profile refinement.",
         "Targets biology/profile prediction, rather than provide an independently calibrated fragment-capture generator. Do not take its polished profiles as unbiased q."]])
    source_list = ''.join(f'<li><a href="{html.escape(s["url"], quote=True)}">{html.escape(s["title"])}</a>. '
                          f'{html.escape(s["version"])}. <small>{html.escape(s["status"])}</small></li>' for s in sources["records"])
    values = {
        "KINETIC_TABLE": kinetic_table, "FITTED_TABLE": fitted_table, "BIAS_TABLE": bias_table,
        "MECHANISM_TABLE": mechanisms, "TOOLS_TABLE": tools_table,
        "OVERVIEW_SVG": svg, "SOURCE_LIST": source_list,
        "POOL_PCC": f(median(pool, "expected_pool_q_pcc", regime="complementary")),
        "POOL_SPEARMAN": f(median(pool, "expected_pool_q_spearman", regime="complementary")),
        "POOL_RMSE": f(median(pool, "expected_pool_q_rmse", regime="complementary")),
        "LK_PCC": f(median(fitted, "L_K_pcc", regime="no_bias", arm="full_original")),
        "RESIDUAL_PCC": f(median(fitted, "error_alignment_pcc", regime="no_bias", arm="full_original")),
        "COMP_FULL_RMSE": f(median(fitted, "L_q_rmse", regime="complementary", arm="full_original")),
        "COMP_UNITY_RMSE": f(median(fitted, "L_q_rmse", regime="complementary", arm="gamma_unity")),
        "COMP_FULL_K_RMSE": f(median(fitted, "L_K_rmse", regime="complementary", arm="full_original")),
        "COMP_UNITY_K_RMSE": f(median(fitted, "L_K_rmse", regime="complementary", arm="gamma_unity")),
        "TEN_POOL_PCC": f(median(old, "pcc", panel="all_ten_equal_budget_pool")),
        "TEN_POOL_RMSE": f(median(old, "rmse", panel="all_ten_equal_budget_pool")),
        "TEN_H_PCC": f(median(old, "pcc", panel="all_ten_geometric_reference")),
        "CC_PCC": f(median(old, "pcc", panel="3prime_cc")),
        "CC_SPEARMAN": f(median(old, "spearman", panel="3prime_cc")),
        "AU_SPEARMAN": f(median(old, "spearman", panel="au_fraction_gt_0p7")),
        "AU_RMSE": f(median(old, "rmse", panel="au_fraction_gt_0p7")),
    }
    links = [
        ("analyses/analyze_synthetic_bias_realism.py", "Numerical diagnostic script"),
        ("analyses/artifacts/synthetic/bias_realism_20260930/manifest.json", "Numerical run and input hashes"),
        ("analyses/artifacts/synthetic/bias_realism_20260930/checks.json", "Checks and limits"),
        ("analyses/artifacts/synthetic/bias_realism_20260930/original_bias_summary.csv", "Ten-rule diagnostic results"),
        ("analyses/artifacts/synthetic/bias_realism_20260930/fitted_kinetic_alignment_summary.csv", "Model, occupancy, and dwell-time comparisons"),
        ("analyses/artifacts/synthetic/rank_metric_audit_20260930/manifest.json", "Rank-metric audit"),
        ("analyses/artifacts/synthetic/pooling_diagnostic_20260930_cohort/manifest.json", "Pooling and count-noise audit"),
        ("analyses/configs/synthetic_bias_realism_sources_20260930.json", "Source records and caveats"),
        ("analyses/build_synthetic_bias_realism_report.py", "Report builder"),
        (str(TEMPLATE.relative_to(ROOT)), "Editable report text"),
        (str((OUT / "report_build_manifest.json").relative_to(ROOT)), "Report build hashes"),
    ]
    values["ARTIFACT_LINKS"] = ' · '.join(local(path, label) for path, label in links) + '.'
    document = TEMPLATE.read_text()
    for key, value in values.items():
        token = '{{' + key + '}}'
        if token not in document:
            raise ValueError(f"Unused report value: {key}")
        document = document.replace(token, value)
    if re.search(r'\{\{[A-Z_]+\}\}', document):
        raise ValueError("Unresolved report token")
    REPORT.write_text(document, encoding="utf-8")
    build = {"kind": "report_render_provenance", "built_at": datetime.now(timezone.utc).isoformat(),
             "source_numerical_manifest": str((A / "manifest.json").relative_to(ROOT)),
             "inputs": input_hashes, "software": {"matplotlib": matplotlib.__version__},
             "outputs": [{"path": str(p.relative_to(ROOT)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                         for p in [REPORT, plot]],
             "limitations": ["Renderer uses frozen summary medians; it performs no model training or empirical calibration.",
                             "Numerical execution provenance and checks are in the separate validated manifests."]}
    (OUT / "report_build_manifest.json").write_text(json.dumps(build, indent=2) + "\n")
    print(REPORT)


if __name__ == "__main__":
    main()
