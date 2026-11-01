#!/usr/bin/env python3
"""Create a standalone HTML design report from audited evidence and oracle pilot."""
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

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ribounmix_bias_proposal_matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "analyses/artifacts/synthetic/bias_realism_20260930"
P = ROOT / "analyses/artifacts/synthetic/pooling_diagnostic_20260930_cohort"
F = ROOT / "analyses/artifacts/synthetic/bias_proposal_preflight_20260930"
OUT = ROOT / "analyses/artifacts/synthetic/bias_proposal_report_20260930"
TEMPLATE = ROOT / "analyses/templates/synthetic_bias_proposals_20260930.html"
REPORT = ROOT / "Docs/TODO/RiboUnmix_new_synthetic_bias_designs_20260930.html"
SOURCES = ROOT / "analyses/configs/synthetic_bias_realism_sources_20260930.json"


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def median(data, metric, **match):
    values = [r for r in data if r["metric"] == metric and all(r[k] == v for k, v in match.items())]
    if len(values) != 1:
        raise ValueError((metric, match))
    return float(values[0]["median"])


def table(headers, rows):
    return '<div class="scroll"><table><thead><tr>' + ''.join(f'<th>{html.escape(h)}</th>' for h in headers) + \
        '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in row) + '</tr>' for row in rows) + \
        '</tbody></table></div>'


def file_link(path, label):
    return f'<a href="../../{html.escape(str(path), quote=True)}">{html.escape(label)}</a>'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replace-report", action="store_true")
    args = parser.parse_args()
    if REPORT.exists() and not args.replace_report:
        raise FileExistsError(REPORT)
    inputs = [Path(__file__), TEMPLATE, SOURCES, A / "manifest.json", A / "kinetic_oracle_summary.csv",
              A / "fitted_kinetic_alignment_summary.csv", A / "original_bias_summary.csv", P / "manifest.json",
              P / "summary.csv", P / "fitted_correction_summary.csv", F / "manifest.json", F / "summary.csv",
              F / "checks.json", F / "pilot_design.json", F / "optimized_pool_weights.json",
              ROOT / "run_synthetic_controlled_bias.py", ROOT / "config/config_ribounmix_synthetic.yaml",
              ROOT / "Docs/TODO/RiboUnmix_detailed_experimental_protocols.md",
              ROOT / "Docs/TODO/RiboUnmix_experiment_roadmap.html"]
    pin = [{"path": str(p.relative_to(ROOT)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in inputs]
    for base in (A, P, F):
        m = json.loads((base / "manifest.json").read_text())
        if m["run"]["status"] != "completed" or m["run"]["exit_status"] != 0:
            raise ValueError(f"Incomplete run: {base}")
    kin, fit, old, pool, gamma, pilot = [read_csv(p) for p in [A / "kinetic_oracle_summary.csv",
        A / "fitted_kinetic_alignment_summary.csv", A / "original_bias_summary.csv", P / "summary.csv",
        P / "fitted_correction_summary.csv", F / "summary.csv"]]
    checks = json.loads((F / "checks.json").read_text())
    sources = json.loads(SOURCES.read_text())
    # Verified against the primary PMC author list in this task. Preserve the
    # earlier source record and retain this correction in the new report record.
    sources["records"][0]["authors"] = sources["records"][0]["authors"].replace("Gaston Benegas", "Gonzalo Benegas")
    sources["report_specific_correction"] = "choros author name rechecked: Gonzalo Benegas"
    sources["report_checked_at"] = "2026-09-30"
    source_order = ["lecanda2016", "choros2023", "simRiboSeq_code", "gerashchenko2017", "ferguson2023", "hussmann2015"]
    by_id = {s["id"]: s for s in sources["records"]}
    sources["report_citations_in_order"] = source_order
    OUT.mkdir(parents=True, exist_ok=True)
    sources_path = OUT / "sources.json"
    sources_path.write_text(json.dumps(sources, indent=2, ensure_ascii=False) + "\n")
    fmt = lambda v: f"{v:.3f}"
    BINARY = "current_binary_complementary"
    mb = lambda metric: median(pilot, metric, family=BINARY, strength="0.5", cohort_part="weight_check")
    mp = lambda family, strength, metric: median(pilot, metric, family=family, strength=str(strength), cohort_part="weight_check")
    values = {
        "BINARY_POOL_PCC": fmt(median(pool, "expected_pool_q_pcc", regime="complementary")),
        "BINARY_POOL_SPEARMAN": fmt(median(pool, "expected_pool_q_spearman", regime="complementary")),
        "BINARY_POOL_RMSE": fmt(median(pool, "expected_pool_q_rmse", regime="complementary")),
        "GAMMA_PCC": f'{median(gamma, "gamma_gstar_pcc", regime="complementary", arm="full_normalized"):.4f}',
        "GAMMA_RMSE": f'{median(gamma, "gamma_gstar_rmse", regime="complementary", arm="full_normalized"):.4f}',
        "LK_PCC": fmt(median(fit, "L_K_pcc", regime="no_bias", arm="full_original")),
        "LQ_PCC": fmt(median(fit, "L_q_pcc", regime="no_bias", arm="full_original")),
        "KQ_PCC": fmt(median(kin, "pcc", comparison="K_q")),
        "RESIDUAL_PCC": fmt(median(fit, "error_alignment_pcc", regime="no_bias", arm="full_original")),
        "TEN_POOL_PCC": fmt(median(old, "pcc", panel="all_ten_equal_budget_pool")),
        "TEN_H_PCC": fmt(median(old, "pcc", panel="all_ten_geometric_reference")),
        "AU_SPEARMAN": fmt(median(old, "spearman", panel="au_fraction_gt_0p7")),
        "AU_RMSE": fmt(median(old, "rmse", panel="au_fraction_gt_0p7")),
        "MAX_H_ERROR": f'{checks["max_H_q_abs_error"]:.2e}',
        "MAX_MASS_ERROR": f'{checks["max_expected_shape_mean_one_error"]:.2e}',
        "MAX_SCORE_ERROR": f'{checks["max_nb2_population_score_at_pool_abs_error"]:.2e}'
    }
    evidence_rows = [
        ["One-rule opposite effects: expected average versus occupancy", values["BINARY_POOL_PCC"], values["BINARY_POOL_RMSE"], "Averaging already removes most bias"],
        ["Original ten rules: equal-budget average versus occupancy", values["TEN_POOL_PCC"], fmt(median(old, "rmse", panel="all_ten_equal_budget_pool")), "Meaningful distortion remains after averaging"],
        ["Original ten rules: geometric reference versus occupancy", values["TEN_H_PCC"], fmt(median(old, "rmse", panel="all_ten_geometric_reference")), "Less distorted than the average, but still biased"],
        ["Programmed dwell times versus simulated occupancy", values["KQ_PCC"], fmt(median(kin, "rmse", comparison="K_q")), "Traffic and finite simulation change the target"],
        ["No bias: original full model versus occupancy", values["LQ_PCC"], fmt(median(fit, "L_q_rmse", regime="no_bias", arm="full_original")), "Error resembles the programmed-profile discrepancy"],
        ["No bias: original full model versus programmed dwell times", values["LK_PCC"], fmt(median(fit, "L_K_rmse", regime="no_bias", arm="full_original")), "The model nearly recovers the programmed sequence signal"]]
    values["CURRENT_EVIDENCE_TABLE"] = table(["Comparison", "Median Pearson", "Median RMSE", "What it tells us"], evidence_rows)
    implementation = [
        ["New design configuration", "Proposed: config/experiment_designs/synthetic_capture_bias.yaml", "Record library count, motif tables, boundary mixtures, coefficient/calibration hashes, strength settings, reference rules, budgets, random seeds, split, and model comparisons."],
        ["Fragment-feature extraction", "Proposed: Utils/synthetic_capture_features.py", "Extract complete fragments at true P-sites; look up end motifs and composition; average retention over boundaries. Use only sequence context supplied to every model."],
        ["Count preparation", "Proposed: run_synthetic_capture_bias.py", "Extend the current two-library format to arbitrary library count. Write count files, dataset encoding, known truth, coordinates, and hashes. Preserve the declared split."],
        ["Saved known synthetic truth", "Proposed: one record per transcript/library", r"Save \(q,h_d,b_d,g_d^*,H\), evaluated positions, depth and mechanisms. These truth fields are for diagnostics; never supply them as training inputs."],
        ["Training configurations and launchers", "Proposed: separate preparation and training entry points", "Resolve reference libraries/weights, valid positions, decoder settings, and equal-input comparisons. Select checkpoints from validation observations, not test truth."],
        ["Expected-profile pilot", "Implemented: analyses/preflight_synthetic_bias_proposals.py", "Constructed four-library effects on training-only sequences; checks ordinary and optimized averaging and the restricted NB2 result. Does not generate production count datasets."],
        ["Checks on the final generator", "Proposed: analyses/preflight_synthetic_capture_panel.py", "Run the checks below on the final mechanisms and coefficients before scheduling model training, including the actual training loss."]]
    values["IMPLEMENTATION_TABLE"] = table(["Component", "Location and status", "Work required"], implementation)
    analyses = [
        ["1. Check truth and reconstruction", r"Calculate \(H\), known multipliers, valid positions, and expected totals. Reconstruct each library's \(h_d\) with the decoder.", r"A balanced design has \(H=q\) to tolerance. The normalized decoder should reproduce each shape; report any original-decoder count-total error separately."],
        ["2. Average the expected shapes", r"Compute \(P=\sum_d w_dh_d\) using the actual read-budget weights. Compare with \(q\), no-bias, and one-rule controls on the same positions.", "Error here survives removal of count noise. Measure paired Pearson, Spearman, value/log error, and false peaks; this is not a trained model result."],
        ["3. Try better fixed library weights", "Fit one nonnegative weight vector summing to one using training truth; assess it on another training group.", "If one clean library or one fixed mixture solves the problem, the proposed challenge is weaker. Truth-assisted weights are an optimistic diagnostic, not a deployable real-data baseline."],
        ["4. Try other simple methods", "Compare medians, robust means, geometric pooling, and a small motif-based correction. Evaluate expected shapes and noisy counts; freeze smoothing and zero handling.", "Balanced noiseless geometric pooling recovers truth exactly. The model must also compete with a competent simple method under realistic noise."],
        [r"5. Check a restricted \(\gamma=1\) objective", "With equal known scales and pure NB2 loss, check that averaging is the best common positional fit. For other weights, optimize the appropriate expected loss.", "This result applies only to the stated objective; do not equate it with the actual neural model."],
        ["6. Check the actual loss cheaply", "On an internal training subset, draw fixed independent count samples and optimize a free positive mean-one profile using the real depth rule, NB2 loss and correlation terms. Use several starts.", "Report convergence and variation across count samples. Correlation of expected shapes is not expected correlation of noisy counts. This numerical probe is not a bound on the neural model."],
        ["7. Check that sequence can predict the bias", "Fit a small sequence-only model or the correction branch to known log effects on one training group, then assess another. Check available context and output bounds.", "Truth supervision checks capacity and visible information; it does not prove the real count-trained model can identify the bias."],
        ["8. Audit counts and budgets", "Compare expected/realized reads, zeros, replicate variation and random streams. Compare diverse libraries with repeated identical mechanisms at equal total budget.", "Separate protocol diversity from extra reads. Random replicate variation alone is not a repeatable sequence bias."],
        ["9. Check local recovery", "Predefine true high-occupancy positions and artifact strata. Measure precision-recall, recall at a fixed number of selections, false peaks, and amplitude error.", "Spearman can overlook wrong peak heights. Report all positions and relevant strata without selecting test examples after seeing results."],
        [r"10. Confirm with matched model training", r"Retrain \(\gamma=1\), the full model, and a pooled or joint sequence predictor on identical counts, inputs and budgets. Use the same validation selection.", r"Only this establishes a trained-model advantage. Compare \(\widehat L\) with both \(q\) and \(H\); also check bias estimates, count fit and totals. One fitted seed does not establish seed robustness."]]
    values["PREFLIGHT_TABLE"] = table(["Check", "How to do it", "What the result means"], analyses)
    families = [("no_bias", "0.0", "No bias"), (BINARY, "0.5", "One codon-ending rule; two libraries")] + [
        (kind, strength, name) for kind, name in [("fixed_boundary_multimotif", "Several end motifs + GC; fixed 30-nt fragments"),
                                                 ("variable_boundary_capture", "Several end motifs + GC; 28–31-nt mixtures")]
        for strength in ("0.5", "1.0", "1.5")]
    values["PILOT_TABLE"] = table(["Constructed library set", "Strength", "Average Pearson", "Average RMSE", "Average log RMSE", "Optimized-weight RMSE", "False peaks"], [
        [name, strength, *[fmt(mp(kind, strength, k)) for k in ["equal_pool_pcc", "equal_pool_rmse", "equal_pool_clr_rmse", "global_pool_rmse"]],
         f'{100*mp(kind, strength, "artifact_top_decile_fdp"):.1f}%'] for kind, strength, name in families])
    plt.rcParams["svg.fonttype"] = "none"
    fig, axs = plt.subplots(1, 2, figsize=(11.8, 4.2), layout="constrained")
    strength_values = [.5, 1., 1.5]
    for family, name, color in [("fixed_boundary_multimotif", "Several motifs + GC; fixed 30-nt fragments", "#206b76"),
                                ("variable_boundary_capture", "Several motifs + GC; 28–31-nt mixtures", "#a65e2e")]:
        y = [mp(family, str(s), "equal_pool_rmse") for s in strength_values]
        y_global = [mp(family, str(s), "global_pool_rmse") for s in strength_values]
        axs[0].plot(strength_values, y, marker="o", color=color, label=name)
        axs[0].plot(strength_values, y_global, linestyle="--", color=color, alpha=.8)
        axs[1].plot(strength_values, [100*mp(family, str(s), "artifact_top_decile_fdp") for s in strength_values], marker="o", color=color)
    axs[0].axhline(mb("equal_pool_rmse"), color="#697681", linestyle=":", label="One codon-ending rule (s=0.5)")
    axs[0].plot([], [], color="#697681", linestyle="--", label="Optimized global weights (dashed)")
    axs[1].axhline(100*mb("artifact_top_decile_fdp"), color="#697681", linestyle=":")
    axs[0].set_ylabel("Median averaging error versus occupancy")
    axs[1].set_ylabel("Median false-peak fraction (%)")
    axs[0].set_title("Fixed library weights remove little remaining error")
    axs[1].set_title("Local artifacts can survive accurate-looking profiles")
    axs[0].legend(frameon=False, fontsize=8)
    for ax in axs:
        ax.set_xlabel("Constructed capture-score strength s")
        ax.set_xticks(strength_values)
        ax.set_ylim(bottom=0)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(alpha=.15)
    svg_path, png_path = OUT / "pilot_pooling.svg", OUT / "pilot_pooling.png"
    fig.savefig(svg_path, metadata={"Date": "2026-09-30", "Description": "Training-only oracle pilot; dashed lines optimized global weights; no model fits."})
    fig.savefig(png_path, dpi=160)
    plt.close(fig)
    svg = svg_path.read_text()
    values["PILOT_SVG"] = svg[svg.index("<svg"):]
    values["PILOT_INTERPRETATION"] = (
        f'<strong>The fixed-fragment candidate leaves a harder averaging problem.</strong> At strength 1.0, several motifs plus GC '
        f'with fixed fragments leave RMSE {fmt(mp("fixed_boundary_multimotif", "1.0", "equal_pool_rmse"))}, '
        f'versus {fmt(mb("equal_pool_rmse"))} for the one-rule control. Even optimized fixed weights leave '
        f'{fmt(mp("fixed_boundary_multimotif", "1.0", "global_pool_rmse"))}. '
        f'<strong>Variable fragments were an informative counterexample:</strong> at the same strength, their RMSE is '
        f'{fmt(mp("variable_boundary_capture", "1.0", "equal_pool_rmse"))}, close to the one-rule control. '
        'Averaging over candidate fragments smooths this constructed bias. This identifies a promising candidate for training; '
        'it does not show that RiboUnmix outperforms a retrained model with '
        r'\(\gamma=1\).')
    reference_notes = {
        "lecanda2016": "Cite for adapter-dependent end-sequence recovery and low-input duplicate effects. Mechanism evidence does not set the new synthetic coefficient magnitudes.",
        "choros2023": "Cite for the observation model's digestion/end/interaction/composition terms. This checked version is a preprint; identify it as such.",
        "simRiboSeq_code": "Cite the repository with commit and access date for executable digestion/retention steps; cite [2] as the associated paper. No package was installed or benchmarked here.",
        "gerashchenko2017": "Cite for nuclease-dependent footprint generation. Its RNase I yeast libraries used a different frozen-cell batch from A/S7/T1; calibration must respect that caveat.",
        "ferguson2023": "Cite for protocol diversity and changed footprint populations; it is not evidence that all captured states share the same latent q.",
        "hussmann2015": "Cite for inhibitor-induced redistribution in yeast; it motivates a separate dynamics/position study, not a universal capture multiplier."
    }
    refs = []
    for index, key in enumerate(source_order, 1):
        s = by_id[key]
        doi = f' DOI: <a href="https://doi.org/{html.escape(s["doi"])}">{html.escape(s["doi"])}</a>.' if "doi" in s else ''
        refs.append(f'<li id="ref-{key}">{html.escape(s["authors"])}. <a href="{html.escape(s["url"], quote=True)}">'
                    f'{html.escape(s["title"])}</a>. {html.escape(s["version"])}.{doi}'
                    f'<span class="cite">{html.escape(reference_notes[key])}</span></li>')
    values["REFERENCES"] = ''.join(refs)
    links = [
        ("Docs/TODO/RiboUnmix_synthetic_bias_realism_analysis_20260930.html", "Companion analysis of the current experiments"),
        ("analyses/preflight_synthetic_bias_proposals.py", "Executed expected-profile pilot script"),
        (str((F / "summary.csv").relative_to(ROOT)), "Pilot summaries"),
        (str((F / "pilot_design.json").relative_to(ROOT)), "Fixed coefficients, boundary mixtures and training IDs"),
        (str((F / "optimized_pool_weights.json").relative_to(ROOT)), "Truth-assisted fixed library weights"),
        (str((F / "checks.json").relative_to(ROOT)), "Pilot checks and limits"),
        (str((F / "manifest.json").relative_to(ROOT)), "Validated numerical run manifest"),
        (str(sources_path.relative_to(ROOT)), "Primary source records and correction"),
        ("analyses/build_synthetic_bias_proposal_report.py", "Report builder"),
        (str((OUT / "report_build_manifest.json").relative_to(ROOT)), "Report build hashes")]
    values["ARTIFACT_LINKS"] = ' · '.join(file_link(path, label) for path, label in links) + '.'
    values["REPRODUCTION"] = (
        'The exact bounded-run argv, versions, seeds, inputs and output hashes are recorded in the numerical manifest. '
        'Use a fresh output directory for a diagnostic rerun. Render the report with '
        '<code>.venv/bin/python analyses/build_synthetic_bias_proposal_report.py</code>; use '
        '<code>--replace-report</code> only for a deliberate regeneration of this report.')
    document = TEMPLATE.read_text()
    for key, value in values.items():
        token = '{{' + key + '}}'
        if token not in document:
            raise ValueError(f"Unused report value: {key}")
        document = document.replace(token, value)
    if re.search(r'\{\{[A-Z_]+\}\}', document):
        raise ValueError("Unresolved report token")
    REPORT.write_text(document, encoding="utf-8")
    outputs = [REPORT, svg_path, png_path, sources_path]
    provenance = {"kind": "report_render_provenance", "built_at": datetime.now(timezone.utc).isoformat(),
                  "inputs": pin, "software": {"matplotlib": matplotlib.__version__},
                  "outputs": [{"path": str(p.relative_to(ROOT)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in outputs],
                  "scientific_evidence": [str((b / "manifest.json").relative_to(ROOT)) for b in (A, P, F)],
                  "limitations": ["Proposal production components are not implemented.",
                                  "Pilot results measure constructed expected profiles, not trained-model performance.",
                                  "Rendering reuses frozen summary medians; no new model or empirical calibration fitted."]}
    (OUT / "report_build_manifest.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(REPORT)


if __name__ == "__main__":
    main()
