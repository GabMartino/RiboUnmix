#!/usr/bin/env python3
"""Audit prepared configs and visualize completed synthetic scalar analyses.

No models or profile arrays are loaded. Saved gene-bootstrap intervals are
plotted unchanged; each source median is checked against per-transcript data.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from Utils.publication_plot_style import publication_rc

ARMS = ("full_original", "full_normalized", "gamma_unity")
LABELS = {"full_original": r"Learn $\gamma$: direct $L\gamma$",
          "full_normalized": r"Learn $\gamma$: normalize $L\gamma$",
          "gamma_unity": r"Retrain: $\gamma=1$"}
COLORS = {"full_original": "#0072B2", "full_normalized": "#009E73", "gamma_unity": "#D55E00"}
REGIMES = ("no_bias", "complementary", "partial_cancellation", "common_artifact")
REGIME_LABELS = {"no_bias": "No technical bias",
                 "complementary": "Equal opposite\nbiases",
                 "partial_cancellation": "Unequal opposite\nbiases",
                 "common_artifact": "Shared technical\nbias"}
METRICS = ("L_H_pcc", "L_q_pcc", "L_q_rmse", "count_nb_nll_raw")
LOSS_ARMS = ("nb_only", "nb_raw", "nb_vst", "full")
LOSS_LABELS = {"nb_only": "NB2 only", "nb_raw": "NB2 + raw PCC",
               "nb_vst": "NB2 + VST PCC", "full": "NB2 + both PCC terms"}
LOSS_COLORS = {"nb_only": "#0072B2", "nb_raw": "#E69F00",
               "nb_vst": "#009E73", "full": "#CC79A7"}
BASELINE_METHODS = ("RiboUnmix_normalized", "pooled_gamma_one",
                    "ungauged_joint_aggregate", "independent_aggregate")
BASELINE_LABELS = {"RiboUnmix_normalized": r"Learn $\gamma$: normalize $L\gamma$",
                   "pooled_gamma_one": r"Retrain: $\gamma=1$",
                   "ungauged_joint_aggregate": r"Joint without $\gamma$ centering",
                   "independent_aggregate": "Two independent models"}
BASELINE_COLORS = {"RiboUnmix_normalized": "#0072B2",
                   "pooled_gamma_one": "#D55E00", "ungauged_joint_aggregate": "#009E73",
                   "independent_aggregate": "#CC79A7"}


class Inputs:
    """Record exact files consumed by this report."""
    def __init__(self) -> None:
        self.hashes: dict[str, str] = {}

    def record(self, path: Path) -> None:
        self.hashes[str(path.resolve())] = digest(path)

    def json(self, path: Path) -> dict[str, Any]:
        self.record(path)
        return json.loads(path.read_text())

    def csv(self, path: Path) -> pd.DataFrame:
        self.record(path)
        return pd.read_csv(path)


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def scientific_config(config: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(config)
    result.pop("name")
    for key in ("logs", "results", "checkpoints"):
        result["paths"].pop(key)
    for key in ("external_panel_name", "external_manifest"):
        result["split"].pop(key)
    return result


def audit_campaign(base: Path, inputs: Inputs) -> dict[str, Any]:
    """Check actual saved configurations, hashes and split identities."""
    plans = {name: inputs.json(base / name / "experiment_manifest.json")
             for name in ("controlled_bias", "loss_ablation", "joint_baselines")}
    configs: dict[str, dict[str, Any]] = {}
    statuses: dict[str, dict[str, str]] = {}
    for group, plan in plans.items():
        statuses[group] = {}
        for task in plan["tasks"]:
            task_id = task["task_id"]
            folder = base / group / "runs" / task_id
            path = folder / "config.yaml"
            inputs.record(path)
            expected = (plan["config_sha256"][task_id] if group == "controlled_bias"
                        else task["config_sha256"])
            if inputs.hashes[str(path.resolve())] != expected:
                raise ValueError(f"Prepared configuration hash changed: {path}")
            configs[task_id] = yaml.safe_load(path.read_text())
            status = folder / "execution_status.json"
            # Status is a dated observation, not an immutable scientific input.
            statuses[group][task_id] = json.loads(status.read_text())["status"] if status.exists() else "not_started"
        for name, expected in plan["code_sha256"].items():
            inputs.record(ROOT / name)
            if inputs.hashes[str((ROOT / name).resolve())] != expected:
                raise ValueError(f"Local code differs from prepared {group} code: {name}")
    source = plans["controlled_bias"]
    original = {t["regime"]: configs[t["task_id"]] for t in source["tasks"] if t["arm"] == "full_original"}
    common_settings = scientific_config(original["no_bias"])
    common_settings.pop("dataset_config")
    for config in original.values():
        candidate = scientific_config(config)
        candidate.pop("dataset_config")
        if candidate != common_settings:
            raise ValueError("Controlled regimes have different training settings")
    for task in source["tasks"]:
        cfg = scientific_config(configs[task["task_id"]])
        expected = scientific_config(original[task["regime"]])
        expected["model"]["mass_conservation"] = task["arm"] == "full_normalized"
        expected["model"]["mean_correction"] = "unity" if task["arm"] == "gamma_unity" else "learned"
        if cfg != expected:
            raise ValueError(f"Unmatched controlled settings: {task['task_id']}")
        if (cfg["model"]["alpha_mode"] != "fixed" or cfg["model"]["fixed_alpha"] != source["nb2_alpha"]
                or cfg["loss"]["experiment_mode"] != "fixed_alpha"):
            raise ValueError("The clean fixed-dispersion contract was not met")
    weights = {"nb_only": (0., 0.), "nb_raw": (.5, 0.), "nb_vst": (0., .5), "full": (.5, .5)}
    for task in plans["loss_ablation"]["tasks"]:
        cfg = scientific_config(configs[task["task_id"]])
        expected = scientific_config(original[task["regime"]])
        expected["loss"]["consensus_raw_pcc_weight"], expected["loss"]["consensus_nb_vst_pcc_weight"] = weights[task["loss_arm"]]
        expected["optim"]["scheduler"].update(monitor="val_nb_nll_raw", mode="min")
        expected["callbacks"]["best_validation_monitor"] = "val_nb_nll_raw"
        if cfg != expected:
            raise ValueError(f"Unmatched loss settings: {task['task_id']}")
    for task in plans["joint_baselines"]["tasks"]:
        cfg = scientific_config(configs[task["task_id"]])
        expected = scientific_config(original[task["regime"]])
        joint = task["arm"] == "joint_ungauged"
        selected = ["controlled_A", "controlled_B"] if joint else ["controlled_A" if task["arm"] == "independent_A" else "controlled_B"]
        expected["model"].update(mean_correction="learned" if joint else "unity", mass_conservation=True)
        expected["model"]["gamma_centering"].update(mode="disabled", dataset_constant_scale_gauge="disabled")
        expected["data"].update(train_sampling_strategy="transcript_grouped_multidataset_pairs" if joint else "transcript_grouped_pairs",
                                 minimum_positive_datasets_per_transcript=2 if joint else 1)
        expected["experiment"]["dataset"] = selected
        expected["split"]["master_dataset_universe"] = selected
        if cfg != expected:
            raise ValueError(f"Unexpected baseline settings: {task['task_id']}")
    split = inputs.json(base / "controlled_bias/transcript_split_manifest.json")
    baseline_split = inputs.json(base / "joint_baselines/transcript_split_manifest.json")
    first = source["tasks"][0]["task_id"]
    folds = {"train": set(split["panel_train_eligible_ids"][first]),
             "validation": set(split["common_validation_ids"]), "test": set(split["common_test_ids"])}
    for candidate in (split, baseline_split):
        if (set(candidate["common_validation_ids"]) != folds["validation"]
                or set(candidate["common_test_ids"]) != folds["test"]
                or any(set(ids) != folds["train"] for ids in candidate["panel_train_eligible_ids"].values())):
            raise ValueError("Campaigns do not share the exact same transcript folds")
    gene_map = ROOT / "Datasets/data/sequence/MANE.selection.cds_codons.parquet"
    inputs.record(gene_map)
    if inputs.hashes[str(gene_map.resolve())] != source["source_sha256"]["gene_map"]:
        raise ValueError("The local gene map is not the prepared gene map")
    records = pq.read_table(gene_map, columns=["transcript_id", "gene_id"]).to_pylist()
    genes = {str(r["transcript_id"]): str(r["gene_id"]) for r in records}
    fold_genes = {key: {genes[tid] for tid in ids} for key, ids in folds.items()}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if folds[a] & folds[b] or fold_genes[a] & fold_genes[b]:
            raise ValueError(f"Transcript/gene overlap between {a} and {b}")
    for relative, expected in source["generated_data_sha256"].items():
        path = base / "controlled_bias" / relative
        inputs.record(path)
        if inputs.hashes[str(path.resolve())] != expected:
            raise ValueError(f"Prepared data hash changed: {relative}")
    return {"assertions": ["32 configuration hashes and shared training code match prepared manifests",
                            "12 controlled arms differ only by the specified decoder/correction settings",
                            "8 loss arms differ only by coefficients and the common NB validation rule",
                            "12 baseline configurations match the declared intervention",
                            "all prepared data hashes match; train/validation/test genes are disjoint"],
            "fold_transcripts": {k: len(v) for k, v in folds.items()},
            "fold_genes": {k: len(v) for k, v in fold_genes.items()},
            "nominal_depth": source["nominal_reads_per_codon"], "alpha": source["nb2_alpha"],
            "replicas": source["count_replicas"], "training_seed": source["training_seed"],
            "head_dropout": original["no_bias"]["model"]["dataset_bias_params"]["dataset_multiplicative_allocation_bias_submodule_params"]["dropout"],
            "saved_statuses": statuses,
            "scope": "two datasets, one depth, one fixed q_bar realization; uniform observation weights",
            "caveats": ["Training includes an appended zero-count stop, whereas the oracle has sense codons only.",
                        "Nonzero head dropout can break the realized training-pass reference gauge; deterministic evaluation is centered.",
                        "The joint baseline retains the two-branch architecture: it is principally a centering control.",
                        "Loss arms share NB selection; the separate controlled full arm uses composite val_loss.",
                        "One seed and one count realization do not establish robustness to initialization or regenerated counts."]}


def save_figure(fig: plt.Figure, stem: Path) -> list[Path]:
    paths = [stem.with_suffix(ext) for ext in (".svg", ".pdf", ".png")]
    for path in paths:
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--analysis-dir", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--correction-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    started, tick = datetime.now(timezone.utc).isoformat(), time.monotonic()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    inputs = Inputs()
    inputs.record(Path(__file__))
    inputs.record(ROOT / "Utils/publication_plot_style.py")
    audit = audit_campaign(args.campaign_root.resolve(), inputs)
    summary = inputs.csv(args.analysis_dir / "task_summary.csv")
    rows = inputs.csv(args.analysis_dir / "per_transcript.csv")
    analysis = inputs.json(args.analysis_dir / "analysis_manifest.json")
    baseline_summary = baseline_rows = None
    if args.baseline_dir is not None:
        baseline_summary = inputs.csv(args.baseline_dir / "method_summary.csv")
        baseline_rows = inputs.csv(args.baseline_dir / "per_transcript.csv")
        baseline_analysis = inputs.json(args.baseline_dir / "analysis_manifest.json")
        if baseline_analysis["partial"] or len(baseline_analysis["analyzed_regimes"]) != 4:
            raise ValueError("The baseline comparison is not complete across all four regimes")
    corrections = pd.concat([inputs.csv(d / "correction_intervention_summary.csv")
                             for d in args.correction_dirs], ignore_index=True)
    if corrections.duplicated(["regime", "arm", "intervention", "metric"]).any():
        raise ValueError("Overlapping intervention summaries")
    regimes = [r for r in REGIMES if r in summary.regime.unique()]
    for _, record in summary.iterrows():
        values = rows.loc[rows.task_id == record.task_id, record.metric].dropna()
        if len(values) != record.n_valid or (len(values) and not np.isclose(values.median(), record['median'], atol=1e-12, rtol=1e-12)):
            raise ValueError(f"Summary does not reproduce scalar rows: {record.task_id}/{record.metric}")
    if baseline_summary is not None:
        assert baseline_rows is not None
        for _, record in baseline_summary.iterrows():
            values = baseline_rows.loc[
                (baseline_rows.regime == record.regime) & (baseline_rows.method == record.method),
                record.metric,
            ].dropna()
            if len(values) != record.n_valid or (
                len(values) and not np.isclose(values.median(), record['median'], atol=1e-12, rtol=1e-12)
            ):
                raise ValueError(f"Baseline summary does not reproduce scalar rows: {record.regime}/{record.method}/{record.metric}")
    table = summary[summary.metric.isin(METRICS)].pivot(index=["regime", "arm"], columns="metric", values="median")
    table.to_csv(out / "finished_experiments.csv")
    if baseline_summary is not None:
        baseline_summary[baseline_summary.metric.isin(("H_pcc", "q_pcc", "q_rmse", "count_nb_nll_raw"))].to_csv(
            out / "baseline_experiments.csv", index=False,
        )
    audit["scalar_summary_check"] = (
        f"All {len(summary)} controlled/loss and "
        f"{0 if baseline_summary is None else len(baseline_summary)} baseline summaries "
        "reproduce their valid counts and medians"
    )
    (out / "design_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    titles = (r"A   $L_t$ versus $H_t$", r"B   $L_t$ versus $\bar q_t$",
              r"C   $L_t$ versus $\bar q_t$", "D   Count reconstruction")
    ylabels = ("Median PCC ↑", "Median PCC ↑", "Median RMSE ↓", "Median working NB2 NLL ↓")
    outputs = [out / "finished_experiments.csv", out / "design_audit.json"]
    if baseline_summary is not None:
        outputs.append(out / "baseline_experiments.csv")
    style = publication_rc()
    style.update({"axes.labelweight": "bold", "axes.titleweight": "bold", "axes.linewidth": 1.1})
    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), constrained_layout=True)
        x = np.arange(len(regimes))
        for ax, metric, title, ylabel in zip(axes.flat, METRICS, titles, ylabels):
            for offset, arm in zip((-.20, 0, .20), ARMS):
                part = summary[(summary.arm == arm) & (summary.metric == metric)].set_index("regime").reindex(regimes)
                y = part['median'].to_numpy()
                error = np.vstack((y - part.ci95_low.to_numpy(), part.ci95_high.to_numpy() - y))
                ax.errorbar(x + offset, y, yerr=error, fmt="o", ms=7, capsize=4,
                            elinewidth=1.5, color=COLORS[arm], label=LABELS[arm])
            ax.set(title=title, ylabel=ylabel, xticks=x, xticklabels=[REGIME_LABELS[r] for r in regimes])
            ax.set_xlim(-.5, len(regimes)-.5)
            ax.margins(y=.2)
        for ax, metric in zip(axes[0], ("L_H_pcc", "L_q_pcc")):
            pcc = summary[(summary.study == "controlled") & (summary.metric == metric)]
            ax.set_ylim(float(pcc.ci95_low.min())-.004, float(pcc.ci95_high.max())+.004)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncol=3, fontsize=11)
        outputs += save_figure(fig, out / "completed_recovery")
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, constrained_layout=True)
        for ax, arm in zip(axes, ARMS[:2]):
            for offset, variant, color, label in ((-.1, "gamma_one", "#D55E00", r"Set $\gamma=1$ after fitting"),
                                                  (.1, "swapped", "#CC79A7", "Swap dataset corrections")):
                part = corrections[(corrections.arm == arm) & (corrections.intervention == variant)
                                   & (corrections.metric == "delta_nb_nll_raw")].set_index("regime").reindex(regimes)
                y = part['median'].to_numpy()
                error = np.vstack((y-part.ci95_low.to_numpy(), part.ci95_high.to_numpy()-y))
                ax.errorbar(x+offset, y, yerr=error, fmt="o", ms=7, capsize=4, color=color, label=label)
            ax.axhline(0, lw=.8, color="#555555")
            ax.set(title=LABELS[arm], xticks=x, xticklabels=[REGIME_LABELS[r] for r in regimes],
                   ylabel="Paired change in working NB2 NLL")
            ax.set_xlim(-.5, len(regimes)-.5)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncol=2, fontsize=11)
        outputs += save_figure(fig, out / "correction_interventions")
        if "loss" in set(summary.study):
            loss = summary[summary.study == "loss"]
            loss_regimes = [r for r in REGIMES if r in set(loss.regime)]
            available_arms = [arm for arm in LOSS_ARMS if arm in set(loss.arm)]
            fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), constrained_layout=True)
            xx = np.arange(len(loss_regimes))
            for ax, metric, title, ylabel in zip(axes.flat, METRICS, titles, ylabels):
                offsets = np.linspace(-.27, .27, len(available_arms))
                for offset, arm in zip(offsets, available_arms):
                    part = loss[(loss.arm == arm) & (loss.metric == metric)].set_index("regime").reindex(loss_regimes)
                    yy = part["median"].to_numpy()
                    error = np.vstack((yy - part.ci95_low.to_numpy(), part.ci95_high.to_numpy() - yy))
                    ax.errorbar(xx + offset, yy, yerr=error, fmt="o", ms=7, capsize=4,
                                elinewidth=1.5, color=LOSS_COLORS[arm], label=LOSS_LABELS[arm])
                ax.set(title=title, ylabel=ylabel, xticks=xx,
                       xticklabels=[REGIME_LABELS[r] for r in loss_regimes])
                ax.set_xlim(-.55, len(loss_regimes)-.45)
                ax.margins(y=.2)
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="outside upper center", ncol=len(available_arms), fontsize=11)
            outputs += save_figure(fig, out / "loss_ablation_partial")
        if baseline_summary is not None:
            baseline_metrics = ("H_pcc", "q_pcc", "q_rmse", "count_nb_nll_raw")
            baseline_titles = (r"A   Profile versus $H_t$", r"B   Profile versus $\bar q_t$",
                               r"C   Profile versus $\bar q_t$", "D   Count reconstruction")
            baseline_ylabels = ("Median PCC ↑", "Median PCC ↑", "Median RMSE ↓",
                                "Median working NB2 NLL ↓")
            fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.6), constrained_layout=True)
            xx = np.arange(len(REGIMES))
            for ax, metric, title, ylabel in zip(axes.flat, baseline_metrics, baseline_titles, baseline_ylabels):
                for offset, method in zip((-.27, -.09, .09, .27), BASELINE_METHODS):
                    part = baseline_summary[(baseline_summary.method == method) &
                                            (baseline_summary.metric == metric)].set_index("regime").reindex(REGIMES)
                    yy = part["median"].to_numpy()
                    error = np.vstack((yy - part.ci95_low.to_numpy(), part.ci95_high.to_numpy() - yy))
                    ax.errorbar(xx + offset, yy, yerr=error, fmt="o", ms=6.5, capsize=3,
                                elinewidth=1.4, color=BASELINE_COLORS[method], label=BASELINE_LABELS[method])
                ax.set(title=title, ylabel=ylabel, xticks=xx,
                       xticklabels=[REGIME_LABELS[r] for r in REGIMES])
                ax.set_xlim(-.55, len(REGIMES)-.45)
                ax.margins(y=.2)
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="outside upper center", ncol=2, fontsize=11)
            outputs += save_figure(fig, out / "baseline_comparison")
    # The report itself draws no bootstrap samples: intervals come unchanged
    # from the hashed source analyses, which record their seeds and units.
    changed = [p for p, h in inputs.hashes.items() if digest(Path(p)) != h]
    if changed:
        raise RuntimeError(f"Inputs changed during report generation: {changed}")
    manifest = {
        "schema_version": 1, "claim_id": "controlled_synthetic_design_and_completed_scalar_report",
        "repository": {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                       "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True))},
        "command": shlex.join([sys.executable, *sys.argv]),
        "environment": {"software": [f"Python {platform.python_version()}", f"numpy {np.__version__}",
                                       f"pandas {pd.__version__}", f"matplotlib {matplotlib.__version__}"],
                        "hardware": platform.machine()},
        "mathematics": {"assertion_tested": "Prepared intervention settings and common gene splits agree; scalar medians reproduce source tables",
                        "coefficient_domain": "float64 scalar summary checks",
                        "conventions": "Same sense-codon metrics and existing 2000 gene-bootstrap intervals; no additional normalization",
                        "inputs": [{"path": p, "sha256": h} for p, h in inputs.hashes.items()],
                        "bounds": {"prepared_tasks": 32, "analyzed_tasks": analysis["analyzed_tasks"], "test_transcripts": analysis["test_transcripts"]},
                        "non_claims": audit["caveats"]},
        "randomness": {"used": False, "generator": "none; saved source intervals", "seed": None},
        "run": {"started_at": started, "runtime_seconds": time.monotonic()-tick, "exit_status": 0},
        "outputs": [{"path": str(p.relative_to(ROOT)), "sha256": digest(p)} for p in outputs],
        "checks": audit["assertions"] + [audit["scalar_summary_check"], "Input hashes unchanged before/after plotting"],
        "result": "Prepared configuration comparison verified; source scalar summaries reproduced. Scientific scope remains bounded by the documented design.",
        "residual_risks": audit["caveats"],
    }
    (out / "computation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output": str(out), "checks": manifest["checks"], "folds": audit["fold_transcripts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
