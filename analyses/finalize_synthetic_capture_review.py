#!/usr/bin/env python3
"""Finalize capture-review figures and test the arithmetic-pooling explanation.

Run after review_synthetic_capture_results.py. Checks the completed numerical
audit before updating its presentation. The added comparison streams the saved
compact L exports against the arithmetic mean of the oracle library shapes.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shlex
import sys

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/ribounmix_capture_review_mpl")

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analyses.review_synthetic_capture_results import LABELS, pcc, read_json, rows, sha256, write_json
from Utils.publication_plot_style import publication_rc


def plot_results(output: Path, summary: pd.DataFrame, contrasts: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter, MaxNLocator

    style = publication_rc()
    style.update({"font.size": 13, "axes.labelweight": "bold", "axes.titleweight": "bold", "axes.linewidth": 1.2,
                  "xtick.major.width": 1.2, "ytick.major.width": 1.2})
    methods = [("full_normalized", r"Learned $\gamma$", "#0072B2", "-"),
               ("gamma_unity", r"Retrained $\gamma=1$", "#D55E00", "--"),
               ("arithmetic_counts", "Arithmetic count pool", "#777777", "-")]
    with plt.rc_context(style):
        for metric, label, filename in (("pearson", "PCC", "profile_correlations"), ("rmse", "RMSE", "profile_errors")):
            fig, axes = plt.subplots(2, 4, figsize=(17, 8), sharex=True, constrained_layout=True)
            for column, panel in enumerate(LABELS):
                for row, target in enumerate(("K", "H")):
                    ax = axes[row, column]
                    for method, name, color, line in methods:
                        selected = summary[(summary.panel == panel) & (summary.target == target) & (summary.method == method)].sort_values("depth")
                        ax.plot(range(3), selected[f"{metric}_median"], marker="o", color=color, linestyle=line, linewidth=2.2, label=name)
                    if target == "K":
                        value = summary[(summary.panel == panel) & (summary.target == "K") & (summary.method == "geometric_expected")].iloc[0][f"{metric}_median"]
                        ax.axhline(value, color="#222222", linestyle=":", linewidth=1.8, label=r"$H_t$ versus $K_t$")
                    ax.set_ylim((.45 if row == 0 else .55, 1.01) if metric == "pearson" else (0, .9 if row == 0 else .8))
                    ax.set_xticks(range(3), ["0.25", "2", "20"])
                    ax.set_title(LABELS[panel].replace(" and ", "\nand "), fontsize=12)
                    if column == 0:
                        ax.set_ylabel(f"Median {label} against ${target}_t$")
                    if row == 1:
                        ax.set_xlabel("Reads/codon per replica")
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="outside upper center", ncol=4, fontsize=13)
            for extension in ("pdf", "png"):
                fig.savefig(output / f"{filename}.{extension}", dpi=300)
            plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(14, 8), sharey=True, constrained_layout=True)
        tick_labels = [f"{LABELS[p]} | C={d:g}" for p in LABELS for d in (.25, 2., 20.)]
        for ax, target in zip(axes, ("K", "H")):
            selected = contrasts[(contrasts.target == target) & (contrasts.comparator == "gamma_unity") & (contrasts.metric == "pearson")]
            for index, (panel, depth) in enumerate((p, d) for p in LABELS for d in (.25, 2., 20.)):
                record = selected[(selected.panel == panel) & (selected.depth == depth)].iloc[0]
                point, low, high = record[["median_paired_difference", "ci95_low", "ci95_high"]]
                ax.errorbar(point, index, xerr=[[point - low], [high - point]], fmt="o", color="#0072B2", capsize=3, linewidth=2)
            ax.axvline(0, color="#555555", linewidth=1)
            ax.set_title(f"PCC against ${target}_t$")
            ax.set_xlabel(r"Paired $\Delta$PCC (learned $\gamma$ minus $\gamma=1$)")
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        axes[0].set_yticks(range(12), tick_labels, fontsize=11)
        axes[0].invert_yaxis()
        for extension in ("pdf", "png"):
            fig.savefig(output / f"paired_correlation_differences.{extension}", dpi=300)
        plt.close(fig)


def arithmetic_reference_diagnostic(root: Path, output: Path, verified: dict[str, str]) -> pd.DataFrame:
    plan = read_json(root / "experiment_manifest.json")
    scalar_rows, batches = [], []
    schema = pa.schema([("panel", pa.string()), ("depth", pa.float64()), ("arm", pa.string()),
                        ("transcript_id", pa.string()), ("pearson", pa.float64()), ("rmse", pa.float64())])
    destination = output / "arithmetic_reference_per_transcript.parquet"
    with pq.ParquetWriter(destination, schema, compression="zstd") as writer:
        for panel in plan["panels"]:
            oracle_path = root / "oracles" / f"{panel}.parquet"
            if sha256(oracle_path) != verified[str(oracle_path.resolve())]:
                raise ValueError("Oracle changed after the numerical audit")
            tasks = [t for t in plan["tasks"] if t["panel"] == panel]
            streams = {}
            for task in tasks:
                path = root / "runs" / task["task_id"] / "common_test_L_profiles.parquet"
                if sha256(path) != verified[str(path.resolve())]:
                    raise ValueError("Compact prediction changed after the numerical audit")
                streams[task["task_id"]] = rows(path, batch_size=8)
            for oracle in rows(oracle_path, batch_size=8):
                expectation = np.asarray(oracle["expected_shapes"], dtype=float).mean(0)
                for task in tasks:
                    row = next(streams[task["task_id"]])
                    if row["transcript_id"] != oracle["transcript_id"] or row["codon_ids"] != oracle["codon_ids"]:
                        raise ValueError("Arithmetic-reference coordinates/order differ")
                    L = np.asarray(row["L_t"], dtype=float)
                    result = {"panel": panel, "depth": task["depth"], "arm": task["arm"],
                              "transcript_id": row["transcript_id"], "pearson": pcc(L, expectation),
                              "rmse": float(np.sqrt(np.mean((L - expectation) ** 2)))}
                    scalar_rows.append(result)
                    batches.append(result)
                    if len(batches) == 1000:
                        writer.write_table(pa.Table.from_pylist(batches, schema=schema))
                        batches.clear()
            if any(next(stream, None) is not None for stream in streams.values()):
                raise ValueError("Extra compact prediction rows")
        if batches:
            writer.write_table(pa.Table.from_pylist(batches, schema=schema))
    frame = pd.DataFrame(scalar_rows)
    summary = frame.groupby(["panel", "depth", "arm"], sort=False).agg(
        n=("transcript_id", "size"), pcc_valid=("pearson", "count"),
        pcc_median=("pearson", "median"), rmse_median=("rmse", "median")).reset_index()
    summary.to_csv(output / "arithmetic_reference_summary.csv", index=False)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-dir", type=Path, required=True)
    parser.add_argument("--metrics-dir", type=Path, required=True)
    args = parser.parse_args()
    output, metrics_dir = args.review_dir.resolve(), args.metrics_dir.resolve()
    manifest_path = output / "computation_manifest.json"
    manifest = read_json(manifest_path)
    for record in manifest["outputs"]:
        if sha256(ROOT / record["path"]) != record["sha256"]:
            raise ValueError(f"Review output changed: {record['path']}")
    if manifest.get("postprocessing"):
        raise ValueError("Review has already been finalized")
    audit = read_json(output / "validation_audit.json")
    if not audit["checks"]["all_checks_passed"]:
        raise ValueError("Numerical audit was not completed")
    root = Path(manifest["mathematics"]["inputs"][0])
    for name in ("summary.csv", "paired_contrasts.csv"):
        path = metrics_dir / name
        if sha256(path) != audit["verified_input_sha256"][str(path.resolve())]:
            raise ValueError("Source scalar results changed")
    summary, contrasts = pd.read_csv(metrics_dir / "summary.csv"), pd.read_csv(metrics_dir / "paired_contrasts.csv")
    arithmetic = arithmetic_reference_diagnostic(root, output, audit["verified_input_sha256"])
    plot_results(output, summary, contrasts)
    display = arithmetic.pivot(index=["panel", "depth"], columns="arm", values=["pcc_median", "rmse_median"])
    display.columns = [f"{metric}: {'learned γ' if arm == 'full_normalized' else 'γ=1'}" for metric, arm in display.columns]
    display = display.reset_index()
    display["panel"] = display.panel.map(LABELS)
    display = display.rename(columns={"panel": "Capture mechanism", "depth": "C"})
    fragment = '<h3>Which pooling target do the trained profiles resemble?</h3><p>This additional diagnostic directly compares L with the arithmetic mean of the four noise-free library expectations, ¼ Σ<sub>d</sub> h<sub>t,d</sub>. It uses the same held-out coordinates and does not rescale L. Together with L–H agreement, it tests whether the two training arms approximate different ways of combining the library expectations. These similarities do not establish that either fitted network is an exact optimizer of the population loss.</p>'
    fragment += '<div class="scroll">' + display.to_html(index=False, border=0, float_format=lambda x: f"{x:.4f}") + '</div>'
    fragment += '<p><a href="arithmetic_reference_summary.csv">Arithmetic-reference summary</a> · <a href="arithmetic_reference_per_transcript.parquet">Per-transcript scalar comparisons</a>. This is an exploratory explanation of the fitted profiles, not an additional independent experiment.</p>'
    report = (output / "analysis_report.html").read_text()
    marker = '<h2 id="correction">'
    if report.count(marker) != 1:
        raise ValueError("Unexpected report section structure")
    report = report.replace(marker, fragment + marker)
    report = report.replace("add a calibrated reference or known capture correction", "anchor the decomposition with a calibrated reference or known capture correction (merely adding one unbiased library to an equal-weight pool is insufficient)")
    report = report.replace('<h2 id="recovery">', '<p class="note"><strong>Scope of the ablation:</strong> this campaign contains no <code>mass_conservation: false</code> arm. It tests learning γ versus fixing γ=1 while normalization is enabled in both cases. It cannot establish the effect of switching normalization on or off.</p><h2 id="recovery">')
    (output / "analysis_report.html").write_text(report)
    command = "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RIBOUNMIX_PLOT_TEX=0 " + shlex.join([sys.executable, *sys.argv])
    with (output / "run_command.txt").open("a") as stream:
        stream.write(command + "\n")
    manifest["postprocessing"] = {"completed_at": datetime.now(timezone.utc).isoformat(), "command": command,
                                  "script": str(Path(__file__).relative_to(ROOT)), "script_sha256": sha256(Path(__file__)),
                                  "operations": ["Improve figure spacing", "Stream L versus the arithmetic oracle expectation", "Add diagnostic table and calibrated-anchor clarification"],
                                  "new_scalar_rows": int(arithmetic.n.sum())}
    manifest["outputs"] = [{"path": str(p.relative_to(ROOT)), "sha256": sha256(p)} for p in sorted(output.iterdir()) if p.is_file() and p != manifest_path]
    write_json(manifest_path, manifest)
    print(arithmetic.to_string(index=False))
    print(f"Finalized {output / 'analysis_report.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
