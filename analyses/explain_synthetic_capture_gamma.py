#!/usr/bin/env python3
"""Diagnose gamma's contribution from saved exports, and extend the capture report.

No fitted model is loaded. Compact shared profiles are streamed in their verified
oracle order; a temporary disk-backed join handles the full exports' different
ordering. Removing gamma is an inference intervention, distinct from retraining
with gamma=1. All comparisons retain the exact saved modeled support.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
import os
from pathlib import Path
import platform
import shlex
import sqlite3
import subprocess
import sys
import tempfile
import time

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/ribounmix_capture_gamma_mpl")

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analyses.review_synthetic_capture_results import (
    Audit, LABELS, bootstrap, normalize_expected, pcc, read_json,
    reference_profiles, rows, sha256, write_json,
)
from Utils.publication_plot_style import publication_rc

ARMS = ("full_normalized", "gamma_unity")
METHODS = ("learned", "retrained_unity", "removed_after_training")


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("RMSE requires finite aligned arrays")
    return float(np.sqrt(np.mean((a - b) ** 2)))


def expected_nb2_excess_nll(truth: np.ndarray, prediction: np.ndarray, alpha: float) -> float:
    """Exact NB2 KL per position for a common fixed dispersion (nats/codon).

Means, not counts, enter this analytic expectation. This is not the existing
observed-scale test NLL. Both means use the known nominal depth in this diagnostic.
No count sampling or pseudocount is involved.
"""
    if truth.shape != prediction.shape or alpha <= 0 or not np.isfinite(alpha):
        raise ValueError("Expected matching mean profiles and positive dispersion")
    if any(not np.isfinite(a).all() or np.any(a <= 0) for a in (truth, prediction)):
        raise ValueError("NB2 mean profiles must be finite and strictly positive")
    r = 1.0 / alpha
    delta = (prediction - truth) / (r + truth)
    values = (r + truth) * np.log1p(delta) + truth * (np.log(truth) - np.log(prediction))
    if values.min() < -1e-10:
        raise ArithmeticError("Negative KL beyond roundoff")
    return float(values.mean())


class ScalarWriter:
    """Bounded scalar-only writes, including for the library-level diagnostics."""
    def __init__(self, path: Path, fields: list[tuple[str, pa.DataType]]):
        self.schema = pa.schema(fields)
        self.writer = pq.ParquetWriter(path, self.schema, compression="zstd")
        self.buffer: list[dict] = []

    def add(self, record: dict) -> None:
        self.buffer.append(record)
        if len(self.buffer) == 1000:
            self.flush()

    def flush(self) -> None:
        if self.buffer:
            self.writer.write_table(pa.Table.from_pylist(self.buffer, schema=self.schema))
            self.buffer.clear()

    def close(self) -> None:
        self.flush()
        self.writer.close()


def select_example(path: Path, target_length: int = 200) -> tuple[str, int]:
    """Closest length to 200, then lexicographic ID; no performance selection."""
    candidates = [(abs(len(r["codon_ids"]) - target_length), r["transcript_id"], len(r["codon_ids"]))
                  for r in rows(path, ["transcript_id", "codon_ids"])]
    _, tid, n = min(candidates)
    return tid, n


def shared_metrics(L: np.ndarray, unity: np.ndarray, K: np.ndarray, H: np.ndarray,
                   expected: np.ndarray) -> dict:
    arithmetic = expected.mean(axis=0)
    result = {"L_pair_pcc": pcc(L, unity), "L_pair_rmse": rmse(L, unity),
              "H_arithmetic_pcc": pcc(H, arithmetic), "H_arithmetic_rmse": rmse(H, arithmetic)}
    for name, profile in (("learned", L), ("retrained_unity", unity)):
        for target, truth in (("K", K), ("H", H), ("arithmetic", arithmetic)):
            result[f"{name}_{target}_pcc"] = pcc(profile, truth)
            result[f"{name}_{target}_rmse"] = rmse(profile, truth)
    return result


def collect(audit: Audit, example_id: str, pinned: dict[str, str]) -> dict:
    """Scan the 12 learned-gamma exports; fixed-unity L uses compact exports."""
    root, output, plan = audit.root, audit.output, audit.plan
    base_fields = [("panel", pa.string()), ("depth", pa.float64()),
                   ("transcript_id", pa.string()), ("gene_id", pa.string()), ("n", pa.int32())]
    pair_keys = list(shared_metrics(np.array([.5, 1.5]), np.array([.7, 1.3]),
                     np.array([.6, 1.4]), np.array([.6, 1.4]), np.array([[.6, 1.4]])))
    library_keys = [f"{method}_{metric}" for method in METHODS for metric in ("pcc", "rmse", "expected_nll_excess")]
    library_keys += ["gamma_log_rms_from_unity", "gamma_log_rmse_to_oracle", "gamma_p05", "gamma_p95", "gamma_near_unity_fraction"]
    pairs = ScalarWriter(output / "shared_profile_comparisons.parquet", base_fields + [(k, pa.float64()) for k in pair_keys])
    libraries = ScalarWriter(output / "library_shape_interventions.parquet", base_fields + [("library", pa.string())] + [(k, pa.float64()) for k in library_keys])
    examples: dict[tuple[str, float], dict] = {}
    prediction_rows = 0

    def verify(path: Path) -> None:
        audit.verify_hash(path, pinned[str(path.resolve())])

    try:
        for panel in plan["panels"]:
            tasks = [t for t in plan["tasks"] if t["panel"] == panel]
            oracle_path = root / "oracles" / f"{panel}.parquet"
            verify(oracle_path)
            streams = {}
            for task in tasks:
                path = root / "runs" / task["task_id"] / "common_test_L_profiles.parquet"
                verify(path)
                streams[task["task_id"]] = rows(path, batch_size=8)
            task_map = {(t["depth"], t["arm"]): t for t in tasks}
            with tempfile.TemporaryDirectory(prefix=".gamma-join-", dir=output) as tmp:
                with sqlite3.connect(str(Path(tmp) / "join.sqlite")) as db:
                    db.execute("PRAGMA cache_size=-16384")
                    db.execute("CREATE TABLE oracle(tid TEXT PRIMARY KEY,gene TEXT,n INT,c BLOB,K BLOB,H BLOB,E BLOB)")
                    db.execute("CREATE TABLE shared(tid TEXT,depth REAL,L BLOB,U BLOB,PRIMARY KEY(tid,depth))")
                    db.execute("CREATE TABLE gamma(tid TEXT,d INT,g BLOB,PRIMARY KEY(tid,d))")
                    for oracle in rows(oracle_path, batch_size=8):
                        tid, gene = oracle["transcript_id"], oracle["gene_id"]
                        K, H, E = [np.asarray(oracle[k], dtype=np.float64) for k in ("K", "H", "expected_shapes")]
                        c = np.asarray(oracle["codon_ids"], dtype=np.int64)
                        n = len(K)
                        db.execute("INSERT INTO oracle VALUES(?,?,?,?,?,?,?)", (tid, gene, n, c.tobytes(), K.tobytes(), H.tobytes(), E.tobytes()))
                        values = {}
                        for task in tasks:
                            row = next(streams[task["task_id"]])
                            if row["transcript_id"] != tid or row["codon_ids"] != oracle["codon_ids"]:
                                raise ValueError("Compact shared-profile coordinate/order mismatch")
                            values[task["depth"], task["arm"]] = np.asarray(row["L_t"], dtype=np.float64)
                        for depth in plan["design"]["depths"]:
                            L, U = (values[depth, arm] for arm in ARMS)
                            pairs.add({"panel": panel, "depth": depth, "transcript_id": tid, "gene_id": gene, "n": n,
                                       **shared_metrics(L, U, K, H, E)})
                            db.execute("INSERT INTO shared VALUES(?,?,?,?)", (tid, depth, L.tobytes(), U.tobytes()))
                            if tid == example_id:
                                examples[panel, depth] = {"panel": panel, "depth": depth, "transcript_id": tid,
                                    "gene_id": gene, "n": n, "codon_ids": c.tolist(), "K": K.tolist(), "H": H.tolist(),
                                    "arithmetic": E.mean(0).tolist(), "learned_L": L.tolist(), "unity_L": U.tolist(), "libraries": {}}
                    if any(next(stream, None) is not None for stream in streams.values()):
                        raise ValueError("Additional compact profile rows")
                    db.commit()
                    for depth in plan["design"]["depths"]:
                        task = task_map[depth, "full_normalized"]
                        state_path = root / "runs" / task["task_id"] / "execution_status.json"
                        audit.verify_hash(state_path, sha256(state_path))
                        state = read_json(state_path)
                        if state["status"] != "complete":
                            raise ValueError("An audited fit is no longer complete")
                        path = audit.resolve(state["test_count_predictions"])
                        verify(path)
                        db.execute("DELETE FROM gamma")
                        columns = ["transcript_id", "dataset_id", "length", "codon_ids", "mask", "L_bio", "gamma", "log_gamma", "normalized_shape"]
                        seen = set()
                        for row in rows(path, columns, 16):
                            tid, d = row["transcript_id"], int(row["dataset_id"])
                            j = task["dataset_ids"].index(d)
                            gene, n, c_blob, K_blob, H_blob, E_blob = db.execute("SELECT gene,n,c,K,H,E FROM oracle WHERE tid=?", (tid,)).fetchone()
                            E = np.frombuffer(E_blob).reshape(4, n)
                            L_blob, U_blob = db.execute("SELECT L,U FROM shared WHERE tid=? AND depth=?", (tid, depth)).fetchone()
                            L, U = np.frombuffer(L_blob), np.frombuffer(U_blob)
                            if row["length"] != n or row["mask"] != [True] * n or np.asarray(row["codon_ids"], dtype=np.int64).tobytes() != c_blob:
                                raise ValueError("Full export coordinate/mask mismatch")
                            if (tid, d) in seen:
                                raise ValueError("Duplicate transcript/library")
                            seen.add((tid, d))
                            gamma = np.asarray(row["gamma"], dtype=np.float64)
                            shape = np.asarray(row["normalized_shape"], dtype=np.float64)
                            if gamma.shape != (n,) or not np.isfinite(gamma).all() or np.any(gamma <= 0):
                                raise ValueError("Invalid correction")
                            log_gamma = np.log(gamma)
                            audit.close("compact_L_equals_prediction_L", L, row["L_bio"], 1e-6)
                            audit.close("shape_equals_normalized_L_gamma", shape, normalize_expected(L * gamma), 2e-4)
                            audit.close("log_gamma_export", log_gamma, row["log_gamma"], 2e-6)
                            audit.close("gamma_positional_log_mean", log_gamma.mean(), 0., 2e-5)
                            # Only the counterfactual final shape uses the model's mass
                            # normalization. Saved L is never rescaled for L metrics.
                            predictions = {"learned": shape, "retrained_unity": normalize_expected(U),
                                           "removed_after_training": normalize_expected(L)}
                            record = {"panel": panel, "depth": depth, "transcript_id": tid, "gene_id": gene,
                                      "n": n, "library": task["datasets"][j].split("_capture_")[-1]}
                            for method, prediction in predictions.items():
                                record[f"{method}_pcc"] = pcc(prediction, E[j])
                                record[f"{method}_rmse"] = rmse(prediction, E[j])
                                record[f"{method}_expected_nll_excess"] = expected_nb2_excess_nll(depth * E[j], depth * prediction, plan["alpha"])
                            _, log_oracle = reference_profiles(E)
                            record.update(gamma_log_rms_from_unity=float(np.sqrt(np.mean(log_gamma ** 2))),
                                          gamma_log_rmse_to_oracle=rmse(log_gamma, log_oracle[j]),
                                          gamma_p05=float(np.quantile(gamma, .05)), gamma_p95=float(np.quantile(gamma, .95)),
                                          gamma_near_unity_fraction=float(np.mean(np.abs(log_gamma) <= np.log(1.1))))
                            libraries.add(record)
                            db.execute("INSERT INTO gamma VALUES(?,?,?)", (tid, d, log_gamma.tobytes()))
                            if tid == example_id:
                                examples[panel, depth]["libraries"][record["library"]] = {
                                    "gamma": gamma.tolist(), "oracle_gamma": np.exp(log_oracle[j]).tolist(),
                                    "predicted_shape": shape.tolist(), "expected_shape": E[j].tolist()}
                            prediction_rows += 1
                            if len(seen) % 2000 == 0:
                                audit.memory(f"{panel} C={depth:g}: {len(seen)}/7680 library rows")
                        ids = [r[0] for r in db.execute("SELECT tid FROM oracle")]
                        if seen != {(tid, d) for tid in ids for d in task["dataset_ids"]}:
                            raise ValueError("Incomplete prediction panel")
                        for tid in ids:
                            g = np.stack([np.frombuffer(r[0]) for r in db.execute("SELECT g FROM gamma WHERE tid=? ORDER BY d", (tid,))])
                            audit.close("gamma_cross_library_log_mean", g.mean(0), np.zeros(g.shape[1]), 2e-5)
                        db.commit()
                        audit.memory(f"finished {panel} C={depth:g}")
    finally:
        pairs.close()
        libraries.close()
    audit.checks.update(prediction_library_rows=prediction_rows, no_trained_models_loaded=True,
                       alignment="exact saved support; no appended terminal position", reference_constraints_passed=True)
    return examples


def summarize(output: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    shared = pd.read_parquet(output / "shared_profile_comparisons.parquet")
    lib = pd.read_parquet(output / "library_shape_interventions.parquet")
    keys = ["panel", "depth", "transcript_id", "gene_id"]
    if not (lib.groupby(keys).size() == 4).all():
        raise ValueError("Every transcript must have all four libraries")
    # RMSE is over all four equally long libraries, not a mean of their RMSEs.
    errors = [c for c in lib if c.endswith("rmse") or c.startswith("gamma_log_")]
    for key in errors:
        lib[key] **= 2
    measures = [c for c in lib.select_dtypes("number") if c not in ("depth", "n")]
    agg = lib.groupby(keys)[measures].agg(lambda v: float(np.mean(v.to_numpy()))).reset_index()
    for key in errors:
        agg[key] = np.sqrt(agg[key])
    paired = shared.merge(agg, on=keys, validate="one_to_one")
    paired.to_parquet(output / "transcript_level_diagnostics.parquet", index=False)
    summary = []
    for (panel, depth), frame in paired.groupby(["panel", "depth"], sort=False):
        record = {"panel": panel, "mechanism": LABELS[panel], "depth": depth, "n": len(frame)}
        for col in [c for c in frame.select_dtypes("number") if c not in ("depth", "n")]:
            valid = frame[col].dropna()
            record[f"{col}_median"] = float(valid.median())
            record[f"{col}_n_valid"] = len(valid)
        for other in ("retrained_unity", "removed_after_training"):
            delta = frame[f"{other}_rmse"] - frame["learned_rmse"]
            point, low, high, n = bootstrap(delta.to_numpy(), frame.gene_id.to_numpy(), 2000, 42)
            record.update({f"{other}_minus_learned_rmse": point, f"{other}_delta_ci_low": low,
                           f"{other}_delta_ci_high": high, f"{other}_paired_n": n,
                           f"{other}_fraction_worse": float((delta > 0).mean())})
        summary.append(record)
    result = pd.DataFrame(summary)
    result.to_csv(output / "gamma_diagnostics_summary.csv", index=False)
    return paired, result


def plot_examples(examples: dict, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator
    style = publication_rc()
    style.update({"font.size": 14, "axes.labelsize": 14, "axes.titlesize": 15, "legend.fontsize": 13,
                  "axes.labelweight": "bold", "axes.titleweight": "bold", "axes.linewidth": 1.3,
                  "xtick.labelsize": 12, "ytick.labelsize": 12})
    blue, orange, black = "#0072B2", "#D55E00", "#333333"
    with plt.rc_context(style):
        for panel in LABELS:
            record = examples[panel, 20.]
            x = np.arange(record["n"])
            L, U, K, H, arithmetic = [np.asarray(record[k]) for k in ("learned_L", "unity_L", "K", "H", "arithmetic")]
            fig, axes = plt.subplots(4, 1, figsize=(16, 13), sharex=True)
            fig.subplots_adjust(left=.08, right=.79, top=.92, bottom=.06, hspace=.50)
            fig.suptitle(f"{LABELS[panel]}\n{record['transcript_id']} · C=20", fontweight="bold", fontsize=17)
            definitions = [
                ("A  Do the two trained shared profiles look alike?", [(L, blue, "-", r"$L_t$: learned $\gamma$"),
                    (U, orange, "--", r"$L_t$: retrained $\gamma=1$"), (K, black, ":", r"$K_t$")]),
                ("B  Learned correction: reference-defined shared profile", [(L, blue, "-", r"$L_t$: learned $\gamma$"),
                    (H, black, "--", r"$H_t$: geometric reference")]),
                ("C  Fixed correction: a compromise across libraries", [(U, orange, "-", r"$L_t$: retrained $\gamma=1$"),
                    (arithmetic, black, "--", "Arithmetic mean\nof oracle shapes")]),
                ("D  Library A1: does the correction improve its predicted shape?", [
                    (np.asarray(record['libraries']['A1']['predicted_shape']), blue, "-", r"$L_t\gamma_{t,A1}/\langle L_t\gamma_{t,A1}\rangle$"),
                    (U, orange, "--", r"$L_t$: retrained $\gamma=1$"),
                    (np.asarray(record['libraries']['A1']['expected_shape']), black, ":", r"$h_{t,A1}$: oracle expectation")]),
            ]
            top = max(np.max(v) for _, lines in definitions for v, *_ in lines) * 1.08
            for ax, (title, lines) in zip(axes, definitions):
                for values, color, linestyle, label in lines:
                    ax.plot(x, values, color=color, linestyle=linestyle, linewidth=1.7 if color != black else 1.15, label=label)
                ax.set_title(title, loc="left", pad=10)
                ax.set_ylabel("Mean-one profile")
                ax.set_ylim(0, top)
                ax.set_xlim(0, record["n"] - 1)
                ax.legend(loc="center left", bbox_to_anchor=(1.015, .5))
            axes[-1].set_xlabel("Modeled P-site codon (0-based; no appended stop)")
            for ext in ("png", "pdf"):
                fig.savefig(output / f"{panel}_L_example.{ext}", dpi=300)
            plt.close(fig)
            fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True, sharey=True)
            fig.subplots_adjust(left=.08, right=.80, top=.91, bottom=.07, hspace=.42)
            fig.suptitle(f"Library-specific corrections: {LABELS[panel]}\n{record['transcript_id']} · C=20", fontweight="bold", fontsize=17)
            values_all = []
            for ax, lib in zip(axes, ("A1", "A2", "B1", "B2")):
                data = record["libraries"][lib]
                ax.plot(x, data["gamma"], color=blue, linewidth=1.9, label=r"Learned $\gamma_{td}$")
                ax.plot(x, data["oracle_gamma"], color=black, linestyle="--", linewidth=1.2, label=r"Oracle $\gamma^*_{td}$")
                ax.axhline(1., color=orange, linestyle=":", linewidth=1.7, label=r"Fixed $\gamma=1$")
                ax.set_title(f"Library {lib}", loc="left", pad=8)
                ax.set_ylabel(r"$\gamma$ (log scale)")
                ax.set_yscale("log", base=2)
                ax.yaxis.set_major_locator(LogLocator(base=2, numticks=6))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
                ax.set_xlim(0, record["n"] - 1)
                values_all.extend(data["gamma"] + data["oracle_gamma"])
            axes[0].set_ylim(min(values_all) / 1.12, max(values_all) * 1.12)
            axes[1].legend(loc="center left", bbox_to_anchor=(1.015, .5))
            axes[-1].set_xlabel("Modeled P-site codon (0-based; no appended stop)")
            for ext in ("png", "pdf"):
                fig.savefig(output / f"{panel}_gamma_example.{ext}", dpi=300)
            plt.close(fig)


def report_section(output: Path, summary: pd.DataFrame, paired: pd.DataFrame, examples: dict) -> str:
    selected = next(iter(examples.values()))
    metadata = []
    for (panel, depth), record in examples.items():
        cohort = paired[(paired.panel == panel) & (paired.depth == depth)]
        row = cohort[cohort.transcript_id == record["transcript_id"]].iloc[0]
        entry = {"panel": panel, "depth": depth, "transcript_id": record["transcript_id"], "n": record["n"]}
        for metric in ("L_pair_pcc", "learned_K_pcc", "retrained_unity_K_pcc", "learned_H_pcc"):
            entry[metric] = float(row[metric])
            entry[metric + "_percentile"] = float(100 * ((cohort[metric] < row[metric]).sum() + .5 * (cohort[metric] == row[metric]).sum()) / cohort[metric].count())
        metadata.append(entry)
    pd.DataFrame(metadata).to_csv(output / "example_metadata.csv", index=False)
    display = summary[summary.depth == 20][["mechanism", "L_pair_pcc_median", "gamma_log_rms_from_unity_median",
               "learned_rmse_median", "retrained_unity_rmse_median", "removed_after_training_rmse_median"]].copy()
    display.columns = ["Mechanism", "PCC between the two L profiles", "RMS(log γ) from zero",
                       "Shape RMSE: learned γ", "Shape RMSE: retrained γ=1", "Shape RMSE: remove γ after training"]
    table = display.to_html(index=False, border=0, float_format=lambda v: f"{v:.4f}")
    relative = output.name
    section = f'''<section id="gamma-logic"><h2>6. Why can the shared profiles look similar while γ matters?</h2>
<p class="note"><strong>Two different questions:</strong> similarity of the learned shared profiles L does not test whether the library-specific correction is useful. The table below compares L directly between the separately trained models, and then measures reconstruction of each library's <em>noise-free expected shape</em>. Removing γ after training is a third condition: the learned L is held fixed and only its correction is removed. No network is retrained for this intervention.</p>
<h3>The actual computation and training signal</h3>
<ol><li>The shared sequence branch predicts a positive, mean-one L<sub>t</sub>. It does not receive dataset identity or observed counts as sequence features.</li>
<li>A separate sequence branch also receives a distinct embedding for A1, A2, B1 or B2. Its raw scores a<sub>tdi</sub> are centered across the four reference libraries and across positions.</li>
<li>The corrected product is divided by its positional mean. This removes a constant multiplier, <em>not the position-dependent correction</em>.</li>
<li>The NB2 term fits each raw replica, using its observed mean as the count scale. Both PCC loss terms fit the replica consensus using the corrected prediction. No training term directly supervises L against K or H; the L-versus-count PCC in the code is a detached diagnostic. The γ regularization coefficient is zero in these runs.</li></ol>
<div class="formula">log γ<sub>tdi</sub> = a<sub>tdi</sub> − mean<sub>d</sub>(a<sub>tdi</sub>) − mean<sub>i</sub>(a<sub>tdi</sub>) + mean<sub>d,i</sub>(a<sub>tdi</sub>)<br>
s<sub>tdi</sub> = L<sub>ti</sub>γ<sub>tdi</sub> / mean<sub>j</sub>(L<sub>tj</sub>γ<sub>tdj</sub>), &nbsp; μ<sub>tdi</sub><sup>(r)</sup> = S<sub>td</sub><sup>(r)</sup>s<sub>tdi</sub><br>
∂ log s<sub>tdi</sub> / ∂ log γ<sub>tdj</sub> = δ<sub>ij</sub> − s<sub>tdj</sub>/ℓ<sub>t</sub>.</div>
<p>The derivative is for the normalization map before the reference projection. It shows why normalization does not turn off γ: gradients remain for changes in shape; a spatially constant change cancels. Reference projection additionally removes effects shared by every reference library. A mean log γ of zero is a constraint, not evidence that every γ equals one.</p>
<h3>Direct test on the held-out transcripts</h3><p>At C=20, each cell summarizes 1,920 matched transcripts. Shape RMSE is first computed over all four libraries and all their unchanged modeled positions within a transcript, then summarized by the median across transcripts. RMS(log γ) measures departure from the neutral correction, not correction error.</p>
<div class="scroll">{table}</div>
<p><a href="{relative}/gamma_diagnostics_summary.csv">All depths, validity counts and paired intervals</a> · <a href="{relative}/transcript_level_diagnostics.parquet">Transcript-level scalars</a> · <a href="{relative}/library_shape_interventions.parquet">Library-level scalars</a>. The intervals use 2,000 paired whole-gene bootstrap samples (seed 42), conditional on these fitted models and generated libraries. No new independent experiment is created by the inference intervention.</p>
<h3>Why two different fits can nevertheless produce similar L</h3>
<p>Both fits see the same sequence-derived K, repeated through four biased libraries. The γ=1 model must compromise across those observations with one shared shape. In the simplified population NB2 problem with common fixed dispersion, equal known depth, free per-position means and no added PCC terms, that compromise is the arithmetic mean of the library expectations. The actual objective also includes PCC terms, observed replica scales and a restricted sequence model, so the arithmetic mean is a diagnostic reference—not a claimed exact optimum.</p>
<p>The learned-γ model instead approaches the mean-one geometric reference H imposed by its centering convention. Arithmetic and normalized geometric averages can have very similar shapes even when individual library corrections are nontrivial. Neither average is guaranteed to equal K. Thus a strong γ=1 baseline is not paradoxical, and improved reconstruction of biased observations need not improve intrinsic-K recovery.</p>
<p class="note caution"><strong>The unresolved scientific problem is identification, not demonstrated γ collapse.</strong> A capture component common to the reference libraries is allocated to L. More counts can improve the estimate of that shared distorted profile without identifying the biological component separately. The saved-export tests establish the correction's numerical contribution for these runs; they do not prove absence of every implementation problem or generality across capture realizations.</p>
<h3>Aligned examples: L, the correction, and the expected library profile</h3>
<p>The example is <strong>{selected['transcript_id']}</strong>, with <strong>{selected['n']} modeled codons</strong>, selected deterministically by closest length to 200 codons and then transcript ID among the fixed held-out cohort. Selection never uses a recovery metric. The same transcript is shown for all four mechanisms at C=20. Every modeled position is shown, with zero-based coordinates and no appended stop, smoothing, clipping, interpolation, or pseudocount. <a href="{relative}/example_metadata.csv">Its metrics and cohort percentiles</a> are reported to reveal unrepresentative cases.</p>
<p>In the profile figures, panel A compares the two separately trained L profiles with K; B compares learned-γ L with H; C compares retrained γ=1 L with the arithmetic oracle; D checks library A1's reconstructed expectation. The separate γ figures show all four libraries. Oracle γ* is the relative correction in the same log-centering convention as the model, <em>not the raw physical capture probability</em>. Logarithmic γ axes preserve the saved values; neither its arithmetic mean nor every position is constrained to one.</p>'''
    for panel in ("proposal3_length_gc_pair", "proposal1_end_motifs", "proposal2_variable_fragments", "proposal4_protocol_families"):
        meta = next(m for m in metadata if m["panel"] == panel and m["depth"] == 20.)
        tail = [k for k in ("L_pair_pcc", "learned_K_pcc", "retrained_unity_K_pcc", "learned_H_pcc") if meta[k + "_percentile"] < 5 or meta[k + "_percentile"] > 95]
        if panel != "proposal3_length_gc_pair":
            section += f'<details><summary><strong>{html.escape(LABELS[panel])}: same-transcript example</strong></summary>'
        section += f'<h4>{html.escape(LABELS[panel])}</h4><p>Example PCC between L profiles: {meta["L_pair_pcc"]:.3f} (cohort percentile {meta["L_pair_pcc_percentile"]:.1f}); learned L–H PCC: {meta["learned_H_pcc"]:.3f} (percentile {meta["learned_H_pcc_percentile"]:.1f}).</p>'
        if tail:
            section += '<p class="note caution">This preselected example lies outside the cohort 5th–95th percentile for: ' + html.escape(', '.join(tail)) + '. It is retained, not replaced after inspection.</p>'
        for kind, caption in (("L", "Shared-profile and library-reconstruction comparisons."), ("gamma", "Learned correction versus its matched oracle, with γ=1 as the neutral reference.")):
            name = f"{panel}_{kind}_example"
            section += f'<figure><img loading="lazy" src="{relative}/{name}.png" alt="{html.escape(caption)}"><figcaption>{caption} <a href="{relative}/{name}.pdf">Vector PDF</a>.</figcaption></figure>'
        if panel != "proposal3_length_gc_pair":
            section += '</details>'
    section += f'''<h3>What would distinguish the remaining explanations?</h3>
<ul><li><strong>Correction usefulness:</strong> use the library-shape errors and the post-training removal test above, not only L–K PCC.</li>
<li><strong>Reference distortion:</strong> evaluate H–K alongside L–H, and vary the library reference with a prespecified design. Pooling all sixteen libraries changes both the reference and the total read budget; it is not guaranteed to remove shared bias.</li>
<li><strong>Intrinsic-K identification:</strong> add a genuinely calibrated anchor or known capture correction. Merely adding an unbiased library to an equal-weight pool does not anchor the whole decomposition to it. This would be a new experiment, not a post-hoc redefinition of the successful endpoint.</li></ul>
<p>The library scalar table also reports an exact expected NB2 excess NLL (KL divergence) using the known nominal-depth means C h and C s at the shared fixed dispersion. It measures misspecification without newly sampled counts and is separate from the earlier observed-replica-scale NLL. All three conditions use the same nominal depth in this diagnostic.</p>
<p><a href="{relative}/validation.json">Numerical checks and tolerances</a> · <a href="{relative}/computation_manifest.json">Provenance</a> · <a href="{relative}/example_profiles.json">Exact example arrays</a></p></section>'''
    return section


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT / "results/synthetic_capture_seed42_fixedalpha")
    parser.add_argument("--review-dir", type=Path, default=ROOT / "results/synthetic_capture_seed42_fixedalpha/analyses/scientific_review_20261005")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-rss-gb", type=float, default=4.)
    parser.add_argument("--publish", action="store_true", help="Append the verified section to the existing report and update its provenance")
    args = parser.parse_args()
    root, review, output = args.source_root.resolve(), args.review_dir.resolve(), args.output_dir.resolve()
    if output.exists():
        raise FileExistsError("Choose a fresh diagnostics output directory")
    if output.parent != review:
        raise ValueError("Diagnostics must be a child of the existing report directory for relative links")
    started, clock = datetime.now(timezone.utc).isoformat(), time.monotonic()
    parent_path = review / "computation_manifest.json"
    parent = read_json(parent_path)
    for r in parent["outputs"]:
        if sha256(ROOT / r["path"]) != r["sha256"]:
            raise ValueError(f"Existing reviewed output changed: {r['path']}")
    output.mkdir()
    plan = read_json(root / "experiment_manifest.json")
    audit = Audit(root, output, plan, args.max_rss_gb)
    old_audit = read_json(review / "validation_audit.json")
    pinned = old_audit["verified_input_sha256"]
    for path in (root / "experiment_manifest.json", root / "transcript_split_manifest.json"):
        audit.verify_hash(path, pinned[str(path)])
    # The training snapshot also listed unrelated historical tools, some no
    # longer present locally. Verify the actual code paths interpreted here.
    model_sources = [
        "Models/RiboUnmixModel/RiboUnmixModel.py", "Models/RiboUnmixModel/DatasetBiasSubmodel.py",
        "Models/RiboUnmixModel/SharedProfileModel.py", "Models/RiboUnmixLightningModule.py",
        "Models/RiboUnmixModel/submodels/DatasetMultiplicativeAllocationBiasHead.py",
        "Models/utils/stable_numerics.py", "Dataloaders/RiboUnmixMultiDataset/RiboUnmixMultiDataset.py",
        "Dataloaders/RiboUnmixMultiDataset/RiboUnmixMultiDatasetDataModule.py",
        "main_ribounmix_multidataset.py", "main_ribounmix_synthetic.py",
        "run_synthetic_capture_experiments.py", "Utils/synthetic_capture_features.py",
    ]
    for name in model_sources:
        audit.verify_hash(ROOT / name, plan["code_sha256"][name])
    audit.verify_hash(Path(__file__), sha256(Path(__file__)))
    for name in ("analyses/review_synthetic_capture_results.py", "Utils/publication_plot_style.py"):
        audit.verify_hash(ROOT / name, sha256(ROOT / name))
    example_id, n = select_example(root / "oracles" / "proposal3_length_gc_pair.parquet")
    print(f"Deterministic example: {example_id}, {n} codons; closest to 200 then ID", flush=True)
    examples = collect(audit, example_id, pinned)
    paired, summary = summarize(output)
    plot_examples(examples, output)
    write_json(output / "example_profiles.json", list(examples.values()))
    section = report_section(output, summary, paired, examples)
    (output / "report_section.html").write_text(section)
    audit.memory("plots and summary finalized")
    pd.DataFrame(audit.rss_records).to_csv(output / "memory_log.csv", index=False)
    audit.checks.update(shared_comparison_rows=len(paired), valid_L_pair_pcc=int(paired.L_pair_pcc.notna().sum()),
                       bootstrap_draws=2000, bootstrap_seed=42, selection_independent_of_metrics=True,
                       example_transcript=example_id, example_codons=n)
    write_json(output / "validation.json", {"checks": audit.checks, "max_deviations": audit.maxima,
        "input_sha256": audit.hashes, "tolerances": {"L_match": 1e-6, "shape_equation": 2e-4, "log_gamma": 2e-6, "centering": 2e-5},
        "peak_measured_rss_gib": max(r["rss_gib"] for r in audit.rss_records)})
    command = "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RIBOUNMIX_PLOT_TEX=0 " + shlex.join([sys.executable, *sys.argv])
    (output / "run_command.txt").write_text(command + "\n")
    manifest = {"schema_version": 1, "claim_id": "capture_gamma_inference_intervention_and_examples",
        "repository": {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), "dirty": True},
        "command": command, "environment": {"software": [f"Python {platform.python_version()}", f"NumPy {np.__version__}", f"PyArrow {pa.__version__}", f"pandas {pd.__version__}"], "hardware": platform.platform()},
        "mathematics": {"assertion_tested": "Shared-profile similarity versus library reconstruction; inference removal of learned gamma versus separate retraining with gamma=1",
            "coefficient_domain": "float64 diagnostics on saved mixed-precision predictions",
            "conventions": "Exact saved coordinates; arithmetic mean over libraries within transcript; median across transcripts; oracle NB2 KL uses nominal depth, not observed count scales",
            "inputs": list(audit.hashes), "bounds": {"test_transcripts": 1920, "groups": 12, "libraries_per_group": 4, "prediction_rows": audit.checks['prediction_library_rows'], "max_rss_gib": args.max_rss_gb},
            "non_claims": ["No retraining, simulation, or proof of a universal performance ceiling", "No generalization across training seeds or capture realizations", "Not a normalization on/off experiment"]},
        "randomness": {"used": True, "generator": "NumPy default_rng PCG64 paired gene bootstrap", "seed": 42},
        "run": {"started_at": started, "runtime_seconds": time.monotonic() - clock, "exit_status": 0},
        "checks": ["Exact alignment and decoder identity", "Reference and positional log-gamma constraints", "Inputs match previous successful audit", "All four libraries per transcript"],
        "outputs": [{"path": str(p.relative_to(ROOT)), "sha256": sha256(p)} for p in sorted(output.iterdir()) if p.is_file()],
        "result": "completed; interpretation in report_section.html and numerical results in gamma_diagnostics_summary.csv",
        "residual_risks": ["RSS sampled at stages, not an OS-enforced cap", "One fitted model per arm; bootstrap uncertainty conditional on this campaign"]}
    write_json(output / "computation_manifest.json", manifest)
    if args.publish:
        report_path = review / "analysis_report.html"
        report = report_path.read_text()
        if 'id="gamma-logic"' in report:
            raise ValueError("Report already has a gamma diagnostic section")
        report = report.replace('</nav>', '<a href="#gamma-logic">Why γ matters + examples</a></nav>')
        report = report.replace('</main>', section + '\n</main>')
        report_path.write_text(report)
        for r in parent["outputs"]:
            if r["path"] == str(report_path.relative_to(ROOT)):
                parent.setdefault("report_revisions", []).append({"previous_sha256": r["sha256"], "new_sha256": sha256(report_path),
                    "completed_at": datetime.now(timezone.utc).isoformat(), "reason": "Add model-logic analysis, saved-export interventions and deterministic profile examples"})
                r["sha256"] = sha256(report_path)
        parent["outputs"].append({"path": str((output / "computation_manifest.json").relative_to(ROOT)), "sha256": sha256(output / "computation_manifest.json")})
        write_json(parent_path, parent)
    print(summary[["mechanism", "depth", "L_pair_pcc_median", "gamma_log_rms_from_unity_median", "learned_rmse_median", "retrained_unity_rmse_median", "removed_after_training_rmse_median"]].to_string(index=False))
    print(f"Finished: {output}; report published={args.publish}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
