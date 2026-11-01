#!/usr/bin/env python3
"""Stream an RNG/conditional-residual audit of prepared synthetic counts.

This is a pre-training diagnostic. It reads one transcript from the oracle
and the two dataset files at a time, reconstructs the known NB2 means, and
compares standardized residuals across dataset/replicate streams. Exact count
matches are reported beside jointly unbiased-site counts; many low-depth
matching zeros are expected even for independent streams.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analyses.analyze_synthetic_input_data import iter_rows
from analyses.analyze_synthetic_controlled_studies import _pcc, _read_json, _sha256
from run_synthetic_controlled_bias import DATASETS

ORACLE_COLUMNS = ("transcript_id", "q_bar", "log_b_A", "log_b_B")
COUNT_COLUMNS = ("id", "ribo", "ribo_cds_replicas", "replica_ids")


def audit(root: Path, output_dir: Path, *, regimes: list[str] | None = None,
          max_transcripts: int | None = None) -> dict[str, Any]:
    if not (root / "experiment_manifest.json").is_file():
        raise FileNotFoundError(
            f"RUN_ROOT is not a prepared controlled campaign: {root}. "
            "Use the exact OUTPUT_ROOT printed by the successful "
            "prepare_synthetic_controlled_bias.slurm job; do not use an example path."
        )
    plan = _read_json(root / "experiment_manifest.json")
    if plan.get("study_id") != "synthetic_controlled_bias_v1":
        raise ValueError("Expected a prepared synthetic_controlled_bias_v1 root")
    all_regimes = sorted({task["regime"] for task in plan["tasks"]})
    selected = all_regimes if regimes is None else regimes
    if not selected or len(selected) != len(set(selected)) or set(selected) - set(all_regimes):
        raise ValueError("Requested regimes must be a nonempty subset of prepared regimes")
    if max_transcripts is not None and max_transcripts < 1:
        raise ValueError("--max-transcripts must be positive")
    if output_dir.exists():
        raise FileExistsError(f"Audit output already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    alpha, depth = float(plan["nb2_alpha"]), float(plan["nominal_reads_per_codon"])
    summary_values: dict[tuple[str, int, int], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    counts_by_regime: dict[str, int] = {}
    with tempfile.TemporaryDirectory(prefix=f".{output_dir.name}.", dir=output_dir.parent) as temporary:
        stage = Path(temporary)
        columns = ("regime", "transcript_id", "replica_A", "replica_B", "n_codons",
                   "n_jointly_unbiased", "residual_pcc", "exact_match_fraction_all",
                   "exact_match_fraction_jointly_unbiased")
        with (stage / "per_transcript.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for regime in selected:
                folder = root / "data" / regime
                oracle_iter = iter_rows(folder / "oracle.parquet", ORACLE_COLUMNS, batch_size=32)
                A_iter = iter_rows(folder / f"{DATASETS[0]}.parquet", COUNT_COLUMNS, batch_size=32)
                B_iter = iter_rows(folder / f"{DATASETS[1]}.parquet", COUNT_COLUMNS, batch_size=32)
                seen: set[str] = set()
                for index, (oracle, row_A, row_B) in enumerate(zip(oracle_iter, A_iter, B_iter, strict=True)):
                    if max_transcripts is not None and index >= max_transcripts:
                        break
                    tid = str(oracle["transcript_id"])
                    if tid in seen or str(row_A["id"]) != tid or str(row_B["id"]) != tid:
                        raise ValueError(f"Oracle and count streams differ in ID/order: {tid}")
                    seen.add(tid)
                    q = np.asarray(oracle["q_bar"], dtype=np.float64)
                    n = q.size
                    if (n < 2 or not np.isfinite(q).all() or np.any(q <= 0)
                            or abs(float(q.mean()) - 1) > 1e-4):
                        raise ValueError(f"Invalid mean-one oracle occupancy: {tid}")
                    log_bias = [np.asarray(oracle[key], dtype=np.float64)
                                for key in ("log_b_A", "log_b_B")]
                    if any(value.shape != (n,) or not np.isfinite(value).all() for value in log_bias):
                        raise ValueError(f"Invalid oracle log-bias support: {tid}")
                    expected = [q * np.exp(value) for value in log_bias]
                    expected = [value / value.mean() for value in expected]
                    mu = [depth * value for value in expected]
                    raw = []
                    for row in (row_A, row_B):
                        counts = np.asarray(row["ribo_cds_replicas"], dtype=np.float64)
                        consensus = np.asarray(row["ribo"], dtype=np.float64)
                        if (row["replica_ids"] != ["rep1", "rep2"] or counts.shape != (2, n + 1)
                                or consensus.shape != (n + 1,) or np.any(counts < 0)
                                or not np.isfinite(counts).all()
                                or not np.equal(counts, np.floor(counts)).all()
                                or np.any(counts[:, -1] != 0)
                                or not np.allclose(consensus, counts.mean(axis=0), rtol=0, atol=1e-5)):
                            raise ValueError(f"Invalid count arrays/terminal stop for {tid}")
                        raw.append(counts[:, :n])
                    unbiased = np.isclose(log_bias[0], 0, rtol=0, atol=1e-12) & np.isclose(
                        log_bias[1], 0, rtol=0, atol=1e-12)
                    n_unbiased = int(unbiased.sum())
                    residual = [(raw[d] - mu[d][None, :]) / np.sqrt(mu[d][None, :] + alpha * mu[d][None, :] ** 2)
                                for d in (0, 1)]
                    for rep_A in (0, 1):
                        for rep_B in (0, 1):
                            exact = raw[0][rep_A] == raw[1][rep_B]
                            record = {
                                "regime": regime, "transcript_id": tid,
                                "replica_A": rep_A + 1, "replica_B": rep_B + 1,
                                "n_codons": n, "n_jointly_unbiased": n_unbiased,
                                "residual_pcc": _pcc(residual[0][rep_A], residual[1][rep_B]),
                                "exact_match_fraction_all": float(exact.mean()),
                                "exact_match_fraction_jointly_unbiased": (
                                    float(exact[unbiased].mean()) if n_unbiased else float("nan")),
                            }
                            writer.writerow(record)
                            bucket = summary_values[regime, rep_A + 1, rep_B + 1]
                            for field in ("residual_pcc", "exact_match_fraction_all",
                                          "exact_match_fraction_jointly_unbiased"):
                                bucket[field].append(float(record[field]))
                if not seen:
                    raise ValueError(f"Prepared regime has no count rows: {regime}")
                counts_by_regime[regime] = len(seen)
                if max_transcripts is None and len(seen) != int(plan["eligibility"]["eligible_transcripts"]):
                    raise ValueError(f"Prepared regime transcript count differs from manifest: {regime}")
                print(f"[audited] {regime}: {len(seen)} transcript rows", flush=True)
        summaries: list[dict[str, Any]] = []
        for (regime, rep_A, rep_B), metrics in sorted(summary_values.items()):
            for metric, values in metrics.items():
                finite = np.asarray(values, dtype=np.float64)
                finite = finite[np.isfinite(finite)]
                summaries.append({"regime": regime, "replica_A": rep_A,
                                  "replica_B": rep_B, "same_replica_index": rep_A == rep_B,
                                  "metric": metric, "n_defined": finite.size,
                                  "median": float(np.median(finite)) if finite.size else float("nan"),
                                  "mean": float(finite.mean()) if finite.size else float("nan")})
        with (stage / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=("regime", "replica_A", "replica_B",
                "same_replica_index", "metric", "n_defined", "median", "mean"))
            writer.writeheader()
            writer.writerows(summaries)
        provenance = {
            "analysis": "controlled_synthetic_rng_audit_v1",
            "prepared_root": str(root), "manifest_sha256": _sha256(root / "experiment_manifest.json"),
            "regimes": selected, "transcripts_by_regime": counts_by_regime,
            "max_transcripts": max_transcripts, "partial": max_transcripts is not None,
            "residual_definition": "(Y-mu)/sqrt(mu+alpha*mu^2) for each raw count replica",
            "interpretation": [
                "Near-zero residual correlation is a diagnostic, not proof of independent random streams.",
                "Exact count matches are expected at low means; compare same-index with cross-index replica pairs.",
                "The generator uses distinct deterministic RNG keys for regime, transcript, dataset and replica.",
            ],
        }
        (stage / "audit_manifest.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        shutil.move(str(stage), str(output_dir))
    return provenance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--regimes", nargs="+")
    parser.add_argument("--max-transcripts", type=int)
    args = parser.parse_args(argv)
    audit(args.run_root.expanduser().resolve(), args.output_dir.expanduser().resolve(),
          regimes=args.regimes, max_transcripts=args.max_transcripts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
