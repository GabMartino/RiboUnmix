#!/usr/bin/env python3
"""Audit rank and amplitude recovery for an explicitly frozen analysis snapshot.

Reads compact best-validation-checkpoint profiles and simulator oracles only.
Outputs are exploratory: they do not change checkpoint selection or training.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml
from scipy.stats import rankdata, spearmanr


def correlation(x: np.ndarray, y: np.ndarray) -> float:
    x, y = x - x.mean(), y - y.mean()
    denom = np.sqrt(np.dot(x, x) * np.dot(y, y))
    return float(np.dot(x, y) / denom) if denom > 0 else float("nan")


def rank_correlation(x: np.ndarray, y: np.ndarray) -> float:
    return correlation(rankdata(x, method="average"), rankdata(y, method="average"))


def centered_log(x: np.ndarray) -> np.ndarray:
    log = np.log(x)
    return log - log.mean()


def iter_rows(path: Path, columns: list[str]):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=columns):
        yield from batch.to_pylist()


def vector(value, n: int) -> np.ndarray:
    x = np.asarray(value, dtype=np.float64)
    if x.shape != (n,) or not np.isfinite(x).all() or np.any(x <= 0):
        raise ValueError("Expected a positive finite profile with aligned positions")
    return x


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap(values: np.ndarray, genes: list[str], draws: int, seed: int):
    finite = np.isfinite(values)
    x = values[finite]
    g = np.asarray(genes)[finite]
    if x.size == 0:
        return float("nan"), float("nan"), float("nan"), 0
    groups = defaultdict(list)
    for i, name in enumerate(g):
        groups[str(name)].append(i)
    units = list(groups.values())
    rng = np.random.default_rng(seed)
    samples = np.empty(draws)
    # Batch the singleton-gene case to avoid allocating all bootstrap draws.
    if len(units) == x.size:
        for start in range(0, draws, 64):
            size = min(64, draws - start)
            samples[start:start + size] = np.median(
                x[rng.integers(0, x.size, size=(size, x.size))], axis=1)
    else:
        for i in range(draws):
            selected = rng.integers(0, len(units), size=len(units))
            samples[i] = np.median(x[[j for k in selected for j in units[k]]])
    return (float(np.median(x)), float(np.quantile(samples, .025)),
            float(np.quantile(samples, .975)), int(x.size))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap_draws < 100:
        raise ValueError("At least 100 bootstrap draws required")
    root = Path(__file__).resolve().parents[1]
    snapshot = json.loads((args.snapshot / "analysis_manifest.json").read_text())
    source = Path(snapshot["source_root"])
    test_ids = list(map(str, json.loads((source / "transcript_split_manifest.json").read_text())["common_test_ids"]))
    expected = {}
    with (args.snapshot / "per_transcript.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["task_id"], row["transcript_id"])
            if key in expected:
                raise ValueError("Duplicate saved metric row")
            expected[key] = row
    encoding = yaml.safe_load((root / "Datasets/encodings/codon_encoding.yaml").read_text())
    stop_ids = {int(encoding[codon]) for codon in ("TAA", "TAG", "TGA")}
    assert np.isnan(rank_correlation(np.ones(4), np.arange(4)))
    assert np.isclose(rank_correlation(np.array([1, 1, 3, 4]), np.array([4, 3, 2, 1])),
                      -0.9486832980505138)
    tasks = snapshot["task_outputs"]
    by_regime = defaultdict(list)
    for task, outputs in tasks.items():
        rows = [row for (name, _), row in expected.items() if name == task]
        if {row["transcript_id"] for row in rows} != set(test_ids):
            raise ValueError("Saved metric cohort differs from test split")
        regime, arm = rows[0]["regime"], rows[0]["arm"]
        if any((r["regime"], r["arm"]) != (regime, arm) for r in rows):
            raise ValueError("Task metadata is inconsistent")
        by_regime[regime].append((task, arm, outputs))
    records = []
    codons = {}
    scipy_checks = 0
    for regime, task_list in sorted(by_regime.items()):
        oracle = {}
        for row in iter_rows(source / "data" / regime / "oracle.parquet", ["transcript_id", "q_bar", "H"]):
            tid = str(row["transcript_id"])
            if tid not in test_ids:
                continue
            n = len(row["q_bar"])
            if tid in oracle:
                raise ValueError("Duplicate oracle row")
            oracle[tid] = (vector(row["q_bar"], n), vector(row["H"], n))
            if any(abs(float(x.mean()) - 1) > 1e-4 for x in oracle[tid]):
                raise ValueError("Oracle is not mean one")
        if set(oracle) != set(test_ids):
            raise ValueError("Oracle cohort mismatch")
        for task, arm, outputs in task_list:
            seen = set()
            for row in iter_rows(Path(outputs["shared_profiles"]),
                                 ["transcript_id", "transcript_length", "L_t", "valid_position_mask", "codon_ids", "run_id"]):
                tid = str(row["transcript_id"])
                if tid not in oracle or tid in seen or row["run_id"] != task:
                    raise ValueError("Unexpected compact profile row")
                seen.add(tid)
                q, H = oracle[tid]
                n = len(q)
                if (row["transcript_length"] != n + 1 or row["valid_position_mask"] != [True] * (n + 1)
                        or len(row["codon_ids"]) != n + 1 or int(row["codon_ids"][-1]) not in stop_ids):
                    raise ValueError("Unexpected terminal-stop support")
                if tid in codons and row["codon_ids"] != codons[tid]:
                    raise ValueError("Codon positions differ across tasks")
                codons[tid] = row["codon_ids"]
                L = vector(row["L_t"], n + 1)
                if abs(float(L.mean()) - 1) > 1e-4:
                    raise ValueError("Full-support prediction is not mean one")
                L = L[:n] / L[:n].mean()
                saved = expected[(task, tid)]
                record = {"task_id": task, "regime": regime, "arm": arm,
                          "transcript_id": tid, "gene_id": saved["gene_id"], "n_codons": n}
                for label, x, y in (("L_q", L, q), ("L_H", L, H), ("H_q", H, q)):
                    record[label + "_pcc"] = correlation(x, y)
                    record[label + "_spearman"] = rank_correlation(x, y)
                    record[label + "_rmse"] = float(np.sqrt(np.mean((x - y) ** 2)))
                    record[label + "_clr_rmse"] = float(np.sqrt(np.mean((centered_log(x) - centered_log(y)) ** 2)))
                    for metric in ("pcc", "rmse"):
                        key = label + "_" + metric
                        if not np.isclose(record[key], float(saved[key]), atol=1e-10, rtol=1e-9, equal_nan=True):
                            raise ValueError(f"Saved metric does not reproduce: {task}/{tid}/{key}")
                    if len(seen) <= 3:
                        assert np.isclose(record[label + "_spearman"], spearmanr(x, y).statistic,
                                          atol=1e-12, equal_nan=True)
                        scipy_checks += 1
                # An exploratory peak diagnostic, not a predeclared protocol-6 endpoint.
                # Strictly above the within-transcript 90th percentile; ties excluded.
                q_sites, L_sites = q > np.quantile(q, .9), L > np.quantile(L, .9)
                overlap = int(np.sum(q_sites & L_sites))
                union = int(np.sum(q_sites | L_sites))
                record["q_top_decile_recall"] = overlap / q_sites.sum() if q_sites.any() else float("nan")
                record["q_top_decile_jaccard"] = overlap / union if union else float("nan")
                records.append(record)
            if seen != set(test_ids):
                raise ValueError("Compact prediction cohort mismatch")
            print(f"Scored {task}: {len(seen)} transcripts", flush=True)
    metric_names = [k for k in records[0] if k not in
                    ("task_id", "regime", "arm", "transcript_id", "gene_id", "n_codons")]
    indexed = defaultdict(dict)
    for record in records:
        indexed[record["task_id"]][record["transcript_id"]] = record
    summary, contrasts = [], []
    for task in tasks:
        rows = [indexed[task][tid] for tid in test_ids]
        for metric in metric_names:
            med, lo, hi, count = bootstrap(np.array([r[metric] for r in rows]),
                                         [r["gene_id"] for r in rows], args.bootstrap_draws, args.seed)
            summary.append({"task_id": task, "regime": rows[0]["regime"], "arm": rows[0]["arm"],
                            "metric": metric, "n_total": len(rows), "n_valid": count,
                            "median": med, "ci95_low": lo, "ci95_high": hi})
    for regime, task_list in sorted(by_regime.items()):
        reference = next(task for task, arm, _ in task_list if arm == "full_original")
        for task, arm, _ in task_list:
            if task == reference:
                continue
            for metric in metric_names:
                left, right = indexed[task], indexed[reference]
                delta = np.array([left[tid][metric] - right[tid][metric] for tid in test_ids])
                med, lo, hi, count = bootstrap(delta, [left[tid]["gene_id"] for tid in test_ids],
                                             args.bootstrap_draws, args.seed)
                contrasts.append({"regime": regime, "arm": arm, "reference_arm": "full_original",
                                  "metric": metric, "n_matched": count, "median_paired_delta": med,
                                  "ci95_low": lo, "ci95_high": hi})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("per_transcript.csv", records), ("task_summary.csv", summary), ("paired_contrasts.csv", contrasts)):
        path = args.output_dir / name
        if path.exists():
            raise FileExistsError(path)
        write_csv(path, rows)
    checks = {"saved_pcc_and_rmse_reproduced": len(records) * 6,
              "independent_scipy_spearman_checks": scipy_checks,
              "known_tie_case_checked": True, "constant_rank_correlation_is_undefined": True,
              "test_transcripts": len(test_ids), "tasks": len(tasks),
              "conventions": "Per-transcript float64; all sense codons; mean-one L; average tied ranks; strict 90th percentile peaks; median paired differences; whole-gene bootstrap.",
              "limitations": ["Exploratory reanalysis of a previously opened test set.",
                              "Bootstrap conditional on single-seed fitted models and fixed counts.",
                              "Peak definition is exploratory and is not the complete protocol-6 experiment.",
                              "No count rescoring or changes to model selection."]}
    (args.output_dir / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
