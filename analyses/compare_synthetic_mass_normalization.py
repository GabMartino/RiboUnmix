#!/usr/bin/env python3
"""Paired test-set comparison of mass-free and mass-normalized loss arms.

Inputs are the compact per-transcript CSV files produced by
``analyze_synthetic_controlled_studies.py`` for the two campaigns. The script
never loads a model or predictions. Intervals resample genes, keeping their
transcripts paired across decoder variants.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

METRICS = (
    "L_q_pcc", "L_q_rmse", "L_H_pcc", "L_H_rmse",
    "gamma_gstar_pcc", "gamma_gstar_rmse",
    "count_nb_nll_raw", "count_consensus_pcc", "count_mean_ratio",
)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _loss_rows(path: Path) -> dict[tuple[str, str, str], dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"study", "regime", "arm", "transcript_id", "gene_id", "n_codons", *METRICS}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing scalar columns in {path}: {required - set(reader.fieldnames or [])}")
        result: dict[tuple[str, str, str], dict[str, str]] = {}
        for row in reader:
            if row["study"] != "loss":
                continue
            key = (row["regime"], row["arm"], row["transcript_id"])
            if key in result:
                raise ValueError(f"Duplicate transcript/arm in {path}: {key}")
            result[key] = row
    if not result:
        raise ValueError(f"No loss-arm rows in {path}")
    return result


def _median_interval(
    differences: np.ndarray, gene_ids: list[str], *, draws: int, seed: int,
) -> tuple[float, float, float, int, int]:
    valid = np.isfinite(differences)
    data = differences[valid]
    genes = [gene_ids[i] for i in np.flatnonzero(valid)]
    if len(data) == 0:
        return float("nan"), float("nan"), float("nan"), 0, 0
    clusters: dict[str, list[int]] = {}
    for index, gene in enumerate(genes):
        clusters.setdefault(gene, []).append(index)
    units = list(clusters.values())
    rng = np.random.default_rng(seed)
    bootstraps = np.empty(draws, dtype=np.float64)
    for draw in range(draws):
        sampled = rng.integers(len(units), size=len(units))
        indices = [index for unit in sampled for index in units[int(unit)]]
        bootstraps[draw] = np.median(data[indices])
    return (
        float(np.median(data)),
        float(np.quantile(bootstraps, 0.025)),
        float(np.quantile(bootstraps, 0.975)),
        len(data), len(units),
    )


def compare(
    reference_analysis: Path, normalized_analysis: Path, output_dir: Path,
    *, draws: int, seed: int,
) -> None:
    if draws < 100:
        raise ValueError("Use at least 100 gene-cluster bootstrap draws")
    if output_dir.exists():
        raise FileExistsError(f"Comparison output exists: {output_dir}")
    reference_prov = _read_json(reference_analysis / "analysis_manifest.json")
    normalized_prov = _read_json(normalized_analysis / "analysis_manifest.json")
    for key in ("source_manifest_sha256", "split_manifest_sha256", "test_transcripts"):
        if reference_prov[key] != normalized_prov[key]:
            raise ValueError(f"Analyses do not share the same source/test partition: {key}")
    if reference_prov["partial"] or normalized_prov["partial"]:
        raise ValueError("Both campaigns must be fully analyzed before a final contrast")

    original_root = Path(reference_prov["loss_root"])
    normalized_root = Path(normalized_prov["loss_root"])
    original_plan = _read_json(original_root / "experiment_manifest.json")
    normalized_plan = _read_json(normalized_root / "experiment_manifest.json")
    if normalized_plan.get("decoder_variant") != "mass_conservation_true":
        raise ValueError("Second campaign is not the prepared mass-normalized variant")
    if normalized_plan.get("paired_reference_manifest_sha256") != _sha256(
        original_root / "experiment_manifest.json"
    ):
        raise ValueError("Normalized campaign was not paired to this reference manifest")
    if original_plan["split_sha256"] != normalized_plan["split_sha256"]:
        raise ValueError("The two loss campaigns have different transcript splits")
    if original_plan["selection_metric"] != normalized_plan["selection_metric"]:
        raise ValueError("The two loss campaigns have different checkpoint criteria")
    original_tasks = {task["task_id"]: task for task in original_plan["tasks"]}
    for new_task in normalized_plan["tasks"]:
        old_id = new_task["paired_reference_task_id"]
        old_task = original_tasks[old_id]
        if any(new_task[key] != old_task[key] for key in (
            "index", "regime", "loss_arm", "source_panel",
            "train_count", "validation_count", "test_count",
        )):
            raise ValueError(f"Paired task metadata differ: {old_id}")
        old_path = original_root / "runs" / old_id / "config.yaml"
        new_path = normalized_root / "runs" / new_task["task_id"] / "config.yaml"
        if (_sha256(old_path) != old_task["config_sha256"]
                or _sha256(new_path) != new_task["config_sha256"]):
            raise ValueError(f"A paired frozen config changed: {old_id}")
        old_config = yaml.safe_load(old_path.read_text(encoding="utf-8"))
        new_config = yaml.safe_load(new_path.read_text(encoding="utf-8"))
        expected = copy.deepcopy(old_config)
        expected["name"] = new_config["name"]
        expected["model"]["mass_conservation"] = True
        for key in ("checkpoints", "logs", "results"):
            expected["paths"][key] = new_config["paths"][key]
        if old_config["model"]["mass_conservation"] is not False or expected != new_config:
            raise ValueError(f"Paired configs differ beyond mass normalization/I-O: {old_id}")

    reference = _loss_rows(reference_analysis / "per_transcript.csv")
    normalized = _loss_rows(normalized_analysis / "per_transcript.csv")
    if set(reference) != set(normalized):
        raise ValueError(
            f"Unmatched transcript/arm rows: reference-only={len(set(reference)-set(normalized))}, "
            f"normalized-only={len(set(normalized)-set(reference))}"
        )
    groups = sorted({(regime, arm) for regime, arm, _ in reference})
    if len(groups) != 8:
        raise ValueError(f"Expected eight matched arms, found {groups}")
    summary: list[dict[str, Any]] = []
    for regime, arm in groups:
        keys = sorted(key for key in reference if key[:2] == (regime, arm))
        if len(keys) != int(reference_prov["test_transcripts"]):
            raise ValueError(f"Incomplete test cohort for {regime}/{arm}: {len(keys)}")
        for key in keys:
            old, new = reference[key], normalized[key]
            if old["gene_id"] != new["gene_id"] or old["n_codons"] != new["n_codons"]:
                raise ValueError(f"Gene or codon support changed: {key}")
        genes = [reference[key]["gene_id"] for key in keys]
        for metric in METRICS:
            delta = np.asarray(
                [float(normalized[key][metric]) - float(reference[key][metric]) for key in keys],
                dtype=np.float64,
            )
            metric_seed = seed + int.from_bytes(
                hashlib.sha256(f"{regime}/{arm}/{metric}".encode()).digest()[:4], "little"
            )
            median, low, high, n_valid, n_genes = _median_interval(
                delta, genes, draws=draws, seed=metric_seed
            )
            summary.append({
                "regime": regime, "loss_arm": arm, "metric": metric,
                "n_transcripts": len(keys), "n_valid": n_valid, "n_genes": n_genes,
                "median_paired_delta_true_minus_false": median,
                "ci95_low": low, "ci95_high": high,
            })
    output_dir.mkdir(parents=True)
    columns = list(summary[0])
    with (output_dir / "paired_mass_contrasts.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(summary)
    provenance = {
        "reference_analysis": str(reference_analysis),
        "normalized_analysis": str(normalized_analysis),
        "reference_analysis_manifest_sha256": _sha256(reference_analysis / "analysis_manifest.json"),
        "normalized_analysis_manifest_sha256": _sha256(normalized_analysis / "analysis_manifest.json"),
        "script_sha256": _sha256(Path(__file__)),
        "estimand": "median within-transcript difference, mass_conservation=true minus false",
        "bootstrap": "whole-gene clusters, preserving all isoforms within each draw",
        "bootstrap_draws": draws,
        "bootstrap_seed": seed,
        "scope": "conditional on one fitted checkpoint per arm and the fixed test partition; not training-seed uncertainty",
    }
    (output_dir / "comparison_manifest.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(summary)} paired contrasts to {output_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-analysis", type=Path, required=True)
    parser.add_argument("--normalized-analysis", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    compare(
        args.reference_analysis.expanduser().resolve(),
        args.normalized_analysis.expanduser().resolve(),
        args.output_dir.expanduser().resolve(),
        draws=args.bootstrap_draws, seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
