#!/usr/bin/env python3
"""Score correction interventions on finished controlled-synthetic test exports.

This is an inference-only diagnostic. It never loads a model or changes a
checkpoint. For each fitted full model it compares the exported correction
with gamma=1 and with the two dataset corrections exchanged. The original
shared profile, observed-derived scale, and fixed NB2 dispersion are held
constant. Count likelihood is evaluated on the two *raw* saved replicas,
using the same per-replica target-derived scale as the training likelihood.

These interventions cannot establish an effect on L: that requires comparing
separately trained full and gamma=1 models on the fixed test cohort.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.special import gammaln
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analyses.analyze_synthetic_input_data import iter_rows


DATASETS = ("controlled_A", "controlled_B")
ARMS = ("full_original", "full_normalized")
INTERVENTIONS = ("correct", "gamma_one", "swapped")
CODON_ENCODING = yaml.safe_load((ROOT / "Datasets/encodings/codon_encoding.yaml").read_text(encoding="utf-8"))
STOP_CODON_IDS = {int(CODON_ENCODING[codon]) for codon in ("TAA", "TAG", "TGA")}
PREDICTION_COLUMNS = (
    "transcript_id", "dataset_id", "length", "mask", "codon_ids",
    "L_bio", "gamma", "mu", "normalized_shape", "scale_dt", "target",
    "log_sigma",
)
RESULT_SCHEMA = pa.schema([
    ("task_id", pa.string()), ("regime", pa.string()), ("arm", pa.string()),
    ("transcript_id", pa.string()), ("dataset", pa.string()),
    ("dataset_id", pa.int8()), ("intervention", pa.string()),
    ("n_codons", pa.int32()), ("n_replicas", pa.int8()),
    ("nb_nll_raw", pa.float64()), ("delta_nb_nll_raw", pa.float64()),
    ("consensus_rmse", pa.float64()), ("delta_consensus_rmse", pa.float64()),
    ("consensus_pcc", pa.float64()), ("delta_consensus_pcc", pa.float64()),
])


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_saved_file(saved: str, task_root: Path) -> Path:
    """Resolve a status-recorded artifact after copying a campaign directory."""
    original = Path(saved)
    if original.is_file():
        return original
    candidates = list(task_root.rglob(original.name))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Saved artifact {saved} is missing; found {len(candidates)} local candidates under {task_root}"
        )
    return candidates[0]


def _vector(row: dict[str, Any], key: str, n: int) -> np.ndarray:
    value = np.asarray(row[key], dtype=np.float64)
    if value.ndim != 1 or value.size != n or not np.isfinite(value).all():
        raise ValueError(f"Invalid {key} for {row['transcript_id']}: expected {n} finite positions")
    return value


def _pcc(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or np.var(a) == 0 or np.var(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def intervention_shape(
    L: np.ndarray, gamma: np.ndarray, other_gamma: np.ndarray,
    intervention: str, *, normalized_decoder: bool,
) -> np.ndarray:
    """Return the decoder shape with only the final correction intervened on."""
    if intervention == "correct":
        selected = gamma
    elif intervention == "gamma_one":
        selected = np.ones_like(gamma)
    elif intervention == "swapped":
        selected = other_gamma
    else:
        raise ValueError(f"Unknown intervention: {intervention}")
    shape = L * selected
    if normalized_decoder:
        shape = shape / float(shape.mean())
    if not np.isfinite(shape).all() or np.any(shape <= 0):
        raise ValueError("An intervention produced a nonpositive or nonfinite shape")
    return shape


def nb2_nll(y: np.ndarray, mu: np.ndarray, alpha: float) -> float:
    """Mean proper NB2 negative log likelihood over valid codons.

    Matches the model's r=1/alpha parameterization and its epsilon floor on
    log mean. The caller supplies a raw integer replica and its own scale.
    """
    if y.shape != mu.shape or y.ndim != 1 or y.size < 2:
        raise ValueError("NB2 input shapes must be equal nontrivial vectors")
    if not np.isfinite(y).all() or np.any(y < 0) or not np.equal(y, np.floor(y)).all():
        raise ValueError("NB2 targets must be finite nonnegative integer counts")
    if not np.isfinite(mu).all() or np.any(mu <= 0) or not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("NB2 parameters must be finite and positive")
    r = 1.0 / alpha
    z = np.log(np.maximum(mu, 1e-8)) + np.log(alpha)
    nll = (gammaln(r) + gammaln(y + 1.0) - gammaln(y + r)
           + r * np.logaddexp(0.0, z) + y * np.logaddexp(0.0, -z))
    return float(nll.mean())


def _load_test_counts(path: Path, test_ids: set[str]) -> dict[str, np.ndarray]:
    rows: dict[str, np.ndarray] = {}
    for row in iter_rows(path, ["id", "ribo", "ribo_cds_replicas", "replica_ids"], batch_size=32):
        tid = str(row["id"])
        if tid not in test_ids:
            continue
        if tid in rows:
            raise ValueError(f"Duplicate prepared count transcript {tid} in {path}")
        if row["replica_ids"] != ["rep1", "rep2"]:
            raise ValueError(f"Unexpected count replica IDs for {tid} in {path}")
        counts = np.asarray(row["ribo_cds_replicas"], dtype=np.float64)
        consensus = np.asarray(row["ribo"], dtype=np.float64)
        if counts.ndim != 2 or counts.shape[0] != 2 or counts.shape[1] != consensus.size:
            raise ValueError(f"Invalid count replica shape for {tid} in {path}")
        if np.any(counts < 0) or not np.isfinite(counts).all() or not np.equal(counts, np.floor(counts)).all():
            raise ValueError(f"Noninteger or invalid raw counts for {tid} in {path}")
        if not np.allclose(consensus, counts.mean(axis=0), rtol=0, atol=1e-6):
            raise ValueError(f"Saved count consensus does not equal raw-replica mean for {tid}")
        rows[tid] = counts
    if set(rows) != test_ids:
        raise ValueError(f"Prepared counts missing test IDs in {path}: {sorted(test_ids - set(rows))[:5]}")
    return rows


def _load_test_predictions(
    path: Path, test_ids: set[str], all_test_ids: set[str]
) -> dict[str, dict[int, dict[str, Any]]]:
    available = set(pq.read_schema(path).names)
    missing = set(PREDICTION_COLUMNS) - available
    if missing:
        raise KeyError(f"Prediction export lacks fields {sorted(missing)}: {path}")
    grouped: dict[str, dict[int, dict[str, Any]]] = {}
    for row in iter_rows(path, list(PREDICTION_COLUMNS), batch_size=32):
        tid = str(row["transcript_id"])
        if tid not in all_test_ids:
            raise ValueError(f"Prediction contains non-test transcript {tid}")
        if tid not in test_ids:
            continue
        dataset_id = int(row["dataset_id"])
        if dataset_id not in (0, 1):
            raise ValueError(f"Unexpected dataset ID {dataset_id} for {tid}")
        pair = grouped.setdefault(tid, {})
        if dataset_id in pair:
            raise ValueError(f"Duplicate prediction for {tid}, dataset {dataset_id}")
        pair[dataset_id] = row
    if set(grouped) != test_ids or any(set(pair) != {0, 1} for pair in grouped.values()):
        raise ValueError("Prediction export must have exactly two dataset rows per test transcript")
    return grouped


def _validate_pair(pair: dict[int, dict[str, Any]], counts: tuple[np.ndarray, np.ndarray],
                   alpha: float, normalized_decoder: bool, tid: str
                   ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray], int]:
    a, b = pair[0], pair[1]
    modeled_length = int(a["length"])
    n = modeled_length - 1
    if n < 2 or int(b["length"]) != modeled_length:
        raise ValueError(f"Invalid modeled length for {tid}")
    if a["mask"] != b["mask"] or a["codon_ids"] != b["codon_ids"]:
        raise ValueError(f"Dataset rows differ in codon coordinates/mask for {tid}")
    if (len(a["codon_ids"]) != modeled_length or len(a["mask"]) != modeled_length
            or not all(a["mask"]) or int(a["codon_ids"][-1]) not in STOP_CODON_IDS):
        raise ValueError(f"Expected one appended terminal stop for {tid}")
    L = _vector(a, "L_bio", modeled_length)
    if np.any(L <= 0) or abs(float(L.mean()) - 1.0) > 1e-4:
        raise ValueError(f"Shared profile is not positive and mean-one for {tid}")
    if not np.allclose(L, _vector(b, "L_bio", modeled_length), rtol=1e-6, atol=1e-6):
        raise ValueError(f"Shared profile depends on dataset at prediction for {tid}")
    gammas = (_vector(a, "gamma", modeled_length), _vector(b, "gamma", modeled_length))
    if any(np.any(gamma <= 0) for gamma in gammas):
        raise ValueError(f"Nonpositive correction for {tid}")
    # Equal-weight, two-dataset fixed-reference centering gives log gamma_A +
    # log gamma_B = 0 at each modeled codon. Swapping preserves this gauge.
    if np.max(np.abs(np.log(gammas[0]) + np.log(gammas[1]))) > 2e-4:
        raise ValueError(f"Equal-reference correction gauge is violated for {tid}")
    for dataset_id, row in pair.items():
        if counts[dataset_id].shape != (2, modeled_length):
            raise ValueError(f"Prepared count length does not have one appended stop for {tid}")
        if np.any(counts[dataset_id][:, -1] != 0):
            raise ValueError(f"Appended terminal stop has nonzero counts for {tid}")
        target = _vector(row, "target", modeled_length)
        if not np.allclose(target, counts[dataset_id].mean(axis=0), rtol=0, atol=1e-5):
            raise ValueError(f"Prediction/count position alignment failed for {tid}, dataset {dataset_id}")
        scale = float(row["scale_dt"])
        if not np.isclose(scale, target.mean(), rtol=1e-5, atol=1e-5):
            raise ValueError(f"Prediction scale differs from observed consensus mean for {tid}")
        shape = intervention_shape(L, gammas[dataset_id], gammas[1-dataset_id],
                                   "correct", normalized_decoder=normalized_decoder)
        if not np.allclose(shape, _vector(row, "normalized_shape", modeled_length), rtol=2e-4, atol=2e-5):
            raise ValueError(f"Algebraic decoder shape does not reproduce saved shape for {tid}")
        if not np.allclose(scale * shape, _vector(row, "mu", modeled_length), rtol=2e-4, atol=2e-5):
            raise ValueError(f"Algebraic decoder does not reproduce saved mean for {tid}")
        if not np.allclose(np.exp(_vector(row, "log_sigma", modeled_length)), alpha, rtol=2e-4, atol=2e-5):
            raise ValueError(f"Saved dispersion is not the fixed generator alpha for {tid}")
    return L, gammas, n


def _score_row(
    *, task: dict[str, Any], tid: str, dataset_id: int, row: dict[str, Any],
    replicas: np.ndarray, L: np.ndarray, gammas: tuple[np.ndarray, np.ndarray],
    alpha: float, normalized_decoder: bool, n_sense: int,
) -> list[dict[str, Any]]:
    target = np.asarray(row["target"], dtype=np.float64)
    if target.size != n_sense + 1 or target[-1] != 0:
        raise ValueError(f"Expected one zero-count terminal stop for {tid}")
    records = []
    for intervention in INTERVENTIONS:
        shape = intervention_shape(L, gammas[dataset_id], gammas[1-dataset_id],
                                   intervention, normalized_decoder=normalized_decoder)
        consensus_mu = float(row["scale_dt"]) * shape
        replica_scores = [
            nb2_nll(replica[:n_sense], max(float(replica.mean()), 1e-8) * shape[:n_sense], alpha)
            for replica in replicas
        ]
        records.append({
            "task_id": str(task["task_id"]), "regime": str(task["regime"]),
            "arm": str(task["arm"]), "transcript_id": tid,
            "dataset": DATASETS[dataset_id], "dataset_id": dataset_id,
            "intervention": intervention, "n_codons": n_sense, "n_replicas": 2,
            "nb_nll_raw": float(np.mean(replica_scores)),
            "consensus_rmse": float(np.sqrt(np.mean((consensus_mu[:n_sense] - target[:n_sense]) ** 2))),
            "consensus_pcc": _pcc(consensus_mu[:n_sense], target[:n_sense]),
        })
    correct = records[0]
    for record in records:
        for metric in ("nb_nll_raw", "consensus_rmse", "consensus_pcc"):
            record[f"delta_{metric}"] = record[metric] - correct[metric]
    return records


def _bootstrap_median(values: np.ndarray, *, seed: int, draws: int = 2000) -> tuple[float, float]:
    valid = values[np.isfinite(values)]
    if valid.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    medians = np.empty(draws, dtype=np.float64)
    for i in range(draws):
        medians[i] = np.median(valid[rng.integers(valid.size, size=valid.size)])
    return tuple(map(float, np.quantile(medians, [0.025, 0.975])))


def _write_summary(rows: list[dict[str, Any]], path: Path, seed: int) -> None:
    """Summarize after averaging the two datasets *within* each transcript."""
    by_key: dict[tuple[str, str, str], dict[str, list[dict[str, Any]]]] = {}
    for row in rows:
        key = (row["regime"], row["arm"], row["intervention"])
        by_key.setdefault(key, {}).setdefault(row["transcript_id"], []).append(row)
    fields = ("regime", "arm", "intervention", "metric", "n_transcripts",
              "n_valid", "median", "mean", "ci95_low", "ci95_high",
              "interval_unit", "interpretation")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for key, by_tid in sorted(by_key.items()):
            if any(len(pair) != 2 for pair in by_tid.values()):
                raise ValueError(f"Incomplete dataset pair in scalar results: {key}")
            for metric in ("nb_nll_raw", "delta_nb_nll_raw", "consensus_rmse",
                           "delta_consensus_rmse", "consensus_pcc", "delta_consensus_pcc"):
                values = np.asarray([
                    np.mean([row[metric] for row in pair])
                    for _, pair in sorted(by_tid.items())
                ], dtype=np.float64)
                valid = values[np.isfinite(values)]
                low, high = _bootstrap_median(valid, seed=seed)
                writer.writerow(dict(zip(("regime", "arm", "intervention"), key)) | {
                    "metric": metric, "n_transcripts": len(values), "n_valid": len(valid),
                    "median": float(np.median(valid)) if len(valid) else float("nan"),
                    "mean": float(np.mean(valid)) if len(valid) else float("nan"),
                    "ci95_low": low, "ci95_high": high,
                    "interval_unit": "whole transcript; both dataset rows together",
                    "interpretation": "conditional on one fitted model and test-derived scale",
                })


def _selected_tasks(plan: dict[str, Any], regimes: set[str] | None) -> list[dict[str, Any]]:
    tasks = [task for task in plan["tasks"] if task["arm"] in ARMS
             and (regimes is None or task["regime"] in regimes)]
    if regimes is not None and regimes - {task["regime"] for task in tasks}:
        raise ValueError(f"Unknown requested regimes: {sorted(regimes - {task['regime'] for task in tasks})}")
    return tasks


def analyze(
    run_root: Path, output_dir: Path, *, regimes: set[str] | None,
    require_complete: bool, max_transcripts: int | None, seed: int,
    dry_run: bool,
) -> dict[str, Any]:
    plan = _read_json(run_root / "experiment_manifest.json")
    split = _read_json(run_root / "transcript_split_manifest.json")
    if plan.get("study_id") != "synthetic_controlled_bias_v1" or plan.get("smoke_only"):
        raise ValueError("Expected a full prepared synthetic_controlled_bias_v1 campaign")
    if split.get("study_id") != plan["study_id"]:
        raise ValueError("Study/split manifest mismatch")
    all_test_ids = list(map(str, split["common_test_ids"]))
    if len(all_test_ids) != len(set(all_test_ids)):
        raise ValueError("Duplicate common-test transcript IDs")
    test_ids = sorted(all_test_ids)[:max_transcripts] if max_transcripts else all_test_ids
    if not test_ids:
        raise ValueError("Empty test cohort")
    selected = _selected_tasks(plan, regimes)
    available: list[tuple[dict[str, Any], Path, Path]] = []
    pending: list[str] = []
    for task in selected:
        root = run_root / "runs" / task["task_id"]
        status_path = root / "execution_status.json"
        if not status_path.is_file() or _read_json(status_path).get("status") != "complete":
            pending.append(task["task_id"])
            continue
        status = _read_json(status_path)
        prediction = _resolve_saved_file(str(status["test_count_predictions"]), root)
        checkpoint = _resolve_saved_file(str(status["best_val_checkpoint"]), root)
        available.append((task, prediction, checkpoint))
    print(f"Controlled synthetic tasks: {len(selected)} selected, {len(available)} complete, {len(pending)} pending")
    for task_id in pending:
        print(f"  pending: {task_id}")
    if require_complete and pending:
        raise RuntimeError("Requested full analysis but some fitted models are incomplete")
    if dry_run:
        return {"selected": len(selected), "complete": len(available), "pending": pending}
    if not available:
        raise RuntimeError("No selected full-model test exports exist yet; use --dry-run while jobs are pending")
    if output_dir.exists():
        raise FileExistsError(f"Analysis output already exists; choose a new --output-dir: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix=f".{output_dir.name}.", dir=output_dir.parent) as temporary:
        stage = Path(temporary)
        parquet_path = stage / "correction_intervention_per_pair.parquet"
        writer = pq.ParquetWriter(parquet_path, RESULT_SCHEMA, compression="zstd")
        buffer: list[dict[str, Any]] = []
        try:
            for task, prediction_path, _ in available:
                config = yaml.safe_load(
                    (run_root / "runs" / task["task_id"] / "config.yaml").read_text(encoding="utf-8")
                )
                model = config["model"]
                if (config["experiment"]["dataset"] != list(DATASETS)
                    or model["mean_correction"] != "learned"
                    or model["alpha_mode"] != "fixed"
                    or model["gamma_centering"]["mode"] != "fixed_reference"
                    or model["gamma_centering"]["reference"]["weighting"] != "equal"):
                    raise ValueError(f"Not the controlled two-dataset full model: {task['task_id']}")
                normalized_decoder = task["arm"] == "full_normalized"
                if bool(model["mass_conservation"]) != normalized_decoder:
                    raise ValueError(f"Decoder arm/config mismatch: {task['task_id']}")
                alpha = float(model["fixed_alpha"])
                if not np.isclose(alpha, float(plan["nb2_alpha"])):
                    raise ValueError(f"Fixed dispersion differs from generator: {task['task_id']}")
                predicted = _load_test_predictions(prediction_path, set(test_ids), set(all_test_ids))
                counts = tuple(_load_test_counts(
                    run_root / "data" / task["regime"] / f"{dataset}.parquet", set(test_ids)
                ) for dataset in DATASETS)
                for tid in test_ids:
                    pair = predicted[tid]
                    raw_pair = (counts[0][tid], counts[1][tid])
                    L, gammas, n_sense = _validate_pair(pair, raw_pair, alpha, normalized_decoder, tid)
                    for dataset_id in (0, 1):
                        new_rows = _score_row(
                            task=task, tid=tid, dataset_id=dataset_id, row=pair[dataset_id],
                            replicas=raw_pair[dataset_id], L=L, gammas=gammas,
                            alpha=alpha, normalized_decoder=normalized_decoder,
                            n_sense=n_sense,
                        )
                        all_rows.extend(new_rows)
                        buffer.extend(new_rows)
                        if len(buffer) >= 512:
                            writer.write_table(pa.Table.from_pylist(buffer, schema=RESULT_SCHEMA))
                            buffer.clear()
                print(f"  analyzed {task['task_id']}: {len(test_ids)} test transcripts")
            if buffer:
                writer.write_table(pa.Table.from_pylist(buffer, schema=RESULT_SCHEMA))
        finally:
            writer.close()
        _write_summary(all_rows, stage / "correction_intervention_summary.csv", seed)
        provenance = {
            "analysis": "inference-only two-dataset correction intervention",
            "run_root": str(run_root.resolve()), "selected_tasks": [t["task_id"] for t in selected],
            "analyzed_tasks": [t["task_id"] for t, _, _ in available], "pending_tasks": pending,
            "prediction_exports": {t["task_id"]: str(p) for t, p, _ in available},
            "best_validation_checkpoints": {t["task_id"]: str(c) for t, _, c in available},
            "n_test_transcripts": len(test_ids), "full_test_cohort_size": len(all_test_ids),
            "bootstrap_seed": seed, "bootstrap_resamples": 2000,
            "count_score": "proper NB2 NLL averaged over positions, then two raw replicas, then two datasets per transcript",
            "scale": "each raw replica's full-CDS observed mean; not a de novo count prediction",
            "position_support": "validate the model's appended stop and zero count, then score sense codons only",
            "mass_conservation": "reapply the fitted decoder's mass normalization after each intervention",
            "limitations": [
                "Post-hoc interventions do not modify the fitted sequence-only L_t.",
                "Intervals are conditional on the fitted model and this fixed transcript split.",
                "Only two datasets are present, so swapping has one derangement.",
            ],
        }
        (stage / "analysis_manifest.json").write_text(
            json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        shutil.move(str(stage), str(output_dir))
    return provenance


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True, help="Prepared controlled-bias campaign root")
    parser.add_argument("--output-dir", type=Path, help="New analysis directory; never overwrites existing output")
    parser.add_argument("--regimes", nargs="+", help="Optional subset of bias regimes")
    parser.add_argument("--require-complete", action="store_true", help="Fail if any selected model is unfinished")
    parser.add_argument("--max-transcripts", type=int, help="Deterministic first-N-ID smoke test")
    parser.add_argument("--seed", type=int, default=42, help="Whole-transcript bootstrap seed")
    parser.add_argument("--dry-run", action="store_true", help="Inspect completion without reading profiles")
    args = parser.parse_args()
    if args.max_transcripts is not None and args.max_transcripts <= 0:
        parser.error("--max-transcripts must be positive")
    root = args.run_root.resolve()
    default_name = (f"posthoc_correction_interventions_smoke{args.max_transcripts}"
                    if args.max_transcripts else "posthoc_correction_interventions")
    analyze(root, args.output_dir or root / default_name,
            regimes=set(args.regimes) if args.regimes else None,
            require_complete=args.require_complete,
            max_transcripts=args.max_transcripts, seed=args.seed, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
