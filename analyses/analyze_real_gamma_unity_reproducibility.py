#!/usr/bin/env python3
"""Audit the completed real-data gamma=1 four-panel experiment.

This analysis reuses validated scalar panel-pair metrics; it never loads a
RiboUnmix model or retrains. The primary unit is one held-out transcript: its
six panel-pair measurements are summarized together before bootstrapping.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "results/four_panel_stability_seed42"
DEFAULT_SOURCE = ROOT / "analyses/artifacts/real_data/four_panel_stability"
DEFAULT_OUTPUT = ROOT / "results/real_gamma_unity_reproducibility_seed42"
DESIGN = ROOT / "config/experiment_designs/panels_equal_seed42_20260906_114323.json"
ARMS = ("equal", "shared_only")
METRICS = ("PCC", "RMSE", "peak_Jaccard")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def ordered_ids_sha256(ids: list[str]) -> str:
    encoded = json.dumps(ids, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def audit_design(run_root: Path, source_dir: Path) -> tuple[list[str], list[str], float]:
    plan = read_json(run_root / "experiment_manifest.json")
    source_manifest = read_json(source_dir / "analysis_manifest.json")
    if source_manifest["experiment_manifest_sha256"] != sha256(run_root / "experiment_manifest.json"):
        raise ValueError("Scalar analysis is not from this experiment manifest")
    split = read_json(run_root / "inputs/split.json")
    identity = read_json(DESIGN)["design_identity"]
    for fold in ("common_validation_ids", "common_test_ids"):
        ids = split[fold]
        fingerprint = identity[fold]
        if (len(ids) != fingerprint["count"]
                or ordered_ids_sha256(ids) != fingerprint["ordered_ids_sha256"]):
            raise ValueError(f"{fold} differs from the original fixed panel design")
    for panel, fingerprint in identity["panel_train_eligible_ids"].items():
        ids = split["panel_train_eligible_ids"][panel]
        if (len(ids) != fingerprint["count"]
                or ordered_ids_sha256(ids) != fingerprint["ordered_ids_sha256"]):
            raise ValueError(f"Training fold differs from the original design: {panel}")
    if set(split["common_validation_ids"]) & set(split["common_test_ids"]):
        raise ValueError("Validation and test transcript IDs overlap")
    tasks = {(task["panel_id"], task["arm"]): task for task in plan["tasks"]}
    panels = sorted(plan["panels"])
    if len(panels) != 4:
        raise ValueError("Expected four source-disjoint panels")
    maximum_gamma_deviation = 0.0
    for panel in panels:
        learned = tasks[(panel, "equal")]
        unity = tasks[(panel, "shared_only")]
        configs = []
        for task in (learned, unity):
            path = run_root / "configs" / f"{task['run_id']}.yaml"
            if sha256(path) != task["config_sha256"]:
                raise ValueError(f"Frozen task config changed: {path}")
            state = read_json(run_root / task["directory"] / "execution_status.json")
            if state.get("status") != "completed" or state.get("config_sha256") != task["config_sha256"]:
                raise ValueError(f"Task not completed under its frozen config: {task['run_id']}")
            configs.append(yaml.safe_load(path.read_text(encoding="utf-8")))
        full, no_gamma = configs
        expected = copy.deepcopy(full)
        expected["name"] = no_gamma["name"]
        expected["model"]["mean_correction"] = "unity"
        for key in ("checkpoints", "logs", "results"):
            expected["paths"][key] = no_gamma["paths"][key]
        expected["orchestrator"]["arm"] = no_gamma["orchestrator"]["arm"]
        expected["orchestrator"]["task_contract_sha256"] = no_gamma["orchestrator"]["task_contract_sha256"]
        if (full["model"]["mean_correction"] != "learned"
                or full["model"]["alpha_mode"] != "learned"
                or full["model"]["mass_conservation"] is not False
                or expected != no_gamma):
            raise ValueError(f"Gamma=1 is not a matched fresh-training ablation: {panel}")
        for arm in ARMS:
            if plan["source_folds"][panel]["test_ids"] != split["common_test_ids"]:
                raise ValueError(f"Task {panel}/{arm} uses another test fold")
        prediction_root = run_root / unity["directory"] / "predictions"
        exports = list(prediction_root.rglob("predictions_main_test_best_val_loss_*.parquet"))
        if len(exports) != 1:
            raise ValueError(f"Expected one gamma=1 test export in {prediction_root}")
        seen: set[str] = set()
        for batch in pq.ParquetFile(exports[0]).iter_batches(
            batch_size=16, columns=["transcript_id", "gamma", "mask"]
        ):
            for row in batch.to_pylist():
                transcript = str(row["transcript_id"])
                if transcript in seen:
                    raise ValueError(f"Duplicate gamma=1 prediction: {transcript}")
                seen.add(transcript)
                gamma = np.asarray(row["gamma"], dtype=np.float64)
                mask = np.asarray(row["mask"], dtype=bool)
                if gamma.shape != mask.shape or not np.isfinite(gamma[mask]).all():
                    raise ValueError(f"Invalid gamma/mask values: {panel}/{transcript}")
                maximum_gamma_deviation = max(
                    maximum_gamma_deviation,
                    float(np.max(np.abs(gamma[mask] - 1.0))),
                )
        if seen != set(split["common_test_ids"]):
            raise ValueError(f"Gamma=1 export has a different test cohort: {panel}")
    if maximum_gamma_deviation > 1e-6:
        raise ValueError(f"Gamma=1 export deviates from unity: {maximum_gamma_deviation}")
    return panels, split["common_test_ids"], maximum_gamma_deviation


def bootstrap_median(values: np.ndarray, *, draws: int, seed: int) -> tuple[float, float, float]:
    if not np.isfinite(values).all() or len(values) == 0:
        raise ValueError("A matched summary contains undefined values")
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(values), size=(draws, len(values)))
    medians = np.median(values[indices], axis=1)
    return (
        float(np.median(values)),
        float(np.quantile(medians, 0.025)),
        float(np.quantile(medians, 0.975)),
    )


def analyze(run_root: Path, source_dir: Path, output_dir: Path, *, draws: int, seed: int) -> None:
    if draws < 100:
        raise ValueError("Use at least 100 seeded transcript-bootstrap draws")
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}")
    panels, test_ids, gamma_deviation = audit_design(run_root, source_dir)
    expected_pairs = {(a, b) for i, a in enumerate(panels) for b in panels[i + 1:]}
    rows = pd.read_csv(source_dir / "transcript_agreement.csv")
    rows = rows.loc[rows.kind.eq("cross_panel") & rows.arm.isin(ARMS)].copy()
    if rows.duplicated(["arm", "panel_a", "panel_b", "transcript_id"]).any():
        raise ValueError("Duplicate transcript/panel-pair metric row")
    observed_pairs = set(zip(rows.panel_a, rows.panel_b))
    if observed_pairs != expected_pairs:
        raise ValueError(f"Panel pairs differ from the four-panel design: {observed_pairs ^ expected_pairs}")
    if set(rows.transcript_id) != set(test_ids):
        raise ValueError("Scalar table does not contain the exact fixed test cohort")
    expected_rows = len(ARMS) * len(expected_pairs) * len(test_ids)
    if len(rows) != expected_rows:
        raise ValueError(f"Expected {expected_rows} arm/pair/transcript rows, found {len(rows)}")
    if (rows.reason != "ok").any() or not np.isfinite(rows[list(METRICS)].to_numpy(float)).all():
        raise ValueError("Undefined or invalid pair metrics need an explicit eligible-cohort analysis")

    table = rows.pivot(index="transcript_id", columns=["arm", "panel_a", "panel_b"], values=list(METRICS))
    table = table.loc[test_ids]
    summaries: list[dict] = []
    per_transcript = pd.DataFrame({"transcript_id": test_ids})
    for metric in METRICS:
        full_columns = [column for column in table.columns if column[0] == metric and column[1] == "equal"]
        unity_columns = [column for column in table.columns if column[0] == metric and column[1] == "shared_only"]
        if len(full_columns) != 6 or len(unity_columns) != 6:
            raise ValueError(f"Missing panel-pair columns for {metric}")
        full = np.median(table[full_columns].to_numpy(float), axis=1)
        unity = np.median(table[unity_columns].to_numpy(float), axis=1)
        improvement = (unity - full) if metric == "RMSE" else (full - unity)
        per_transcript[f"equal_{metric}"] = full
        per_transcript[f"gamma1_{metric}"] = unity
        per_transcript[f"improvement_{metric}"] = improvement
        for label, values in (("equal", full), ("gamma1", unity), ("paired_improvement", improvement)):
            estimate, low, high = bootstrap_median(
                values, draws=draws,
                seed=seed + int.from_bytes(hashlib.sha256(f"{metric}/{label}".encode()).digest()[:4], "little"),
            )
            summaries.append({
                "metric": metric, "statistic": label, "n_transcripts": len(values),
                "median": estimate, "ci95_low": low, "ci95_high": high,
                "unit": "transcript median across six panel pairs",
            })
    variance = pd.read_csv(source_dir / "profile_variance.csv")
    variance = variance.loc[variance.arm.isin(ARMS)]
    if len(variance) != len(ARMS) * len(panels) * len(test_ids):
        raise ValueError("Incomplete profile-variance audit")
    variance_summary = variance.groupby("arm", sort=True).agg(
        n_profiles=("variance", "size"),
        median_variance=("variance", "median"),
        near_constant_profiles=("near_constant", "sum"),
    ).reset_index()
    validation = pd.read_csv(source_dir / "validation_fit.csv")
    validation = validation.loc[validation.arm.isin(ARMS)]
    if len(validation) != len(ARMS) * len(panels):
        raise ValueError("Expected one logged validation-fit row per panel and arm")
    validation_rows = []
    for panel in panels:
        pair = validation.loc[validation.panel_id.eq(panel)].set_index("arm")
        if set(pair.index) != set(ARMS):
            raise ValueError(f"Missing matched validation-fit arm: {panel}")
        validation_rows.append({
            "panel_id": panel,
            "equal_selected_val_loss": float(pair.loc["equal", "selected_val_loss"]),
            "gamma1_selected_val_loss": float(pair.loc["shared_only", "selected_val_loss"]),
            "equal_selected_val_mu_pcc": float(pair.loc["equal", "selected_val_mu_pcc"]),
            "gamma1_selected_val_mu_pcc": float(pair.loc["shared_only", "selected_val_mu_pcc"]),
            "equal_selected_val_replica_nll": float(pair.loc["equal", "selected_val_replica_nll"]),
            "gamma1_selected_val_replica_nll": float(pair.loc["shared_only", "selected_val_replica_nll"]),
        })

    output_dir.mkdir(parents=True)
    per_transcript.to_csv(output_dir / "per_transcript_six_pair_metrics.csv", index=False)
    pd.DataFrame(summaries).to_csv(output_dir / "paired_summary.csv", index=False)
    variance_summary.to_csv(output_dir / "profile_structure_summary.csv", index=False)
    pd.DataFrame(validation_rows).to_csv(output_dir / "validation_fit_comparison.csv", index=False)
    provenance = {
        "run_manifest_sha256": sha256(run_root / "experiment_manifest.json"),
        "source_scalar_sha256": sha256(source_dir / "transcript_agreement.csv"),
        "script_sha256": sha256(Path(__file__)),
        "n_test_transcripts": len(test_ids), "n_panel_pairs": 6,
        "maximum_gamma_deviation_from_one": gamma_deviation,
        "bootstrap_draws": draws, "bootstrap_seed": seed,
        "bootstrap_unit": "transcript; gene IDs were unavailable in the saved source tables",
        "scope": "conditional on eight completed single-seed fits and this panel assignment; six panel pairs are not independent experiments",
        "limitation": "Cross-panel agreement and profile variance are not biological ground-truth accuracy. Test-count reconstruction is not scored by this analysis; the separate saved validation-fit table is selection-dependent.",
    }
    (output_dir / "analysis_manifest.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(pd.DataFrame(summaries).to_string(index=False))
    print(f"Output: {output_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--source-analysis", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    analyze(
        args.run_root.expanduser().resolve(),
        args.source_analysis.expanduser().resolve(),
        args.output_dir.expanduser().resolve(),
        draws=args.bootstrap_draws, seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
