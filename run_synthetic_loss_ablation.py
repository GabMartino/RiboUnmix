#!/usr/bin/env python3
"""Prepare and run matched loss ablations on a prepared controlled-bias study.

No synthetic data are regenerated. One array task trains one full-correction,
mass-free model on one GPU. The four optimized objectives differ only in their
two correlation coefficients; all use the same raw-NB2 validation criterion
for checkpointing, scheduling, and early stopping.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import yaml

from run_synthetic_controlled_bias import (
    DATASETS,
    _export_L_from_multidataset_prediction,
    _hash_file,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_DESIGN = ROOT / "config/experiment_designs/synthetic_loss_ablation.yaml"
ARMS = ("nb_only", "nb_raw", "nb_vst", "full")
CODE_PATHS = (
    "run_synthetic_loss_ablation.py",
    "run_synthetic_controlled_bias.py",
    "main_ribounmix_synthetic.py",
    "main_ribounmix_multidataset.py",
    "Models/RiboUnmixLightningModule.py",
    "Models/RiboUnmix/RiboUnmix.py",
    "Dataloaders/RiboUnmixMultiDataset/RiboUnmixMultiDatasetDataModule.py",
    "Dataloaders/RiboUnmixMultiDataset/RiboUnmixMultiDataset.py",
)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_design(path: Path) -> dict[str, Any]:
    design = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(design, dict) or design.get("study_id") != "synthetic_loss_ablation":
        raise ValueError("Expected synthetic_loss_ablation design")
    regimes = design.get("regimes")
    if not isinstance(regimes, list) or not regimes or len(regimes) != len(set(regimes)):
        raise ValueError("Design regimes must be a nonempty, unique list")
    if set(design.get("arms", {})) != set(ARMS):
        raise ValueError(f"Expected exactly the four loss arms {ARMS}")
    for arm, coefficients in design["arms"].items():
        if set(coefficients) != {"raw_pcc", "vst_pcc"}:
            raise ValueError(f"Incomplete loss coefficients for {arm}")
        if any(float(value) < 0 for value in coefficients.values()):
            raise ValueError(f"Negative loss coefficient for {arm}")
    if design["selection_metric"] != "val_nb_nll_raw":
        raise ValueError("This comparison requires common val_nb_nll_raw selection")
    return design


def validate_source_config(
    cfg: dict[str, Any], source_task: dict[str, Any], seed: int,
    expected_alpha: float = 0.1,
) -> None:
    """Require the controlled full-model configuration, not an arbitrary fit."""
    loss = cfg["loss"]
    model = cfg["model"]
    checks = {
        "same_task": cfg["name"] == source_task["task_id"],
        "full_original_arm": source_task["arm"] == "full_original",
        "two_datasets": cfg["experiment"]["dataset"] == list(DATASETS),
        "fixed_seed": int(cfg["experiment"]["seed"]) == seed,
        "learned_gamma": model["mean_correction"] == "learned",
        "mass_free": model["mass_conservation"] is False,
        "fixed_alpha": model["alpha_mode"] == "fixed",
        "alpha_matches_generator": float(model["fixed_alpha"]) == expected_alpha,
        "fixed_reference": model["gamma_centering"]["mode"] == "fixed_reference",
        "equal_reference": model["gamma_centering"]["reference"]["weighting"] == "equal",
        "complete_reference": model["gamma_centering"]["reference"]["dataset_names"] is None,
        "ordinary_fixed_alpha_nb": loss["experiment_mode"] == "fixed_alpha",
        "raw_nb_weight_one": float(loss["replica_nb_weight"]) == 1.0,
        "original_raw_coefficient": float(loss["consensus_raw_pcc_weight"]) == 0.5,
        "original_vst_coefficient": float(loss["consensus_nb_vst_pcc_weight"]) == 0.5,
        "no_gamma_penalty": float(loss["gamma_reg_weight"]) == 0.0,
        "no_mean_reweighting": float(loss["nb_mean_gradient_beta"]) == 0.0,
        "transcript_balanced": loss["sample_reduction"] == "transcript_balanced",
    }
    if not all(checks.values()):
        raise ValueError(f"Source task is not the controlled full-model arm: {checks}")


def ablated_config(
    source: dict[str, Any], *, task_id: str, task_root: Path,
    source_task_id: str, design: dict[str, Any], arm: str,
) -> dict[str, Any]:
    """Clone one source config; change only loss, selection, and task identity/I-O."""
    cfg = copy.deepcopy(source)
    cfg["name"] = task_id
    cfg["experiment"].update(from_checkpoint=False, train=True, predict=True)
    cfg["split"]["external_panel_name"] = source_task_id
    cfg["loss"]["consensus_raw_pcc_weight"] = float(design["arms"][arm]["raw_pcc"])
    cfg["loss"]["consensus_nb_vst_pcc_weight"] = float(design["arms"][arm]["vst_pcc"])
    cfg["optim"]["scheduler"].update(monitor="val_nb_nll_raw", mode="min")
    cfg["callbacks"]["best_validation_monitor"] = "val_nb_nll_raw"
    cfg["callbacks"]["save_best_pcc_checkpoint"] = False
    cfg["prediction"]["checkpoint_variants"] = ["best_val_loss"]
    for key, folder in (("checkpoints", "checkpoints"), ("logs", "logs"), ("results", "predictions")):
        cfg["paths"][key] = str(task_root / folder)
    return cfg


def build_plan(source_root: Path, output_root: Path, design_path: Path) -> tuple[dict[str, Any], dict[str, str]]:
    design = load_design(design_path)
    source_path = source_root / "experiment_manifest.json"
    source = _read_json(source_path)
    if source.get("study_id") != "synthetic_controlled_bias_v1" or source.get("smoke_only"):
        raise ValueError("Source must be a full prepared synthetic_controlled_bias_v1 campaign")
    for name, digest in source["code_sha256"].items():
        if _hash_file(ROOT / name) != digest:
            raise ValueError(f"Prepared controlled campaign has a different shared code hash: {name}")
    split_path = source_root / "transcript_split_manifest.json"
    split = _read_json(split_path)
    test_ids = list(split["common_test_ids"])
    val_ids = list(split["common_validation_ids"])
    if not test_ids or not val_ids or set(test_ids) & set(val_ids):
        raise ValueError("Source common test/validation folds are empty or overlap")
    task_by_regime = {
        task["regime"]: task for task in source["tasks"]
        if task["arm"] == "full_original"
    }
    if any(regime not in task_by_regime for regime in design["regimes"]):
        raise ValueError("Requested regime lacks a full_original source configuration")
    input_hashes = {
        str(source_path): _hash_file(source_path),
        str(split_path): _hash_file(split_path),
        str(design_path): _hash_file(design_path),
    }
    sequence_path = Path(source["source_paths"]["sequences"])
    sequence_hash = _hash_file(sequence_path)
    if sequence_hash != source["source_sha256"]["sequences"]:
        raise ValueError("Prepared master sequence table changed")
    input_hashes[str(sequence_path)] = sequence_hash
    configs: dict[str, str] = {}
    tasks: list[dict[str, Any]] = []
    for regime in design["regimes"]:
        source_task = task_by_regime[regime]
        source_config_path = Path(source_task["config"])
        if _hash_file(source_config_path) != source["config_sha256"][source_task["task_id"]]:
            raise ValueError(f"Source config changed: {source_config_path}")
        source_config = yaml.safe_load(source_config_path.read_text(encoding="utf-8"))
        validate_source_config(
            source_config, source_task, int(source["training_seed"]),
            float(source["nb2_alpha"]),
        )
        if source_config["split"]["external_manifest"] != str(split_path):
            raise ValueError("Source configuration points to a different transcript split")
        if split["panels"].get(source_task["task_id"]) != list(DATASETS):
            raise ValueError("Source split panel has different dataset identities")
        train_ids = split["panel_train_eligible_ids"][source_task["task_id"]]
        if not train_ids or set(train_ids) & (set(val_ids) | set(test_ids)):
            raise ValueError("Source training fold overlaps a held-out fold")
        input_hashes[str(source_config_path)] = _hash_file(source_config_path)
        if source_config["paths"]["sequences_path"] != str(sequence_path):
            raise ValueError("Source config uses another master sequence table")
        for encoding in source_config["paths"]["encodings"].values():
            encoding_path = Path(encoding)
            input_hashes[str(encoding_path)] = _hash_file(encoding_path)
        for dataset in DATASETS:
            relative = f"data/{regime}/{dataset}.parquet"
            data_path = source_root / relative
            if _hash_file(data_path) != source["generated_data_sha256"][relative]:
                raise ValueError(f"Prepared count data changed: {data_path}")
            if source_config["dataset_config"]["dataset_path"][dataset] != str(data_path):
                raise ValueError(f"Source config uses another count file: {dataset}")
            input_hashes[str(data_path)] = source["generated_data_sha256"][relative]
        for arm in ARMS:
            task_id = f"synthetic_loss_{regime}_{arm}_seed{source['training_seed']}"
            task_root = output_root / "runs" / task_id
            cfg = ablated_config(
                source_config, task_id=task_id, task_root=task_root,
                source_task_id=source_task["task_id"], design=design, arm=arm,
            )
            content = yaml.safe_dump(cfg, sort_keys=False)
            configs[task_id] = content
            tasks.append({
                "index": len(tasks), "task_id": task_id, "regime": regime,
                "loss_arm": arm, "source_panel": source_task["task_id"],
                "config": str(task_root / "config.yaml"), "root": str(task_root),
                "config_sha256": hashlib.sha256(content.encode()).hexdigest(),
                "command": ["python", "-u", str(ROOT / "main_ribounmix_synthetic.py"),
                            f"--config-path={task_root}", "--config-name=config",
                            f"hydra.run.dir={task_root / 'hydra'}", "hydra.job.chdir=false"],
                "train_count": len(train_ids), "validation_count": len(val_ids),
                "test_count": len(test_ids),
            })
    code_hashes = {name: _hash_file(ROOT / name) for name in CODE_PATHS}
    plan = {
        "study_id": design["study_id"], "source_root": str(source_root),
        "output_root": str(output_root), "selection_metric": "val_nb_nll_raw",
        "selection_semantics": "ordinary NB2 NLL, fixed transcript-balanced and length-tempered reduction",
        "checkpoint_variant_label": "best_val_loss is the production export tag; selection is val_nb_nll_raw",
        "source_training_seed": int(source["training_seed"]),
        "split_sha256": input_hashes[str(split_path)],
        "input_sha256": input_hashes, "code_sha256": code_hashes,
        "tasks": tasks,
        "limitations": [
            "One initialization: no across-seed uncertainty is estimated.",
            "This ablation estimates the effect of objective terms, not the effect of changing the model architecture.",
            "The validation selection score is a common working NB2 score; the learned S is observation-dependent.",
        ],
    }
    return plan, configs


def prepare(source_root: Path, output_root: Path, design_path: Path, *, dry_run: bool) -> dict[str, Any]:
    plan, configs = build_plan(source_root, output_root, design_path)
    for task in plan["tasks"]:
        print(f"[{task['index']:02d}] {task['task_id']} train/val/test="
              f"{task['train_count']}/{task['validation_count']}/{task['test_count']}")
        print("    " + " ".join(task["command"]))
    print(f"Common checkpoint criterion: {plan['selection_metric']}; "
          f"{len(plan['tasks'])} fresh single-GPU trainings")
    if dry_run:
        return plan
    manifest = output_root / "experiment_manifest.json"
    if output_root.exists():
        if _read_json(manifest) != plan:
            raise ValueError("Existing loss-ablation design differs; use a new output root")
        for task in plan["tasks"]:
            path = Path(task["config"])
            if not path.is_file() or _hash_file(path) != task["config_sha256"]:
                raise ValueError(f"Prepared config missing or changed: {path}")
        print(f"Prepared design already exists: {output_root}")
        return plan
    output_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output_root.name}.prepare_", dir=output_root.parent) as tmp:
        stage = Path(tmp)
        for task in plan["tasks"]:
            path = stage / "runs" / task["task_id"] / "config.yaml"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(configs[task["task_id"]], encoding="utf-8")
        _write_json(stage / "experiment_manifest.json", plan)
        shutil.move(str(stage), str(output_root))
    print(f"Prepared immutable loss ablation: {output_root}")
    return plan


def run_task(output_root: Path, index: int, *, resume: bool) -> None:
    plan = _read_json(output_root / "experiment_manifest.json")
    if plan["study_id"] != "synthetic_loss_ablation":
        raise ValueError("Incorrect run manifest")
    tasks = plan["tasks"]
    if not 0 <= index < len(tasks):
        raise IndexError(f"Task index must be 0..{len(tasks)-1}")
    task = tasks[index]
    task_root = Path(task["root"])
    if _hash_file(Path(task["config"])) != task["config_sha256"]:
        raise ValueError("Task configuration changed after preparation")
    for name, digest in plan["code_sha256"].items():
        if _hash_file(ROOT / name) != digest:
            raise ValueError(f"Training code changed after preparation: {name}")
    for name, digest in plan["input_sha256"].items():
        if _hash_file(Path(name)) != digest:
            raise ValueError(f"Source input changed after preparation: {name}")
    with (task_root / "execution.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Task already running: {task['task_id']}") from exc
        _run_locked(plan, task, resume=resume)


def _run_locked(plan: dict[str, Any], task: dict[str, Any], *, resume: bool) -> None:
    root = Path(task["root"])
    status_path = root / "execution_status.json"
    previous = _read_json(status_path) if status_path.exists() else None
    if previous and previous.get("status") == "complete":
        if not resume:
            raise FileExistsError(f"Completed task already exists: {root}")
        if all(Path(previous[key]).is_file() for key in
               ("checkpoint", "test_predictions", "common_test_L_profiles")):
            print(f"[skip complete] {task['task_id']}")
            return
        raise FileNotFoundError(f"Completed task lost an output: {root}")
    checkpoints = list((root / "checkpoints").rglob("*.ckpt"))
    if (previous or checkpoints) and not resume:
        raise FileExistsError(f"Task has an earlier attempt; use --resume-task: {root}")
    last = list((root / "checkpoints").rglob("last.ckpt"))
    if len(last) > 1 or (resume and (previous or checkpoints) and not last):
        raise RuntimeError("Exact full-state resume requires exactly one last.ckpt")
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA GPU per task; DDP is not used")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The fixed bf16-mixed configuration requires BF16 support")
    command = [sys.executable, *task["command"][1:]]
    if last:
        command.extend(("experiment.from_checkpoint=true", "+experiment.resume_training_state=true",
                        f"+experiment.resume_checkpoint_path={last[0]}"))
    attempt = 1 if previous is None else int(previous["attempt_index"]) + 1
    log = root / ("train.log" if attempt == 1 else f"train_resume_{attempt:02d}.log")
    state = {"status": "running", "task_id": task["task_id"], "attempt_index": attempt,
             "selection_metric": plan["selection_metric"], "command": command,
             "log": str(log), "started_at": datetime.now(timezone.utc).isoformat(),
             "gpu": torch.cuda.get_device_name(0)}
    _write_json(status_path, state)
    try:
        with log.open("w", encoding="utf-8") as handle:
            completed = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=False)
        candidates = list((root / "checkpoints").rglob("val-nb-*.ckpt"))
        predictions = list((root / "predictions").rglob("predictions_main_test_best_val_loss_*.parquet"))
        prediction_manifests = list(
            (root / "predictions").rglob("prediction_checkpoint_manifest.json")
        )
        if (completed.returncode or len(candidates) != 1 or len(predictions) != 1
                or len(prediction_manifests) != 1):
            raise RuntimeError(
                f"Training exited {completed.returncode}; NB-selected checkpoints={len(candidates)}, "
                f"test predictions={len(predictions)}, prediction manifests="
                f"{len(prediction_manifests)}; see {log}"
            )
        selected = _read_json(prediction_manifests[0])["best_val_loss"]
        if (selected.get("checkpoint_selection_monitor") != "val_nb_nll_raw"
                or selected.get("checkpoint_path") != str(candidates[0])
                or selected.get("output_path") != str(predictions[0])):
            raise ValueError("Prediction did not use the NB2-selected validation checkpoint")
        split = _read_json(Path(plan["source_root"]) / "transcript_split_manifest.json")
        shared = root / "common_test_L_profiles.parquet"
        _export_L_from_multidataset_prediction(
            predictions[0], shared, split["common_test_ids"], task["task_id"]
        )
        state.update(status="complete", checkpoint=str(candidates[0]),
                     test_predictions=str(predictions[0]), common_test_L_profiles=str(shared))
    except BaseException as exc:
        state.update(status="failed_or_interrupted", error=str(exc))
        raise
    finally:
        state["ended_at"] = datetime.now(timezone.utc).isoformat()
        _write_json(status_path, state)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True,
                        help="Full prepared synthetic_controlled_bias_v1 campaign")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Read-only contract and task preview")
    mode.add_argument("--prepare", action="store_true", help="Write frozen configs; no GPU work")
    mode.add_argument("--run-task", type=int, metavar="INDEX")
    mode.add_argument("--resume-task", type=int, metavar="INDEX")
    args = parser.parse_args(argv)
    source_root = args.source_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    design_path = args.design.expanduser().resolve()
    if args.dry_run or args.prepare:
        prepare(source_root, output_root, design_path, dry_run=args.dry_run)
    else:
        run_task(output_root, args.run_task if args.run_task is not None else args.resume_task,
                 resume=args.resume_task is not None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
