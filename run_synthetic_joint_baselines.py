#!/usr/bin/env python3
"""Prepare and run matched joint/independent controls on frozen synthetic counts.

No training code used by an already-prepared campaign is edited. The
``joint_ungauged`` arm uses the same two trainable branches and full objective
as normalized RiboUnmix, but disables the cross-dataset correction gauge. Its
dataset-specific shape is the prediction; its internal sequence-only branch
is not treated as an identifiable shared profile. The two ``independent``
arms train the shared sequence predictor on only one dataset each. Their
test shapes can be aggregated geometrically after both fits are complete.

This is a capacity-matched ungauged *two-branch* joint baseline. It is not a
single-backbone direct predictor; that architectural alternative remains a
separate possible follow-up.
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

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from analyses.analyze_synthetic_input_data import iter_rows
from run_synthetic_controlled_bias import DATASETS, _hash_file
from run_synthetic_loss_ablation import validate_source_config

ROOT = Path(__file__).resolve().parent
DEFAULT_DESIGN = ROOT / "config/experiment_designs/synthetic_joint_baselines.yaml"
ARMS = ("joint_ungauged", "independent_A", "independent_B")
SHAPE_SCHEMA = pa.schema([
    ("transcript_id", pa.string()), ("dataset_id", pa.int8()),
    ("length", pa.int32()), ("mask", pa.list_(pa.bool_())),
    ("codon_ids", pa.list_(pa.int32())), ("shape", pa.list_(pa.float32())),
    ("task_id", pa.string()),
])
CODE_PATHS = (
    "run_synthetic_joint_baselines.py", "main_ribounmix_synthetic.py",
    "main_ribounmix_multidataset.py", "Models/RiboUnmixLightningModule.py",
    "Models/RiboUnmix/RiboUnmix.py",
    "Dataloaders/RiboUnmixMultiDataset/RiboUnmixMultiDatasetDataModule.py",
    "Dataloaders/RiboUnmixMultiDataset/RiboUnmixMultiDataset.py",
)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_design(path: Path) -> dict[str, Any]:
    design = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (not isinstance(design, dict)
            or design.get("study_id") != "synthetic_joint_baselines_v1"
            or design.get("selection_metric") != "val_loss"
            or list(design.get("arms", [])) != list(ARMS)):
        raise ValueError("Expected the frozen synthetic_joint_baselines_v1 design")
    regimes = list(map(str, design.get("regimes", [])))
    if not regimes or len(regimes) != len(set(regimes)):
        raise ValueError("Baseline regimes must be nonempty and unique")
    return design


def baseline_config(source: dict[str, Any], *, task_id: str, task_root: Path,
                    split_manifest: Path, arm: str) -> dict[str, Any]:
    """Clone the controlled full-objective config and change only the arm."""
    if arm not in ARMS:
        raise ValueError(f"Unknown baseline arm: {arm}")
    cfg = copy.deepcopy(source)
    cfg["name"] = task_id
    cfg["experiment"].update(from_checkpoint=False, train=True, predict=True)
    if arm == "joint_ungauged":
        selected = list(DATASETS)
        cfg["model"]["mean_correction"] = "learned"
        cfg["model"]["mass_conservation"] = True
        cfg["data"]["train_sampling_strategy"] = "transcript_grouped_multidataset_pairs"
        cfg["data"]["minimum_positive_datasets_per_transcript"] = 2
    else:
        selected = [DATASETS[0 if arm == "independent_A" else 1]]
        cfg["model"]["mean_correction"] = "unity"
        cfg["model"]["mass_conservation"] = True
        cfg["data"]["train_sampling_strategy"] = "transcript_grouped_pairs"
        cfg["data"]["minimum_positive_datasets_per_transcript"] = 1
    # Disabled centering makes the joint arm a direct dataset-conditioned
    # predictor F(sequence,d). The independent arms use gamma=1 exactly.
    cfg["model"]["gamma_centering"]["mode"] = "disabled"
    cfg["model"]["gamma_centering"]["dataset_constant_scale_gauge"] = "disabled"
    cfg["experiment"]["dataset"] = selected
    cfg["split"]["master_dataset_universe"] = selected
    cfg["split"]["external_manifest"] = str(split_manifest)
    cfg["split"]["external_panel_name"] = task_id
    cfg["prediction"].update(checkpoint_variants=["best_val_loss"],
                              sequence_only_shared_profile=False)
    for key, folder in (("checkpoints", "checkpoints"),
                        ("logs", "logs"), ("results", "predictions")):
        cfg["paths"][key] = str(task_root / folder)
    return cfg


def build_plan(source_root: Path, output_root: Path, design_path: Path
               ) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
    design = load_design(design_path)
    source_path = source_root / "experiment_manifest.json"
    if not source_path.is_file():
        raise FileNotFoundError(
            f"SOURCE_ROOT is not a prepared controlled campaign: {source_root}. "
            "Use the exact OUTPUT_ROOT printed by the successful "
            "prepare_synthetic_controlled_bias.slurm job; do not use an example path."
        )
    source = _read_json(source_path)
    if source.get("study_id") != "synthetic_controlled_bias_v1" or source.get("smoke_only"):
        raise ValueError("Source must be a full prepared controlled-bias campaign")
    split_path = source_root / "transcript_split_manifest.json"
    split = _read_json(split_path)
    train_ids = list(split["panel_train_eligible_ids"][source["tasks"][0]["task_id"]])
    val_ids = list(split["common_validation_ids"])
    test_ids = list(split["common_test_ids"])
    if any(not ids or len(ids) != len(set(ids)) for ids in (train_ids, val_ids, test_ids)):
        raise ValueError("Source split has empty or duplicated folds")
    if set(train_ids) & set(val_ids) or set(train_ids) & set(test_ids) or set(val_ids) & set(test_ids):
        raise ValueError("Source transcript folds overlap")
    source_tasks = {task["regime"]: task for task in source["tasks"] if task["arm"] == "full_original"}
    if set(design["regimes"]) - set(source_tasks):
        raise ValueError("A requested regime lacks a controlled full-original source config")
    # Do not change the shared training code while the source jobs are queued.
    for name, digest in source["code_sha256"].items():
        if _hash_file(ROOT / name) != digest:
            raise ValueError(f"Prepared controlled campaign has a different shared code hash: {name}")
    input_sha = {str(source_path): _hash_file(source_path),
                 str(split_path): _hash_file(split_path),
                 str(design_path): _hash_file(design_path)}
    tasks: list[dict[str, Any]] = []
    configs: dict[str, str] = {}
    panels: dict[str, list[str]] = {}
    train_by_panel: dict[str, list[str]] = {}
    new_split_path = output_root / "transcript_split_manifest.json"
    for regime in design["regimes"]:
        source_task = source_tasks[regime]
        config_path = source_root / "runs" / source_task["task_id"] / "config.yaml"
        if _hash_file(config_path) != source["config_sha256"][source_task["task_id"]]:
            raise ValueError(f"Source config changed: {config_path}")
        source_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        validate_source_config(source_cfg, source_task, int(source["training_seed"]),
                               float(source["nb2_alpha"]))
        if (source_cfg["split"]["external_manifest"] != str(split_path)
                or source_cfg["split"]["external_panel_name"] != source_task["task_id"]):
            raise ValueError(f"Source task uses another transcript split: {source_task['task_id']}")
        input_sha[str(config_path)] = _hash_file(config_path)
        for encoding in source_cfg["paths"]["encodings"].values():
            input_sha[str(encoding)] = _hash_file(Path(encoding))
        if split["panel_train_eligible_ids"][source_task["task_id"]] != train_ids:
            raise ValueError("Source regimes do not share the same training IDs")
        for dataset in DATASETS:
            data_path = source_root / "data" / regime / f"{dataset}.parquet"
            relative = str(data_path.relative_to(source_root))
            if _hash_file(data_path) != source["generated_data_sha256"][relative]:
                raise ValueError(f"Prepared counts changed: {data_path}")
            if source_cfg["dataset_config"]["dataset_path"][dataset] != str(data_path):
                raise ValueError(f"Source task points to other counts: {source_task['task_id']}/{dataset}")
            input_sha[str(data_path)] = source["generated_data_sha256"][relative]
        for arm in ARMS:
            task_id = f"synthetic_baseline_{regime}_{arm}_seed{source['training_seed']}"
            task_root = output_root / "runs" / task_id
            cfg = baseline_config(source_cfg, task_id=task_id, task_root=task_root,
                                  split_manifest=new_split_path, arm=arm)
            selected = list(cfg["experiment"]["dataset"])
            panels[task_id] = selected
            train_by_panel[task_id] = train_ids
            content = yaml.safe_dump(cfg, sort_keys=False)
            configs[task_id] = content
            tasks.append({
                "index": len(tasks), "task_id": task_id, "regime": regime,
                "arm": arm, "selected_datasets": selected,
                "config": str(task_root / "config.yaml"), "root": str(task_root),
                "config_sha256": hashlib.sha256(content.encode()).hexdigest(),
                "command": ["python", "-u", str(ROOT / "main_ribounmix_synthetic.py"),
                            f"--config-path={task_root}", "--config-name=config",
                            f"hydra.run.dir={task_root / 'hydra'}", "hydra.job.chdir=false"],
            })
    new_split = {
        "manifest_version": 1, "study_id": design["study_id"],
        "panels": panels, "panel_train_eligible_ids": train_by_panel,
        "common_validation_ids": val_ids, "common_test_ids": test_ids,
        "fold_id_hashes": split["fold_id_hashes"],
    }
    code_sha = {name: _hash_file(ROOT / name) for name in CODE_PATHS}
    plan = {
        "study_id": design["study_id"], "source_root": str(source_root),
        "output_root": str(output_root), "source_manifest_sha256": input_sha[str(source_path)],
        "source_split_sha256": input_sha[str(split_path)],
        "source_training_seed": int(source["training_seed"]),
        "nb2_alpha": float(source["nb2_alpha"]),
        "selection_metric": "val_loss", "input_sha256": input_sha,
        "code_sha256": code_sha, "tasks": tasks,
        "comparison": "joint_ungauged versus controlled full_normalized; independent A/B aggregate versus both",
        "limitations": [
            "The ungauged joint predictor retains two branches and an implicit additive log-score parameterization.",
            "Its internal L branch is not identifiable and must not be scored as a biological profile.",
            "Independent A/B models together use two fitted networks; report their total parameters and runtime.",
            "One training seed does not estimate optimization-initialization variability.",
        ],
    }
    return plan, configs, new_split


def prepare(source_root: Path, output_root: Path, design_path: Path, *, dry_run: bool
            ) -> dict[str, Any]:
    plan, configs, split = build_plan(source_root, output_root, design_path)
    print(f"Matched baseline tasks: {len(plan['tasks'])}; same prepared counts and one test cohort")
    for task in plan["tasks"]:
        print(f"[{task['index']:02d}] {task['task_id']}: {task['selected_datasets']}")
    if dry_run:
        return plan
    manifest = output_root / "experiment_manifest.json"
    if output_root.exists():
        if _read_json(manifest) != plan:
            raise ValueError("Existing baseline design differs; use a new output root")
        for task in plan["tasks"]:
            if _hash_file(Path(task["config"])) != task["config_sha256"]:
                raise ValueError(f"Baseline config changed: {task['config']}")
        print(f"Prepared baseline campaign already exists: {output_root}")
        return plan
    output_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output_root.name}.prepare_", dir=output_root.parent) as temporary:
        stage = Path(temporary)
        for task in plan["tasks"]:
            relative = Path("runs") / task["task_id"] / "config.yaml"
            path = stage / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(configs[task["task_id"]], encoding="utf-8")
        _write_json(stage / "transcript_split_manifest.json", split)
        _write_json(stage / "experiment_manifest.json", plan)
        shutil.move(str(stage), str(output_root))
    print(f"Prepared immutable baseline campaign: {output_root}")
    return plan


def export_test_shapes(prediction_path: Path, output_path: Path,
                       expected_ids: list[str], task_id: str, arm: str) -> int:
    """Export direct dataset shapes, not the ungauged model's internal L."""
    columns = ("transcript_id", "dataset_id", "length", "mask", "codon_ids",
               "normalized_shape", "L_bio")
    if not set(columns).issubset(pq.read_schema(prediction_path).names):
        raise ValueError(f"Prediction schema lacks direct-shape columns: {prediction_path}")
    selected = [0, 1] if arm == "joint_ungauged" else [0 if arm == "independent_A" else 1]
    expected = set(expected_ids)
    if len(expected) != len(expected_ids):
        raise ValueError("Test IDs contain duplicates")
    seen: set[tuple[str, int]] = set()
    rows: list[dict[str, Any]] = []
    shared_support: dict[str, tuple[int, list[bool], list[int]]] = {}
    for row in iter_rows(prediction_path, columns, batch_size=32):
        tid, dataset_id = str(row["transcript_id"]), int(row["dataset_id"])
        if tid not in expected or dataset_id not in selected or (tid, dataset_id) in seen:
            raise ValueError(f"Unexpected/duplicate baseline prediction: {tid}/{dataset_id}")
        seen.add((tid, dataset_id))
        n = int(row["length"])
        mask = list(map(bool, row["mask"]))
        codon_ids = list(map(int, row["codon_ids"]))
        if n < 2 or mask != [True] * n or len(codon_ids) != n:
            raise ValueError(f"Invalid modeled support for {tid}/{dataset_id}")
        support = (n, mask, codon_ids)
        if tid in shared_support and support != shared_support[tid]:
            raise ValueError(f"Dataset codon support differs for {tid}")
        shared_support[tid] = support
        key = "normalized_shape" if arm == "joint_ungauged" else "L_bio"
        shape = np.asarray(row[key], dtype=np.float64)
        if shape.shape != (n,) or not np.isfinite(shape).all() or np.any(shape <= 0):
            raise ValueError(f"Invalid positive baseline shape for {tid}/{dataset_id}")
        if abs(float(shape.mean()) - 1) > 2e-4:
            raise ValueError(f"Baseline dataset output is not mean-one for {tid}/{dataset_id}")
        rows.append({"transcript_id": tid, "dataset_id": dataset_id, "length": n,
                     "mask": mask, "codon_ids": codon_ids,
                     "shape": shape.astype(np.float32).tolist(), "task_id": task_id})
    if seen != {(tid, d) for tid in expected for d in selected}:
        raise ValueError(f"Baseline predictions do not cover the complete test cohort for {task_id}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=SHAPE_SCHEMA), output_path, compression="zstd")
    return len(rows)


def run_task(output_root: Path, index: int, *, resume: bool) -> None:
    plan = _read_json(output_root / "experiment_manifest.json")
    if plan.get("study_id") != "synthetic_joint_baselines_v1":
        raise ValueError("Incorrect baseline campaign")
    if not 0 <= index < len(plan["tasks"]):
        raise IndexError(f"Task index must be 0..{len(plan['tasks']) - 1}")
    task = plan["tasks"][index]
    if _hash_file(Path(task["config"])) != task["config_sha256"]:
        raise ValueError("Baseline configuration changed after preparation")
    for name, digest in plan["code_sha256"].items():
        if _hash_file(ROOT / name) != digest:
            raise ValueError(f"Training code changed after baseline preparation: {name}")
    for path, digest in plan["input_sha256"].items():
        if _hash_file(Path(path)) != digest:
            raise ValueError(f"Source input changed after baseline preparation: {path}")
    root = output_root / "runs" / task["task_id"]
    with (root / "execution.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Task is already running: {task['task_id']}") from exc
        _run_locked(plan, task, output_root, resume=resume)


def _run_locked(plan: dict[str, Any], task: dict[str, Any], output_root: Path,
                *, resume: bool) -> None:
    root = output_root / "runs" / task["task_id"]
    status_path = root / "execution_status.json"
    previous = _read_json(status_path) if status_path.is_file() else None
    if previous and previous.get("status") == "complete":
        if not resume:
            raise FileExistsError(f"Task is complete; use --resume-task to skip: {task['task_id']}")
        if all(Path(previous[key]).is_file() for key in ("checkpoint", "test_predictions", "test_shapes")):
            print(f"[skip complete] {task['task_id']}")
            return
        raise FileNotFoundError(f"Completed baseline task lost an output: {task['task_id']}")
    checkpoints = list((root / "checkpoints").rglob("*.ckpt"))
    if not resume and (previous or checkpoints):
        raise FileExistsError(f"Earlier attempt exists; use --resume-task: {task['task_id']}")
    last = list((root / "checkpoints").rglob("last.ckpt"))
    if len(last) > 1 or (resume and (previous or checkpoints) and not last):
        raise RuntimeError("Exact full-state continuation requires exactly one last.ckpt")
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expose exactly one BF16-capable GPU; this baseline does not use DDP")
    command = [sys.executable, *task["command"][1:]]
    if last:
        command.extend(("experiment.from_checkpoint=true", "+experiment.resume_training_state=true",
                        f"+experiment.resume_checkpoint_path={last[0]}"))
    attempt = 1 if previous is None else int(previous["attempt_index"]) + 1
    log = root / ("train.log" if attempt == 1 else f"train_resume_{attempt:02d}.log")
    state = {"status": "running", "task_id": task["task_id"], "attempt_index": attempt,
             "command": command, "log": str(log), "started_at": datetime.now(timezone.utc).isoformat(),
             "gpu": torch.cuda.get_device_name(0)}
    _write_json(status_path, state)
    try:
        with log.open("w", encoding="utf-8") as stream:
            result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
        checkpoints = list((root / "checkpoints").rglob("val-loss-*.ckpt"))
        predictions = list((root / "predictions").rglob("predictions_main_test_best_val_loss_*.parquet"))
        if result.returncode != 0 or len(checkpoints) != 1 or len(predictions) != 1:
            raise RuntimeError(f"Training exited {result.returncode}; best checkpoints={len(checkpoints)}, "
                               f"test predictions={len(predictions)}; inspect {log}")
        test_ids = _read_json(output_root / "transcript_split_manifest.json")["common_test_ids"]
        shapes = root / "test_dataset_shapes.parquet"
        export_test_shapes(predictions[0], shapes, test_ids, task["task_id"], task["arm"])
        state.update(status="complete", checkpoint=str(checkpoints[0]),
                     test_predictions=str(predictions[0]), test_shapes=str(shapes))
    except BaseException as exc:
        state.update(status="failed_or_interrupted", error=str(exc))
        raise
    finally:
        state["ended_at"] = datetime.now(timezone.utc).isoformat()
        _write_json(status_path, state)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--run-task", type=int, metavar="INDEX")
    action.add_argument("--resume-task", type=int, metavar="INDEX")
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
