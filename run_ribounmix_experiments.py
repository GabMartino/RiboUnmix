#!/usr/bin/env python3
"""Prepare/run versioned v2 experiments while preserving all v1 artifacts."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import numpy as np
from omegaconf import OmegaConf
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from run_synthetic_capture_bias import depth_name, file_hash, load_K
from run_synthetic_capture_experiments import DATA_SCHEMA, convert_counts, frozen_folds, panel_definitions, trim_sequences
from Utils.ribounmix_data import balanced_log_bias, control_features, structured_capture
from Utils.synthetic_capture_features import capture_effects, fragment_features, mean_one, sample_nb2, stable_seed

ROOT = Path(__file__).resolve().parent
DEFAULT_DESIGN = ROOT / "config/experiment_designs/ribounmix_experiments.yaml"
DEFAULT_ROOT = ROOT / "results/ribounmix_seed42"
CONTROL_PANELS = {"balanced_capture": ["v2_balanced_positive", "v2_balanced_negative"],
                  "shared_separated": [f"v2_shared_separated_{i}" for i in range(4)],
                  "shared_overlap": [f"v2_shared_overlap_{i}" for i in range(4)]}


def resolve(value):
    path = Path(value).expanduser()
    return (ROOT / path if not path.is_absolute() else path).resolve()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def load_training_config(path):
    settings = yaml.safe_load(Path(path).read_text())
    parent = settings.pop("base_config", None)
    base = yaml.safe_load(resolve(parent).read_text()) if parent else {}
    base.pop("defaults", None)
    return OmegaConf.to_container(OmegaConf.merge(base, settings), resolve=True)


def task_config(base, design, root, task, encoding):
    cfg = copy.deepcopy(base)
    cfg["name"] = task["task_id"]
    cfg["experiment"].update(seed=42, dataset=task["datasets"])
    cfg["dataset_config"] = {"dataset_path": {name: str(root / "data" / depth_name(task["depth"]) / f"{name}.parquet") for name in task["datasets"]}}
    cfg["paths"]["sequences_path"] = str(root / "sequences.parquet")
    for key, path in cfg["paths"]["encodings"].items():
        cfg["paths"]["encodings"][key] = str(root / "dataset_encoding.yaml") if key == "datasets" else str(resolve(path))
    for key, folder in (("checkpoints", "checkpoints"), ("logs", "logs"), ("results", "predictions")):
        cfg["paths"][key] = str(Path(task["root"]) / folder)
    cfg["split"].update(master_dataset_universe=task["datasets"])
    cfg["model"]["dataset_bias_params"]["num_datasets"] = len(encoding)
    cfg["model"]["gamma_centering"]["mode"] = "fixed_reference"
    cfg["model"]["gamma_centering"]["reference"].update(dataset_names=None, weighting="equal", quality_rank_power=0.0, minimum_datasets=2)
    arm, panel = task["arm"], task["panel"]
    v2 = cfg["model"]["v2"]
    v2["correction_mode"] = "known_capture" if arm == "known_capture" else "unity" if arm in {"gamma_unity", "predicted_unity"} else "learned"
    v2["amplitude_mode"] = "observed_mean_normalized" if arm == "normalized_reference" else "predicted" if arm.startswith("predicted_") else "profiled_nb"
    if panel.startswith("shared_"):
        v2.update(biological_architecture="linear_features", relative_architecture="linear_features",
                  shared_technical=arm == "shared_gamma" or task["stage"] == "loss")
        if arm == "known_capture":
            v2["shared_technical"] = False
    cfg["model"]["mean_correction"] = "unity" if v2["correction_mode"] == "unity" else "learned"
    cfg["loss"].update(consensus_raw_pcc_weight=0.5 if arm in {"raw_pcc", "both_pcc"} else 0.0,
                      consensus_nb_vst_pcc_weight=0.5 if arm in {"vst_pcc", "both_pcc"} else 0.0)
    if arm == "learned_alpha":
        cfg["model"]["alpha_mode"] = "learned"
        cfg["model"]["dataset_bias_params"]["dataset_log_sigma_submodule_params"]["init_log_sigma"] = math.log(0.1)
        cfg["loss"]["experiment_mode"] = "standard_nb"
    cfg["data"].update(num_workers=design.get("num_workers", 2), max_cds_codons=4000)
    # Keep the same 32 transcript groups in one logical optimizer batch for
    # every panel. Execution chunks may cap activation memory but never shrink
    # the transcript batch or split a transcript's dataset panel.
    cfg["data"]["batch_size"] = 32
    cfg["trainer"].update(max_epochs=design["max_epochs"], accumulate_grad_batches=1)
    cfg["v2_data"].update(depth=task["depth"], panel=panel, support=design["support"],
        folds_path=str(root / "folds.json"), capture_design=str(root / "capture_design.yaml"),
        capture_coefficients=str(root / "capture_coefficients.json"))
    return cfg


def build_plan(design, root, stages, depths):
    capture = resolve(design["inputs"]["capture_root"])
    design_file = (
        capture / "capture_design.yaml"
        if (capture / "capture_design.yaml").is_file()
        else (capture / "design.yaml" if (capture / "design.yaml").is_file() else ROOT / "config/experiment_designs/synthetic_capture_bias.yaml")
    )
    generator = yaml.safe_load(design_file.read_text())
    panels = panel_definitions(generator) | CONTROL_PANELS
    selected = list(design["stages"]) if stages == "all" else stages.split(",")
    if set(selected) - set(design["stages"]):
        raise ValueError("Unknown experiment stage")
    tasks = []
    for stage in selected:
        for panel in design["stages"][stage]["panels"]:
            for depth in depths:
                for arm in design["stages"][stage]["arms"]:
                    task_id = f"v2_{panel}_{depth_name(depth)}_{arm}_seed42"
                    # NB-only arms shared by multiple stages refer to one fit.
                    if any(t["task_id"] == task_id for t in tasks):
                        task_id = f"{task_id}_{stage}"
                    tasks.append({"index": len(tasks), "task_id": task_id, "stage": stage,
                                  "panel": panel, "depth": float(depth), "arm": arm,
                                  "datasets": panels[panel], "root": str(root / "runs" / task_id)})
    encoding = {name: i for i, name in enumerate(sorted({n for task in tasks for n in task["datasets"]}))}
    return tasks, encoding, generator


def expected_panel(panel, codons, k, generator, coefficients):
    if panel == "balanced_capture":
        _, technical, features = control_features(codons, generator)
        u = balanced_log_bias(technical, features["complete_fragment_mask"])
        capture = np.exp(np.stack((u, -u)) - 2.0)
    elif panel.startswith("shared_"):
        bio, technical, features = control_features(codons, generator, overlap=panel == "shared_overlap")
        k = mean_one(np.exp(bio @ np.array([0.6, -0.35])))
        capture = structured_capture(technical, features["complete_fragment_mask"])[0]
    else:
        features = fragment_features(codons, generator)
        captures = [capture_effects(features, mechanism, generator, coefficients)[0] for mechanism in generator["mechanisms"]]
        if panel == "all_sixteen":
            capture = np.concatenate(captures)
        else:
            idx = [m["name"] for m in generator["mechanisms"]].index(panel)
            capture = captures[idx]
    shapes = mean_one(k * capture)
    return k, capture, shapes, features["complete_fragment_mask"]


def prepare(design_path, root, stages="all", depths=None, smoke_transcripts=None, dry_run=False, max_epochs=None, support=None):
    design = yaml.safe_load(Path(design_path).read_text())
    if design["study_id"] != "ribounmix_synthetic_experiments" or design["training_seed"] != 42:
        raise ValueError("Unexpected v2 study or training seed")
    if max_epochs is not None:
        design["max_epochs"] = max_epochs
    if support is not None:
        design["support"] = support
    depths = design["depths"] if depths is None else depths
    if not depths or any(not np.isfinite(d) or d <= 0 for d in depths):
        raise ValueError("Depths must be finite positive values")
    tasks, encoding, generator = build_plan(design, root, stages, depths)
    if any(t["panel"].startswith("shared_") for t in tasks):
        raise ValueError("This historical plan contains retired shared-s controls. Existing outputs "
                         "are retained, but new relative-only experiments must use "
                         "run_ribounmix_tasep_quality.py and its separate result root.")
    if design["support"] == "full" and any(t["panel"].startswith("shared_") for t in tasks):
        raise ValueError("Structured shared controls are defined on complete positions; full-support sensitivity is available for oracle, balanced, scale and predicted_amplitude stages")
    for task in tasks:
        print(f"[{task['index']:02d}] {task['stage']} | {task['panel']} | C={task['depth']} | {task['arm']}", flush=True)
    if dry_run:
        return {"tasks": tasks, "encoding": encoding}
    if root.exists():
        raise FileExistsError(f"Prepared v2 root exists: {root}; use --status/--run-task")
    inputs = {key: resolve(value) for key, value in design["inputs"].items()}
    capture_root = inputs["capture_root"]
    source_manifest = read_json(capture_root / "manifest.json")
    if not source_manifest.get("complete") or source_manifest.get("smoke_only"):
        raise ValueError("Need the completed original capture generation")
    if set(depths) - set(source_manifest["depths"]):
        raise ValueError("Requested depth missing from source capture generation")
    coefficients = read_json(capture_root / "bias_profile/coefficients.json")
    frozen_sources = [(capture_root / "design.yaml", source_manifest["source_sha256"]["design"]),
                      (capture_root / "bias_profile/coefficients.json", source_manifest["output_sha256"]["bias_profile/coefficients.json"]),
                      (ROOT / "Utils/synthetic_capture_features.py", source_manifest["source_sha256"]["features"])]
    if any(file_hash(path) != expected for path, expected in frozen_sources):
        raise ValueError("Generating capture definitions differ from the saved source generation")
    print("[v2 prepare] loading fixed folds and the existing K", flush=True)
    base = load_training_config(inputs["training_config"])
    folds = frozen_folds(inputs["split"], smoke_transcripts=smoke_transcripts)
    K = load_K(resolve(generator["inputs"]["kinetics"]))
    excluded = {fold: [tid for tid in ids if len(K[tid]) <= 11] for fold, ids in folds.items()}
    folds = {fold: [tid for tid in ids if tid not in set(excluded[fold])] for fold, ids in folds.items()}
    if any(not ids for ids in folds.values()):
        raise ValueError("Complete-fragment eligibility emptied a fold")
    ids = set().union(*map(set, folds.values()))
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{root.name}-", dir=root.parent) as temp:
        stage = Path(temp)
        # The existing adapter verifies terminal handling, feature lengths and gene disjointness.
        genes, _ = trim_sequences(inputs["sequences"], inputs["gene_map"], K, folds, base, stage / "sequences.parquet", 4000)
        codons = {}
        for batch in pq.ParquetFile(stage / "sequences.parquet").iter_batches(columns=["transcript_id", "codons"]):
            for row in batch.to_pylist():
                codons[row["transcript_id"]] = row["codons"]
        write_json(stage / "folds.json", folds)
        write_json(stage / "capture_coefficients.json", coefficients)
        (stage / "capture_design.yaml").write_text(yaml.safe_dump(generator, sort_keys=False))
        (stage / "dataset_encoding.yaml").write_text(yaml.safe_dump(encoding, sort_keys=False))
        original = {name for name in encoding if name not in sum(CONTROL_PANELS.values(), [])}
        count_checks = {}
        for depth in depths:
            for name in sorted(original):
                print(f"[v2 prepare] converting exact saved replicas: {name}, C={depth}", flush=True)
                source = capture_root / depth_name(depth) / f"{name}_psite_counts_{depth_name(depth)}.parquet"
                rel = str(source.relative_to(capture_root))
                if file_hash(source) != source_manifest["output_sha256"][rel]:
                    raise ValueError(f"Saved source counts changed: {source}")
                count_checks[f"{depth}/{name}"] = convert_counts(source, stage / "data" / depth_name(depth) / f"{name}.parquet", ids, K)
            print(f"[v2 prepare] preserved original count replicas at C={depth}", flush=True)
        requested_controls = {t["panel"] for t in tasks} & set(CONTROL_PANELS)
        audits = {}
        for panel in sorted(requested_controls):
            gram = np.zeros((4, 4))
            arithmetic_errors = []
            geometric_errors = []
            for tid in folds["train"]:
                b, t, f = control_features(codons[tid], generator, overlap=panel == "shared_overlap")
                valid = f["complete_fragment_mask"]
                X = np.concatenate((b[valid] - b[valid].mean(0), t[valid] - t[valid].mean(0)), axis=1)
                gram += X.T @ X
                if panel == "balanced_capture":
                    k, c, h, _ = expected_panel(panel, codons[tid], K[tid], generator, coefficients)
                    reference = mean_one(k[valid])
                    arithmetic = mean_one(h[:, valid].mean(0))
                    geometric = mean_one(np.exp(np.log(h[:, valid]).mean(0)))
                    arithmetic_errors.append(float(np.sqrt(np.mean((arithmetic - reference)**2))))
                    geometric_errors.append(float(np.max(np.abs(geometric - reference))))
            eigen = np.linalg.eigvalsh(gram)
            rank = int(np.sum(eigen > max(eigen.max(), 1) * 1e-10))
            if panel == "shared_separated" and rank != 4:
                raise ValueError("Planted separated features do not have joint rank four")
            if panel == "shared_overlap" and rank >= 4:
                raise ValueError("The intended overlap negative control is not rank deficient")
            audits[panel] = {"training_joint_rank": rank, "columns": 4,
                             "gram_eigenvalues": eigen.tolist(), "uses_test_for_feature_selection": False}
            if panel == "balanced_capture":
                if max(geometric_errors) > 1e-10 or np.median(arithmetic_errors) < 1e-6:
                    raise ValueError("Balanced control must select K geometrically while leaving arithmetic distortion")
                audits[panel].update(training_arithmetic_K_rmse_median=float(np.median(arithmetic_errors)),
                                     training_geometric_K_max_error=float(max(geometric_errors)))
            for depth in depths:
                paths = [stage / "data" / depth_name(depth) / f"{name}.parquet" for name in CONTROL_PANELS[panel]]
                for path in paths:
                    path.parent.mkdir(parents=True, exist_ok=True)
                writers = [pq.ParquetWriter(path, DATA_SCHEMA, compression="zstd") for path in paths]
                buffers = [[] for _ in writers]
                try:
                    for tid in sorted(ids):
                        _, _, shapes, _ = expected_panel(panel, codons[tid], K[tid], generator, coefficients)
                        for j, (name, shape) in enumerate(zip(CONTROL_PANELS[panel], shapes)):
                            replicas = [sample_nb2(depth * shape, 0.1, stable_seed(42, "ribounmix", panel, depth, tid, j, r)) for r in (0, 1)]
                            buffers[j].append({"id": tid, "ribo": ((replicas[0].astype(float) + replicas[1]) / 2).tolist(),
                                "ribo_cds_replicas": [r.tolist() for r in replicas], "replica_ids": ["rep1", "rep2"], "weight": 1.0})
                            if len(buffers[j]) == 64:
                                writers[j].write_table(pa.Table.from_pylist(buffers[j], schema=DATA_SCHEMA))
                                buffers[j] = []
                    for writer, buffer in zip(writers, buffers):
                        if buffer:
                            writer.write_table(pa.Table.from_pylist(buffer, schema=DATA_SCHEMA))
                finally:
                    for writer in writers:
                        writer.close()
            print(f"[v2 prepare] {panel}: training joint feature rank {rank}/4", flush=True)
        oracle_dir = stage / "oracles"
        oracle_dir.mkdir()
        codon_encoding = yaml.safe_load(resolve(base["paths"]["encodings"]["codon"]).read_text())
        for panel in sorted({t["panel"] for t in tasks}):
            rows = []
            for tid in folds["test"]:
                k, c, h, complete = expected_panel(panel, codons[tid], K[tid], generator, coefficients)
                support = complete if design["support"] == "complete_fragments" else np.ones(len(k), dtype=bool)
                centered = np.log(c) - np.log(c[:, support]).mean(1, keepdims=True)
                common = centered.mean(0)
                reference = mean_one(k * np.exp(common))
                rows.append({"transcript_id": tid, "gene_id": genes[tid], "K": k.tolist(), "H": reference.tolist(),
                             "codon_ids": [codon_encoding[x] for x in codons[tid]], "profile_mask": support.tolist(),
                             "captures": c.tolist(), "log_gamma_relative": (centered - common).tolist(),
                             "log_gamma_shared": common.tolist(), "expected_shapes": h.tolist()})
            pq.write_table(pa.Table.from_pylist(rows), oracle_dir / f"{panel}.parquet", compression="zstd")
        for task in tasks:
            task["config"] = str(Path(task["root"]) / "config.yaml")
            cfg = task_config(base, design, root, task, encoding)
            if smoke_transcripts:
                cfg["model"]["biological_params"].update(hidden_size=8, num_layers=1)
                cfg["model"]["dataset_bias_params"].update(context_gru_hidden_size=8, context_gru_num_layers=1)
                cfg["data"]["num_workers"] = 0
                cfg["trainer"]["accumulate_grad_batches"] = 1
            path = stage / Path(task["config"]).relative_to(root)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        scientific_inputs = [Path(design_path), inputs["training_config"], inputs["split"], capture_root / "manifest.json", capture_root / "design.yaml", capture_root / "bias_profile/coefficients.json"]
        code_paths = [ROOT / "main_ribounmix_tasep.py", Path(__file__), ROOT / "Models/RiboUnmixLightningModule.py", ROOT / "Utils/ribounmix_data.py", *sorted((ROOT / "Models/RiboUnmix").rglob("*.py")),
                      *sorted((ROOT / "Models/utils").glob("*.py")),
                      *sorted((ROOT / "Dataloaders/RiboUnmixMultiDataset").glob("*.py")), ROOT / "main_ribounmix_multidataset.py", ROOT / "Utils/synthetic_capture_features.py"]
        manifest = {"study_id": design["study_id"], "model_version": "RiboUnmix", "tasks": tasks,
                    "design": design, "encoding": encoding, "smoke_only": smoke_transcripts is not None,
                    "split_sizes": {k: len(v) for k, v in folds.items()}, "excluded_no_complete_fragments": excluded,
                    "feature_audits": audits, "count_preservation": count_checks,
                    "input_sha256": {str(p): file_hash(p) for p in scientific_inputs},
                    "code_sha256_at_preparation": {str(p.relative_to(ROOT)): file_hash(p) for p in code_paths},
                    "prepared_at": datetime.now(timezone.utc).isoformat(),
                    "limitations": ["One seed; constructed capture parameters; no empirical realism claim.",
                        "Known capture is an oracle. Shared-overlap control is deliberately unidentified.",
                        "Profiled amplitudes condition on calibration counts; cross-replica scores use the other replica."]}
        write_json(stage / "experiment_manifest.json", manifest)
        stage.rename(root)
    print(f"[v2 ready] {len(tasks)} tasks -> {root}", flush=True)
    return manifest


def run_task(root, index, *, cpu=False, allow_smoke=False):
    manifest = read_json(root / "experiment_manifest.json")
    if manifest["model_version"] not in {"RiboUnmix", "RiboUnmixv2Model"}:
        raise ValueError("Not a canonical RiboUnmix campaign")
    if manifest["smoke_only"] and not allow_smoke:
        raise ValueError("Smoke preparation requires explicit --allow-smoke; it is not a scientific fit")
    task = manifest["tasks"][index]
    folder = Path(task["root"])
    with (folder / "execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status_path = folder / "execution_status.json"
        previous = read_json(status_path) if status_path.exists() else {}
        if previous.get("status") == "complete":
            outputs = previous.get("output_sha256", {})
            if not outputs or any(not Path(p).is_file() or file_hash(Path(p)) != h for p, h in outputs.items()):
                raise ValueError("Completed v2 outputs are missing or changed")
            print(f"[v2 skip complete] {task['task_id']}", flush=True)
            return
        command = [sys.executable, "-u", str(ROOT / "main_ribounmix_tasep.py"), "--config", task["config"]]
        last = folder / "checkpoints/last.ckpt"
        if last.exists():
            command += ["--resume", str(last)]
        if cpu:
            command.append("--cpu")
        if manifest["smoke_only"]:
            command.append("--smoke")
        state = {"status": "running", "task_id": task["task_id"], "command": command,
                 "scientific_fit": not manifest["smoke_only"], "started_at": datetime.now(timezone.utc).isoformat(),
                 "config_sha256": file_hash(Path(task["config"])),
                 "code_sha256_at_execution": {p: file_hash(ROOT / p) for p in manifest.get("code_sha256_at_preparation", {})}}
        if previous and previous.get("config_sha256") != state["config_sha256"]:
            raise ValueError("Attempted task configuration changed; use a separate campaign root")
        if last.exists() and previous.get("code_sha256_at_execution") != state["code_sha256_at_execution"]:
            raise ValueError("Resuming a checkpoint requires the same v2 computation code")
        write_json(status_path, state)
        child = None
        def interrupted(signum, frame):
            raise KeyboardInterrupt(f"Interrupted by signal {signum}")
        previous_handler = signal.signal(signal.SIGTERM, interrupted)
        try:
            with (folder / "train.log").open("a", buffering=1) as stream:
                child = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, bufsize=1, start_new_session=True)
                for line in child.stdout:
                    stream.write(line)
                    print(line, end="", flush=True)
                code = child.wait()
            if code or not (folder / "predictions/test_predictions.parquet").exists():
                raise RuntimeError(f"v2 training/export failed; inspect {folder / 'train.log'}")
            output_paths = [folder / "predictions/test_predictions.parquet", folder / "predictions/training_summary.json", last]
            state.update(status="complete", exit_code=code, output_sha256={str(p): file_hash(p) for p in output_paths})
        except BaseException as exc:
            if child is not None and child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            state.update(status="failed_or_interrupted", error=str(exc))
            raise
        finally:
            signal.signal(signal.SIGTERM, previous_handler)
            state["ended_at"] = datetime.now(timezone.utc).isoformat()
            write_json(status_path, state)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--stages", default="all")
    parser.add_argument("--depths", help="Optional comma-separated depth sensitivity")
    parser.add_argument("--support", choices=["complete_fragments", "full"])
    parser.add_argument("--smoke-transcripts", type=int)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--allow-smoke", action="store_true")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--run-task", type=int)
    group.add_argument("--status", action="store_true")
    group.add_argument("--list-tasks", action="store_true")
    args = parser.parse_args(argv)
    root = args.output_root.expanduser().resolve()
    if args.prepare or args.dry_run:
        prepare(args.design.resolve(), root, args.stages,
                [float(v) for v in args.depths.split(",")] if args.depths else None,
                args.smoke_transcripts, args.dry_run, args.max_epochs, args.support)
    elif args.run_task is not None:
        run_task(root, args.run_task, cpu=args.cpu, allow_smoke=args.allow_smoke)
    else:
        manifest = read_json(root / "experiment_manifest.json")
        selected = manifest["tasks"] if args.stages == "all" else [t for t in manifest["tasks"] if t["stage"] in args.stages.split(",")]
        for task in selected:
            path = Path(task["root"]) / "execution_status.json"
            status = read_json(path)["status"] if path.exists() else "not_started"
            print(task["index"] if args.list_tasks else f"{task['index']:02d} {status:22s} {task['task_id']}")


if __name__ == "__main__":
    main()
