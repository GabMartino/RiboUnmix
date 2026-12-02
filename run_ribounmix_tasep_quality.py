#!/usr/bin/env python3
"""Prepare/run the seven-arm observation-only QC comparison on saved TASEP data.

New result root; no source count resampling, old campaign rewriting, or v1
model editing. Raw replicas, folds, QC scores, explicit pi and code/input
hashes are frozen before training. Resume is allowed only for the same code.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import sys
import tempfile

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from run_ribounmix_experiments import load_training_config, resolve, run_task as legacy_run_task, write_json
from run_synthetic_capture_bias import depth_name, file_hash, load_K
from run_synthetic_capture_experiments import DATA_SCHEMA, frozen_folds, trim_sequences
from Utils.reliability_references import transcript_id_hash
from Utils.ribounmix_quality import (
    add_continuous_quality_scores,
    component_score_table,
    observable_qc,
    score_reference,
    SCORE_COMPONENTS,
)
from Utils.ribounmix_source_counts import iter_selected_source_triplets

ROOT = Path(__file__).resolve().parent
DEFAULT_DESIGN = ROOT / "config/experiment_designs/ribounmix_tasep_quality_score.yaml"
DEFAULT_OUTPUT = ROOT / "results/ribounmix_tasep_quality_seed42"
FORMULATION = "relative_only_v2_20261010"
# normalized_* is the v1 count scale (observed replica mean, normalized product);
# each is matched to the predicted_* arm with the same correction.
NEURAL_ARMS = ("normalized_unity", "predicted_unity", "normalized_gamma_equal",
               "predicted_gamma_equal", "predicted_gamma_score")
OPTIONAL_NEURAL_ARMS = (
    "predicted_gamma_score_tau1",
    "predicted_gamma_score_tau2",
    "predicted_gamma_score_tau3",
    "predicted_gamma_equal_tau2",
    "normalized_gamma_score",
    "predicted_gamma_score_beta0p1",
    "predicted_gamma_score_beta0p2",
    "predicted_gamma_score_beta0p4",
    "predicted_gamma_score_beta0p6",
    "predicted_gamma_score_beta0p8",
    "predicted_gamma_score_beta1p0",
    "predicted_gamma_score_tau3_beta0p1",
    "predicted_gamma_score_tau3_beta0p2",
    "predicted_gamma_score_tau3_beta0p4",
    "predicted_gamma_score_tau3_beta0p6",
    "predicted_gamma_score_tau3_beta0p8",
    "predicted_gamma_score_tau3_beta1p0",
    "predicted_gamma_equal_beta0p1",
    "predicted_gamma_equal_beta0p2",
    "predicted_gamma_equal_beta0p4",
    "predicted_gamma_equal_beta0p6",
    "predicted_gamma_equal_beta0p8",
    "predicted_gamma_equal_beta1p0",
    "normalized_gamma_score_beta0p4",
    "normalized_gamma_equal_beta0p4",
    "profiled_gamma_score_beta0p4",
    "profiled_gamma_equal_beta0p4",
    "predicted_gamma_score_offset_beta0p4",
)
POOL_ARMS = ("pool_equal", "pool_score")
LEGACY_BETA0_CODE_SHA256 = {
    "run_ribounmix_tasep_quality.py": "76132936073e38f1455c610f2ebb1a70f8d0ad7e943893d37bf00dfed52142b5",
    "Models/RiboUnmixv2LightningModule.py": "13fd4052a26db530339c80b5a252a6d2f16a972157808ba09dd3b3e71b395c02",
    "analyses/analyze_ribounmix_tasep_quality.py": "3244bac515c4438e3ebe2fbd8190a374d73da297d543afcb91f49751fb868098",
}


def panel_definitions(generator: dict) -> dict[str, list[str]]:
    panels = {m["name"]: [f"artificial_tasep_{m['name']}_{library['name']}" for library in generator["libraries"]]
              for m in generator["mechanisms"]}
    panels["all_sixteen"] = [name for names in panels.values() for name in names]
    return panels


def source_count_path(capture_root: Path, depth: float, dataset_name: str) -> Path:
    """Locate one immutable generator output for a library and exposure."""
    exposure = f"exposure_{str(float(depth)).rstrip('0').rstrip('.').replace('.', 'p')}"
    return capture_root / exposure / f"{dataset_name}_psite_counts_{exposure}.parquet"


def build_plan(design: dict, root: Path, generator: dict) -> tuple[list[dict], dict[str, int]]:
    """Predeclared single-seed, matched-panel tasks, with pooling as real tasks."""
    if type(design.get("batch_size")) is not int or design["batch_size"] != 32:
        raise ValueError("This campaign requires batch_size=32 distinct transcripts per logical optimizer batch")
    if design.get("count_storage", "prepared_pairs") not in {"source_triplets", "prepared_pairs"}:
        raise ValueError("count_storage must be source_triplets or prepared_pairs")
    grouped = design.get("grouped_optimizer_batch", {})
    expected_grouped = {
        "enabled": True,
        "target_unique_transcripts_per_optimizer_step": 32,
        "auto_accumulate_grad_batches": True,
        "accumulation_statistic": "median",
        "max_accumulate_grad_batches": 32,
        "target_scope": "per_rank",
        "log_batch_structure": True,
    }
    if grouped != expected_grouped:
        raise ValueError(
            "This campaign requires the established 32-unique-transcript "
            "grouped optimizer-batch resolver contract"
        )
    execution = design.get("execution_microbatching", {})
    if (not execution.get("enabled") or
            type(execution.get("max_pair_rows_per_forward")) is not int or
            execution["max_pair_rows_per_forward"] < 16 or
            type(execution.get("max_padded_codon_tokens_per_forward")) is not int or
            execution["max_padded_codon_tokens_per_forward"] < 1):
        raise ValueError("This campaign requires explicit positive execution-memory limits")
    seed = design.get("training_seed")
    if type(seed) is not int or seed < 0 or design["formulation"] != FORMULATION:
        raise ValueError("Unexpected seed/formulation")
    if not design["depths"] or len(set(design["depths"])) != len(design["depths"]) or any(not np.isfinite(d) or d <= 0 for d in design["depths"]):
        raise ValueError("Need unique finite positive exposures")
    if len(set(design["panels"])) != len(design["panels"]) or len(set(design["arms"])) != len(design["arms"]):
        raise ValueError("Duplicate panel or arm")
    panels = panel_definitions(generator)
    declared_overrides = tuple(
        arm_name for arm_name in (design.get("arm_overrides") or {})
        if str(arm_name).startswith(("predicted_", "normalized_", "profiled_"))
    )
    required_arms = set(POOL_ARMS) if design.get("allow_neural_subset", False) else set(NEURAL_ARMS + POOL_ARMS)
    allowed_arms = set(NEURAL_ARMS + OPTIONAL_NEURAL_ARMS + declared_overrides + POOL_ARMS)
    if (set(design["panels"]) - set(panels) or
            not required_arms.issubset(set(design["arms"])) or
            not (set(design["arms"]) - set(POOL_ARMS)) or
            set(design["arms"]) - allowed_arms):
        raise ValueError("Unknown panel or incomplete arm comparison")
    tasks = []
    # Large-depth all16 is a useful first pilot; the full design still covers
    # every family and depth. Task IDs, rather than this order, identify fits.
    for depth in sorted(design["depths"], reverse=True):
        for panel in reversed(design["panels"]):
            for arm in design["arms"]:
                task_id = f"v2_tasep_{panel}_{depth_name(depth)}_{arm}_seed{seed}"
                tasks.append({"index": len(tasks), "task_id": task_id, "stage": "quality_score",
                              "panel": panel, "depth": float(depth), "arm": arm,
                              "seed": int(seed),
                              "kind": "pooling" if arm in POOL_ARMS else "training",
                              "count_storage": design.get("count_storage", "prepared_pairs"),
                              "datasets": panels[panel], "root": str(root / "runs" / task_id)})
    encoding = {name: i for i, name in enumerate(sorted(panels["all_sixteen"]))}
    return tasks, encoding


def task_config(base: dict, design: dict, root: Path, task: dict, encoding: dict) -> dict:
    """Match all NN settings except the count scale, exact unity and the fixed pi."""
    cfg = copy.deepcopy(base)
    cfg["name"] = task["task_id"]
    seed = int(task.get("seed", design.get("training_seed", 42)))
    cfg["experiment"].update(seed=seed, dataset=task["datasets"], from_checkpoint=False)
    count_storage = design.get("count_storage", "prepared_pairs")
    if count_storage == "source_triplets":
        capture_root = resolve(design["inputs"]["capture_root"])
        dataset_paths = {
            name: str(source_count_path(capture_root, task["depth"], name))
            for name in task["datasets"]
        }
    else:
        dataset_paths = {
            name: str(root / "data" / depth_name(task["depth"]) / f"{name}.parquet")
            for name in task["datasets"]
        }
    cfg["dataset_config"] = {"dataset_path": dataset_paths}
    cfg["paths"]["sequences_path"] = str(root / "sequences.parquet")
    for key, path in cfg["paths"]["encodings"].items():
        cfg["paths"]["encodings"][key] = str(root / "dataset_encoding.yaml") if key == "datasets" else str(resolve(path))
    for key, folder in (("checkpoints", "checkpoints"), ("logs", "logs"), ("results", "predictions")):
        cfg["paths"][key] = str(Path(task["root"]) / folder)
    unity = task["arm"].endswith("_unity")
    arm_override = dict(design.get("arm_overrides", {}).get(task["arm"], {}))
    reference_gauge = str(arm_override.get(
        "reference_gauge",
        design.get("reference_gauge", cfg["model"]["v2"].get("reference_gauge", "arithmetic")),
    ))
    reference_power_tau = float(arm_override.get(
        "reference_power_tau",
        design.get("reference_power_tau", cfg["model"]["v2"].get("reference_power_tau", 1.0)),
    ))
    shape_orthogonalization = bool(arm_override.get(
        "shape_orthogonalization",
        design.get("shape_orthogonalization", cfg["model"]["v2"].get("shape_orthogonalization", True)),
    ))
    alpha_mode = str(arm_override.get(
        "alpha_mode",
        design.get("alpha_mode", cfg["model"].get("alpha_mode", "fixed")),
    )).lower()
    fixed_alpha = float(arm_override.get(
        "fixed_alpha",
        design.get("fixed_alpha", cfg["model"].get("fixed_alpha", 0.1)),
    ))
    cfg["model"].update(mass_conservation=False, alpha_mode=alpha_mode, fixed_alpha=fixed_alpha,
                         mean_correction="unity" if unity else "learned")
    if alpha_mode == "learned":
        init_log_sigma = float(design.get("init_log_sigma", np.log(fixed_alpha)))
        cfg["model"]["dataset_bias_params"]["dataset_log_sigma_submodule_params"]["init_log_sigma"] = init_log_sigma
    cfg["model"]["dataset_bias_params"]["num_datasets"] = len(encoding)
    cfg["model"]["v2"].pop("shared_technical", None)
    default_amp_mode = (
        "observed_mean_normalized"
        if task["arm"].startswith("normalized_")
        else "profiled_nb_per_replica"
        if task["arm"].startswith("profiled_")
        else "predicted"
    )
    amplitude_mode = str(arm_override.get("amplitude_mode", design.get("amplitude_mode", default_amp_mode)))
    cross_replica_scale_mode = str(
        arm_override.get("cross_replica_scale_mode", design.get("cross_replica_scale_mode", "raw_transfer"))
    )
    replica_exposure_offset = str(
        arm_override.get("replica_exposure_offset", design.get("replica_exposure_offset", "none"))
    )
    cfg["model"]["v2"].update(
        amplitude_mode=amplitude_mode,
        cross_replica_scale_mode=cross_replica_scale_mode,
        replica_exposure_offset=replica_exposure_offset,
        biological_architecture="gru", relative_architecture="gru",
        correction_mode="unity" if unity else "learned",
        reference_gauge=reference_gauge,
        reference_power_tau=reference_power_tau,
        shape_orthogonalization=shape_orthogonalization,
    )
    reference = cfg["model"]["gamma_centering"]["reference"]
    cfg["model"]["gamma_centering"]["mode"] = "fixed_reference"
    reference.update(dataset_names=task["datasets"], minimum_datasets=2, weighting="explicit",
                     quality_rank_power=1.0, explicit_weights=task["reference_weights"])
    cfg["data"].update(batch_size=design["batch_size"],
                       num_workers=design["num_workers"], predict_num_workers=0, max_cds_codons=4000)
    cfg["data"]["dataset_quality_ranking"]["path"] = ""
    cfg["data"].pop("reliability_reference_manifest", None)
    # All D datasets are retained for each of the 32 transcripts. Execution
    # chunks only cap activation memory and do not alter optimizer semantics.
    cfg["trainer"].update(max_epochs=design["max_epochs"], accumulate_grad_batches=1)
    cfg["training"]["execution_microbatching"] = copy.deepcopy(
        design["execution_microbatching"]
    )
    cfg["training"]["grouped_optimizer_batch"] = copy.deepcopy(
        design["grouped_optimizer_batch"]
    )
    cfg["callbacks"]["early_stopping_patience"] = design["early_stopping_patience"]
    cfg["loss"].update(
        experiment_mode="standard_nb" if alpha_mode == "learned" else "fixed_alpha",
        replica_nb_weight=1.0,
        consensus_raw_pcc_weight=0.0,
        consensus_nb_vst_pcc_weight=0.0,
        gamma_reg_weight=0.0,
        decouple_nb_alpha_gradient=False,
        normalize_nb_mean_gradient_weight=False,
        shape_only_nb_mean_gradient=False,
    )
    if "loss" in design:
        cfg["loss"].update(design["loss"])
    if "loss" in arm_override:
        cfg["loss"].update(arm_override["loss"])
    beta = float(cfg["loss"].get("nb_mean_gradient_beta", 0.0))
    exp_mode_raw = str(cfg["loss"].get("experiment_mode", "")).lower()
    decouple_alpha = bool(
        cfg["loss"].get("decouple_nb_alpha_gradient", False)
        or exp_mode_raw in {"decoupled_nb_mean_gradient", "domain_normalized_shape_only_nb"}
    )
    normalize_weight = bool(
        cfg["loss"].get("normalize_nb_mean_gradient_weight", False)
        or exp_mode_raw == "domain_normalized_shape_only_nb"
    )
    shape_only = bool(
        cfg["loss"].get("shape_only_nb_mean_gradient", False)
        or exp_mode_raw == "domain_normalized_shape_only_nb"
    )
    cfg["loss"]["decouple_nb_alpha_gradient"] = decouple_alpha
    cfg["loss"]["normalize_nb_mean_gradient_weight"] = normalize_weight
    cfg["loss"]["shape_only_nb_mean_gradient"] = shape_only
    if beta > 0.0:
        if normalize_weight and shape_only:
            cfg["loss"]["experiment_mode"] = "domain_normalized_shape_only_nb"
        elif decouple_alpha:
            cfg["loss"]["experiment_mode"] = "decoupled_nb_mean_gradient"
        elif cfg["loss"].get("experiment_mode") == "standard_nb":
            cfg["loss"]["experiment_mode"] = "mean_gradient_reweighted_nb"
    cfg["v2_data"].update(loader="tasep_zero_safe", count_format=count_storage,
                         formulation=FORMULATION, depth=task["depth"],
                         panel=task["panel"], support=design["support"], folds_path=str(root / "folds.json"),
                         capture_design=str(root / "capture_design.yaml"), capture_coefficients=str(root / "capture_coefficients.json"),
                         replica_log_offsets_by_dataset_id=task.get("replica_log_offsets_by_dataset_id", {}))
    cfg["v2_quality"] = {"score_path": str(root / "quality_scores.tsv"), "reference_policy": task["arm"],
                         "uses_quality_rank": False, "loss_dataset_weights": "equal", "training_only": True}
    return cfg


def inspect_source_and_score(
    source: Path,
    destination: Path | None,
    ids: set[str],
    training: set[str],
    lengths: dict[str, int],
    masks: dict[str, np.ndarray],
    threshold: int,
    support_mode: str = "both_replicas",
) -> tuple[dict, dict]:
    """Validate counts and score training data; optionally write legacy pairs."""
    if destination is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)
    pending = []
    checks = {"raw_reads": 0, "all_zero_pairs": 0, "resampled_counts": False, "added_positions": 0}
    writer_context = (
        pq.ParquetWriter(destination, DATA_SCHEMA, compression="zstd")
        if destination is not None else nullcontext(None)
    )
    with writer_context as writer:
        def rows():
            for tid, a, b, average in iter_selected_source_triplets(source, ids, lengths):
                checks["raw_reads"] += int(a.sum() + b.sum())
                checks["all_zero_pairs"] += int(average.sum() == 0)
                if writer is not None:
                    pending.append({"id": tid, "ribo": average.tolist(),
                                    "ribo_cds_replicas": [a.tolist(), b.tolist()],
                                    "replica_ids": ["rep1", "rep2"], "weight": 1.0})
                    if len(pending) == 64:
                        writer.write_table(pa.Table.from_pylist(pending, schema=DATA_SCHEMA))
                        pending.clear()
                yield tid, a, b
        qc = observable_qc(rows(), training, masks, support_reads=threshold, support_mode=support_mode)
        if writer is not None and pending:
            writer.write_table(pa.Table.from_pylist(pending, schema=DATA_SCHEMA))
    checks["transcripts"] = len(ids)
    return checks, qc


def convert_and_score(source: Path, destination: Path, ids: set[str], training: set[str],
                      lengths: dict[str, int], masks: dict[str, np.ndarray], threshold: int) -> tuple[dict, dict]:
    """Retain the historical prepared-pair format for existing campaigns."""
    return inspect_source_and_score(source, destination, ids, training, lengths, masks, threshold)


def code_files() -> list[Path]:
    """Code whose hashes are frozen at preparation; every task requires the same bytes."""
    paths = [ROOT / "run_ribounmix_tasep_quality.py", ROOT / "run_ribounmix_experiments.py",
             ROOT / "run_synthetic_capture_experiments.py", ROOT / "main_ribounmix_tasep.py",
             ROOT / "main_ribounmix_multidataset.py",
             ROOT / "Models/RiboUnmixLightningModule.py",
             ROOT / "Utils/ribounmix_tasep_data.py", ROOT / "Utils/ribounmix_quality.py",
             ROOT / "Utils/ribounmix_source_counts.py",
             ROOT / "Utils/ribounmix_data.py", ROOT / "Utils/synthetic_capture_features.py",
             ROOT / "Utils/quality_selection_experiments.py", ROOT / "Utils/reliability_references.py",
             ROOT / "Utils/transcript_batch_metadata.py", ROOT / "run_synthetic_capture_bias.py",
             ROOT / "analyses/analyze_synthetic_capture_pooling.py",
             ROOT / "analyses/analyze_ribounmix_tasep_quality.py",
             ROOT / "analyses/analyze_ribounmix.py", ROOT / "Models/utils/stable_numerics.py"]
    paths += sorted((ROOT / "Models/RiboUnmix").rglob("*.py"))
    paths += sorted((ROOT / "Dataloaders/RiboUnmixMultiDataset").rglob("*.py"))
    return paths


def prepare(design_path: Path, root: Path, *, smoke_transcripts: int | None = None,
            dry_run: bool = False, max_epochs: int | None = None,
            training_seed: int | None = None) -> dict:
    design = yaml.safe_load(design_path.read_text())
    if max_epochs is not None:
        design["max_epochs"] = max_epochs
    if training_seed is not None:
        design["training_seed"] = int(training_seed)
    score_col = str(design["score"].get("column", "quality_rank_score"))
    lower_is_better = bool(design["score"].get("lower_is_better", score_col == "quality_rank_score"))
    valid_score_spec = (
        (score_col == "quality_rank_score" and lower_is_better)
        or (score_col == "quality_score_01" and not lower_is_better)
    )
    if (design["max_epochs"] < 1 or design["support"] != "full_cds" or
        design["score"]["components"] != list(SCORE_COMPONENTS) or
        not valid_score_spec or
        design["score"]["power"] != 1 or design["score"]["cohort"] != "train_only"):
        raise ValueError("Primary design requires the declared domain and three observable QC components")
    inputs = {k: resolve(v) for k, v in design["inputs"].items()}
    capture = inputs["capture_root"]
    source = json.loads((capture / "manifest.json").read_text())
    generator = yaml.safe_load((capture / "capture_design.yaml").read_text())
    tasks, encoding = build_plan(design, root, generator)
    for task in tasks:
        print(f"[{task['index']:02d}] {task['kind']} | {task['panel']} | E={task['depth']} | {task['arm']}", flush=True)
    if dry_run:
        return {"tasks": tasks, "encoding": encoding}
    if root.exists():
        raise FileExistsError(f"Campaign root already exists: {root}. Use --status or --run-task; do not overwrite it.")
    if not source.get("complete") or (source.get("smoke_only") and smoke_transcripts is None) or source.get("occupancy_scale") != "mean_one_before_capture":
        raise ValueError("Need completed mean-one-before-capture TASEP generation")
    allow_imbalanced_replicas = bool(design.get("allow_imbalanced_replicas", False))
    if (not allow_imbalanced_replicas and source.get("replica_exposures", [1, 1]) != [1, 1]) or source["nb2_alpha"] != 0.1:
        raise ValueError("This matched design requires equal replica exposures and fixed alpha=0.1")
    if set(design["depths"]) - set(source["exposures"]):
        raise ValueError("Requested exposure unavailable")
    base = load_training_config(inputs["training_config"])
    folds = frozen_folds(inputs["split"], smoke_transcripts=smoke_transcripts)
    K = load_K(capture / "artificial_ground_truth_kinetics_target_mean_one.parquet")
    # Same cohort as v3: CDSs without a complete fragment (<= 11 codons) stay out.
    excluded = {fold: [tid for tid in tids if len(K[tid]) <= 11] for fold, tids in folds.items()}
    folds = {fold: [tid for tid in tids if tid not in set(excluded[fold])] for fold, tids in folds.items()}
    if any(not tids for tids in folds.values()):
        raise ValueError("Sequence-only cohort eligibility emptied a fold")
    ids, training = set().union(*map(set, folds.values())), set(folds["train"])
    lengths = {tid: len(K[tid]) for tid in ids}
    # Full CDS: QC, training and evaluation share one domain.
    masks = {tid: np.ones(n, dtype=bool) for tid, n in lengths.items()}
    base_parent = resolve(yaml.safe_load(inputs["training_config"].read_text())["base_config"])
    encoding_inputs = [resolve(v) for k, v in base["paths"]["encodings"].items() if k != "datasets"]
    hashes = {str(p): file_hash(p) for p in [design_path, base_parent, *encoding_inputs, capture / "manifest.json", *inputs.values()]
              if p.is_file()}
    for name in ("capture_design.yaml", "bias_profile/coefficients.json", "biological_references.parquet",
                 "artificial_ground_truth_kinetics_target_mean_one.parquet"):
        p = capture / name
        digest = file_hash(p)
        if digest != source["output_sha256"][name]:
            raise ValueError(f"Source generation artifact changed: {p}")
        hashes[str(p)] = digest
    code_paths = code_files()
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{root.name}-", dir=root.parent) as temp:
        stage = Path(temp)
        genes, _ = trim_sequences(inputs["sequences"], inputs["gene_map"], K, folds, base, stage / "sequences.parquet", 4000)
        write_json(stage / "folds.json", folds)
        (stage / "dataset_encoding.yaml").write_text(yaml.safe_dump(encoding, sort_keys=False))
        (stage / "capture_design.yaml").write_text(yaml.safe_dump(generator, sort_keys=False))
        coefficients = json.loads((capture / "bias_profile/coefficients.json").read_text())
        write_json(stage / "capture_coefficients.json", coefficients)
        records, count_checks = [], {}
        count_storage = design.get("count_storage", "prepared_pairs")
        support_mode = str(design["score"].get("support_mode", "both_replicas"))
        for depth in design["depths"]:
            for name in encoding:
                path = source_count_path(capture, depth, name)
                digest = file_hash(path)
                if digest != source["output_sha256"][str(path.relative_to(capture))]:
                    raise ValueError(f"Saved counts changed: {path}")
                hashes[str(path)] = digest
                destination = (stage / "data" / depth_name(depth) / f"{name}.parquet"
                               if count_storage == "prepared_pairs" else None)
                print(f"[v2 QC/prepare] E={depth} {name}; training-only score; "
                      f"counts={'copied' if destination else 'read-from-source'}", flush=True)
                checks, qc = inspect_source_and_score(
                    path, destination, ids, training, lengths, masks,
                    int(design["score"]["support_reads_per_replica"]),
                    support_mode=support_mode,
                )
                count_checks[f"{depth}/{name}"] = checks
                records.append({"dataset": name, "exposure": depth, **qc})
        table = component_score_table(records)
        table.to_csv(stage / "quality_scores.tsv", sep="\t", index=False)
        for task in tasks:
            names = task["datasets"]
            sub_table = table[table.exposure == task["depth"]].set_index("dataset")
            score_pi = score_reference(
                table[table.exposure == task["depth"]],
                names,
                int(design["score"]["power"]),
                score_column=score_col,
                lower_is_better=lower_is_better,
            )
            task["score_weights"] = score_pi
            task["reference_weights"] = score_pi if "score" in task["arm"] else {n: 1 / len(names) for n in names}
            task["replica_log_offsets_by_dataset_id"] = {
                str(encoding[n]): [
                    float(sub_table.loc[n, "replica_log_offset_rep1"]),
                    float(sub_table.loc[n, "replica_log_offset_rep2"]),
                ]
                for n in names
            }
            config = task_config(base, design, root, task, encoding)
            folder = stage / "runs" / task["task_id"]
            folder.mkdir(parents=True)
            (folder / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
            task["config"] = str(root / "runs" / task["task_id"] / "config.yaml")
        # Evaluator-only truth is kept separate from all training paths.
        test = set(folds["test"])
        rows = []
        for batch in pq.ParquetFile(capture / "biological_references.parquet").iter_batches(batch_size=128):
            for row in batch.to_pylist():
                tid = row["transcript_id"]
                if tid in test:
                    rows.append({"transcript_id": tid, "gene_id": genes[tid], "K": K[tid].tolist(),
                                 "q_bar": row["q_bar"], "profile_mask": masks[tid].tolist()})
        if {r["transcript_id"] for r in rows} != test:
            raise ValueError("Incomplete evaluator truth")
        pq.write_table(pa.Table.from_pylist(rows), stage / "evaluation_truth.parquet", compression="zstd")
        prepared_hashes = {str(p.relative_to(stage)): file_hash(p) for p in stage.rglob("*") if p.is_file()}
        manifest = {"study_id": design["study_id"], "model_version": "RiboUnmix", "formulation": FORMULATION,
                    "count_storage": count_storage,
                    "created_at": datetime.now(timezone.utc).isoformat(), "command": sys.argv,
                    "smoke_only": smoke_transcripts is not None, "design": design, "tasks": tasks, "encoding": encoding,
                    "fold_counts": {f: len(v) for f, v in folds.items()}, "fold_id_hashes": {f: transcript_id_hash(v) for f, v in folds.items()},
                    "sequence_only_excluded": excluded, "input_sha256": hashes,
                    "code_sha256_at_preparation": {str(p.relative_to(ROOT)): file_hash(p) for p in code_paths},
                    "prepared_sha256": prepared_hashes, "count_checks": count_checks,
                    "batching_contract": {"batch_size": design["batch_size"], "unit": "distinct_transcripts",
                                          "pair_rows_per_full_batch": "32 * selected_dataset_count",
                                          "replicas_per_pair": 2, "accumulate_grad_batches": 1,
                                          "grouped_optimizer_batch": copy.deepcopy(
                                              design["grouped_optimizer_batch"]
                                          ),
                                          "execution_microbatching": copy.deepcopy(design["execution_microbatching"]),
                                          "optimizer_steps_per_full_logical_batch": 1,
                                          "final_partial_batch": "retained; may contain fewer than 32 transcripts"},
                    "qc_contract": {"training_id_hash": transcript_id_hash(folds["train"]),
                                    "validation_or_test_used": False, "K_q_or_capture_used_for_scoring": False,
                                    "formula": (
                                        "continuous geometric mean of three training-only QC components in (0, 1]; pi_d = s_d / sum_e s_e"
                                        if score_col == "quality_score_01"
                                        else "sum of three component ranks; pi proportional to quality_rank_score^(-1)"
                                    ),
                                    "loss_weights": "all one, independent of pi", "all_zero_pairs_retained": True,
                                    "constant_replica_PCC": "-1 plus explicit valid fraction", "source_counts_resampled": False},
                    "software": {"python": sys.version, "numpy": np.__version__, "pyarrow": pa.__version__,
                                 "pytorch": __import__("torch").__version__, "lightning": __import__("lightning").__version__},
                    "non_claims": ["QC score is not accuracy against K or unbiased capture quality.",
                                   "One seed does not measure optimizer-seed uncertainty.",
                                   "Common technical error remains in the learned reference-consensus L."]}
        write_json(stage / "experiment_manifest.json", manifest)
        stage.rename(root)
    fits = sum(task["kind"] == "training" for task in tasks)
    print(f"[v2 prepared] {root}: {fits} fits and {len(tasks) - fits} pooling tasks; no GPU training launched", flush=True)
    return manifest


def verify_prepared(root: Path, task: dict | None = None) -> dict:
    plan = json.loads((root / "experiment_manifest.json").read_text())
    count_storage = plan.get("count_storage", "prepared_pairs")
    if count_storage not in {"prepared_pairs", "source_triplets"}:
        raise ValueError(f"Unknown count storage mode: {count_storage}")
    batching = plan.get("batching_contract", {})
    grouped = batching.get("grouped_optimizer_batch", {})
    if (plan.get("formulation") != FORMULATION or batching.get("batch_size") != 32 or
        batching.get("unit") != "distinct_transcripts" or
        batching.get("accumulate_grad_batches") != 1 or
        grouped.get("enabled") is not True or
        grouped.get("target_unique_transcripts_per_optimizer_step") != 32 or
        grouped.get("auto_accumulate_grad_batches") is not True or
        grouped.get("accumulation_statistic") != "median" or
        grouped.get("max_accumulate_grad_batches") != 32 or
        not batching.get("execution_microbatching", {}).get("enabled")):
        raise ValueError(f"Not the logical-batch-32 TASEP score campaign; prepare a fresh root: {DEFAULT_OUTPUT}")
    paths = {"folds.json", "dataset_encoding.yaml", "sequences.parquet", "capture_design.yaml",
             "capture_coefficients.json", "quality_scores.tsv"}
    if task is not None:
        paths.add(str(Path(task["config"]).relative_to(root)))
        if count_storage == "prepared_pairs":
            paths.update(f"data/{depth_name(task['depth'])}/{n}.parquet" for n in task["datasets"])
    for relative in paths:
        if file_hash(root / relative) != plan["prepared_sha256"][relative]:
            raise ValueError(f"Prepared artifact changed: {relative}; use a new root")
    for relative, digest in plan["code_sha256_at_preparation"].items():
        current_digest = file_hash(ROOT / relative)
        if current_digest != digest and LEGACY_BETA0_CODE_SHA256.get(relative) != digest:
            raise ValueError(f"Computation code changed since preparation: {relative}; do not mix versions")
    # Direct-source campaigns recheck immutable counts at each execution.
    # Historical copied campaigns remain self-contained.
    config = yaml.safe_load(Path(task["config"]).read_text()) if task else None
    if config:
        if config.get("v2_data", {}).get("count_format", "prepared_pairs") != count_storage:
            raise ValueError("Task count format differs from frozen campaign storage mode")
        if count_storage == "source_triplets":
            if set(config["dataset_config"]["dataset_path"]) != set(task["datasets"]):
                raise ValueError("Task source counts differ from the frozen dataset panel")
            for path in config["dataset_config"]["dataset_path"].values():
                source_path = Path(path)
                expected = plan["input_sha256"].get(str(source_path))
                if expected is None or file_hash(source_path) != expected:
                    raise ValueError(f"Source count artifact changed or is undeclared: {source_path}")
        if (config["data"]["batch_size"] != 32 or
                config["trainer"]["accumulate_grad_batches"] != 1 or
                config["training"]["grouped_optimizer_batch"] != grouped or
                not config["training"]["execution_microbatching"]["enabled"]):
            raise ValueError(
                "Expected 32 distinct transcripts per logical optimizer batch "
                "with memory-only execution splitting"
            )
        expected_loss = dict(plan.get("design", {}).get("loss") or {})
        arm_loss = (plan.get("design", {}).get("arm_overrides", {}).get(task["arm"], {}) or {}).get("loss") or {}
        expected_loss.update(arm_loss)
        if float(expected_loss.get("nb_mean_gradient_beta", 0.0)) > 0.0:
            if expected_loss.get("normalize_nb_mean_gradient_weight") and expected_loss.get("shape_only_nb_mean_gradient"):
                expected_loss["experiment_mode"] = "domain_normalized_shape_only_nb"
            elif expected_loss.get("decouple_nb_alpha_gradient"):
                expected_loss["experiment_mode"] = "decoupled_nb_mean_gradient"
            elif expected_loss.get("experiment_mode") == "standard_nb":
                expected_loss["experiment_mode"] = "mean_gradient_reweighted_nb"
        if expected_loss:
            for loss_key, loss_val in expected_loss.items():
                if config["loss"].get(loss_key) != loss_val:
                    raise ValueError(
                        f"Task loss[{loss_key}]={config['loss'].get(loss_key)} differs from design ({loss_val})"
                    )
        for key, path in config["paths"]["encodings"].items():
            if key != "datasets" and file_hash(Path(path)) != plan["input_sha256"][str(Path(path))]:
                raise ValueError(f"Encoding input changed: {path}")
    return plan


def run_task(root: Path, index: int, *, cpu: bool = False, allow_smoke: bool = False) -> None:
    plan = json.loads((root / "experiment_manifest.json").read_text())
    if not 0 <= index < len(plan["tasks"]):
        raise ValueError("Task index out of bounds")
    task = plan["tasks"][index]
    verify_prepared(root, task)
    if task["kind"] == "training":
        legacy_run_task(root, index, cpu=cpu, allow_smoke=allow_smoke)
        return
    if plan["smoke_only"] and not allow_smoke:
        raise ValueError("Smoke pooling requires --allow-smoke")
    from analyses.analyze_ribounmix_tasep_quality import pooling_metrics
    folder = Path(task["root"])
    with (folder / "execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output = folder / "pooling_metrics.csv"
        status = folder / "execution_status.json"
        if status.exists() and json.loads(status.read_text()).get("status") == "complete":
            state = json.loads(status.read_text())
            if file_hash(output) != state["output_sha256"][str(output)]:
                raise ValueError("Completed pooling artifact changed")
            print(f"[v2 skip complete] {task['task_id']}", flush=True)
            return
        state = {"status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
                 "scientific_fit": not plan["smoke_only"], "formulation": FORMULATION}
        write_json(status, state)
        try:
            pooling_metrics(root, task).to_csv(output, index=False)
            state.update(status="complete", output_sha256={str(output): file_hash(output)})
        except BaseException as exc:
            state.update(status="failed_or_interrupted", error=str(exc))
            raise
        finally:
            state["ended_at"] = datetime.now(timezone.utc).isoformat()
            write_json(status, state)


def refresh_quality_weights(
    design_path: Path,
    root: Path,
    *,
    force_all_configs: bool = False,
    reset_score_tasks: bool = False,
    panels: set[str] | None = None,
) -> None:
    """Update quality_scores.tsv, reference_weights, and pending/selected score task configs in place (<1s)."""
    import shutil
    import pandas as pd
    design = yaml.safe_load(design_path.read_text())
    score_col = str(design["score"].get("column", "quality_score_01"))
    lower_is_better = bool(design["score"].get("lower_is_better", score_col == "quality_rank_score"))
    power = int(design["score"].get("power", 1))

    q_path = root / "quality_scores.tsv"
    table = pd.read_csv(q_path, sep="\t")
    table = add_continuous_quality_scores(table)
    table.to_csv(q_path, sep="\t", index=False)

    manifest_path = root / "experiment_manifest.json"
    plan = json.loads(manifest_path.read_text())
    plan["design"]["score"] = copy.deepcopy(design["score"])
    if "loss" in design:
        plan["design"]["loss"] = copy.deepcopy(design["loss"])
    if "arm_overrides" in design:
        plan["design"]["arm_overrides"] = copy.deepcopy(design["arm_overrides"])
    updated_configs = 0
    reset_indices: list[int] = []
    for task in plan["tasks"]:
        names = task["datasets"]
        sub_table = table[table.exposure == task["depth"]]
        score_pi = score_reference(
            sub_table,
            names,
            power,
            score_column=score_col,
            lower_is_better=lower_is_better,
        )
        tdir = Path(task["root"]) if Path(task["root"]).exists() else (root / "runs" / task["task_id"])
        status_path = tdir / "execution_status.json"
        is_complete = status_path.exists() and json.loads(status_path.read_text()).get("status") == "complete"
        is_selected_score = ("score" in task["arm"]) and (panels is None or task["panel"] in panels)
        should_update = force_all_configs or not is_complete or (reset_score_tasks and is_selected_score)
        if should_update:
            task["score_weights"] = score_pi
            task["reference_weights"] = score_pi if "score" in task["arm"] else {n: 1.0 / len(names) for n in names}
        cfg_path = tdir / "config.yaml"
        if cfg_path.exists() and should_update:
            cfg = yaml.safe_load(cfg_path.read_text())
            cfg["model"]["gamma_centering"]["reference"]["explicit_weights"] = task["reference_weights"]
            arm_loss = (design.get("arm_overrides", {}).get(task["arm"], {}) or {}).get("loss") or {}
            if "gamma_reg_weight" in arm_loss:
                cfg["loss"]["gamma_reg_weight"] = float(arm_loss["gamma_reg_weight"])
            elif "loss" in design and "gamma_reg_weight" in design["loss"]:
                cfg["loss"]["gamma_reg_weight"] = float(design["loss"]["gamma_reg_weight"])
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
            rel_cfg = f"runs/{task['task_id']}/config.yaml"
            plan.setdefault("prepared_sha256", {})[rel_cfg] = file_hash(cfg_path)
            updated_configs += 1
        if reset_score_tasks and is_selected_score:
            for artifact in (status_path, tdir / "pooling_metrics.csv"):
                if artifact.exists():
                    artifact.unlink()
            for subdir in (tdir / "checkpoints", tdir / "predictions", tdir / "lightning_logs"):
                if subdir.exists():
                    shutil.rmtree(subdir)
            reset_indices.append(int(task["index"]))
    plan.setdefault("prepared_sha256", {})["quality_scores.tsv"] = file_hash(q_path)
    code_paths = code_files()
    plan["code_sha256_at_preparation"] = {str(p.relative_to(ROOT)): file_hash(p) for p in code_paths}
    write_json(manifest_path, plan)
    print(
        f"[v2 refresh-quality-weights] Updated {q_path} with {score_col} (lower_is_better={lower_is_better}) "
        f"and refreshed {updated_configs} task configs.",
        flush=True,
    )
    if reset_indices:
        arr_str = ",".join(str(i) for i in reset_indices)
        print(f"[v2 reset-score-tasks] Reset {len(reset_indices)} score tasks; Slurm --array={arr_str}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--smoke-transcripts", type=int)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--seed", type=int, help="Override design training_seed during --prepare/--dry-run")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--allow-smoke", action="store_true")
    parser.add_argument("--force-all-configs", action="store_true")
    parser.add_argument("--reset-score-tasks", action="store_true",
                        help="Reset execution status/checkpoints of score-weighted tasks so they re-run with quality_score_01")
    parser.add_argument("--panels", help="Filter prepared tasks: comma-separated panel names")
    parser.add_argument("--depths", help="Filter prepared tasks: comma-separated exposures")
    parser.add_argument("--arms", help="Filter prepared tasks: comma-separated arm names")
    parser.add_argument("--pending-only", action="store_true", help="Only list tasks whose status != complete")
    parser.add_argument("--kind", choices=["training", "pooling", "all"], default="all")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--refresh-quality-weights", action="store_true")
    action.add_argument("--run-task", type=int)
    action.add_argument("--status", action="store_true")
    action.add_argument("--list-tasks", action="store_true")
    args = parser.parse_args()
    root = args.output_root.expanduser().resolve()
    panels = set(args.panels.split(",")) if args.panels else None
    if args.prepare or args.dry_run:
        prepare(args.design.resolve(), root, smoke_transcripts=args.smoke_transcripts,
                dry_run=args.dry_run, max_epochs=args.max_epochs, training_seed=args.seed)
    elif args.refresh_quality_weights:
        refresh_quality_weights(
            args.design.resolve(),
            root,
            force_all_configs=args.force_all_configs,
            reset_score_tasks=args.reset_score_tasks,
            panels=panels,
        )
    elif args.run_task is not None:
        run_task(root, args.run_task, cpu=args.cpu, allow_smoke=args.allow_smoke)
    else:
        plan = json.loads((root / "experiment_manifest.json").read_text())
        depths = set(map(float, args.depths.split(","))) if args.depths else None
        arms = {a.strip() for a in args.arms.split(",") if a.strip()} if args.arms else None
        if panels and panels - {t["panel"] for t in plan["tasks"]}:
            raise ValueError("Unknown prepared panel")
        if depths and depths - {t["depth"] for t in plan["tasks"]}:
            raise ValueError("Unknown prepared exposure")
        if arms and arms - {t["arm"] for t in plan["tasks"]}:
            raise ValueError(f"Unknown prepared arm(s): {sorted(arms - {t['arm'] for t in plan['tasks']})}")
        for task in plan["tasks"]:
            if (panels and task["panel"] not in panels) or (depths and task["depth"] not in depths):
                continue
            if arms and task["arm"] not in arms:
                continue
            if args.kind != "all" and task["kind"] != args.kind:
                continue
            tdir = Path(task["root"]) if Path(task["root"]).exists() else (root / "runs" / task["task_id"])
            status = tdir / "execution_status.json"
            state = json.loads(status.read_text()).get("status", "not_started") if status.exists() else "not_started"
            if args.pending_only and state == "complete":
                continue
            if args.list_tasks:
                print(task["index"])
            else:
                print(f"{task['index']:03d} {state:22} {task['task_id']}")


if __name__ == "__main__":
    main()
