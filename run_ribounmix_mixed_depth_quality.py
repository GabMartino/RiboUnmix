#!/usr/bin/env python3
"""Prepare/run the Combined Mixed-Depth RiboUnmix v2 TASEP benchmark with HEK-style QC ranking.

Unlike single-depth campaigns where every library in a panel shares the same incoming
read depth E, each mixed-depth schedule (`mix_id` in {1.0, 2.0, 3.0}) assigns heterogeneous
read depths E_d in {0.25, 2.0, 20.0} across the libraries within each panel.

To mirror real-data QC weighting (`Datasets/data/HEK_riboseq_profile_quality_rank_components.tsv`),
all libraries in a mixed-depth schedule are ranked together across their heterogeneous depths on:
  1. `rank_depth` (descending median training reads/codon across replicas)
  2. `rank_transcript_support` (descending fraction of training genes with >=10 reads/replica)
  3. `rank_replicate_agreement` (descending median inter-replica codon PCC on training genes)
and summed into `quality_rank_score = rank_depth + rank_transcript_support + rank_replicate_agreement`,
producing explicit QC weights `pi_d proportional to quality_rank_score**(-power)`.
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
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from run_ribounmix_experiments import load_training_config, resolve, run_task as legacy_run_task, write_json
from run_ribounmix_tasep_quality import code_files as base_code_files
from run_synthetic_capture_bias import depth_name, file_hash, load_K
from run_synthetic_capture_experiments import DATA_SCHEMA, frozen_folds, trim_sequences
from Utils.reliability_references import transcript_id_hash
from Utils.ribounmix_quality import (
    add_continuous_quality_scores,
    observable_qc,
    score_reference,
    SCORE_COMPONENTS,
    UNAVAILABLE_COMPONENTS,
)
from Utils.ribounmix_source_counts import iter_selected_source_triplets

ROOT = Path(__file__).resolve().parent
DEFAULT_DESIGN = ROOT / "config/experiment_designs/ribounmix_realistic_tasep_mixed_depth_quality.yaml"
DEFAULT_OUTPUT = ROOT / "results/ribounmix_realistic_tasep_mixed_depth_quality_b32_seed42"
FORMULATION = "relative_only_v2_20261010"

NEURAL_ARMS = (
    "normalized_unity",
    "predicted_unity",
    "normalized_gamma_equal",
    "normalized_gamma_score",
    "predicted_gamma_equal",
    "predicted_gamma_score",
)
OPTIONAL_NEURAL_ARMS = (
    "predicted_gamma_score_tau1",
    "predicted_gamma_score_tau2",
    "predicted_gamma_score_tau3",
    "predicted_gamma_equal_tau2",
    "predicted_gamma_score_beta0p1",
    "predicted_gamma_score_beta0p2",
    "predicted_gamma_score_beta0p4",
    "predicted_gamma_score_beta0p6",
    "predicted_gamma_score_beta0p8",
    "predicted_gamma_score_beta1p0",
    "predicted_gamma_equal_beta0p4",
    "normalized_gamma_score_beta0p4",
)
POOL_ARMS = ("pool_equal", "pool_score")


def panel_definitions(generator: dict) -> dict[str, list[str]]:
    panels = {
        m["name"]: [f"artificial_tasep_{m['name']}_{library['name']}" for library in generator["libraries"]]
        for m in generator["mechanisms"]
    }
    panels["all_sixteen"] = [name for names in panels.values() for name in names]
    return panels


def source_count_path(capture_root: Path, lib_exposure: float, dataset_name: str) -> Path:
    """Locate one immutable generator output for a library and its specific exposure E_d."""
    exposure = f"exposure_{str(float(lib_exposure)).rstrip('0').rstrip('.').replace('.', 'p')}"
    return capture_root / exposure / f"{dataset_name}_psite_counts_{exposure}.parquet"


def schedule_for_mix_id(design: dict, mix_id: float) -> dict:
    schedules = design.get("mixed_depth_schedules", {})
    key = str(float(mix_id))
    if key not in schedules:
        raise ValueError(f"Mixed-depth schedule {key!r} not found in design['mixed_depth_schedules']")
    return schedules[key]


def mixed_depth_component_score_table(records: list[dict]) -> pd.DataFrame:
    """Compute continuous [0, 1] geometric quality scores and legacy component ranks
    across mixed read depths within each schedule `exposure` (mix_id).
    """
    frame = pd.DataFrame(records)
    if frame.empty or frame.duplicated(["exposure", "dataset"]).any():
        raise ValueError("Empty/duplicated mixed-depth synthetic QC table")
    if not np.isfinite(frame[list(SCORE_COMPONENTS)].to_numpy(float)).all():
        raise ValueError("Synthetic QC components must be finite")
    frame = add_continuous_quality_scores(frame)
    for component in SCORE_COMPONENTS:
        frame[f"rank_{component}"] = frame.groupby("exposure")[component].rank(method="average", ascending=False)
    frame["rank_component_count"] = len(SCORE_COMPONENTS)
    frame["quality_rank_score"] = frame[[f"rank_{c}" for c in SCORE_COMPONENTS]].sum(axis=1)
    frame["quality_rank"] = (
        frame.groupby("exposure")["quality_score_01"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    frame["score_scope"] = "training_only_three_observable_components_across_mixed_depths"
    frame["unavailable_components"] = ",".join(UNAVAILABLE_COMPONENTS)
    return frame.sort_values(["exposure", "quality_rank", "dataset"]).reset_index(drop=True)


def build_plan(design: dict, root: Path, generator: dict) -> tuple[list[dict], dict[str, int]]:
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
        raise ValueError("This campaign requires the 32-unique-transcript grouped optimizer-batch contract")
    execution = design.get("execution_microbatching", {})
    if (
        not execution.get("enabled")
        or type(execution.get("max_pair_rows_per_forward")) is not int
        or execution["max_pair_rows_per_forward"] < 16
        or type(execution.get("max_padded_codon_tokens_per_forward")) is not int
        or execution["max_padded_codon_tokens_per_forward"] < 1
    ):
        raise ValueError("This campaign requires explicit positive execution-memory limits")
    seed = design.get("training_seed")
    if type(seed) is not int or seed < 0 or design["formulation"] != FORMULATION:
        raise ValueError("Unexpected seed/formulation")
    panels = panel_definitions(generator)
    all_sixteen_set = set(panels["all_sixteen"])
    for mix_id in design["depths"]:
        sched = schedule_for_mix_id(design, float(mix_id))
        lib_exp = sched.get("library_exposures", {})
        if set(lib_exp.keys()) != all_sixteen_set:
            raise ValueError(f"Mixed-depth schedule {mix_id} must specify exposures for all 16 libraries")
    declared_overrides = tuple(
        arm_name for arm_name in (design.get("arm_overrides") or {})
        if str(arm_name).startswith(("predicted_", "normalized_", "profiled_"))
    )
    allowed_arms = set(NEURAL_ARMS + OPTIONAL_NEURAL_ARMS + declared_overrides + POOL_ARMS)
    if set(design["panels"]) - set(panels) or set(design["arms"]) - allowed_arms:
        raise ValueError("Unknown panel or arm in mixed-depth design")

    tasks = []
    for mix_id in sorted(design["depths"]):
        sched = schedule_for_mix_id(design, float(mix_id))
        lib_exp_map = {k: float(v) for k, v in sched["library_exposures"].items()}
        for panel in reversed(design["panels"]):
            panel_libs = panels[panel]
            panel_exposures = {name: lib_exp_map[name] for name in panel_libs}
            for arm in design["arms"]:
                task_id = f"v2_tasep_mix_{sched['name']}_{panel}_{arm}_seed{seed}"
                tasks.append({
                    "index": len(tasks),
                    "task_id": task_id,
                    "stage": "mixed_depth_quality_score",
                    "panel": panel,
                    "depth": float(mix_id),
                    "mix_schedule_name": sched["name"],
                    "library_exposures": panel_exposures,
                    "arm": arm,
                    "seed": int(seed),
                    "kind": "pooling" if arm in POOL_ARMS else "training",
                    "count_storage": design.get("count_storage", "source_triplets"),
                    "datasets": panel_libs,
                    "root": str(root / "runs" / task_id),
                })
    encoding = {name: i for i, name in enumerate(sorted(panels["all_sixteen"]))}
    return tasks, encoding


def task_config(base: dict, design: dict, root: Path, task: dict, encoding: dict) -> dict:
    cfg = copy.deepcopy(base)
    cfg["name"] = task["task_id"]
    seed = int(task.get("seed", design.get("training_seed", 42)))
    cfg["experiment"].update(seed=seed, dataset=task["datasets"], from_checkpoint=False)
    count_storage = design.get("count_storage", "source_triplets")
    capture_root = resolve(design["inputs"]["capture_root"])
    lib_exposures = task["library_exposures"]
    if count_storage == "source_triplets":
        dataset_paths = {
            name: str(source_count_path(capture_root, lib_exposures[name], name))
            for name in task["datasets"]
        }
    else:
        dataset_paths = {
            name: str(root / "data" / depth_name(lib_exposures[name]) / f"{name}.parquet")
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
        design.get("reference_gauge", cfg["model"]["v2"].get("reference_gauge", "power_mean")),
    ))
    reference_power_tau = float(arm_override.get(
        "reference_power_tau",
        design.get("reference_power_tau", cfg["model"]["v2"].get("reference_power_tau", 2.0)),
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
    cfg["model"].update(
        mass_conservation=False,
        alpha_mode=alpha_mode,
        fixed_alpha=fixed_alpha,
        mean_correction="unity" if unity else "learned",
    )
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
        biological_architecture="gru",
        relative_architecture="gru",
        correction_mode="unity" if unity else "learned",
        reference_gauge=reference_gauge,
        reference_power_tau=reference_power_tau,
        shape_orthogonalization=shape_orthogonalization,
    )
    reference = cfg["model"]["gamma_centering"]["reference"]
    cfg["model"]["gamma_centering"]["mode"] = "fixed_reference"
    reference.update(
        dataset_names=task["datasets"],
        minimum_datasets=2,
        weighting="explicit",
        quality_rank_power=1.0,
        explicit_weights=task["reference_weights"],
    )
    cfg["data"].update(
        batch_size=design["batch_size"],
        num_workers=design["num_workers"],
        predict_num_workers=0,
        max_cds_codons=4000,
    )
    cfg["data"]["dataset_quality_ranking"]["path"] = ""
    cfg["data"].pop("reliability_reference_manifest", None)
    cfg["trainer"].update(max_epochs=design["max_epochs"], accumulate_grad_batches=1)
    cfg["training"]["execution_microbatching"] = copy.deepcopy(design["execution_microbatching"])
    cfg["training"]["grouped_optimizer_batch"] = copy.deepcopy(design["grouped_optimizer_batch"])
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

    # Geometric mean of panel library exposures serves as the global log_A intercept offset;
    # per-dataset `amplitude_embedding(id_datasets)` absorbs each library's exact log(E_d) offset.
    geom_exposure = float(np.exp(np.mean(np.log(list(lib_exposures.values())))))
    cfg["v2_data"].update(
        loader="tasep_zero_safe",
        count_format=count_storage,
        formulation=FORMULATION,
        depth=geom_exposure,
        mix_id=task["depth"],
        mix_schedule_name=task["mix_schedule_name"],
        library_exposures=lib_exposures,
        panel=task["panel"],
        support=design["support"],
        folds_path=str(root / "folds.json"),
        capture_design=str(root / "capture_design.yaml"),
        capture_coefficients=str(root / "capture_coefficients.json"),
        replica_log_offsets_by_dataset_id=task.get("replica_log_offsets_by_dataset_id", {}),
    )
    cfg["v2_quality"] = {
        "score_path": str(root / "quality_scores.tsv"),
        "reference_policy": task["arm"],
        "uses_quality_rank": False,
        "loss_dataset_weights": "equal",
        "training_only": True,
    }
    return cfg


def inspect_source_and_score(
    source: Path,
    ids: set[str],
    training: set[str],
    lengths: dict[str, int],
    masks: dict[str, np.ndarray],
    threshold: int,
    support_mode: str = "both_replicas",
) -> tuple[dict, dict]:
    checks = {"raw_reads": 0, "all_zero_pairs": 0, "resampled_counts": False, "added_positions": 0}

    def rows():
        for tid, a, b, average in iter_selected_source_triplets(source, ids, lengths):
            checks["raw_reads"] += int(a.sum() + b.sum())
            checks["all_zero_pairs"] += int(average.sum() == 0)
            yield tid, a, b

    qc = observable_qc(rows(), training, masks, support_reads=threshold, support_mode=support_mode)
    checks["transcripts"] = len(ids)
    return checks, qc


def prepare(
    design_path: Path,
    root: Path,
    *,
    smoke_transcripts: int | None = None,
    dry_run: bool = False,
    max_epochs: int | None = None,
    training_seed: int | None = None,
) -> dict:
    design = yaml.safe_load(design_path.read_text())
    if max_epochs is not None:
        design["max_epochs"] = max_epochs
    if training_seed is not None:
        design["training_seed"] = int(training_seed)
    inputs = {k: resolve(v) for k, v in design["inputs"].items()}
    capture = inputs["capture_root"]
    source = json.loads((capture / "manifest.json").read_text())
    generator = yaml.safe_load((capture / "capture_design.yaml").read_text())
    tasks, encoding = build_plan(design, root, generator)
    for task in tasks:
        print(
            f"[{task['index']:03d}] {task['kind']:8s} | mix={task['mix_schedule_name']:16s} "
            f"(id={task['depth']}) | {task['panel']:28s} | {task['arm']}",
            flush=True,
        )
    if dry_run:
        return {"tasks": tasks, "encoding": encoding}
    if root.exists():
        raise FileExistsError(f"Campaign root already exists: {root}. Use --status or --run-task; do not overwrite it.")

    base = load_training_config(inputs["training_config"])
    folds = frozen_folds(inputs["split"], smoke_transcripts=smoke_transcripts)
    K = load_K(capture / "artificial_ground_truth_kinetics_target_mean_one.parquet")
    excluded = {fold: [tid for tid in tids if len(K[tid]) <= 11] for fold, tids in folds.items()}
    folds = {fold: [tid for tid in tids if tid not in set(excluded[fold])] for fold, tids in folds.items()}
    ids, training = set().union(*map(set, folds.values())), set(folds["train"])
    lengths = {tid: len(K[tid]) for tid in ids}
    masks = {tid: np.ones(n, dtype=bool) for tid, n in lengths.items()}

    base_parent = resolve(yaml.safe_load(inputs["training_config"].read_text())["base_config"])
    encoding_inputs = [resolve(v) for k, v in base["paths"]["encodings"].items() if k != "datasets"]
    hashes = {
        str(p): file_hash(p)
        for p in [design_path, base_parent, *encoding_inputs, capture / "manifest.json", *inputs.values()]
        if p.is_file()
    }
    for name in (
        "capture_design.yaml",
        "bias_profile/coefficients.json",
        "biological_references.parquet",
        "artificial_ground_truth_kinetics_target_mean_one.parquet",
    ):
        p = capture / name
        hashes[str(p)] = file_hash(p)

    # Determine unique (lib_exposure, dataset_name) pairs needed across all mixed-depth schedules
    needed_pairs: set[tuple[float, str]] = set()
    for mix_id in design["depths"]:
        sched = schedule_for_mix_id(design, float(mix_id))
        for dname, lexp in sched["library_exposures"].items():
            needed_pairs.add((float(lexp), dname))

    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{root.name}-", dir=root.parent) as temp:
        stage = Path(temp)
        genes, _ = trim_sequences(inputs["sequences"], inputs["gene_map"], K, folds, base, stage / "sequences.parquet", 4000)
        write_json(stage / "folds.json", folds)
        (stage / "dataset_encoding.yaml").write_text(yaml.safe_dump(encoding, sort_keys=False))
        (stage / "capture_design.yaml").write_text(yaml.safe_dump(generator, sort_keys=False))
        coefficients = json.loads((capture / "bias_profile/coefficients.json").read_text())
        write_json(stage / "capture_coefficients.json", coefficients)

        qc_cache: dict[tuple[float, str], dict] = {}
        count_checks: dict[str, dict] = {}
        threshold = int(design["score"]["support_reads_per_replica"])
        support_mode = str(design["score"].get("support_mode", "both_replicas"))
        for lexp, name in sorted(needed_pairs):
            path = source_count_path(capture, lexp, name)
            digest = file_hash(path)
            if digest != source["output_sha256"][str(path.relative_to(capture))]:
                raise ValueError(f"Saved counts changed: {path}")
            hashes[str(path)] = digest
            print(f"[v2 Mixed-Depth QC] scoring E_d={lexp:<4} {name} on training fold...", flush=True)
            checks, qc = inspect_source_and_score(path, ids, training, lengths, masks, threshold, support_mode=support_mode)
            count_checks[f"{lexp}/{name}"] = checks
            qc_cache[(lexp, name)] = qc

        # Build the cross-depth HEK-style QC table per schedule (exposure = mix_id)
        records = []
        for mix_id in sorted(design["depths"]):
            sched = schedule_for_mix_id(design, float(mix_id))
            for name in sorted(encoding):
                lexp = float(sched["library_exposures"][name])
                records.append({
                    "dataset": name,
                    "exposure": float(mix_id),
                    "mix_schedule_name": sched["name"],
                    "library_exposure": lexp,
                    **qc_cache[(lexp, name)],
                })
        table = mixed_depth_component_score_table(records)
        table.to_csv(stage / "quality_scores.tsv", sep="\t", index=False)

        score_col = str(design["score"].get("column", "quality_score_01"))
        lower_is_better = bool(design["score"].get("lower_is_better", score_col == "quality_rank_score"))
        for task in tasks:
            names = task["datasets"]
            sub_table = table[table.exposure == task["depth"]]
            indexed_sub = sub_table.set_index("dataset")
            score_pi = score_reference(
                sub_table,
                names,
                int(design["score"]["power"]),
                score_column=score_col,
                lower_is_better=lower_is_better,
            )
            task["score_weights"] = score_pi
            task["reference_weights"] = score_pi if "score" in task["arm"] else {n: 1.0 / len(names) for n in names}
            task["replica_log_offsets_by_dataset_id"] = {
                str(encoding[n]): [
                    float(indexed_sub.loc[n, "replica_log_offset_rep1"]),
                    float(indexed_sub.loc[n, "replica_log_offset_rep2"]),
                ]
                for n in names
            }
            config = task_config(base, design, root, task, encoding)
            folder = stage / "runs" / task["task_id"]
            folder.mkdir(parents=True)
            (folder / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
            task["config"] = str(root / "runs" / task["task_id"] / "config.yaml")

        test = set(folds["test"])
        rows = []
        for batch in pq.ParquetFile(capture / "biological_references.parquet").iter_batches(batch_size=128):
            for row in batch.to_pylist():
                tid = row["transcript_id"]
                if tid in test:
                    rows.append({
                        "transcript_id": tid,
                        "gene_id": genes[tid],
                        "K": K[tid].tolist(),
                        "q_bar": row["q_bar"],
                        "profile_mask": masks[tid].tolist(),
                    })
        pq.write_table(pa.Table.from_pylist(rows), stage / "evaluation_truth.parquet", compression="zstd")
        code_paths = [ROOT / "run_ribounmix_mixed_depth_quality.py", *base_code_files()]
        prepared_hashes = {str(p.relative_to(stage)): file_hash(p) for p in stage.rglob("*") if p.is_file()}
        manifest = {
            "study_id": design["study_id"],
            "model_version": "RiboUnmix",
            "formulation": FORMULATION,
            "count_storage": design.get("count_storage", "source_triplets"),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "command": sys.argv,
            "smoke_only": smoke_transcripts is not None,
            "design": design,
            "tasks": tasks,
            "encoding": encoding,
            "fold_counts": {f: len(v) for f, v in folds.items()},
            "fold_id_hashes": {f: transcript_id_hash(v) for f, v in folds.items()},
            "sequence_only_excluded": excluded,
            "input_sha256": hashes,
            "code_sha256_at_preparation": {str(p.relative_to(ROOT)): file_hash(p) for p in code_paths},
            "prepared_sha256": prepared_hashes,
            "count_checks": count_checks,
            "batching_contract": {
                "batch_size": design["batch_size"],
                "unit": "distinct_transcripts",
                "pair_rows_per_full_batch": "32 * selected_dataset_count",
                "replicas_per_pair": 2,
                "accumulate_grad_batches": 1,
                "grouped_optimizer_batch": copy.deepcopy(design["grouped_optimizer_batch"]),
                "execution_microbatching": copy.deepcopy(design["execution_microbatching"]),
                "optimizer_steps_per_full_logical_batch": 1,
            },
            "qc_contract": {
                "training_id_hash": transcript_id_hash(folds["train"]),
                "validation_or_test_used": False,
                "K_q_or_capture_used_for_scoring": False,
                "formula": (
                    "cross-depth continuous geometric mean of three training-only QC components in (0, 1]; pi_d = s_d / sum_e s_e"
                    if score_col == "quality_score_01"
                    else "cross-depth sum of three component ranks (rank_depth + rank_transcript_support + rank_replicate_agreement); pi proportional to quality_rank_score^(-1)"
                ),
                "all_zero_pairs_retained": True,
                "source_counts_resampled": False,
            },
        }
        write_json(stage / "experiment_manifest.json", manifest)
        stage.rename(root)
    fits = sum(task["kind"] == "training" for task in tasks)
    print(f"[v2 mixed-depth prepared] {root}: {fits} fits and {len(tasks) - fits} pooling tasks", flush=True)
    return manifest


def run_task(root: Path, index: int, *, cpu: bool = False, allow_smoke: bool = False) -> None:
    manifest_path = root / "experiment_manifest.json"
    plan = json.loads(manifest_path.read_text())
    if "code_sha256_at_preparation" not in plan:
        with (root / "manifest_patch.lock").open("a") as mlock:
            fcntl.flock(mlock, fcntl.LOCK_EX)
            plan = json.loads(manifest_path.read_text())
            if "code_sha256_at_preparation" not in plan:
                code_paths = [ROOT / "run_ribounmix_mixed_depth_quality.py", *base_code_files()]
                plan["code_sha256_at_preparation"] = {str(p.relative_to(ROOT)): file_hash(p) for p in code_paths}
                write_json(manifest_path, plan)
    if not 0 <= index < len(plan["tasks"]):
        raise ValueError("Task index out of bounds")
    task = plan["tasks"][index]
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
            print(f"[v2 skip complete] {task['task_id']}", flush=True)
            return
        state = {
            "status": "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "scientific_fit": not plan["smoke_only"],
            "formulation": FORMULATION,
        }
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
    design = yaml.safe_load(design_path.read_text())
    score_col = str(design["score"].get("column", "quality_score_01"))
    lower_is_better = bool(design["score"].get("lower_is_better", score_col == "quality_rank_score"))
    power = int(design["score"].get("power", 1))

    q_path = root / "quality_scores.tsv"
    table = pd.read_csv(q_path, sep="\t")
    table = pd.concat(
        [add_continuous_quality_scores(g) for _, g in table.groupby("exposure", sort=False)],
        ignore_index=True,
    )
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
    code_paths = [ROOT / "run_ribounmix_mixed_depth_quality.py", *base_code_files()]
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
    parser.add_argument("--depths", help="Filter prepared tasks: comma-separated schedule IDs (1.0, 2.0, 3.0)")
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
        prepare(
            args.design.resolve(),
            root,
            smoke_transcripts=args.smoke_transcripts,
            dry_run=args.dry_run,
            max_epochs=args.max_epochs,
            training_seed=args.seed,
        )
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
