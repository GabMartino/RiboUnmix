#!/usr/bin/env python3
"""Prepare and launch the first controlled synthetic-bias experiment.

Preparation streams saved TASEP occupancies and the MANE sequence table. It
creates one fixed q_bar per transcript, sequence-derived observation effects,
two independent NB2 count replicas per dataset, and an immutable 80/10/10
gene-disjoint split. GPU tasks are separate and never run during preparation.
The historical synthetic generator and all trained checkpoints are untouched.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from Utils.reliability_references import transcript_id_hash
from Utils.stratified_transcript_split import css_bin, css_count, sample_stratified_ids
from analyses.analyze_synthetic_input_data import iter_rows
from analyses.analyze_synthetic_tasep_occupancy_agreement import (
    iter_occupancy_replicates,
    normalize_occupancy,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_DESIGN = ROOT / "config/experiment_designs/synthetic_controlled_bias.yaml"
DATASETS = ("controlled_A", "controlled_B")
ALLOWED_KINDS = {"no_bias", "complementary", "unbalanced", "shared_artifact"}
ALLOWED_ARMS = {"full_original", "full_normalized", "gamma_unity"}
DATA_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("ribo", pa.list_(pa.float32())),
        ("ribo_cds_replicas", pa.list_(pa.list_(pa.int32()))),
        ("replica_ids", pa.list_(pa.string())),
        ("weight", pa.float32()),
    ]
)
ORACLE_SCHEMA = pa.schema(
    [
        ("transcript_id", pa.string()),
        ("q_bar", pa.list_(pa.float32())),
        ("H", pa.list_(pa.float32())),
        ("log_b_A", pa.list_(pa.float32())),
        ("log_b_B", pa.list_(pa.float32())),
        ("g_star_A", pa.list_(pa.float32())),
        ("g_star_B", pa.list_(pa.float32())),
    ]
)


def _json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _input_path(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.resolve()


def load_design(path: Path) -> tuple[dict[str, Any], dict[str, Path]]:
    design = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(design, dict) or design.get("study_id") != "synthetic_controlled_bias_v1":
        raise ValueError("Design must declare study_id: synthetic_controlled_bias_v1.")
    if int(design["count_replicas"]) != 2:
        raise ValueError("This first controlled experiment requires exactly two count replicas.")
    if int(design["max_cds_codons"]) < 2:
        raise ValueError("max_cds_codons must include sense codons and a terminal stop.")
    if not 0 < float(design["nb2_alpha"]) < 1:
        raise ValueError("nb2_alpha must be positive and below one for this design.")
    if float(design["nominal_reads_per_codon"]) <= 0:
        raise ValueError("nominal_reads_per_codon must be positive.")
    if float(design["bias_log_strength"]) < 0:
        raise ValueError("bias_log_strength cannot be negative.")
    fractions = float(design["test_fraction"]) + float(design["validation_fraction"])
    if fractions <= 0 or fractions >= 1:
        raise ValueError("Test and validation fractions must sum to a value in (0,1).")
    regimes = design["regimes"]
    names = [str(item["name"]) for item in regimes]
    if len(names) != len(set(names)) or not names:
        raise ValueError("Regime names must be unique and nonempty.")
    for item in regimes:
        if item["kind"] not in ALLOWED_KINDS:
            raise ValueError(f"Unknown regime kind: {item['kind']}")
        if item["kind"] == "unbalanced" and not 0 <= float(item["kappa"]) <= 1:
            raise ValueError("Unbalanced kappa must lie in [0,1].")
        if item["kind"] == "shared_artifact" and float(item["lambda"]) < 0:
            raise ValueError("Shared-artifact lambda cannot be negative.")
    arms = list(map(str, design["arms"]))
    if len(arms) != len(set(arms)) or set(arms) != ALLOWED_ARMS:
        raise ValueError(f"This design requires exactly the three arms {sorted(ALLOWED_ARMS)}.")
    inputs = {name: _input_path(value) for name, value in design["inputs"].items()}
    if set(inputs) != {"sequences", "gene_map", "occupancy", "training_config"}:
        raise ValueError("Design inputs must specify sequences, gene_map, occupancy, training_config.")
    return design, inputs


def _gene_mapping(path: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for row in iter_rows(path, ["transcript_id", "gene_id"]):
        tid = str(row["transcript_id"])
        if tid in mapping:
            raise ValueError(f"Duplicate transcript in gene map: {tid}")
        gene = row["gene_id"]
        if gene is None or not str(gene).strip():
            raise ValueError(f"Missing gene identifier for {tid}")
        mapping[tid] = str(gene)
    return mapping


def _occupancy_ids(path: Path) -> set[str]:
    counts: Counter[str] = Counter()
    for row in iter_rows(path, ["transcript_id"]):
        counts[str(row["transcript_id"])] += 1
    invalid = {tid: count for tid, count in counts.items() if count != 2}
    if invalid:
        raise ValueError(f"Expected two occupancy trajectories per transcript: {list(invalid.items())[:5]}")
    return set(counts)


def _sequence_index(
    path: Path,
    gene_map: dict[str, str],
    index_path: Path,
    max_cds_codons: int,
) -> tuple[sqlite3.Connection, dict[str, dict[str, Any]], dict[str, int]]:
    """Keep codons on disk; retain only IDs and scalar eligibility in RAM."""
    connection = sqlite3.connect(index_path)
    connection.execute(
        "CREATE TABLE sequences (tid TEXT PRIMARY KEY, codons BLOB NOT NULL)"
    )
    eligible: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    input_rows = 0
    too_long = 0
    for row in iter_rows(
        path, ["transcript_id", "codons", "conserved_stalling_sites"], batch_size=64
    ):
        input_rows += 1
        tid = str(row["transcript_id"])
        if tid in seen:
            raise ValueError(f"Duplicate master-sequence transcript: {tid}")
        seen.add(tid)
        if tid not in gene_map:
            raise ValueError(f"No gene identifier for master transcript {tid}")
        codons = [str(value).upper() for value in row["codons"]]
        if len(codons) < 3 or any(len(c) != 3 or set(c) - set("ACGT") for c in codons):
            raise ValueError(f"Invalid codon sequence for {tid}")
        if codons[-1] not in {"TAA", "TAG", "TGA"}:
            raise ValueError(f"{tid} lacks an annotated terminal stop codon")
        if len(codons) > max_cds_codons:
            too_long += 1
            continue
        connection.execute(
            "INSERT INTO sequences VALUES (?, ?)", (tid, "".join(codons).encode("ascii"))
        )
        sense_length = len(codons) - 1
        length_bin = int(np.searchsorted([250, 500, 1000, 2000], sense_length))
        eligible[tid] = {
            "gene_id": gene_map[tid],
            "sense_length": sense_length,
            "stratum": f"length_{length_bin}_{css_bin(css_count(row['conserved_stalling_sites']))}",
        }
        if input_rows % 1024 == 0:
            connection.commit()
    connection.commit()
    return connection, eligible, {"master_rows": input_rows, "excluded_max_cds": too_long}


def _fixed_gene_split(
    eligible: dict[str, dict[str, Any]], design: dict[str, Any]
) -> dict[str, list[str]]:
    """Allocate multi-transcript genes atomically, then stratify singletons."""
    n = len(eligible)
    if n < 20:
        raise ValueError("At least 20 eligible transcripts are needed for this split.")
    test_target = round(n * float(design["test_fraction"]))
    val_target = round(n * float(design["validation_fraction"]))
    train_target = n - test_target - val_target
    targets = {"train": train_target, "validation": val_target, "test": test_target}
    by_gene: dict[str, list[str]] = defaultdict(list)
    for tid, record in eligible.items():
        by_gene[str(record["gene_id"])].append(tid)
    multis = [sorted(ids) for _, ids in sorted(by_gene.items()) if len(ids) > 1]
    singletons = [ids[0] for _, ids in sorted(by_gene.items()) if len(ids) == 1]
    rng = np.random.default_rng(int(design["split_seed"]))
    fold: dict[str, list[str]] = {key: [] for key in targets}
    for index in rng.permutation(len(multis)):
        group = multis[int(index)]
        preferred = str(rng.choice(["train", "validation", "test"], p=[0.8, 0.1, 0.1]))
        destination = preferred if len(fold[preferred]) + len(group) <= targets[preferred] else "train"
        if len(fold[destination]) + len(group) > targets[destination]:
            raise ValueError("Gene groups exceed the requested split capacities.")
        fold[destination].extend(group)
    strata = {tid: str(eligible[tid]["stratum"]) for tid in singletons}
    available = singletons
    for name in ("test", "validation"):
        need = targets[name] - len(fold[name])
        chosen = sample_stratified_ids(
            candidate_ids=available,
            stratum_by_transcript=strata,
            target_count=need,
            rng=rng,
        )
        fold[name].extend(chosen)
        chosen_set = set(chosen)
        available = [tid for tid in available if tid not in chosen_set]
    fold["train"].extend(available)
    for name in fold:
        fold[name].sort()
        if len(fold[name]) != targets[name]:
            raise AssertionError(f"Incorrect {name} fold size")
    gene_sets = {
        name: {eligible[tid]["gene_id"] for tid in ids} for name, ids in fold.items()
    }
    if any(gene_sets[a] & gene_sets[b] for a, b in
           (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise AssertionError("A gene crossed transcript folds")
    if set().union(*(set(ids) for ids in fold.values())) != set(eligible):
        raise AssertionError("Split does not cover the complete eligible cohort")
    return fold


def _features(codon_blob: bytes, frequencies: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    triplets = np.frombuffer(codon_blob, dtype=np.uint8).reshape(-1, 3)
    sense = triplets[:-1]
    binary_1 = np.isin(sense[:, 2], [ord("G"), ord("C")]).astype(np.float64)
    binary_2 = (sense[:, 0] == ord("A")).astype(np.float64)
    p1, p2 = frequencies["gc_third"], frequencies["a_first"]
    return (
        (binary_1 - p1) / np.sqrt(p1 * (1 - p1)),
        (binary_2 - p2) / np.sqrt(p2 * (1 - p2)),
    )


def _train_feature_frequencies(
    connection: sqlite3.Connection, train_ids: list[str]
) -> dict[str, float]:
    total = count_gc3 = count_a1 = 0
    for tid in train_ids:
        row = connection.execute("SELECT codons FROM sequences WHERE tid=?", (tid,)).fetchone()
        if row is None:
            raise KeyError(f"Training sequence missing from index: {tid}")
        sense = np.frombuffer(row[0], dtype=np.uint8).reshape(-1, 3)[:-1]
        total += len(sense)
        count_gc3 += int(np.isin(sense[:, 2], [ord("G"), ord("C")]).sum())
        count_a1 += int((sense[:, 0] == ord("A")).sum())
    frequencies = {"gc_third": count_gc3 / total, "a_first": count_a1 / total}
    if any(not 0 < p < 1 for p in frequencies.values()):
        raise ValueError(f"Training feature has zero variance: {frequencies}")
    return frequencies


def _log_biases(
    f1: np.ndarray, f2: np.ndarray, regime: dict[str, Any], strength: float
) -> tuple[np.ndarray, np.ndarray]:
    kind = str(regime["kind"])
    if kind == "no_bias":
        return np.zeros_like(f1), np.zeros_like(f1)
    if kind == "complementary":
        return strength * f1, -strength * f1
    if kind == "unbalanced":
        kappa = float(regime["kappa"])
        return strength * f1, -kappa * strength * f1
    if kind == "shared_artifact":
        common = float(regime["lambda"]) * strength * f2
        return strength * f1 + common, -strength * f1 + common
    raise ValueError(f"Unsupported bias regime: {kind}")


def _mean_one(profile: np.ndarray) -> np.ndarray:
    mean = float(profile.mean())
    if not np.isfinite(profile).all() or mean <= 0:
        raise ValueError("Expected a finite profile with a positive positional mean")
    return profile / mean


def _seed_for(*items: Any) -> int:
    key = "|".join(map(str, items)).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")


def _sample_nb2(mu: np.ndarray, alpha: float, seed: int) -> np.ndarray:
    size = 1.0 / alpha
    probability = size / (size + mu)
    counts = np.random.default_rng(seed).negative_binomial(size, probability)
    if counts.max(initial=0) > np.iinfo(np.int32).max:
        raise OverflowError("Simulated count exceeds int32 storage")
    return counts.astype(np.int32)


def _oracle(
    q: np.ndarray, log_biases: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], float]:
    h = tuple(_mean_one(q * np.exp(value)) for value in log_biases)
    H = _mean_one(q * np.exp(0.5 * (log_biases[0] + log_biases[1])))
    g = tuple(
        (np.log(value) - np.log(H))
        - float(np.mean(np.log(value) - np.log(H)))
        for value in h
    )
    centered_error = float(np.max(np.abs(0.5 * (g[0] + g[1]))))
    for target, correction in zip(h, g, strict=True):
        recovered = _mean_one(H * np.exp(correction))
        if not np.allclose(recovered, target, rtol=1e-12, atol=1e-12):
            raise AssertionError("Normalized decoder does not reconstruct the oracle shape")
    return H, h, g, centered_error


def _write_rows(writer: pq.ParquetWriter, rows: list[dict[str, Any]], schema: pa.Schema) -> None:
    if rows:
        writer.write_table(pa.Table.from_pylist(rows, schema=schema))
        rows.clear()


def _generate_data(
    stage: Path,
    connection: sqlite3.Connection,
    eligible: dict[str, dict[str, Any]],
    frequencies: dict[str, float],
    design: dict[str, Any],
    occupancy_path: Path,
) -> dict[str, Any]:
    writers: dict[tuple[str, str], pq.ParquetWriter] = {}
    buffers: dict[tuple[str, str], list[dict[str, Any]]] = {}
    regime_by_name = {str(item["name"]): item for item in design["regimes"]}
    for name in regime_by_name:
        folder = stage / "data" / name
        folder.mkdir(parents=True, exist_ok=True)
        for dataset in DATASETS:
            key = (name, dataset)
            writers[key] = pq.ParquetWriter(folder / f"{dataset}.parquet", DATA_SCHEMA, compression="zstd")
            buffers[key] = []
        key = (name, "oracle")
        writers[key] = pq.ParquetWriter(folder / "oracle.parquet", ORACLE_SCHEMA, compression="zstd")
        buffers[key] = []
    diagnostics: dict[str, Any] = {
        "generated_transcripts": 0,
        "maximum_q_mean_one_deviation": 0.0,
        "maximum_H_mean_one_deviation": 0.0,
        "maximum_oracle_centering_deviation": 0.0,
        "zero_information_cells": 0,
    }
    seen: set[str] = set()
    alpha = float(design["nb2_alpha"])
    depth = float(design["nominal_reads_per_codon"])
    strength = float(design["bias_log_strength"])
    try:
        for tid, trajectories in iter_occupancy_replicates(occupancy_path):
            if tid not in eligible:
                continue
            if tid in seen:
                raise ValueError(f"Duplicate eligible occupancy transcript: {tid}")
            seen.add(tid)
            row = connection.execute("SELECT codons FROM sequences WHERE tid=?", (tid,)).fetchone()
            if row is None:
                raise KeyError(f"Eligible transcript lacks sequence: {tid}")
            f1, f2 = _features(row[0], frequencies)
            q1 = normalize_occupancy(trajectories["rep1"])
            q2 = normalize_occupancy(trajectories["rep2"])
            q = 0.5 * (q1 + q2)
            if q.size != int(eligible[tid]["sense_length"]) or f1.size != q.size:
                raise ValueError(f"Exact P-site/codon alignment failed for {tid}")
            if np.any(q <= 0):
                raise ValueError(f"Oracle log-effect evaluation requires positive q: {tid}")
            diagnostics["maximum_q_mean_one_deviation"] = max(
                diagnostics["maximum_q_mean_one_deviation"], abs(float(q.mean()) - 1.0)
            )
            for name, regime in regime_by_name.items():
                logs = _log_biases(f1, f2, regime, strength)
                H, expected_shapes, corrections, centering_error = _oracle(q, logs)
                diagnostics["maximum_H_mean_one_deviation"] = max(
                    diagnostics["maximum_H_mean_one_deviation"], abs(float(H.mean()) - 1.0)
                )
                diagnostics["maximum_oracle_centering_deviation"] = max(
                    diagnostics["maximum_oracle_centering_deviation"], centering_error
                )
                oracle = {
                    "transcript_id": tid,
                    "q_bar": q.astype(np.float32).tolist(),
                    "H": H.astype(np.float32).tolist(),
                    "log_b_A": logs[0].astype(np.float32).tolist(),
                    "log_b_B": logs[1].astype(np.float32).tolist(),
                    "g_star_A": corrections[0].astype(np.float32).tolist(),
                    "g_star_B": corrections[1].astype(np.float32).tolist(),
                }
                buffers[(name, "oracle")].append(oracle)
                for dataset, expected in zip(DATASETS, expected_shapes, strict=True):
                    mu = depth * expected
                    replicas = [
                        _sample_nb2(
                            mu,
                            alpha,
                            _seed_for(design["count_seed"], name, tid, dataset, replicate),
                        )
                        for replicate in range(2)
                    ]
                    if not np.any(replicas[0]) and not np.any(replicas[1]):
                        diagnostics["zero_information_cells"] += 1
                        raise ValueError(
                            f"Both count replicas have zero reads for {name}/{dataset}/{tid}; "
                            "do not silently exclude this training cell."
                        )
                    consensus = 0.5 * (replicas[0].astype(np.float64) + replicas[1])
                    buffers[(name, dataset)].append(
                        {
                            "id": tid,
                            "ribo": np.append(consensus, 0).astype(np.float32).tolist(),
                            "ribo_cds_replicas": [
                                np.append(replica, 0).astype(np.int32).tolist()
                                for replica in replicas
                            ],
                            "replica_ids": ["rep1", "rep2"],
                            "weight": 1.0,
                        }
                    )
            diagnostics["generated_transcripts"] += 1
            if diagnostics["generated_transcripts"] % 64 == 0:
                for key, writer in writers.items():
                    _write_rows(writer, buffers[key], ORACLE_SCHEMA if key[1] == "oracle" else DATA_SCHEMA)
            if diagnostics["generated_transcripts"] % 1000 == 0:
                print(f"[prepare] generated {diagnostics['generated_transcripts']:,} transcripts", flush=True)
        if seen != set(eligible):
            missing = sorted(set(eligible) - seen)
            raise ValueError(f"Occupancy scan missed eligible transcripts: {missing[:5]}")
        for key, writer in writers.items():
            _write_rows(writer, buffers[key], ORACLE_SCHEMA if key[1] == "oracle" else DATA_SCHEMA)
    finally:
        for writer in writers.values():
            writer.close()
    if any(diagnostics[key] > 1e-10 for key in (
        "maximum_q_mean_one_deviation", "maximum_H_mean_one_deviation",
        "maximum_oracle_centering_deviation"
    )):
        raise AssertionError(f"Oracle numerical identity failed: {diagnostics}")
    return diagnostics


def _resolved_config(
    base: dict[str, Any],
    design: dict[str, Any],
    inputs: dict[str, Path],
    root: Path,
    task_id: str,
    regime: str,
    arm: str,
) -> dict[str, Any]:
    cfg = copy.deepcopy(base)
    cfg.pop("defaults", None)
    cfg["name"] = task_id
    cfg["dataset_config"] = {
        "_name_": f"controlled_bias_{regime}",
        "dataset_path": {
            dataset: str(root / "data" / regime / f"{dataset}.parquet")
            for dataset in DATASETS
        },
    }
    cfg["experiment"].update(
        seed=int(design["training_seed"]),
        dataset=list(DATASETS),
        from_checkpoint=False,
        train=True,
        predict=True,
    )
    cfg["prediction"].update(
        # Predict both dataset rows on test, preserving count reconstruction.
        # run_task subsequently validates their identical sequence-only L.
        checkpoint_variants=["best_val_loss"], sequence_only_shared_profile=False
    )
    cfg["split"].update(
        master_dataset_universe=list(DATASETS),
        external_manifest=str(root / "transcript_split_manifest.json"),
        external_panel_name=task_id,
    )
    cfg["paths"]["sequences_path"] = str(inputs["sequences"])
    cfg["paths"]["encodings"]["datasets"] = str(root / "dataset_encoding.yaml")
    for key, value in cfg["paths"]["encodings"].items():
        if key != "datasets":
            cfg["paths"]["encodings"][key] = str(_input_path(value))
    task_root = root / "runs" / task_id
    for key, folder in (("checkpoints", "checkpoints"), ("logs", "logs"), ("results", "predictions")):
        cfg["paths"][key] = str(task_root / folder)
    cfg["data"].update(
        max_cds_codons=int(design["max_cds_codons"]),
        multiprocessing_context="spawn",
        minimum_positive_datasets_per_transcript=2,
        train_sampling_strategy="transcript_grouped_multidataset_pairs",
    )
    cfg["data"]["dataset_quality_ranking"]["path"] = ""
    cfg["model"]["mean_correction"] = "unity" if arm == "gamma_unity" else "learned"
    cfg["model"]["mass_conservation"] = arm == "full_normalized"
    cfg["model"]["alpha_mode"] = "fixed"
    cfg["model"]["fixed_alpha"] = float(design["nb2_alpha"])
    cfg["model"]["dataset_bias_params"]["num_datasets"] = len(DATASETS)
    cfg["model"]["gamma_centering"]["mode"] = "fixed_reference"
    cfg["model"]["gamma_centering"]["reference"].update(
        dataset_names=None, weighting="equal", quality_rank_power=0.0, minimum_datasets=2
    )
    # The module pairs a fixed dispersion head with fixed_alpha mode. With
    # beta=0, this uses the ordinary, unreweighted NB2 objective.
    cfg["loss"]["experiment_mode"] = "fixed_alpha"
    cfg["loss"]["nb_mean_gradient_beta"] = 0.0
    cfg["loss"]["sample_reduction"] = "transcript_balanced"
    cfg["trainer"]["devices"] = [0]
    cfg["trainer"]["use_distributed_sampler"] = False
    cfg["trainer"]["log_every_n_steps"] = 25
    cfg["callbacks"]["save_best_pcc_checkpoint"] = False
    cfg["metrics"]["log_example_plot"] = False
    cfg["metrics"]["log_validation_transcript_mu_pcc_distribution"] = False
    # The historical validation diagnostic compares L with K, not with this
    # experiment's q/H oracle. Keep oracle evaluation fully held out and post-hoc.
    cfg["synthetic_ground_truth"] = {"enabled": False, "latent_path": None, "observed_path": None}
    return cfg


def _tasks(design: dict[str, Any], root: Path) -> list[dict[str, Any]]:
    tasks = []
    for regime in design["regimes"]:
        for arm in design["arms"]:
            task_id = f"synthetic_controlled_{regime['name']}_{arm}_seed{design['training_seed']}"
            task_root = root / "runs" / task_id
            tasks.append(
                {
                    "index": len(tasks),
                    "task_id": task_id,
                    "regime": regime["name"],
                    "arm": arm,
                    "root": str(task_root),
                    "config": str(task_root / "config.yaml"),
                    "command": [
                        "python", "-u", str(ROOT / "main_ribounmix_synthetic.py"),
                        f"--config-path={task_root}", "--config-name=config",
                        f"hydra.run.dir={task_root / 'hydra'}", "hydra.job.chdir=false",
                    ],
                }
            )
    return tasks


def _split_manifest(design: dict[str, Any], split: dict[str, list[str]], tasks: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "manifest_version": 1,
        "study_id": design["study_id"],
        "panels": {task["task_id"]: list(DATASETS) for task in tasks},
        "panel_train_eligible_ids": {task["task_id"]: split["train"] for task in tasks},
        "common_validation_ids": split["validation"],
        "common_test_ids": split["test"],
        "fold_id_hashes": {name: transcript_id_hash(ids) for name, ids in split.items()},
    }


def _preflight_training_configs(
    tasks: list[dict[str, Any]], configs: dict[str, dict[str, Any]]
) -> None:
    """Exercise Lightning's configuration contract before generating count files."""
    import torch
    from omegaconf import OmegaConf

    from Models.RiboUnmix import RiboUnmix
    from Models.RiboUnmixLightningModule import RiboUnmixLightningModule

    for arm in sorted(ALLOWED_ARMS):
        task = next(task for task in tasks if task["arm"] == arm)
        cfg = configs[task["task_id"]]
        model = torch.nn.Identity()
        model.FORMULATION = RiboUnmix.FORMULATION
        model.alpha_mode = str(cfg["model"]["alpha_mode"])
        model.fixed_alpha = float(cfg["model"]["fixed_alpha"])
        RiboUnmixLightningModule(
            model,
            OmegaConf.create(cfg),
            dataset_encoding={name: index for index, name in enumerate(DATASETS)},
        )
    print("Preflight: all controlled arms satisfy the Lightning loss/dispersion contract")


def prepare(
    design_path: Path, output_root: Path, *, max_transcripts: int | None, dry_run: bool
) -> dict[str, Any]:
    design, inputs = load_design(design_path)
    if output_root.exists():
        manifest = output_root / "experiment_manifest.json"
        if not manifest.is_file():
            raise FileExistsError(f"Output root exists without a completed design: {output_root}")
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if saved["design_sha256"] != _hash_file(design_path):
            raise ValueError("Prepared design differs from the requested design; choose a new output root.")
        if saved["smoke_only"] != (max_transcripts is not None):
            raise ValueError("Cannot mix smoke and full preparation in one output root.")
        for name, expected_hash in saved["code_sha256"].items():
            if _hash_file(ROOT / name) != expected_hash:
                raise ValueError(
                    f"Prepared code changed: {name}. Choose a new output root; "
                    "do not edit the saved manifest or configs."
                )
        print(f"Prepared design already exists: {output_root}")
        return saved
    tasks = _tasks(design, output_root)
    base = yaml.safe_load(inputs["training_config"].read_text(encoding="utf-8"))
    resolved_configs = {
        task["task_id"]: _resolved_config(
            base, design, inputs, output_root, task["task_id"],
            task["regime"], task["arm"],
        )
        for task in tasks
    }
    _preflight_training_configs(tasks, resolved_configs)
    output_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output_root.name}.prepare_", dir=output_root.parent) as temp:
        stage = Path(temp)
        gene_map = _gene_mapping(inputs["gene_map"])
        connection, eligible, eligibility = _sequence_index(
            inputs["sequences"], gene_map, stage / "sequence_index.sqlite",
            int(design["max_cds_codons"]),
        )
        try:
            occupancy_ids = _occupancy_ids(inputs["occupancy"])
            missing = sorted(set(eligible) - occupancy_ids)
            if missing:
                raise ValueError(f"Eligible sequences lack saved TASEP occupancy: {missing[:5]}")
            if max_transcripts is not None:
                if max_transcripts < 20:
                    raise ValueError("--max-transcripts must be at least 20.")
                eligible = {tid: eligible[tid] for tid in sorted(eligible)[:max_transcripts]}
            split = _fixed_gene_split(eligible, design)
            frequencies = _train_feature_frequencies(connection, split["train"])
            plan = {
                "study_id": design["study_id"],
                "design_sha256": _hash_file(design_path),
                "smoke_only": max_transcripts is not None,
                "training_seed": int(design["training_seed"]),
                "split_seed": int(design["split_seed"]),
                "count_seed": int(design["count_seed"]),
                "count_replicas": 2,
                "nominal_reads_per_codon": float(design["nominal_reads_per_codon"]),
                "nb2_alpha": float(design["nb2_alpha"]),
                "source_paths": {name: str(path) for name, path in inputs.items()},
                "eligibility": {**eligibility, "eligible_transcripts": len(eligible)},
                "split_sizes": {name: len(ids) for name, ids in split.items()},
                "fold_id_hashes": {name: transcript_id_hash(ids) for name, ids in split.items()},
                "training_only_feature_frequencies": frequencies,
                "tasks": tasks,
                "limitations": [
                    "One model initialization: uncertainty across optimization seeds is not estimated.",
                    "The oracle H is an identifiability reference, not an independent biological truth.",
                    "Gene-disjoint splitting does not exclude all cross-gene sequence homology.",
                ],
            }
            print(
                f"Contract: {len(eligible):,} eligible; split="
                f"{plan['split_sizes']}; {len(tasks)} single-GPU trainings; "
                f"one training seed={design['training_seed']}"
            )
            for task in tasks:
                print(f"[{task['index']:02d}] {task['task_id']}\n    {' '.join(task['command'])}")
            if dry_run:
                return plan
            plan["source_sha256"] = {name: _hash_file(path) for name, path in inputs.items()}
            plan["code_sha256"] = {
                name: _hash_file(ROOT / name)
                for name in (
                    "run_synthetic_controlled_bias.py", "main_ribounmix_synthetic.py",
                    "main_ribounmix_multidataset.py",
                    "analyses/analyze_synthetic_tasep_occupancy_agreement.py",
                    "Models/RiboUnmixLightningModule.py",
                    "Models/RiboUnmix/RiboUnmix.py",
                    "Dataloaders/RiboUnmixMultiDataset/RiboUnmixMultiDatasetDataModule.py",
                    "Dataloaders/RiboUnmixMultiDataset/RiboUnmixMultiDataset.py",
                )
            }
            _json(stage / "transcript_split_manifest.json", _split_manifest(design, split, tasks))
            (stage / "dataset_encoding.yaml").write_text(
                yaml.safe_dump({name: i for i, name in enumerate(DATASETS)}, sort_keys=False),
                encoding="utf-8",
            )
            _json(stage / "feature_definition.json", {
                "features": ["third codon nucleotide is G/C", "first codon nucleotide is A"],
                "standardization": "codon-pooled Bernoulli mean and SD on train transcripts only",
                "training_frequencies": frequencies,
                "regimes": design["regimes"],
            })
            diagnostics = _generate_data(
                stage, connection, eligible, frequencies, design, inputs["occupancy"]
            )
            plan["generator_validation"] = diagnostics
            plan["config_sha256"] = {}
            for task in tasks:
                cfg = resolved_configs[task["task_id"]]
                target = stage / "runs" / task["task_id"] / "config.yaml"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
                plan["config_sha256"][task["task_id"]] = _hash_file(target)
            plan["generated_data_sha256"] = {
                str(path.relative_to(stage)): _hash_file(path)
                for path in sorted((stage / "data").rglob("*.parquet"))
            }
            (stage / "sequence_index.sqlite").unlink()
            _json(stage / "experiment_manifest.json", plan)
        finally:
            connection.close()
        if output_root.exists():
            raise FileExistsError(f"Output appeared during preparation: {output_root}")
        shutil.move(str(stage), str(output_root))
        print(f"Prepared immutable synthetic campaign: {output_root}")
        return plan


def run_task(output_root: Path, index: int, *, resume: bool = False) -> None:
    manifest_path = output_root / "experiment_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Prepare data before GPU training: {manifest_path}")
    plan = json.loads(manifest_path.read_text(encoding="utf-8"))
    if plan["smoke_only"]:
        raise RuntimeError("Smoke-test artifacts cannot be used for model training.")
    tasks = plan["tasks"]
    if index < 0 or index >= len(tasks):
        raise IndexError(f"Task index {index} is outside 0..{len(tasks)-1}")
    task = tasks[index]
    task_root = Path(task["root"])
    if _hash_file(Path(task["config"])) != plan["config_sha256"][task["task_id"]]:
        raise ValueError("Resolved training config changed after preparation.")
    for name, expected_hash in plan["code_sha256"].items():
        if _hash_file(ROOT / name) != expected_hash:
            raise ValueError(f"Training code changed after preparation: {name}")
    sequence_path = Path(plan["source_paths"]["sequences"])
    if _hash_file(sequence_path) != plan["source_sha256"]["sequences"]:
        raise ValueError("Master sequence table changed after preparation.")
    for dataset in DATASETS:
        relative = f"data/{task['regime']}/{dataset}.parquet"
        dataset_path = output_root / relative
        if not dataset_path.is_file():
            raise FileNotFoundError(f"Missing prepared dataset: {dataset_path}")
        if _hash_file(dataset_path) != plan["generated_data_sha256"][relative]:
            raise ValueError(f"Generated dataset changed after preparation: {relative}")
    with (task_root / "execution.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process is already running {task['task_id']}") from exc
        _run_task_locked(output_root, task, resume=resume)


def _run_task_locked(output_root: Path, task: dict[str, Any], *, resume: bool) -> None:
    task_root = Path(task["root"])
    status_path = task_root / "execution_status.json"
    previous = json.loads(status_path.read_text()) if status_path.is_file() else None
    checkpoint_paths = list((task_root / "checkpoints").rglob("*.ckpt"))
    if previous and previous.get("status") == "complete":
        if not resume:
            raise FileExistsError(f"Completed task already exists: {task_root}")
        for field in ("best_val_checkpoint", "test_count_predictions", "common_test_L_profiles"):
            if not Path(previous[field]).is_file():
                raise FileNotFoundError(f"Completed task has missing {field}: {previous[field]}")
        print(f"[skip complete] {task['task_id']}")
        return
    if not resume and (previous is not None or checkpoint_paths):
        raise FileExistsError(
            f"Run already attempted: {task_root}. Use --resume-task for a full-state resume."
        )
    last_paths = list((task_root / "checkpoints").rglob("last.ckpt"))
    if resume and len(last_paths) > 1:
        raise RuntimeError(f"Ambiguous full-state checkpoints for {task['task_id']}: {last_paths}")
    if resume and not last_paths and (previous is not None or checkpoint_paths):
        raise RuntimeError(
            f"Cannot exactly resume {task['task_id']}: no full-state last.ckpt exists. "
            "Do not restart Adam and label it continuation."
        )
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one allocated CUDA GPU to each task; no DDP.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Configured bf16-mixed precision requires BF16 GPU support.")
    command = [sys.executable, *task["command"][1:]]
    if last_paths:
        command.extend([
            "experiment.from_checkpoint=true",
            "+experiment.resume_training_state=true",
            f"+experiment.resume_checkpoint_path={last_paths[0]}",
        ])
    attempt_index = 1 if previous is None else int(previous.get("attempt_index", 1)) + 1
    log_path = task_root / ("train.log" if attempt_index == 1 else f"train_resume_{attempt_index:02d}.log")
    state = {
        "status": "running",
        "task_id": task["task_id"],
        "attempt_index": attempt_index,
        "resume_checkpoint": str(last_paths[0]) if last_paths else None,
        "command": command,
        "log_path": str(log_path),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "gpu": torch.cuda.get_device_name(0),
    }
    _json(status_path, state)
    try:
        with log_path.open("w", encoding="utf-8") as handle:
            result = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=False)
        state["exit_code"] = result.returncode
        checkpoints = list((task_root / "checkpoints").rglob("val-loss-*.ckpt"))
        count_predictions = list(
            (task_root / "predictions").rglob("predictions_main_test_best_val_loss_*.parquet")
        )
        if result.returncode != 0 or len(checkpoints) != 1 or len(count_predictions) != 1:
            raise RuntimeError(
                f"Task exited {result.returncode}; best-val checkpoints={len(checkpoints)}, "
                f"test count-prediction files={len(count_predictions)}. "
                f"Inspect {log_path}"
            )
        split = json.loads((output_root / "transcript_split_manifest.json").read_text())
        shared_path = task_root / "common_test_L_profiles.parquet"
        _export_L_from_multidataset_prediction(
            count_predictions[0], shared_path, split["common_test_ids"], task["task_id"]
        )
        state.update(status="complete", best_val_checkpoint=str(checkpoints[0]),
                     test_count_predictions=str(count_predictions[0]),
                     common_test_L_profiles=str(shared_path))
    except BaseException as exc:
        state.update(status="failed_or_interrupted", error=str(exc))
        raise
    finally:
        state["ended_at"] = datetime.now(timezone.utc).isoformat()
        _json(status_path, state)


def _export_L_from_multidataset_prediction(
    prediction_path: Path,
    output_path: Path,
    expected_transcript_ids: list[str],
    run_id: str,
) -> int:
    """Collapse two test dataset rows only after exact L/coordinate agreement.

    The production sequence-only mode emits one L row but no dataset-specific
    count predictions. This export preserves both endpoints without another
    GPU pass. Test profiles are small enough to retain two arrays per ID here.
    """
    columns = ["transcript_id", "dataset_id", "length", "mask", "codon_ids", "L_bio"]
    available = set(pq.read_schema(prediction_path).names)
    missing = sorted(set(columns) - available)
    if missing:
        raise KeyError(f"Test prediction lacks shared-profile fields: {missing}")
    expected = set(map(str, expected_transcript_ids))
    if len(expected) != len(expected_transcript_ids):
        raise ValueError("Test split contains duplicate transcript IDs")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in iter_rows(prediction_path, columns, batch_size=32):
        tid = str(row["transcript_id"])
        if tid not in expected:
            raise ValueError(f"Unexpected test prediction transcript: {tid}")
        grouped[tid].append(row)
        if len(grouped[tid]) > len(DATASETS):
            raise ValueError(f"More than two test prediction rows for {tid}")
    if set(grouped) != expected:
        raise ValueError(f"Missing test prediction IDs: {sorted(expected - set(grouped))[:5]}")
    output_rows: list[dict[str, Any]] = []
    for tid in expected_transcript_ids:
        pair = sorted(grouped[tid], key=lambda row: int(row["dataset_id"]))
        if len(pair) != 2 or [int(row["dataset_id"]) for row in pair] != [0, 1]:
            raise ValueError(f"Expected dataset IDs 0 and 1 for {tid}")
        first, second = pair
        length = int(first["length"])
        if int(second["length"]) != length:
            raise ValueError(f"Test prediction lengths differ for {tid}")
        if first["mask"] != second["mask"] or first["codon_ids"] != second["codon_ids"]:
            raise ValueError(f"Test codon coordinates or masks differ for {tid}")
        values = np.asarray(first["L_bio"], dtype=np.float64)
        other = np.asarray(second["L_bio"], dtype=np.float64)
        mask = np.asarray(first["mask"], dtype=bool)
        if values.shape != other.shape or values.shape != mask.shape or mask.ndim != 1:
            raise ValueError(f"Invalid L/mask shapes for {tid}")
        if length != values.size or not mask.all():
            raise ValueError(f"Invalid modeled-codon length or mask for {tid}")
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError(f"Non-finite or nonpositive L for {tid}")
        if not np.allclose(values, other, rtol=1e-6, atol=1e-6):
            raise ValueError(f"L depends on dataset row at inference for {tid}")
        mean = float(values.mean())
        if abs(mean - 1.0) > 1e-4:
            raise ValueError(f"L is not mean-one for {tid}: {mean}")
        output_rows.append({
            "transcript_id": tid,
            "transcript_length": length,
            "L_t": values.astype(np.float32).tolist(),
            "valid_position_mask": mask.tolist(),
            "codon_ids": list(map(int, first["codon_ids"])),
            "run_id": run_id,
            "N": len(DATASETS),
            "subset_identifier": None,
            "L_mean": mean,
        })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(output_rows), output_path, compression="zstd")
    return len(output_rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--max-transcripts", type=int, default=None,
                        help="Preparation smoke test only; resulting root cannot train")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--run-task", type=int, metavar="INDEX")
    action.add_argument("--resume-task", type=int, metavar="INDEX")
    args = parser.parse_args(argv)
    root = args.output_root.expanduser().resolve()
    task_index = args.run_task if args.run_task is not None else args.resume_task
    if task_index is not None:
        if args.max_transcripts is not None:
            parser.error("--max-transcripts is only valid with --dry-run or --prepare")
        run_task(root, task_index, resume=args.resume_task is not None)
    else:
        prepare(args.design.expanduser().resolve(), root,
                max_transcripts=args.max_transcripts, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
