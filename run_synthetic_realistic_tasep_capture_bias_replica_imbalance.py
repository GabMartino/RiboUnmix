#!/usr/bin/env python3
"""Generate the Real-Data-Calibrated Inter-Replica Read-Depth Imbalance variant of
Datasets/Synthetic_realistic_tasep_capture_data ->
Datasets/Synthetic_realistic_tasep_capture_replica_imbalance_data.

Preserves exact directory structure, Parquet schemas, biophysical kinetics K_t,
3-regime Gillespie TASEP biological occupancy replicas q_t^(1), q_t^(2), and
16-library capture thinning profiles c_{t,d,i} of
Datasets/Synthetic_realistic_tasep_capture_data, while replacing the idealized
equal-depth assumption (replica_exposures = [1.0, 1.0]) with:
  1. Library-specific global replica depth splits rho_{d,r} (rho_{d,1} + rho_{d,2} = 2.0)
     spanning the 4 empirical tiers observed across 108 real multi-replica Ribo-seq
     datasets (1.15x mild -> 1.80x-2.35x moderate -> 3.20x-4.45x strong -> 6.50x-9.00x severe),
     mixed within every 4-library mechanism panel and alternating whether R1 or R2 is deeper.
  2. Gene-specific inter-replica biological/prep log-ratio jitter (sigma = 0.15, matching
     the empirical median robust log-ratio SD = 0.149 across the 108 real datasets) while
     preserving total two-replica expected exposure w_{d,t,1} + w_{d,t,2} == 2.0 per gene.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import platform
import shutil
import time
import uuid

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
import yaml

from run_synthetic_capture_bias import (
    CountWriter,
    file_hash,
    load_design as load_capture_design,
    write_json,
)
from run_synthetic_realistic_tasep_capture_bias import (
    BIO_SCHEMA,
    K_SCHEMA,
    OCC_SCHEMA,
    assign_initiation_interval,
    biological_profiles,
    compile_tasep_kernel,
    compute_biophysical_dwell_and_K,
    exposure_name,
    extract_consensus_tai_table,
    load_tasep_cdll,
    load_te_residuals,
    resolve,
    sample_counts,
    simulate_biological_replicas,
)
from Utils.synthetic_capture_features import (
    capture_effects,
    fragment_features,
    make_coefficients,
    stable_seed,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_DESIGN = ROOT / "config/experiment_designs/synthetic_realistic_tasep_capture_bias_replica_imbalance.yaml"
DEFAULT_OUTPUT = ROOT / "Datasets/Synthetic_realistic_tasep_capture_replica_imbalance_data"
STUDY_ID = "synthetic_realistic_tasep_capture_replica_imbalance_v1"

_WORKER_STATE: dict = {}


def compute_gene_replica_weights(
    rho: tuple[float, float] | list[float],
    gene_log_ratio_sd: float,
    imbalance_seed: int,
    dname: str,
    tid: str,
    target_sum: float = 2.0,
) -> tuple[np.ndarray, float]:
    """Compute gene-specific replica exposure weights w_{d,t} = [w_{d,t,1}, w_{d,t,2}]
    such that:
      - w_{d,t,1} + w_{d,t,2} == target_sum (2.0)
      - log(w_{d,t,2} / w_{d,t,1}) = log(rho_2 / rho_1) + eps_{d,t},
        where eps_{d,t} ~ Normal(0, gene_log_ratio_sd^2).
    Returns (w_array_shape_2, eps_dt).
    """
    rho1, rho2 = float(rho[0]), float(rho[1])
    base_log_ratio = np.log(rho2 / rho1)
    if gene_log_ratio_sd > 0.0:
        rng = np.random.Generator(
            np.random.PCG64(stable_seed(imbalance_seed, STUDY_ID, "gene_replica_jitter", dname, tid))
        )
        eps = float(rng.normal(0.0, gene_log_ratio_sd))
    else:
        eps = 0.0
    kappa_dt = float(np.exp(base_log_ratio + eps))
    w1 = target_sum / (1.0 + kappa_dt)
    w2 = target_sum * kappa_dt / (1.0 + kappa_dt)
    return np.array([w1, w2], dtype=np.float64), eps


def _init_worker(
    so_path: Path | None,
    design: dict,
    capture: dict,
    coefficients: dict,
    codon_tai: dict,
    lam: float,
    te_map: dict,
    datasets: list,
):
    _WORKER_STATE["lib"] = load_tasep_cdll(so_path) if so_path is not None else None
    _WORKER_STATE["design"] = design
    _WORKER_STATE["capture"] = capture
    _WORKER_STATE["coefficients"] = coefficients
    _WORKER_STATE["codon_tai"] = codon_tai
    _WORKER_STATE["lam"] = lam
    _WORKER_STATE["te_map"] = te_map
    _WORKER_STATE["datasets"] = datasets


def _process_transcript_item(item: tuple) -> dict | None:
    """Process one transcript either from precomputed biological references or from scratch."""
    mode = item[0]
    design = _WORKER_STATE["design"]
    capture = _WORKER_STATE["capture"]
    coefficients = _WORKER_STATE["coefficients"]
    datasets = _WORKER_STATE["datasets"]

    strength = float(capture["strength"])
    imb_cfg = design["replica_imbalance"]
    imb_seed = int(design.get("replica_imbalance_seed", 20261023))
    gene_log_sd = float(imb_cfg.get("gene_log_ratio_sd", 0.15))
    target_sum = float(imb_cfg.get("preserve_two_replica_sum", 2.0))
    lib_profiles = imb_cfg["library_profiles"]

    if mode == "precomputed_bio":
        _, tid, raw_codons, K_list, q1_list, q2_list, qbar_list, qss_list, raw_means_list, I_t, regime, log_ep_list = item
        codons = raw_codons[:-1]
        L = len(codons)
        if L <= 0:
            return None
        K = np.asarray(K_list, dtype=np.float64)
        q1 = np.asarray(q1_list, dtype=np.float64)
        q2 = np.asarray(q2_list, dtype=np.float64)
        q = np.stack([q1, q2], axis=0)
        q_bar = np.asarray(qbar_list, dtype=np.float64)
        q_ss = np.asarray(qss_list, dtype=np.float64)
        raw_means = np.asarray(raw_means_list, dtype=np.float64)
        raw_occ = q * raw_means[:, None]
        log_epistatic = np.asarray(log_ep_list, dtype=np.float64)
    else:
        _, tid, raw_codons = item
        codons = raw_codons[:-1]
        L = len(codons)
        if L <= 0:
            return None
        lib = _WORKER_STATE["lib"]
        codon_tai = _WORKER_STATE["codon_tai"]
        lam = _WORKER_STATE["lam"]
        te_map = _WORKER_STATE["te_map"]
        kin_cfg = design["kinetics"]
        tasep_cfg = design["tasep"]
        kinetic_seed = int(design["kinetic_seed"])
        tasep_seed = int(design["tasep_seed"])

        tau, K, log_epistatic = compute_biophysical_dwell_and_K(
            tid, codons, codon_tai, lam, kin_cfg, kinetic_seed
        )
        I_t, regime = assign_initiation_interval(tid, codons, te_map, tasep_cfg, tasep_seed)
        raw_occ, q_ss = simulate_biological_replicas(lib, tid, tau, I_t, tasep_cfg, tasep_seed)
        q = biological_profiles(raw_occ, design["occupancy_scale"])
        q_bar = 0.5 * (q[0] + q[1])

    pcc_qk = float(np.corrcoef(q_bar, K)[0, 1]) if (L >= 3 and np.std(q_bar) > 1e-12 and np.std(K) > 1e-12) else None
    pcc_ssk = float(np.corrcoef(q_ss, K)[0, 1]) if (L >= 3 and np.std(q_ss) > 1e-12 and np.std(K) > 1e-12) else None
    pcc_12 = float(np.corrcoef(q[0], q[1])[0, 1]) if (L >= 3 and np.std(q[0]) > 1e-12 and np.std(q[1]) > 1e-12) else None

    features = fragment_features(codons, capture)
    captures = {
        m["name"]: capture_effects(features, m, capture, coefficients)[0]
        for m in capture["mechanisms"]
    }
    unbiased_c = np.ones(L, dtype=np.float64)

    sampled_by_ed: dict[tuple[float, str], tuple[np.ndarray, np.ndarray, float, float, float, float]] = {}
    for dname, _, m, j in datasets:
        c = unbiased_c if m["kind"] == "no_bias" else captures[m["name"]][j]
        rho_d = lib_profiles[dname]["replica_exposures"]
        w_dt, _ = compute_gene_replica_weights(
            rho_d, gene_log_sd, imb_seed, dname, tid, target_sum=target_sum
        )
        q_weighted_sum = float((w_dt[:, None] * q).sum())

        for exposure in design["exposures"]:
            mu_before_sum = float(exposure) * q_weighted_sum
            mu = float(exposure) * w_dt[:, None] * q * c[None, :]
            s0 = stable_seed(
                design["count_seed"], STUDY_ID, dname, strength,
                design["occupancy_scale"], exposure, float(rho_d[0]), tid, 0
            )
            s1 = stable_seed(
                design["count_seed"], STUDY_ID, dname, strength,
                design["occupancy_scale"], exposure, float(rho_d[1]), tid, 1
            )
            a = sample_counts(mu[0], design["nb2_alpha"], s0)
            b = sample_counts(mu[1], design["nb2_alpha"], s1)
            sampled_by_ed[(exposure, dname)] = (
                a, b, mu_before_sum, float(mu.sum()), float(mu[0].sum()), float(mu[1].sum())
            )

    return {
        "tid": tid,
        "L": L,
        "K": K,
        "raw_occ": raw_occ,
        "q": q,
        "q_bar": q_bar,
        "q_ss": q_ss,
        "I_t": float(I_t),
        "regime": str(regime),
        "log_epistatic": log_epistatic,
        "complete_fragment_mask": features["complete_fragment_mask"],
        "pcc_qk": pcc_qk,
        "pcc_ssk": pcc_ssk,
        "pcc_12": pcc_12,
        "sampled_by_ed": sampled_by_ed,
    }


def prepare(
    design_path: Path = DEFAULT_DESIGN,
    output: Path = DEFAULT_OUTPUT,
    limit: int | None = None,
    flush_transcripts: int = 128,
    workers: int = 8,
    recompute_biology: bool = False,
) -> dict:
    """Generate the complete realistic synthetic benchmark with inter-replica read-depth imbalance."""
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output.parent / f".{output.name}.prepare.lock"
    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite existing collection: {output}")

        design = yaml.safe_load(design_path.read_text())
        if design.get("study_id") != STUDY_ID:
            raise ValueError(f"Unexpected study_id: {design.get('study_id')}")

        capture_design_path = resolve(design["inputs"]["capture_design"])
        if not capture_design_path.is_file():
            capture_design_path = ROOT / "config/experiment_designs/synthetic_capture_bias.yaml"
        capture, _ = load_capture_design(capture_design_path)
        coeff_path = resolve(design["inputs"]["capture_coefficients"])
        computed_coeffs = make_coefficients(capture, capture["feature_frequencies"])
        if coeff_path.is_file():
            coefficients = json.loads(coeff_path.read_text())
            if coefficients != computed_coeffs:
                raise ValueError("Capture coefficients do not match capture design")
        else:
            coefficients = computed_coeffs

        seq_path = resolve(design["inputs"]["sequences"])
        emb_path = resolve(design["inputs"]["sequence_embeddings"])
        te_path = resolve(design["inputs"]["te_residuals"])
        ref_root = resolve(design["inputs"].get("reference_benchmark_root", "Datasets/Synthetic_realistic_tasep_capture_data"))

        can_reuse_bio = (
            not recompute_biology
            and limit is None
            and (ref_root / "manifest.json").is_file()
            and (ref_root / "biological_references.parquet").is_file()
            and (ref_root / "artificial_ground_truth_kinetics_target_mean_one.parquet").is_file()
            and (ref_root / "artificial_ground_truth_tasep_occupancy_replicates.parquet").is_file()
        )

        sources = {
            "design": design_path.resolve(),
            "capture_design": capture_design_path,
            "sequences": seq_path,
            "sequence_embeddings": emb_path,
            "te_residuals": te_path,
            "generator": Path(__file__).resolve(),
            "capture_functions": ROOT / "Utils/synthetic_capture_features.py",
        }
        if coeff_path.is_file():
            sources["capture_coefficients"] = coeff_path
        if can_reuse_bio:
            sources["reference_manifest"] = ref_root / "manifest.json"
        hashes = {k: file_hash(p) for k, p in sources.items()}

        so_path = None if can_reuse_bio else compile_tasep_kernel()
        codon_tai, lam = extract_consensus_tai_table(emb_path)
        te_map = {} if can_reuse_bio else load_te_residuals(te_path)

        stage = output.parent / f".{output.name}.preparing-{uuid.uuid4().hex[:10]}"
        stage.mkdir()
        start = time.monotonic()

        writers: dict[tuple[float, str], CountWriter] = {}
        k_writer = None
        occ_writer = None
        bio_writer = None

        try:
            (stage / "bias_profile").mkdir()
            write_json(stage / "bias_profile/coefficients.json", coefficients)
            (stage / "design.yaml").write_text(design_path.read_text())
            (stage / "capture_design.yaml").write_text(capture_design_path.read_text())

            datasets = [("artificial_tasep_ground_truth", "tasep_gt", {"name": "ground_truth", "kind": "no_bias"}, 0)]
            datasets += [
                (f"artificial_tasep_{m['name']}_{lib_spec['name']}", f"tasep_{m['name']}_{lib_spec['name']}", m, j)
                for m in capture["mechanisms"]
                for j, lib_spec in enumerate(capture["libraries"])
            ]

            imb_cfg = design["replica_imbalance"]
            lib_profiles = imb_cfg["library_profiles"]
            for dname, *_ in datasets:
                if dname not in lib_profiles:
                    raise ValueError(f"Missing replica_imbalance.library_profiles entry for {dname}")
                rho = lib_profiles[dname]["replica_exposures"]
                if len(rho) != 2 or abs(float(rho[0]) + float(rho[1]) - 2.0) > 1e-6:
                    raise ValueError(f"Library {dname} replica_exposures must have length 2 and sum to 2.0: {rho}")

            for exposure in design["exposures"]:
                ename = exposure_name(exposure)
                for dname, _, m, _ in datasets:
                    prof = lib_profiles[dname]
                    writers[exposure, dname] = CountWriter(
                        stage / ename / f"{dname}_psite_counts_{ename}.parquet",
                        {
                            "study_id": STUDY_ID,
                            "biological_source": "from-scratch biophysical K_t + 3-regime Gillespie TASEP replicas",
                            "occupancy_scale": design["occupancy_scale"],
                            "post_capture_normalization": "false",
                            "capture_mechanism": m["name"],
                            "incoming_exposure_reads_per_codon": exposure,
                            "replica_exposures": json.dumps(design["replica_exposures"]),
                            "library_replica_exposures": json.dumps(prof["replica_exposures"]),
                            "target_global_replica_kappa": prof["target_kappa"],
                            "deeper_replica": prof["deeper_replica"],
                            "imbalance_tier": prof["tier"],
                            "gene_log_ratio_sd": imb_cfg["gene_log_ratio_sd"],
                            "nb2_alpha": design["nb2_alpha"],
                        },
                    )

            yield_stats = {
                exposure_name(e): {
                    dname: {
                        "imbalance_tier": lib_profiles[dname]["tier"],
                        "target_global_replica_kappa": float(lib_profiles[dname]["target_kappa"]),
                        "deeper_replica": int(lib_profiles[dname]["deeper_replica"]),
                        "library_replica_exposures": [float(x) for x in lib_profiles[dname]["replica_exposures"]],
                        "real_data_analog": str(lib_profiles[dname].get("real_data_analog", "")),
                        "expected_before_capture_two_replicas": 0.0,
                        "expected_after_capture_two_replicas": 0.0,
                        "expected_after_capture_replica_1": 0.0,
                        "expected_after_capture_replica_2": 0.0,
                        "sampled_total_reads_two_replicas": 0,
                        "sampled_reads_replica_1": 0,
                        "sampled_reads_replica_2": 0,
                        "all_zero_pairs_retained": 0,
                        "zero_replica_vectors_retained": 0,
                    }
                    for dname, *_ in datasets
                }
                for e in design["exposures"]
            }
            gene_ratios_by_ed: dict[tuple[str, str], list[float]] = {
                (exposure_name(e), dname): []
                for e in design["exposures"]
                for dname, *_ in datasets
            }
            gene_log_res_by_ed: dict[tuple[str, str], list[float]] = {
                (exposure_name(e), dname): []
                for e in design["exposures"]
                for dname, *_ in datasets
            }

            if can_reuse_bio:
                print(f"[realistic_tasep_replica_imbalance] Reusing verified biological ground truth from {ref_root}", flush=True)
                for fname in (
                    "artificial_ground_truth_kinetics_target_mean_one.parquet",
                    "artificial_ground_truth_tasep_occupancy_replicates.parquet",
                    "biological_references.parquet",
                ):
                    shutil.copy2(ref_root / fname, stage / fname)
            else:
                k_writer = pq.ParquetWriter(
                    stage / "artificial_ground_truth_kinetics_target_mean_one.parquet",
                    K_SCHEMA,
                    compression="zstd",
                )
                occ_writer = pq.ParquetWriter(
                    stage / "artificial_ground_truth_tasep_occupancy_replicates.parquet",
                    OCC_SCHEMA,
                    compression="zstd",
                )
                bio_writer = pq.ParquetWriter(
                    stage / "biological_references.parquet",
                    BIO_SCHEMA,
                    compression="zstd",
                )

            k_buf = {"sample": [], "transcript_id": [], "rib_profile": []}
            occ_buf = {"sample": [], "transcript_id": [], "rib_profile": []}
            bio_buf = {field.name: [] for field in BIO_SCHEMA}

            def flush_all():
                if k_writer is not None and k_buf["transcript_id"]:
                    k_writer.write_table(pa.Table.from_pydict(k_buf, schema=K_SCHEMA))
                    for v in k_buf.values():
                        v.clear()
                if occ_writer is not None and occ_buf["transcript_id"]:
                    occ_writer.write_table(pa.Table.from_pydict(occ_buf, schema=OCC_SCHEMA))
                    for v in occ_buf.values():
                        v.clear()
                if bio_writer is not None and bio_buf["transcript_id"]:
                    bio_writer.write_table(pa.Table.from_pydict(bio_buf, schema=BIO_SCHEMA))
                    for v in bio_buf.values():
                        v.clear()
                for w in writers.values():
                    w.flush()

            count_transcripts = 0
            codon_positions = 0
            regime_counts = Counter()
            pcc_qbar_K = []
            pcc_q1_q2 = []
            pcc_qss_K = []

            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_worker,
                initargs=(so_path, design, capture, coefficients, codon_tai, lam, te_map, datasets),
            ) as pool:
                if can_reuse_bio:
                    seq_pf = pq.ParquetFile(seq_path)
                    bio_pf = pq.ParquetFile(ref_root / "biological_references.parquet")
                    seq_iter = seq_pf.iter_batches(batch_size=flush_transcripts, columns=["transcript_id", "codons"], use_threads=False)
                    bio_iter = bio_pf.iter_batches(
                        batch_size=flush_transcripts,
                        columns=[
                            "transcript_id", "K_profile", "q_rep1", "q_rep2", "q_bar",
                            "q_steady_state", "raw_occupancy_means", "initiation_interval_sec",
                            "traffic_regime", "epistatic_log_residual",
                        ],
                        use_threads=False,
                    )
                    batch_pairs = zip(seq_iter, bio_iter)
                else:
                    seq_pf = pq.ParquetFile(seq_path)
                    batch_pairs = ((b, None) for b in seq_pf.iter_batches(batch_size=flush_transcripts, columns=["transcript_id", "codons"], use_threads=False))

                for seq_batch, bio_batch in batch_pairs:
                    items = []
                    if bio_batch is not None:
                        s_tids = seq_batch.column("transcript_id").to_pylist()
                        s_cods = seq_batch.column("codons").to_pylist()
                        b_tids = bio_batch.column("transcript_id").to_pylist()
                        if s_tids != b_tids:
                            raise ValueError("Transcript alignment mismatch between sequences and biological_references.parquet")
                        b_K = bio_batch.column("K_profile").to_pylist()
                        b_q1 = bio_batch.column("q_rep1").to_pylist()
                        b_q2 = bio_batch.column("q_rep2").to_pylist()
                        b_qb = bio_batch.column("q_bar").to_pylist()
                        b_qss = bio_batch.column("q_steady_state").to_pylist()
                        b_rm = bio_batch.column("raw_occupancy_means").to_pylist()
                        b_It = bio_batch.column("initiation_interval_sec").to_pylist()
                        b_reg = bio_batch.column("traffic_regime").to_pylist()
                        b_ep = bio_batch.column("epistatic_log_residual").to_pylist()
                        for idx in range(len(s_tids)):
                            if limit is not None and count_transcripts + len(items) >= limit:
                                break
                            items.append((
                                "precomputed_bio",
                                s_tids[idx], s_cods[idx], b_K[idx], b_q1[idx], b_q2[idx],
                                b_qb[idx], b_qss[idx], b_rm[idx], b_It[idx], b_reg[idx], b_ep[idx],
                            ))
                    else:
                        for tid_scalar, codons_scalar in zip(*seq_batch.columns):
                            if limit is not None and count_transcripts + len(items) >= limit:
                                break
                            items.append(("simulate", tid_scalar.as_py(), codons_scalar.as_py()))

                    if not items:
                        break

                    for res in pool.map(_process_transcript_item, items, chunksize=16):
                        if res is None:
                            continue
                        tid = res["tid"]
                        L = res["L"]
                        K = res["K"]
                        raw_occ = res["raw_occ"]
                        q = res["q"]
                        q_bar = res["q_bar"]
                        q_ss = res["q_ss"]
                        I_t = res["I_t"]
                        regime = res["regime"]
                        log_epistatic = res["log_epistatic"]

                        regime_counts[regime] += 1
                        if res["pcc_qk"] is not None:
                            pcc_qbar_K.append(res["pcc_qk"])
                        if res["pcc_ssk"] is not None:
                            pcc_qss_K.append(res["pcc_ssk"])
                        if res["pcc_12"] is not None:
                            pcc_q1_q2.append(res["pcc_12"])

                        if not can_reuse_bio:
                            k_buf["sample"].append("target_mean_one")
                            k_buf["transcript_id"].append(tid)
                            k_buf["rib_profile"].append(K.tolist())

                            occ_buf["sample"].extend([
                                "replicate_1_mean_psite_occupancy",
                                "replicate_2_mean_psite_occupancy",
                            ])
                            occ_buf["transcript_id"].extend([tid, tid])
                            occ_buf["rib_profile"].extend([raw_occ[0].tolist(), raw_occ[1].tolist()])

                            bio_buf["transcript_id"].append(tid)
                            bio_buf["K_profile"].append(K.tolist())
                            bio_buf["q_rep1"].append(q[0].tolist())
                            bio_buf["q_rep2"].append(q[1].tolist())
                            bio_buf["q_bar"].append(q_bar.tolist())
                            bio_buf["q_steady_state"].append(q_ss.tolist())
                            bio_buf["raw_occupancy_means"].append(raw_occ.mean(axis=1).tolist())
                            bio_buf["initiation_interval_sec"].append(I_t)
                            bio_buf["traffic_regime"].append(regime)
                            bio_buf["epistatic_log_residual"].append(log_epistatic.tolist())
                            bio_buf["complete_fragment_mask"].append(res["complete_fragment_mask"].tolist())

                        sampled_by_ed = res["sampled_by_ed"]
                        for dname, prefix, _, _ in datasets:
                            for exposure in design["exposures"]:
                                ename = exposure_name(exposure)
                                a, b, mu_before_sum, mu_after_sum, mu0_sum, mu1_sum = sampled_by_ed[(exposure, dname)]
                                writers[exposure, dname].add(tid, prefix, a, b)

                                sum_a = int(a.sum(dtype=np.int64))
                                sum_b = int(b.sum(dtype=np.int64))
                                st = yield_stats[ename][dname]
                                st["expected_before_capture_two_replicas"] += mu_before_sum
                                st["expected_after_capture_two_replicas"] += mu_after_sum
                                st["expected_after_capture_replica_1"] += mu0_sum
                                st["expected_after_capture_replica_2"] += mu1_sum
                                st["sampled_total_reads_two_replicas"] += sum_a + sum_b
                                st["sampled_reads_replica_1"] += sum_a
                                st["sampled_reads_replica_2"] += sum_b
                                st["all_zero_pairs_retained"] += int(not (a.any() or b.any()))
                                st["zero_replica_vectors_retained"] += int(not a.any()) + int(not b.any())

                                if sum_a > 0 and sum_b > 0:
                                    gene_ratios_by_ed[(ename, dname)].append(
                                        float(max(sum_a, sum_b) / min(sum_a, sum_b))
                                    )
                                if sum_a >= 25 and sum_b >= 25:
                                    gene_log_res_by_ed[(ename, dname)].append(
                                        float(np.log(sum_b / sum_a))
                                    )

                        count_transcripts += 1
                        codon_positions += L
                        if count_transcripts % 2000 == 0:
                            elapsed = time.monotonic() - start
                            print(f"[realistic_tasep_replica_imbalance] {count_transcripts:,} transcripts ({elapsed:.1f}s)", flush=True)

                    flush_all()
                    if limit is not None and count_transcripts >= limit:
                        break

            flush_all()
            if k_writer is not None:
                k_writer.close(); k_writer = None
            if occ_writer is not None:
                occ_writer.close(); occ_writer = None
            if bio_writer is not None:
                bio_writer.close(); bio_writer = None
            for w in writers.values():
                w.close()
            writers.clear()

            imbalance_audit: dict[str, dict] = {}
            for ename, by_dataset in yield_stats.items():
                imbalance_audit[ename] = {}
                for dname, st in by_dataset.items():
                    before = st["expected_before_capture_two_replicas"]
                    after = st["expected_after_capture_two_replicas"]
                    r1_reads = max(1, st["sampled_reads_replica_1"])
                    r2_reads = max(1, st["sampled_reads_replica_2"])
                    emp_kappa = float(max(r1_reads, r2_reads) / min(r1_reads, r2_reads))
                    g_ratios = np.asarray(gene_ratios_by_ed[(ename, dname)], dtype=np.float64)
                    g_logs = np.asarray(gene_log_res_by_ed[(ename, dname)], dtype=np.float64)
                    if len(g_logs) > 10:
                        centered_logs = g_logs - np.median(g_logs)
                        emp_log_sd = float(1.4826 * np.median(np.abs(centered_logs)))
                    else:
                        emp_log_sd = 0.0

                    st["expected_retained_fraction"] = after / before if before > 0 else 0.0
                    st["expected_outgoing_reads_per_codon_per_replica"] = after / (2.0 * codon_positions)
                    st["empirical_global_replica_kappa"] = emp_kappa
                    st["empirical_gene_kappa_p50"] = float(np.percentile(g_ratios, 50)) if len(g_ratios) else None
                    st["empirical_gene_kappa_p90"] = float(np.percentile(g_ratios, 90)) if len(g_ratios) else None
                    st["empirical_gene_log_ratio_robust_sd"] = emp_log_sd

                    imbalance_audit[ename][dname] = {
                        "tier": st["imbalance_tier"],
                        "target_global_replica_kappa": st["target_global_replica_kappa"],
                        "empirical_global_replica_kappa": emp_kappa,
                        "deeper_replica": st["deeper_replica"],
                        "library_replica_exposures": st["library_replica_exposures"],
                        "sampled_reads_replica_1": st["sampled_reads_replica_1"],
                        "sampled_reads_replica_2": st["sampled_reads_replica_2"],
                        "empirical_gene_kappa_p50": st["empirical_gene_kappa_p50"],
                        "empirical_gene_kappa_p90": st["empirical_gene_kappa_p90"],
                        "empirical_gene_log_ratio_robust_sd": emp_log_sd,
                        "real_data_analog": st["real_data_analog"],
                    }

            write_json(stage / "yield_summary.json", yield_stats)
            write_json(stage / "replica_imbalance_summary.json", imbalance_audit)
            (stage / "README.txt").write_text(
                "Realistic from-scratch synthetic Ribo-seq benchmark with Real-Data-Calibrated Inter-Replica Read-Depth Imbalance:\n"
                "1. Identical multi-scale biophysical K_t and 3-regime Gillespie TASEP biological replicas q_t^(1), q_t^(2) as Synthetic_realistic_tasep_capture_data.\n"
                "2. Identical 16-library capture thinning c_{t,d,i} in (0, 1] without post-capture normalization.\n"
                "3. Heterogeneous library-global replica depth splits rho_{d,r} (rho_{d,1}+rho_{d,2}=2.0) spanning 1.15x to 9.00x across the 4 libraries of each mechanism panel (mild A1, moderate A2, strong B1, severe B2, alternating deeper replica R1 vs R2).\n"
                "4. Per-gene inter-replica log-ratio jitter (sigma=0.15, matching the 0.149 median robust SD across 108 real Ribo-seq datasets) while preserving w_{d,t,1}+w_{d,t,2}=2.0.\n"
            )

            outputs = {str(p.relative_to(stage)): file_hash(p) for p in sorted(stage.rglob("*")) if p.is_file()}
            summary = {
                "complete": True,
                "study_id": STUDY_ID,
                "base_study_id": design.get("base_study_id"),
                "created_at": datetime.now(timezone.utc).isoformat(),
                "runtime_seconds": time.monotonic() - start,
                "transcripts": count_transcripts,
                "codon_positions": codon_positions,
                "calibrated_tai_lambda_sec": lam,
                "traffic_regime_counts": dict(regime_counts),
                "biological_agreement_summary": {
                    "median_pcc_qbar_vs_K": float(np.median(pcc_qbar_K)) if pcc_qbar_K else None,
                    "mean_pcc_qbar_vs_K": float(np.mean(pcc_qbar_K)) if pcc_qbar_K else None,
                    "median_pcc_qss_vs_K": float(np.median(pcc_qss_K)) if pcc_qss_K else None,
                    "median_pcc_q1_vs_q2": float(np.median(pcc_q1_q2)) if pcc_q1_q2 else None,
                },
                "datasets": [x[0] for x in datasets],
                "count_files": len(datasets) * len(design["exposures"]),
                "exposures": design["exposures"],
                "replica_exposures": design["replica_exposures"],
                "replica_imbalance_enabled": True,
                "gene_replica_log_ratio_sd": float(imb_cfg["gene_log_ratio_sd"]),
                "library_replica_exposures": {
                    dname: [float(x) for x in lib_profiles[dname]["replica_exposures"]]
                    for dname, *_ in datasets
                },
                "library_target_global_kappa": {
                    dname: float(lib_profiles[dname]["target_kappa"])
                    for dname, *_ in datasets
                },
                "nb2_alpha": design["nb2_alpha"],
                "occupancy_scale": design["occupancy_scale"],
                "post_capture_normalization": False,
                "source_paths": {
                    k: str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
                    for k, p in sources.items()
                },
                "source_sha256": hashes,
                "output_sha256": outputs,
                "software": {
                    "python": platform.python_version(),
                    "numpy": np.__version__,
                    "scipy": scipy.__version__,
                    "pyarrow": pa.__version__,
                    "yaml": yaml.__version__,
                },
            }
            write_json(stage / "manifest.json", summary)
            stage.rename(output)
            print(
                f"[realistic_tasep_replica_imbalance] Complete: {count_transcripts:,} transcripts, "
                f"{summary['count_files']} count tables in {summary['runtime_seconds']:.1f}s",
                flush=True,
            )
            return summary
        except BaseException as exc:
            for w in [k_writer, occ_writer, bio_writer, *writers.values()]:
                if w is not None:
                    try:
                        w.close()
                    except Exception:
                        pass
            write_json(stage / "generation_failed.json", {"complete": False, "error": str(exc)})
            raise


def verify(root: Path = DEFAULT_OUTPUT, check_sources: bool = True) -> dict:
    """Verify SHA-256 hashes and row counts of the generated collection."""
    root = Path(root).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    if not manifest.get("complete"):
        raise ValueError("Collection is marked incomplete")
    for rel, expected_hash in manifest["output_sha256"].items():
        fpath = root / rel
        if file_hash(fpath) != expected_hash:
            raise ValueError(f"Hash mismatch for {rel}")
        if "_psite_counts_" in rel:
            with pq.ParquetFile(fpath) as pf:
                if pf.metadata.num_rows != 3 * manifest["transcripts"]:
                    raise ValueError(f"Row count mismatch in {rel}")
    if check_sources:
        for name, spath in manifest["source_paths"].items():
            cand = Path(spath)
            if not cand.is_file():
                cand = resolve(spath)
            if file_hash(cand) != manifest["source_sha256"][name]:
                raise ValueError(f"Source file changed: {name}")
    print(f"[realistic_tasep_replica_imbalance] Verified {manifest['count_files']} count tables and all SHA-256 hashes.", flush=True)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "verify"])
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-transcripts", type=int, default=None)
    parser.add_argument("--flush-transcripts", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--recompute-biology", action="store_true")
    parser.add_argument("--outputs-only", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(
            args.design,
            args.output_root,
            args.max_transcripts,
            args.flush_transcripts,
            args.workers,
            args.recompute_biology,
        )
    else:
        verify(args.output_root, not args.outputs_only)
