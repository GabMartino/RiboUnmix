#!/usr/bin/env python3
"""Generate realistic from-scratch synthetic Ribo-seq benchmark:
Multi-scale biophysical K_t -> 3-regime physiological TASEP replicas q_t^(r) ->
16-library capture thinning c_{t,d,i} in (0, 1] -> NB2 count tables.

Preserves exact directory structure and Parquet schemas of
Datasets/Synthetic_tasep_capture_data while generating K_t and TASEP
occupancy replicas from first principles using low-RAM multiprocessing.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import ctypes
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import uuid

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
from scipy.ndimage import gaussian_filter1d
import yaml

from run_synthetic_capture_bias import (
    CountWriter,
    file_hash,
    load_design as load_capture_design,
    write_json,
)
from Utils.synthetic_capture_features import (
    capture_effects,
    fragment_features,
    make_coefficients,
    stable_seed,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_DESIGN = ROOT / "config/experiment_designs/synthetic_realistic_tasep_capture_bias.yaml"
DEFAULT_OUTPUT = ROOT / "Datasets/Synthetic_realistic_tasep_capture_data"
STUDY_ID = "synthetic_realistic_tasep_capture_no_product_normalization_v1"

K_SCHEMA = pa.schema([
    ("sample", pa.string()),
    ("transcript_id", pa.string()),
    ("rib_profile", pa.list_(pa.float64())),
])

OCC_SCHEMA = pa.schema([
    ("sample", pa.string()),
    ("transcript_id", pa.string()),
    ("rib_profile", pa.list_(pa.float64())),
])

BIO_SCHEMA = pa.schema([
    ("transcript_id", pa.string()),
    ("K_profile", pa.list_(pa.float64())),
    ("q_rep1", pa.list_(pa.float64())),
    ("q_rep2", pa.list_(pa.float64())),
    ("q_bar", pa.list_(pa.float64())),
    ("q_steady_state", pa.list_(pa.float64())),
    ("raw_occupancy_means", pa.list_(pa.float64())),
    ("initiation_interval_sec", pa.float64()),
    ("traffic_regime", pa.string()),
    ("epistatic_log_residual", pa.list_(pa.float64())),
    ("complete_fragment_mask", pa.list_(pa.bool_())),
])

# Standard genetic code & biophysical amino acid properties
CODON_TO_AA = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

# Formal side-chain electrostatic charge at physiological pH 7.4
AA_CHARGE = {
    "K": 1.0, "R": 1.0, "H": 0.5,
    "D": -1.0, "E": -1.0,
}

# Steric bulk / aromaticity index in the upper ribosomal exit tunnel
AA_BULK = {
    "W": 1.00, "Y": 0.85, "F": 0.80, "I": 0.70, "L": 0.65,
    "V": 0.55, "M": 0.55, "R": 0.50, "K": 0.45, "P": 0.60,
}

# Wobble-decoded or non-optimal G/U/A-3' codons in human HEK293 tRNA pool
WOBBLE_CODONS = {
    "TTA", "CTT", "CTA", "ATA", "GTT", "GTA", "TCT", "TCA", "TCG",
    "CCT", "CCA", "CCG", "ACT", "ACA", "ACG", "GCT", "GCA", "GCG",
    "CAT", "AAT", "GAT", "TGT", "CGT", "CGA", "CGG", "AGT", "AGA",
    "GGT", "GGA", "GGG",
}

_C_TASEP_SOURCE = r"""
#include <stdint.h>
#include <math.h>
#include <string.h>

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline double rand_uniform(uint64_t *state) {
    uint64_t r = splitmix64(state);
    return ((r >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

void simulate_tasep_trajectory(
    const double *elong_rates,
    int L,
    double init_rate,
    double term_rate,
    int footprint,
    double burn_in_time,
    double record_time,
    uint64_t seed,
    double *out_occ
) {
    for (int i = 0; i < L; ++i) out_occ[i] = 0.0;
    if (L <= 0 || record_time <= 0.0) return;

    int ribo_pos[4096];
    double active_rates[4098];
    int active_idx[4098];
    int n_ribos = 0;
    uint64_t rng = seed ^ 0x2545F4914F6CDD1DULL;
    splitmix64(&rng);

    /* Phase 1: Burn-in to reach non-equilibrium steady state */
    double t = 0.0;
    while (t < burn_in_time) {
        int n_events = 0;
        double total_rate = 0.0;

        if (n_ribos == 0 || ribo_pos[0] >= footprint) {
            active_rates[n_events] = init_rate;
            active_idx[n_events] = -1;
            total_rate += init_rate;
            n_events++;
        }

        for (int r = 0; r < n_ribos; ++r) {
            int pos = ribo_pos[r];
            if (pos == L - 1) {
                active_rates[n_events] = term_rate;
                active_idx[n_events] = r;
                total_rate += term_rate;
                n_events++;
            } else {
                int blocked = (r + 1 < n_ribos) && (ribo_pos[r + 1] - pos <= footprint);
                if (!blocked) {
                    double rate = elong_rates[pos];
                    active_rates[n_events] = rate;
                    active_idx[n_events] = r;
                    total_rate += rate;
                    n_events++;
                }
            }
        }

        if (total_rate <= 0.0) break;
        double u1 = rand_uniform(&rng);
        double dt = -log(u1) / total_rate;
        t += dt;

        double u2 = rand_uniform(&rng) * total_rate;
        double cum = 0.0;
        int chosen = n_events - 1;
        for (int e = 0; e < n_events; ++e) {
            cum += active_rates[e];
            if (u2 <= cum) {
                chosen = e;
                break;
            }
        }

        int act = active_idx[chosen];
        if (act == -1) {
            if (n_ribos < 4095) {
                for (int k = n_ribos; k > 0; --k) ribo_pos[k] = ribo_pos[k - 1];
                ribo_pos[0] = 0;
                n_ribos++;
            }
        } else if (ribo_pos[act] == L - 1) {
            n_ribos--;
        } else {
            ribo_pos[act]++;
        }
    }

    /* Phase 2: Exact continuous-time residence integration over [0, record_time] */
    t = 0.0;
    while (t < record_time) {
        int n_events = 0;
        double total_rate = 0.0;

        if (n_ribos == 0 || ribo_pos[0] >= footprint) {
            active_rates[n_events] = init_rate;
            active_idx[n_events] = -1;
            total_rate += init_rate;
            n_events++;
        }

        for (int r = 0; r < n_ribos; ++r) {
            int pos = ribo_pos[r];
            if (pos == L - 1) {
                active_rates[n_events] = term_rate;
                active_idx[n_events] = r;
                total_rate += term_rate;
                n_events++;
            } else {
                int blocked = (r + 1 < n_ribos) && (ribo_pos[r + 1] - pos <= footprint);
                if (!blocked) {
                    double rate = elong_rates[pos];
                    active_rates[n_events] = rate;
                    active_idx[n_events] = r;
                    total_rate += rate;
                    n_events++;
                }
            }
        }

        if (total_rate <= 0.0) break;
        double u1 = rand_uniform(&rng);
        double dt = -log(u1) / total_rate;
        double step_dt = (t + dt > record_time) ? (record_time - t) : dt;

        for (int r = 0; r < n_ribos; ++r) {
            out_occ[ribo_pos[r]] += step_dt;
        }
        t += step_dt;
        if (t >= record_time) break;

        double u2 = rand_uniform(&rng) * total_rate;
        double cum = 0.0;
        int chosen = n_events - 1;
        for (int e = 0; e < n_events; ++e) {
            cum += active_rates[e];
            if (u2 <= cum) {
                chosen = e;
                break;
            }
        }

        int act = active_idx[chosen];
        if (act == -1) {
            if (n_ribos < 4095) {
                for (int k = n_ribos; k > 0; --k) ribo_pos[k] = ribo_pos[k - 1];
                ribo_pos[0] = 0;
                n_ribos++;
            }
        } else if (ribo_pos[act] == L - 1) {
            n_ribos--;
        } else {
            ribo_pos[act]++;
        }
    }

    for (int i = 0; i < L; ++i) {
        out_occ[i] /= record_time;
    }
}
"""


def compile_tasep_kernel() -> Path:
    """Return a compiled C Gillespie TASEP shared library (using prebuilt portable .so or gcc)."""
    prebuilt = ROOT / "Utils" / "libtasep_gillespie_x86_64.so"
    if prebuilt.is_file():
        try:
            ctypes.CDLL(str(prebuilt))
            return prebuilt
        except OSError:
            pass
    cache_dir = Path(tempfile.gettempdir()) / f"ribounmix_tasep_kernel_cache_{os.getuid()}"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        cache_dir = ROOT / ".tasep_kernel_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / "libtasep_gillespie.so"
    c_path = cache_dir / "tasep_gillespie.c"
    if not so_path.exists() or not c_path.exists() or c_path.read_text() != _C_TASEP_SOURCE:
        c_path.write_text(_C_TASEP_SOURCE)
        subprocess.run(
            ["gcc", "-O3", "-shared", "-fPIC", str(c_path), "-o", str(so_path), "-lm"],
            check=True,
        )
    return so_path


def load_tasep_cdll(so_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    lib.simulate_tasep_trajectory.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.simulate_tasep_trajectory.restype = None
    return lib


def resolve(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def exposure_name(value: float) -> str:
    return "exposure_" + format(value, ".12g").replace(".", "p")


def extract_consensus_tai_table(embeddings_path: Path) -> tuple[dict[str, float], float]:
    """Extract the 61 sense-codon tAI weights from MANE sequence embeddings and calibrate lambda."""
    codon_to_tai: dict[str, float] = {}
    with pq.ParquetFile(embeddings_path) as f:
        for batch in f.iter_batches(batch_size=64, columns=["codons", "tAI_profile_codon"], use_threads=False):
            for codons, tai in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
                for c, w in zip(codons[:-1], tai[:-1]):
                    if w > 0 and c not in {"TAA", "TAG", "TGA"} and c not in codon_to_tai:
                        codon_to_tai[c] = float(w)
            if len(codon_to_tai) >= 61:
                break
    if len(codon_to_tai) != 61:
        raise ValueError(f"Expected 61 sense codons, found {len(codon_to_tai)}")

    weights = np.array([codon_to_tai[c] for c in sorted(codon_to_tai)], dtype=np.float64)
    lo, hi = 0.001, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if np.maximum(mid / weights, 0.05).mean() < 0.25:
            lo = mid
        else:
            hi = mid
    lam = 0.5 * (lo + hi)
    return codon_to_tai, float(lam)


def load_te_residuals(te_csv_path: Path) -> dict[str, float]:
    """Load experimental HEK293 TE CLR residuals (Tomuro et al. 2024 / compendium)."""
    te_map: dict[str, float] = {}
    if not te_csv_path.exists():
        return te_map
    with te_csv_path.open("r") as f:
        next(f, None)
        for line in f:
            parts = line.strip().split(",")
            if len(parts) >= 2:
                tid, val = parts[0].strip(), float(parts[1])
                if np.isfinite(val):
                    te_map[tid] = val
    return te_map


def build_exit_tunnel_kernels() -> tuple[np.ndarray, np.ndarray]:
    k = np.arange(1, 33, dtype=np.float64)
    k_elec = np.exp(-0.5 * ((k - 13.5) / 5.5) ** 2)
    k_elec[:2] = 0.0
    k_elec /= k_elec.sum()

    k_steric = np.exp(-0.5 * ((k - 7.0) / 3.2) ** 2)
    k_steric[:2] = 0.0
    k_steric /= k_steric.sum()
    return k_elec, k_steric


K_ELEC_KERNEL, K_STERIC_KERNEL = build_exit_tunnel_kernels()


def compute_biophysical_dwell_and_K(
    tid: str,
    codons: list[str],
    codon_tai: dict[str, float],
    lam: float,
    kin_cfg: dict,
    kinetic_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct intrinsic dwell time tau_{t,i} (sec) and mean-one K_{t,i} from first principles."""
    n = len(codons)
    min_dwell = float(kin_cfg["min_codon_dwell_sec"])

    w_c = np.array([codon_tai.get(c, 0.35) for c in codons], dtype=np.float64)
    tau_base = np.maximum(lam / w_c, min_dwell)

    slowness = np.clip(1.0 - w_c, 0.0, 1.0)
    ap_coop = np.zeros(n, dtype=np.float64)
    if n > 1:
        ap_coop[:-1] = slowness[:-1] * slowness[1:]
        ap_coop[1:] += 0.5 * slowness[:-1] * slowness[1:]

    is_wobble = np.array([1.0 if c in WOBBLE_CODONS else 0.0 for c in codons], dtype=np.float64)
    aas = [CODON_TO_AA.get(c, "A") for c in codons]
    is_pro = np.array([1.0 if a == "P" else 0.0 for a in aas], dtype=np.float64)
    pro_motif = is_pro.copy()
    if n > 1:
        is_gly = np.array([1.0 if a == "G" else 0.0 for a in aas], dtype=np.float64)
        pro_motif[:-1] += 0.85 * is_pro[:-1] * (is_pro[1:] + 0.6 * is_gly[1:])
    is_acidic = np.array([1.0 if a in ("D", "E") else 0.0 for a in aas], dtype=np.float64)
    acidic_ptc = is_acidic.copy()
    if n > 1:
        acidic_ptc[1:] += 0.5 * is_acidic[:-1] * is_acidic[1:]

    log_ap = (
        float(kin_cfg["ap_cooperativity_weight"]) * ap_coop
        + float(kin_cfg["wobble_slowdown_weight"]) * is_wobble
        + float(kin_cfg["proline_ptc_weight"]) * pro_motif
        + float(kin_cfg["acidic_ptc_weight"]) * acidic_ptc
    )

    pos_charge = np.array([max(0.0, AA_CHARGE.get(a, 0.0)) for a in aas], dtype=np.float64)
    bulk_score = np.array([AA_BULK.get(a, 0.0) for a in aas], dtype=np.float64)
    tunnel_elec = np.zeros(n, dtype=np.float64)
    tunnel_steric = np.zeros(n, dtype=np.float64)
    max_k = min(32, n - 1)
    for k in range(1, max_k + 1):
        tunnel_elec[k:] += K_ELEC_KERNEL[k - 1] * pos_charge[:-k]
        tunnel_steric[k:] += K_STERIC_KERNEL[k - 1] * bulk_score[:-k]

    log_tunnel = (
        float(kin_cfg["exit_tunnel_electrostatic_weight"]) * (tunnel_elec + 0.8 * tunnel_elec ** 2)
        + float(kin_cfg["exit_tunnel_steric_weight"]) * tunnel_steric
    )

    codon_gc = np.array([(c.count("G") + c.count("C")) / 3.0 for c in codons], dtype=np.float64)
    stem_barrier = np.zeros(n, dtype=np.float64)
    for offset in range(4, 10):
        if n > offset:
            stem_barrier[:-offset] += np.clip(codon_gc[offset:] - 0.50, 0.0, 0.50) / 6.0
    hydro_core = gaussian_filter1d(bulk_score, sigma=3.0, mode="nearest")
    cotrans_pause = np.zeros(n, dtype=np.float64)
    if n > 30:
        cotrans_pause[30:] = np.clip(hydro_core[:-30] - 0.32, 0.0, None)

    log_struct = (
        float(kin_cfg["mrna_stem_helicase_weight"]) * stem_barrier
        + float(kin_cfg["cotrans_folding_weight"]) * cotrans_pause
    )

    rng = np.random.Generator(np.random.PCG64(stable_seed(kinetic_seed, STUDY_ID, "epistatic_bio", tid)))
    white = rng.standard_normal(n)
    smooth_gp = gaussian_filter1d(white, sigma=float(kin_cfg["epistatic_gp_lengthscale_codons"]), mode="reflect")
    smooth_gp = smooth_gp / (np.std(smooth_gp) + 1e-8) * float(kin_cfg["epistatic_gp_sigma"])

    sparse_mask = rng.random(n) < float(kin_cfg["epistatic_sparse_pause_prob"])
    sparse_amp = rng.exponential(scale=float(kin_cfg["epistatic_sparse_pause_log_amp"]), size=n) * sparse_mask
    log_epistatic = smooth_gp + sparse_amp
    log_epistatic -= np.mean(log_epistatic)

    log_modifier = log_ap + log_tunnel + log_struct + log_epistatic
    log_modifier -= np.mean(log_modifier)
    tau = np.maximum(tau_base * np.exp(log_modifier), min_dwell)
    K = tau / np.mean(tau)
    return tau, K, log_epistatic


def assign_initiation_interval(
    tid: str,
    codons: list[str],
    te_map: dict[str, float],
    tasep_cfg: dict,
    tasep_seed: int,
) -> tuple[float, str]:
    rng = np.random.Generator(np.random.PCG64(stable_seed(tasep_seed, STUDY_ID, "initiation", tid)))
    five_prime_gc = sum((c.count("G") + c.count("C")) for c in codons[: min(15, len(codons))]) / (3.0 * min(15, len(codons)))
    latent_score = rng.standard_normal() - 0.8 * (five_prime_gc - 0.55)
    if tid in te_map:
        latent_score = 0.70 * te_map[tid] + 0.30 * latent_score

    u = float(scipy.stats.norm.cdf(latent_score))
    frac_dilute = float(tasep_cfg["regime_fractions"]["dilute"])
    frac_mod = float(tasep_cfg["regime_fractions"]["moderate_traffic"])
    intervals = tasep_cfg["regime_initiation_intervals_sec"]

    if u < frac_dilute:
        regime = "dilute"
        lo, hi = intervals["dilute"]
        rel = u / max(frac_dilute, 1e-6)
        I_t = hi * ((lo / hi) ** rel)
    elif u < frac_dilute + frac_mod:
        regime = "moderate_traffic"
        lo, hi = intervals["moderate_traffic"]
        rel = (u - frac_dilute) / max(frac_mod, 1e-6)
        I_t = hi * ((lo / hi) ** rel)
    else:
        regime = "high_queueing"
        lo, hi = intervals["high_queueing"]
        rel = (u - frac_dilute - frac_mod) / max(1.0 - frac_dilute - frac_mod, 1e-6)
        I_t = hi * ((lo / hi) ** rel)

    return float(I_t), regime


def simulate_biological_replicas(
    lib: ctypes.CDLL,
    tid: str,
    tau: np.ndarray,
    I_t: float,
    tasep_cfg: dict,
    tasep_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    L = len(tau)
    footprint = int(tasep_cfg["footprint_codons"])
    term_rate = 1.0 / float(tasep_cfg["termination_dwell_sec"])
    burn_transits = float(tasep_cfg["burn_in_transits"])
    rec_events = float(tasep_cfg["recording_events_per_replica"])
    ss_events = float(tasep_cfg["steady_state_events"])
    init_sd = float(tasep_cfg["replicate_initiation_log_sd"])
    elong_sd = float(tasep_cfg["replicate_elongation_log_sd"])

    cf_transit_time = float(np.sum(tau))
    burn_in_time = max(120.0, burn_transits * cf_transit_time)

    raw_reps = np.zeros((2, L), dtype=np.float64)
    for r in (0, 1):
        rng = np.random.Generator(np.random.PCG64(stable_seed(tasep_seed, STUDY_ID, "bio_rep_perturb", tid, r)))
        I_rep = I_t * float(np.exp(rng.normal(0.0, init_sd)))
        init_rate_rep = 1.0 / max(I_rep, 0.25)
        elong_noise = gaussian_filter1d(rng.normal(0.0, elong_sd, size=L), sigma=2.0, mode="reflect")
        tau_rep = np.maximum(tau * np.exp(elong_noise), 0.03)
        elong_rates_rep = np.ascontiguousarray(1.0 / tau_rep, dtype=np.float64)

        record_time = max(300.0, rec_events * I_rep)
        c_seed = stable_seed(tasep_seed, STUDY_ID, "gillespie_trajectory", tid, r) & 0xFFFFFFFFFFFFFFFF
        out_occ = np.zeros(L, dtype=np.float64)
        lib.simulate_tasep_trajectory(
            elong_rates_rep.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            L,
            init_rate_rep,
            term_rate,
            footprint,
            burn_in_time,
            record_time,
            ctypes.c_uint64(c_seed),
            out_occ.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if out_occ.sum() <= 0:
            out_occ = tau_rep / np.mean(tau_rep) * (cf_transit_time / max(I_rep * L, 1.0))
        raw_reps[r] = out_occ

    elong_rates_ss = np.ascontiguousarray(1.0 / tau, dtype=np.float64)
    record_time_ss = max(900.0, ss_events * I_t)
    ss_seed = stable_seed(tasep_seed, STUDY_ID, "gillespie_steady_state", tid) & 0xFFFFFFFFFFFFFFFF
    occ_ss = np.zeros(L, dtype=np.float64)
    lib.simulate_tasep_trajectory(
        elong_rates_ss.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        L,
        1.0 / I_t,
        term_rate,
        footprint,
        burn_in_time,
        record_time_ss,
        ctypes.c_uint64(ss_seed),
        occ_ss.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if occ_ss.sum() <= 0:
        occ_ss = tau.copy()
    q_ss = occ_ss / np.mean(occ_ss)
    return raw_reps, q_ss


def biological_profiles(raw: np.ndarray, scale: str) -> np.ndarray:
    if scale == "raw_occupancy":
        return raw.copy()
    means = raw.mean(axis=1, keepdims=True)
    return raw / means


def generating_means(q: np.ndarray, capture: np.ndarray, exposure: float, replica_exposures: list[float]) -> np.ndarray:
    return exposure * np.asarray(replica_exposures, dtype=np.float64)[:, None] * q * capture[None, :]


def sample_counts(mu: np.ndarray, alpha: float, seed: int) -> np.ndarray:
    size = 1.0 / alpha
    rng = np.random.Generator(np.random.PCG64(seed))
    counts = rng.negative_binomial(size, size / (size + mu))
    return counts.astype(np.int32)


# Worker global state for low-RAM multiprocessing
_WORKER_STATE: dict = {}


def _init_worker(so_path: Path, design: dict, capture: dict, coefficients: dict, codon_tai: dict, lam: float, te_map: dict, datasets: list):
    _WORKER_STATE["lib"] = load_tasep_cdll(so_path)
    _WORKER_STATE["design"] = design
    _WORKER_STATE["capture"] = capture
    _WORKER_STATE["coefficients"] = coefficients
    _WORKER_STATE["codon_tai"] = codon_tai
    _WORKER_STATE["lam"] = lam
    _WORKER_STATE["te_map"] = te_map
    _WORKER_STATE["datasets"] = datasets


def _process_transcript_item(item: tuple[str, list[str]]) -> dict | None:
    tid, raw_codons = item
    codons = raw_codons[:-1]
    L = len(codons)
    if L <= 0:
        return None

    lib = _WORKER_STATE["lib"]
    design = _WORKER_STATE["design"]
    capture = _WORKER_STATE["capture"]
    coefficients = _WORKER_STATE["coefficients"]
    codon_tai = _WORKER_STATE["codon_tai"]
    lam = _WORKER_STATE["lam"]
    te_map = _WORKER_STATE["te_map"]
    datasets = _WORKER_STATE["datasets"]

    kin_cfg = design["kinetics"]
    tasep_cfg = design["tasep"]
    kinetic_seed = int(design["kinetic_seed"])
    tasep_seed = int(design["tasep_seed"])
    strength = float(capture["strength"])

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
    rep_exp = np.asarray(design["replica_exposures"], dtype=np.float64)[:, None]
    q_weighted_sum = float((rep_exp * q).sum())

    sampled_by_ed: dict[tuple[float, str], tuple[np.ndarray, np.ndarray, float, float]] = {}
    for dname, _, m, j in datasets:
        c = unbiased_c if m["kind"] == "no_bias" else captures[m["name"]][j]
        for exposure in design["exposures"]:
            mu_before_sum = exposure * q_weighted_sum
            mu = generating_means(q, c, exposure, design["replica_exposures"])
            s0 = stable_seed(
                design["count_seed"], STUDY_ID, dname, strength,
                design["occupancy_scale"], exposure, design["replica_exposures"][0], tid, 0
            )
            s1 = stable_seed(
                design["count_seed"], STUDY_ID, dname, strength,
                design["occupancy_scale"], exposure, design["replica_exposures"][1], tid, 1
            )
            a = sample_counts(mu[0], design["nb2_alpha"], s0)
            b = sample_counts(mu[1], design["nb2_alpha"], s1)
            sampled_by_ed[(exposure, dname)] = (a, b, mu_before_sum, float(mu.sum()))

    return {
        "tid": tid,
        "L": L,
        "K": K,
        "raw_occ": raw_occ,
        "q": q,
        "q_bar": q_bar,
        "q_ss": q_ss,
        "I_t": I_t,
        "regime": regime,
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
) -> dict:
    """Generate the complete realistic synthetic benchmark atomically."""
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
        hashes = {k: file_hash(p) for k, p in sources.items()}

        so_path = compile_tasep_kernel()
        codon_tai, lam = extract_consensus_tai_table(emb_path)
        te_map = load_te_residuals(te_path)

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

            datasets = [("artificial_tasep_ground_truth", "tasep_gt", {"name": "ground_truth", "kind": "no_bias"}, 0)]
            datasets += [
                (f"artificial_tasep_{m['name']}_{lib_spec['name']}", f"tasep_{m['name']}_{lib_spec['name']}", m, j)
                for m in capture["mechanisms"]
                for j, lib_spec in enumerate(capture["libraries"])
            ]

            for exposure in design["exposures"]:
                ename = exposure_name(exposure)
                for dname, _, m, _ in datasets:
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
                            "nb2_alpha": design["nb2_alpha"],
                        },
                    )

            yield_stats = {
                exposure_name(e): {
                    dname: {
                        "expected_before_capture_two_replicas": 0.0,
                        "expected_after_capture_two_replicas": 0.0,
                        "sampled_total_reads_two_replicas": 0,
                        "all_zero_pairs_retained": 0,
                        "zero_replica_vectors_retained": 0,
                    }
                    for dname, *_ in datasets
                }
                for e in design["exposures"]
            }

            k_buf = {"sample": [], "transcript_id": [], "rib_profile": []}
            occ_buf = {"sample": [], "transcript_id": [], "rib_profile": []}
            bio_buf = {field.name: [] for field in BIO_SCHEMA}

            def flush_all():
                if k_buf["transcript_id"]:
                    k_writer.write_table(pa.Table.from_pydict(k_buf, schema=K_SCHEMA))
                    for v in k_buf.values():
                        v.clear()
                if occ_buf["transcript_id"]:
                    occ_writer.write_table(pa.Table.from_pydict(occ_buf, schema=OCC_SCHEMA))
                    for v in occ_buf.values():
                        v.clear()
                if bio_buf["transcript_id"]:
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
            ) as pool, pq.ParquetFile(seq_path) as seq_file:
                for batch in seq_file.iter_batches(batch_size=flush_transcripts, columns=["transcript_id", "codons"], use_threads=False):
                    items = []
                    for tid_scalar, codons_scalar in zip(*batch.columns):
                        if limit is not None and count_transcripts + len(items) >= limit:
                            break
                        items.append((tid_scalar.as_py(), codons_scalar.as_py()))
                    if not items:
                        break

                    for res in pool.map(_process_transcript_item, items, chunksize=8):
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
                                a, b, mu_before_sum, mu_after_sum = sampled_by_ed[(exposure, dname)]
                                writers[exposure, dname].add(tid, prefix, a, b)

                                st = yield_stats[ename][dname]
                                st["expected_before_capture_two_replicas"] += mu_before_sum
                                st["expected_after_capture_two_replicas"] += mu_after_sum
                                st["sampled_total_reads_two_replicas"] += int(a.sum(dtype=np.int64) + b.sum(dtype=np.int64))
                                st["all_zero_pairs_retained"] += int(not (a.any() or b.any()))
                                st["zero_replica_vectors_retained"] += int(not a.any()) + int(not b.any())

                        count_transcripts += 1
                        codon_positions += L
                        if count_transcripts % 1000 == 0:
                            elapsed = time.monotonic() - start
                            print(f"[realistic_tasep_capture] {count_transcripts:,} transcripts ({elapsed:.1f}s)", flush=True)

                    flush_all()
                    if limit is not None and count_transcripts >= limit:
                        break

            flush_all()
            k_writer.close(); k_writer = None
            occ_writer.close(); occ_writer = None
            bio_writer.close(); bio_writer = None
            for w in writers.values():
                w.close()
            writers.clear()

            for ename, by_dataset in yield_stats.items():
                for st in by_dataset.values():
                    before = st["expected_before_capture_two_replicas"]
                    after = st["expected_after_capture_two_replicas"]
                    st["expected_retained_fraction"] = after / before if before > 0 else 0.0
                    st["expected_outgoing_reads_per_codon_per_replica"] = after / (2.0 * codon_positions)

            write_json(stage / "yield_summary.json", yield_stats)
            (stage / "README.txt").write_text(
                "Realistic from-scratch synthetic Ribo-seq benchmark:\n"
                "1. Multi-scale biophysical K_t (tAI + A/P cooperativity + 30-AA exit tunnel + mRNA stem helicase + gene-specific epistatic GP).\n"
                "2. 3-regime physiological initiation intervals I_t + Gillespie open extended TASEP biological replicas q_t^(1), q_t^(2).\n"
                "3. 16-library capture thinning c_{t,d,i} in (0, 1] without post-capture normalization + conditional NB2 counts.\n"
                "See Docs/Synthetic_realistic_tasep_capture_data_manual.html for the complete manual and equations.\n"
            )

            outputs = {str(p.relative_to(stage)): file_hash(p) for p in sorted(stage.rglob("*")) if p.is_file()}
            summary = {
                "complete": True,
                "study_id": STUDY_ID,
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
                f"[realistic_tasep_capture] Complete: {count_transcripts:,} transcripts, "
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
    print(f"[realistic_tasep_capture] Verified {manifest['count_files']} count tables and all SHA-256 hashes.", flush=True)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "verify"])
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-transcripts", type=int, default=None)
    parser.add_argument("--flush-transcripts", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--outputs-only", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.design, args.output_root, args.max_transcripts, args.flush_transcripts, args.workers)
    else:
        verify(args.output_root, not args.outputs_only)
