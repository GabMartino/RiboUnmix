#!/usr/bin/env python3
"""Read-only diagnosis of capture-reference identifiability.

Reconstructs deterministic efficiencies from saved coefficients, not simulations.
Streams the four oracle tables and 48 compact shared-profile exports in their
verified saved order. Eight C=20 full exports audit clipping and an independent
centered-log error identity. Only scalar outputs accumulate in memory.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import yaml

from Utils.synthetic_capture_features import capture_effects, fragment_features, mean_one
from prepare_synthetic_capture_massfree import relocate
from analyses.review_synthetic_capture_results import pcc, reference_profiles, rows, read_json, sha256, write_json
from analyses.explain_synthetic_capture_gamma import ScalarWriter, rmse


def centered_log(profile: np.ndarray) -> np.ndarray:
    """Center log on the last (position) axis; never add pseudocounts."""
    if not np.isfinite(profile).all() or np.any(profile <= 0):
        raise ValueError("Positive finite profiles are required for this diagnostic.")
    log = np.log(profile)
    return log - log.mean(axis=-1, keepdims=True)


def rms(profile: np.ndarray) -> float:
    return float(np.sqrt(np.mean(profile ** 2)))


def toy_check() -> dict:
    """Exact-form toy counterexample to an unconditional PCC(H,K) ceiling."""
    K = np.array([.5, 1., 1.5])
    common = np.array([1., 4., .25])
    opposing = np.array([2., 1., .5])
    capture = np.stack([common * opposing, common / opposing])
    capture /= capture.max(axis=1, keepdims=True)  # admissible probabilities
    h = mean_one(K * capture)
    H, g = reference_profiles(h)
    np.testing.assert_allclose(mean_one(H * np.exp(g)), h, atol=1e-14, rtol=0)
    np.testing.assert_allclose(g.mean(0), 0, atol=1e-14, rtol=0)
    np.testing.assert_allclose(g.mean(1), 0, atol=1e-14, rtol=0)
    identity = float(np.mean((centered_log(mean_one(K * np.exp(g))) - centered_log(h)) ** 2))
    lower = float(np.mean((centered_log(K) - centered_log(H)) ** 2))
    np.testing.assert_allclose(identity, lower, atol=1e-14, rtol=0)
    # L=K, gamma=1 satisfies all centering/positivity constraints but fits h poorly.
    return {"K": K.tolist(), "h": h.tolist(), "H": H.tolist(), "H_K_pcc": pcc(H, K),
            "admissible_L_K_gamma_unity_pcc": 1.0,
            "K_fixed_min_centered_log_library_mse": lower,
            "domain": "Positive mean-one shapes, four constraints checked in a two-library toy; not a simulated result."}


def audit(reference: Path, massfree: Path, output: Path, max_rss_gb: float) -> None:
    if output.exists():
        raise FileExistsError("Use a fresh diagnostic directory.")
    output.mkdir(parents=True)
    hashes, maxima, memory = {}, {}, []

    def verify(path: Path, expected: str | None = None) -> None:
        if str(path) not in hashes:
            hashes[str(path)] = sha256(path)
        if expected is not None and hashes[str(path)] != expected:
            raise ValueError(f"Changed saved input: {path}")

    def close(label: str, a: np.ndarray, b: np.ndarray, tol: float = 2e-12) -> None:
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"Invalid diagnostic arrays: {label}")
        deviation = float(np.max(np.abs(a - b), initial=0))
        maxima[label] = max(maxima.get(label, 0.), deviation)
        if deviation > tol:
            raise ValueError(f"{label} error {deviation} exceeds {tol}")

    def rss(label: str) -> None:
        value = psutil.Process().memory_info().rss / 2 ** 30
        memory.append({"stage": label, "rss_gib": value})
        print(f"{label}: RSS={value:.3f} GiB", flush=True)
        if value > max_rss_gb:
            raise MemoryError("Exceeded diagnostic RSS cap")

    roots = {True: reference, False: massfree}
    plans = {mass: read_json(root / "experiment_manifest.json") for mass, root in roots.items()}
    for root in roots.values():
        verify(root / "experiment_manifest.json")
    verify(reference / "experiment_manifest.json", plans[False]["source_manifest_sha256"])
    split = read_json(reference / "transcript_split_manifest.json")
    test_ids = split["common_test_ids"]
    if len(test_ids) != 1920 or len(set(test_ids)) != 1920:
        raise ValueError("Unexpected held-out cohort")
    capture_root = ROOT / "Datasets/Synthetic_capture_data"
    generation = read_json(capture_root / "manifest.json")
    design = yaml.safe_load((capture_root / "design.yaml").read_text())
    coefficients = read_json(capture_root / "bias_profile/coefficients.json")
    for rel in ("design.yaml", "bias_profile/coefficients.json"):
        verify(capture_root / rel, generation["output_sha256"][rel])
    for key, file in (("generator", "run_synthetic_capture_bias.py"),
                      ("features", "Utils/synthetic_capture_features.py")):
        verify(ROOT / file, generation["source_sha256"][key])
    task0 = plans[True]["tasks"][0]
    cfg = yaml.safe_load((reference / "runs" / task0["task_id"] / "config.yaml").read_text())
    old_project = Path(task0["command"][2]).parent
    codon_path = Path(relocate(cfg["paths"]["encodings"]["codon"],
                               Path(plans[True]["output_root"]), reference, old_project))
    verify(codon_path)
    inverse_codon = {int(v): k for k, v in yaml.safe_load(codon_path.read_text()).items()}
    oracle_scalars, raw_bound_records, identity_records = [], [], []
    profile_fields = [
        ("panel", pa.string()), ("depth", pa.float64()), ("mass_conservation", pa.bool_()),
        ("mean_correction", pa.string()), ("transcript_id", pa.string()), ("gene_id", pa.string()),
    ] + [(key, pa.float64()) for key in (
        "L_K_pcc", "L_H_pcc", "H_K_pcc", "L_K_rmse", "L_H_rmse", "H_K_rmse",
        "L_K_centered_log_rmse", "L_H_centered_log_rmse", "H_K_centered_log_rmse",
        "L_H_over_H_K_centered_log_rmse", "conditional_pcc_upper", "conditional_pcc_lower",
        "K_error_triangle_lower", "L_K_error_cross_term")]
    scalar_writer = ScalarWriter(output / "per_transcript.parquet", profile_fields)
    count = 0
    try:
        for panel, names in plans[True]["panels"].items():
            mechanism = next(m for m in design["mechanisms"] if m["name"] == panel)
            oracle_path = reference / "oracles" / f"{panel}.parquet"
            verify(oracle_path, plans[True]["prepared_sha256"][f"oracles/{panel}.parquet"])
            streams = []
            selected_tasks = []
            for mass, root in roots.items():
                for task in plans[mass]["tasks"]:
                    if task["panel"] != panel:
                        continue
                    folder = root / "runs" / task["task_id"]
                    state = read_json(folder / "execution_status.json")
                    if state["status"] != "complete":
                        raise ValueError("Unfinished fit")
                    configuration = yaml.safe_load((folder / "config.yaml").read_text())
                    correction = configuration["model"]["mean_correction"]
                    shared_path = folder / "common_test_L_profiles.parquet"
                    verify(shared_path, state["output_sha256"][state["common_test_L_profiles"]])
                    streams.append((mass, task, correction, iter(rows(shared_path, batch_size=8))))
                    if float(task["depth"]) == 20 and correction == "learned":
                        selected_tasks.append((mass, task, state, configuration))
            if len(streams) != 12:
                raise ValueError("Expected twelve shared-profile streams per mechanism")
            with tempfile.TemporaryDirectory(prefix=".oracle-", dir=output) as tmp:
                db = sqlite3.connect(str(Path(tmp) / "oracle.sqlite"))
                try:
                    db.execute("CREATE TABLE oracle(tid TEXT PRIMARY KEY,n INT,c BLOB,reference_profile BLOB,expected_shapes BLOB)")
                    for i, oracle in enumerate(rows(oracle_path, batch_size=8)):
                        tid = oracle["transcript_id"]
                        if i >= len(test_ids) or tid != test_ids[i]:
                            raise ValueError("Oracle order does not match the saved split; no silent realignment")
                        K, H, h = [np.asarray(oracle[key], dtype=np.float64)
                                   for key in ("K", "H", "expected_shapes")]
                        codons = [inverse_codon[x] for x in oracle["codon_ids"]]
                        features = fragment_features(codons, design)
                        capture, _ = capture_effects(features, mechanism, design, coefficients)
                        close("saved_efficiency_reconstruction", mean_one(K * capture), h)
                        rebuilt_H, gstar = reference_profiles(h)
                        close("reference_H", rebuilt_H, H)
                        close("oracle_normalized_decoder", mean_one(H * np.exp(gstar)), h)
                        close("gstar_cross_library_mean", gstar.mean(0), np.zeros(len(K)))
                        close("gstar_positional_mean", gstar.mean(1), np.zeros(len(names)))
                        kcl, hcl = centered_log(K), centered_log(H)
                        log_bias = centered_log(capture)
                        common = log_bias.mean(0)
                        close("common_log_capture_is_H_minus_K", hcl - kcl, common)
                        required_g_K = centered_log(h) - kcl
                        close("K_fixed_constraint_violation", required_g_K.mean(0), common)
                        close("K_fixed_best_log_error",
                              np.asarray(np.mean((centered_log(mean_one(K * np.exp(gstar))) - centered_log(h)) ** 2)),
                              np.asarray(np.mean(common ** 2)))
                        arithmetic = h.mean(0)
                        total_energy = float(np.mean(log_bias ** 2))
                        common_energy = float(np.mean(common ** 2))
                        oracle_scalars.append({
                            "panel": panel, "transcript_id": tid, "gene_id": oracle["gene_id"],
                            "n": len(K), "complete_fragment_positions": int(features["complete_fragment_mask"].sum()),
                            "H_K_pcc": pcc(H, K), "H_K_rmse": rmse(H, K),
                            "H_K_centered_log_rmse": rms(common),
                            "arithmetic_K_pcc": pcc(arithmetic, K), "arithmetic_K_rmse": rmse(arithmetic, K),
                            "common_capture_energy_fraction": common_energy / total_energy if total_energy > 0 else np.nan,
                            "gstar_max_abs": float(abs(gstar).max()),
                            "K_with_gstar_library_rmse": rmse(mean_one(K * np.exp(gstar)), h),
                        })
                        c = np.asarray(oracle["codon_ids"], dtype=np.int64)
                        db.execute("INSERT INTO oracle VALUES(?,?,?,?,?)",
                                   (tid, len(K), c.tobytes(), H.tobytes(), h.tobytes()))
                        for mass, task, correction, stream in streams:
                            row = next(stream)
                            if row["transcript_id"] != tid or row["codon_ids"] != oracle["codon_ids"]:
                                raise ValueError("Compact prediction/oracle coordinate mismatch")
                            L = np.asarray(row["L_t"], dtype=np.float64)
                            lcl = centered_log(L)
                            r, c_hk, actual = pcc(L, H), pcc(H, K), pcc(L, K)
                            radius = np.sqrt(max(0., (1-r*r)*(1-c_hk*c_hk)))
                            lo, hi = r*c_hk-radius, r*c_hk+radius
                            if np.isfinite(actual) and not (lo-1e-10 <= actual <= hi+1e-10):
                                raise ArithmeticError("Correlation Gram-matrix bound violated")
                            e, b = lcl-hcl, hcl-kcl
                            cross = float(2*np.mean(e*b))
                            close("shared_log_error_decomposition",
                                  np.asarray(np.mean((lcl-kcl)**2)),
                                  np.asarray(np.mean(e**2)+np.mean(b**2)+cross))
                            scalar_writer.add({
                                "panel": panel, "depth": task["depth"], "mass_conservation": mass,
                                "mean_correction": correction, "transcript_id": tid, "gene_id": oracle["gene_id"],
                                "L_K_pcc": actual, "L_H_pcc": r, "H_K_pcc": c_hk,
                                "L_K_rmse": rmse(L, K), "L_H_rmse": rmse(L, H), "H_K_rmse": rmse(H, K),
                                "L_K_centered_log_rmse": rms(lcl-kcl), "L_H_centered_log_rmse": rms(e),
                                "H_K_centered_log_rmse": rms(b),
                                "L_H_over_H_K_centered_log_rmse": rms(e)/rms(b) if rms(b)>0 else np.nan,
                                "conditional_pcc_upper": hi, "conditional_pcc_lower": lo,
                                "K_error_triangle_lower": max(0., rms(b)-rms(e)),
                                "L_K_error_cross_term": cross,
                            })
                            count += 1
                        if (i+1) % 500 == 0:
                            rss(f"{panel} {i+1}/1920")
                    if i+1 != len(test_ids):
                        raise ValueError("Incomplete oracle")
                    for _, _, _, stream in streams:
                        if next(stream, None) is not None:
                            raise ValueError("Additional compact rows")
                    db.commit()
                    # Independent reconstruction-error check, not inferred from compact summaries.
                    for mass, task, state, configuration in selected_tasks:
                        path = Path(relocate(state["test_count_predictions"], Path(plans[mass]["output_root"]),
                                             roots[mass], Path(plans[mass]["tasks"][0]["command"][2]).parent))
                        verify(path, state["output_sha256"][state["test_count_predictions"]])
                        bounds = configuration["model"]["dataset_bias_params"]["raw_log_gamma_bound"]
                        accum = defaultdict(lambda: [set(), 0., 0., None])
                        n_positions, near_bound, maximum_raw, maximum_gamma = 0, 0, 0., 0.
                        columns = ["transcript_id", "dataset_id", "codon_ids", "L_bio", "gamma",
                                   "log_gamma_raw", "normalized_shape"]
                        for row in rows(path, columns, batch_size=8):
                            tid, d = row["transcript_id"], row["dataset_id"]
                            n, codon_blob, H_blob, expected_blob = db.execute(
                                "SELECT n,c,reference_profile,expected_shapes FROM oracle WHERE tid=?", (tid,)).fetchone()
                            if np.asarray(row["codon_ids"], dtype=np.int64).tobytes() != codon_blob:
                                raise ValueError("Full-export support changed")
                            j = task["dataset_ids"].index(d)
                            expected = np.frombuffer(expected_blob).reshape(4, n)
                            H = np.frombuffer(H_blob)
                            _, oracle_g = reference_profiles(expected)
                            L, gamma, raw, shape = [np.asarray(row[key], dtype=np.float64)
                                                   for key in ("L_bio", "gamma", "log_gamma_raw", "normalized_shape")]
                            entry = accum[tid]
                            if d in entry[0]:
                                raise ValueError("Duplicate full-export row")
                            entry[0].add(d)
                            entry[1] += float(np.mean((centered_log(shape)-centered_log(expected[j]))**2))/4
                            entry[2] += float(np.mean((np.log(gamma)-oracle_g[j])**2))/4
                            entry[3] = float(np.mean((centered_log(L)-centered_log(H))**2))
                            n_positions += n
                            near_bound += int((abs(raw) >= bounds-1e-6).sum())
                            maximum_raw = max(maximum_raw, float(abs(raw).max()))
                            maximum_gamma = max(maximum_gamma, float(abs(np.log(gamma)).max()))
                        for tid, (datasets, reconstruction, correction, shared) in accum.items():
                            if datasets != set(task["dataset_ids"]):
                                raise ValueError("Incomplete library group")
                            close("library_log_error_identity", np.asarray(reconstruction),
                                  np.asarray(shared+correction), 3e-6)
                            identity_records.append({"panel": panel, "mass_conservation": mass,
                                "transcript_id": tid, "library_centered_log_mse": reconstruction,
                                "L_H_centered_log_mse": shared, "relative_gamma_log_mse": correction,
                                "identity_error": reconstruction-shared-correction})
                        raw_bound_records.append({"panel": panel, "depth": 20., "mass_conservation": mass,
                            "raw_bound": bounds, "positions_checked": n_positions, "max_abs_raw_log_gamma": maximum_raw,
                            "max_abs_centered_log_gamma": maximum_gamma, "positions_within_1e_6_of_bound": near_bound})
                        rss(f"{panel} C=20 mass={mass} raw-score/identity audit")
                finally:
                    db.close()
    finally:
        scalar_writer.close()
    scalars = pd.read_parquet(output / "per_transcript.parquet")
    metrics = list(scalars.select_dtypes("number").columns)
    metrics.remove("depth")
    summary = scalars.groupby(["panel", "depth", "mass_conservation", "mean_correction"])[metrics].median().reset_index()
    summary.to_csv(output / "profile_summary.csv", index=False)
    oracle_table = pd.DataFrame(oracle_scalars)
    oracle_table.to_csv(output / "oracle_per_transcript.csv.gz", index=False)
    oracle_summary = oracle_table.groupby("panel").median(numeric_only=True).reset_index()
    oracle_summary.to_csv(output / "oracle_summary.csv", index=False)
    pd.DataFrame(raw_bound_records).to_csv(output / "raw_score_bounds.csv", index=False)
    pd.DataFrame(identity_records).to_csv(output / "log_error_identity.csv.gz", index=False)
    pd.DataFrame(memory).to_csv(output / "memory_log.csv", index=False)
    check = toy_check()
    write_json(output / "validation.json", {
        "created_at": datetime.now(timezone.utc).isoformat(), "scalar_rows": count,
        "oracle_transcript_mechanism_rows": len(oracle_scalars), "undefined_counts": scalars.isna().sum().to_dict(),
        "input_sha256": hashes, "maximum_deviations": maxima, "toy_counterexample": check,
        "interpretation": "H-K agreement is forced only by exact library reconstruction under the gauge, not a universal PCC ceiling.",
        "clipping_audit_scope": "Eight learned-gamma C=20 checkpoints, not all training steps.",
        "arithmetic": "Float64 diagnostics on unchanged profiles; 2e-12 algebraic identity tolerance; 3e-6 saved float export identity tolerance.",
    })
    print(oracle_summary.to_string(index=False), flush=True)
    print(summary[summary.depth == 20].to_string(index=False), flush=True)
    print(pd.DataFrame(raw_bound_records).to_string(index=False), flush=True)
    print(f"Completed: {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, default=ROOT / "results/synthetic_capture_seed42_fixedalpha")
    parser.add_argument("--massfree-root", type=Path, default=ROOT / "results/synthetic_capture_massfree_seed42_fixedalpha")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-rss-gb", type=float, default=4.)
    args = parser.parse_args()
    audit(args.reference_root.resolve(), args.massfree_root.resolve(), args.output_dir.resolve(), args.max_rss_gb)
