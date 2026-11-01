#!/usr/bin/env python3
"""Expected-profile K -> qbar counterfactual; no simulations, counts, or fits.

Keep the four saved capture mechanisms, support and 1,920 test IDs fixed.
Reuse h(K)/K as capture up to a library scalar, which cancels when defining
mean-one expected profiles. A temporary SQLite index holds occupancy arrays;
only scalar metrics are retained after each transcript.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import os
from pathlib import Path
import sqlite3
import sys
import tempfile

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(key, "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import psutil

from analyses.analyze_synthetic_tasep_occupancy_agreement import iter_occupancy_replicates, normalize_occupancy
from analyses.review_synthetic_capture_results import pcc, read_json, reference_profiles, rows, sha256, write_json
from Utils.synthetic_capture_features import mean_one


def centered_log(v: np.ndarray) -> np.ndarray:
    log = np.log(v)
    return log - log.mean(axis=-1, keepdims=True)


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a-b)**2)))


def run(output: Path, max_rss_gib: float = 4.0) -> None:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    campaign = ROOT / "results/synthetic_capture_seed42_fixedalpha"
    occupancy = ROOT / "Datasets/Synthetic_data/artificial_ground_truth_tasep_occupancy_replicates.parquet"
    plan = read_json(campaign / "experiment_manifest.json")
    split = read_json(campaign / "transcript_split_manifest.json")
    test_ids = set(split["common_test_ids"])
    if len(test_ids) != 1920:
        raise ValueError("Expected the unchanged 1,920-transcript test cohort")
    inputs = [campaign / "experiment_manifest.json", campaign / "transcript_split_manifest.json", occupancy]
    maxima, peak_rss = {}, 0.0

    def check(name: str, left: np.ndarray, right: np.ndarray) -> None:
        if left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError(f"Invalid arrays in {name}")
        error = float(np.max(np.abs(left-right), initial=0.))
        maxima[name] = max(maxima.get(name, 0.), error)
        if error > 2e-12:
            raise ArithmeticError(f"{name} error {error}")

    def rss(stage: str) -> None:
        nonlocal peak_rss
        value = psutil.Process().memory_info().rss / 2**30
        peak_rss = max(peak_rss, value)
        print(f"{stage}: RSS {value:.3f} GiB", flush=True)
        if value > max_rss_gib:
            raise MemoryError("Expected-profile diagnostic exceeded RSS limit")

    # Exact rational toy: normalizing replicas and averaging does not commute.
    toy_q = np.array([[.5, 1.5], [1.5, .5]])
    toy_c = np.array([.5, 1.])
    np.testing.assert_allclose(mean_one(toy_q*toy_c).mean(0), [26/35, 44/35], atol=1e-14, rtol=0)
    np.testing.assert_allclose(mean_one(toy_q.mean(0)*toy_c), [2/3, 4/3], atol=1e-14, rtol=0)

    with tempfile.TemporaryDirectory(prefix=".occupancy-", dir=output) as temporary:
        db = sqlite3.connect(str(Path(temporary) / "profiles.sqlite"))
        try:
            db.execute("CREATE TABLE occupancy(tid TEXT PRIMARY KEY,n INT,qone BLOB,qtwo BLOB)")
            present = set()
            for tid, raw in iter_occupancy_replicates(occupancy, batch_size=16):
                if tid not in test_ids:
                    continue
                q1, q2 = [normalize_occupancy(raw[key]) for key in ("rep1", "rep2")]
                if tid in present or q1.shape != q2.shape or np.any(q1 <= 0) or np.any(q2 <= 0):
                    raise ValueError(f"Duplicated or incompatible occupancy: {tid}")
                db.execute("INSERT INTO occupancy VALUES(?,?,?,?)", (tid, len(q1), q1.tobytes(), q2.tobytes()))
                present.add(tid)
                if len(present) % 500 == 0:
                    rss(f"Indexed {len(present)} occupancy pairs")
            if present != test_ids:
                raise ValueError(f"Missing occupancy: {sorted(test_ids-present)}")
            db.commit()
            with gzip.open(output / "per_transcript.csv.gz", "wt", newline="") as stream:
                writer = None
                for panel in plan["panels"]:
                    oracle_path = campaign / "oracles" / f"{panel}.parquet"
                    inputs.append(oracle_path)
                    if sha256(oracle_path) != plan["prepared_sha256"][f"oracles/{panel}.parquet"]:
                        raise ValueError(f"Changed oracle: {oracle_path}")
                    seen = set()
                    for row in rows(oracle_path, batch_size=8):
                        tid = row["transcript_id"]
                        if tid not in test_ids or tid in seen:
                            raise ValueError(f"Unexpected or duplicated oracle ID: {tid}")
                        seen.add(tid)
                        n, blob1, blob2 = db.execute("SELECT n,qone,qtwo FROM occupancy WHERE tid=?", (tid,)).fetchone()
                        q1, q2 = np.frombuffer(blob1), np.frombuffer(blob2)
                        qbar = (q1+q2)/2
                        K, hK = np.asarray(row["K"]), np.asarray(row["expected_shapes"])
                        if K.shape != (n,) or hK.shape != (4,n) or len(row["codon_ids"]) != n:
                            raise ValueError(f"Saved P-site support mismatch: {tid}")
                        if np.any(K <= 0) or np.any(hK <= 0):
                            raise ValueError("Nonpositive expectation; log identities do not apply")
                        capture_relative = hK/K
                        hq = mean_one(qbar*capture_relative)
                        HK, gK = reference_profiles(hK)
                        Hq, gq = reference_profiles(hq)
                        check("saved_H_reproduction", HK, np.asarray(row["H"]))
                        check("unchanged_common_log_distortion", centered_log(Hq)-centered_log(qbar),
                              centered_log(HK)-centered_log(K))
                        check("unchanged_relative_gamma", gq, gK)
                        check("mean_one_K_q", np.array([K.mean(),q1.mean(),q2.mean(),qbar.mean()]), np.ones(4))
                        # Separate alternative: normalize each trajectory's biased mean first.
                        mean_of_normalized = (mean_one(q1*capture_relative)+mean_one(q2*capture_relative))/2
                        record = {"panel":panel, "transcript_id":tid, "n":n,
                            "q1_K_pcc":pcc(q1,K), "q2_K_pcc":pcc(q2,K), "qbar_K_pcc":pcc(qbar,K),
                            "q1_q2_pcc":pcc(q1,q2), "H_K_pcc":pcc(HK,K), "Hq_qbar_pcc":pcc(Hq,qbar),
                            "arithmetic_K_pcc":pcc(hK.mean(0),K), "arithmetic_qbar_pcc":pcc(hq.mean(0),qbar),
                            "H_K_rmse":rmse(HK,K), "Hq_qbar_rmse":rmse(Hq,qbar),
                            "H_K_log_shape_rmse":rmse(centered_log(HK),centered_log(K)),
                            "Hq_qbar_log_shape_rmse":rmse(centered_log(Hq),centered_log(qbar)),
                            "replica_normalization_order_rmse":rmse(mean_of_normalized,hq)}
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=list(record))
                            writer.writeheader()
                        writer.writerow(record)
                    if seen != test_ids:
                        raise ValueError(f"Incomplete oracle panel: {panel}")
                    rss(f"Completed expected-profile panel {panel}")
        finally:
            db.close()
    scalars = pd.read_csv(output / "per_transcript.csv.gz")
    if len(scalars) != 7680 or scalars.isna().any().any():
        raise ValueError("Unexpected row count or undefined scalar metric")
    summary = scalars.groupby("panel").median(numeric_only=True).reset_index()
    summary.to_csv(output / "summary.csv", index=False)
    write_json(output / "checks.json", {"rows":len(scalars), "test_transcripts":len(test_ids),
        "maximum_deviations":maxima, "identity_tolerance":2e-12, "toy_tolerance":1e-14,
        "sampled_peak_rss_gib":peak_rss, "undefined_scalar_metrics":0,
        "input_sha256":{str(p.relative_to(ROOT)):sha256(p) for p in inputs},
        "scope":"Counterfactual expectations for fixed qbar; not trained-model performance or newly generated counts.",
        "coordinates":"Implicit saved P-site codon-index order, terminal absent; joined by transcript and exact lengths. No new source fingerprint establishes that old occupancies generated old counts."})
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-rss-gib", type=float, default=4.)
    args = parser.parse_args()
    run(args.output_dir.resolve(), args.max_rss_gib)
