#!/usr/bin/env python3
"""Post-hoc boundary sensitivity on saved capture predictions; no model loading.

Stream one transcript and one panel at a time. Compare all 54 completed fits
on full support, the simulator's complete-fragment mask, and symmetric 5/10/20
codon trims fixed before examining results. Primary RMSE keeps saved values;
within-window mean-one RMSE is a separately labelled scale sensitivity.
Only scalar outputs survive each transcript. Full gamma diagnostics are limited
to the joint-sixteen learned-gamma C=20 export, joined through temporary SQLite.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
from typing import Any

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import yaml

from analyses.review_synthetic_capture_results import (
    bootstrap, pcc, read_json, reference_profiles, rows, sha256, write_json,
)
from analyses.explain_synthetic_capture_gamma import ScalarWriter
from Utils.synthetic_capture_features import capture_effects, fragment_features, mean_one

CAMPAIGNS = {
    "four_normalized": "results/synthetic_capture_seed42_fixedalpha",
    "four_massfree": "results/synthetic_capture_massfree_seed42_fixedalpha",
    "joint_sixteen": "results/synthetic_capture_all16_seed42_fixedalpha",
}
WINDOWS = ("full", "complete_fragment", "trim5", "trim10", "trim20")
PROFILE_METRICS = (
    "L_K_pcc", "L_K_rmse_saved", "L_K_rmse_window_mean_one", "L_H_pcc",
    "L_arithmetic_pcc", "L_H_log_shape_rmse", "L_K_log_shape_rmse", "mean_L",
)


def log_shape(values: np.ndarray) -> np.ndarray:
    """Center logs on the last axis, only for strictly positive saved profiles."""
    if np.any(values <= 0) or not np.isfinite(values).all():
        raise ValueError("Expected positive finite profiles; no log floor is allowed")
    log = np.log(values)
    return log - log.mean(axis=-1, keepdims=True)


def rmse(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.sqrt(np.mean((left - right) ** 2)))


def window_masks(n: int, design: dict) -> dict[str, np.ndarray]:
    """Derive fragment support from half-open nucleotide intervals [3i-u,3i+3+v)."""
    positions = np.arange(n)
    complete = np.ones(n, dtype=bool)
    for u, v in design["candidate_boundaries"] + [design["fixed_boundary"]]:
        complete &= (3 * positions - u >= 0) & (3 * positions + 3 + v <= 3 * n)
    masks = {"full": np.ones(n, dtype=bool), "complete_fragment": complete}
    masks.update({f"trim{k}": (positions >= k) & (positions < n - k) for k in (5, 10, 20)})
    return masks


def profile_metrics(L: np.ndarray, K: np.ndarray, H: np.ndarray, arithmetic: np.ndarray,
                    mask: np.ndarray) -> dict[str, float]:
    if mask.sum() < 2:
        return {name: float("nan") for name in PROFILE_METRICS}
    l, k, h, a = (value[mask] for value in (L, K, H, arithmetic))
    return {
        "L_K_pcc": pcc(l, k), "L_K_rmse_saved": rmse(l, k),
        "L_K_rmse_window_mean_one": rmse(mean_one(l), mean_one(k)),
        "L_H_pcc": pcc(l, h), "L_arithmetic_pcc": pcc(l, a),
        "L_H_log_shape_rmse": rmse(log_shape(l), log_shape(h)),
        "L_K_log_shape_rmse": rmse(log_shape(l), log_shape(k)), "mean_L": float(l.mean()),
    }


def summary(frame: pd.DataFrame, keys: list[str], metrics: list[str]) -> pd.DataFrame:
    result = []
    for values, group in frame.groupby(keys, sort=False, dropna=False):
        for name in metrics:
            array = group[name].to_numpy(dtype=float)
            finite = array[np.isfinite(array)]
            record = dict(zip(keys, values if isinstance(values, tuple) else (values,)))
            record.update(metric=name, n_total=len(array), n_valid=len(finite),
                          n_undefined=len(array)-len(finite))
            for label, quantile in (("median", .5), ("q25", .25), ("q75", .75)):
                record[label] = float(np.quantile(finite, quantile)) if len(finite) else float("nan")
            result.append(record)
    return pd.DataFrame(result)


def run(output: Path, draws: int, max_rss_gib: float) -> None:
    if output.exists():
        raise FileExistsError("Use a fresh boundary-audit output directory")
    output.mkdir(parents=True)
    hashes: dict[str, str] = {}
    maxima: dict[str, float] = {}
    memory: list[dict[str, Any]] = []

    def verify(path: Path, expected: str | None = None) -> None:
        key = str(path.relative_to(ROOT))
        if key not in hashes:
            hashes[key] = sha256(path)
        if expected is not None and hashes[key] != expected:
            raise ValueError(f"Changed input: {path}")

    def check(name: str, actual: Any, expected: Any, tol: float = 2e-12) -> None:
        a, b = np.asarray(actual), np.asarray(expected)
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"Invalid arrays: {name}")
        error = float(np.max(np.abs(a-b), initial=0))
        maxima[name] = max(maxima.get(name, 0.), error)
        if error > tol:
            raise ArithmeticError(f"{name}: {error} > {tol}")

    def rss(stage: str) -> None:
        value = psutil.Process().memory_info().rss / 2**30
        memory.append({"stage": stage, "rss_gib": value})
        print(f"{stage}: RSS={value:.3f} GiB", flush=True)
        if value > max_rss_gib:
            raise MemoryError("Boundary audit exceeded its application RSS cap")

    source = ROOT / "Datasets/Synthetic_capture_data"
    design = yaml.safe_load((source / "design.yaml").read_text())
    coefficients = read_json(source / "bias_profile/coefficients.json")
    encoding_path = ROOT / "Datasets/encodings/codon_encoding.yaml"
    inverse_codon = {v: k for k, v in yaml.safe_load(encoding_path.read_text()).items()}
    for path in (source / "design.yaml", source / "bias_profile/coefficients.json", encoding_path):
        verify(path)
    roots = {key: ROOT / value for key, value in CAMPAIGNS.items()}
    plans = {key: read_json(root / "experiment_manifest.json") for key, root in roots.items()}
    splits = {key: read_json(root / "transcript_split_manifest.json") for key, root in roots.items()}
    ids = splits["four_normalized"]["common_test_ids"]
    if len(ids) != 1920 or len(set(ids)) != 1920:
        raise ValueError("Expected the unchanged 1,920-transcript test cohort")
    tasks = []
    for campaign, plan in plans.items():
        root = roots[campaign]
        verify(root / "experiment_manifest.json")
        verify(root / "transcript_split_manifest.json")
        if plan["smoke_only"] or splits[campaign]["common_test_ids"] != ids:
            raise ValueError("Smoke campaign or different test cohort")
        for task in plan["tasks"]:
            folder = root / "runs" / task["task_id"]
            state = read_json(folder / "execution_status.json")
            cfg = yaml.safe_load((folder / "config.yaml").read_text())
            if state["status"] != "complete" or state["exit_code"] != 0:
                raise ValueError(f"Incomplete task: {task['task_id']}")
            if state["experiment_manifest_sha256"] != sha256(root / "experiment_manifest.json"):
                raise ValueError("Execution state does not belong to the saved plan")
            path = folder / "common_test_L_profiles.parquet"
            verify(path, state["output_sha256"][state["common_test_L_profiles"]])
            verify(folder / "execution_status.json")
            verify(folder / "config.yaml")
            tasks.append({"campaign": campaign, "task": task, "state": state, "path": path,
                          "folder": folder, "mass": bool(cfg["model"]["mass_conservation"]),
                          "correction": cfg["model"]["mean_correction"]})
    if len(tasks) != 54:
        raise ValueError(f"Expected 54 completed fits, found {len(tasks)}")
    rss("Verified 54 compact exports and experiment states")

    fields = [(name, pa.string()) for name in ("campaign", "panel", "correction", "window", "transcript_id", "gene_id")]
    fields += [("mass_conservation", pa.bool_()), ("depth", pa.float64()), ("n_positions", pa.int32())]
    fields += [(name, pa.float64()) for name in PROFILE_METRICS]
    oracle_records, error_records, gamma_records = [], [], []
    edge_position_sums: dict[tuple, list[float]] = defaultdict(lambda: [0., 0., 0.])
    panel_metadata = []
    with ExitStack() as stack:
        writer = ScalarWriter(output / "per_transcript.parquet", fields)
        stack.callback(writer.close)
        temporary = stack.enter_context(tempfile.TemporaryDirectory(prefix=".boundary-", dir=output))
        db = stack.enter_context(closing(sqlite3.connect(str(Path(temporary) / "oracle.sqlite"))))
        db.execute("CREATE TABLE oracle(tid TEXT PRIMARY KEY,n INT,codon_ids BLOB,H BLOB,expected BLOB)")
        panels = list(plans["four_normalized"]["panels"]) + ["all_sixteen"]
        for panel in panels:
            reference = roots["joint_sixteen"] if panel == "all_sixteen" else roots["four_normalized"]
            plan = plans["joint_sixteen"] if panel == "all_sixteen" else plans["four_normalized"]
            oracle_path = reference / "oracles" / f"{panel}.parquet"
            verify(oracle_path, plan["prepared_sha256"][f"oracles/{panel}.parquet"])
            selected = [record for record in tasks if record["task"]["panel"] == panel]
            streams = [stack.enter_context(closing(rows(record["path"], batch_size=4))) for record in selected]
            mechanisms = design["mechanisms"] if panel == "all_sixteen" else [m for m in design["mechanisms"] if m["name"] == panel]
            min_length, max_length = 10**9, 0
            for index, oracle in enumerate(rows(oracle_path, batch_size=4)):
                if index >= len(ids) or oracle["transcript_id"] != ids[index]:
                    raise ValueError("Oracle order differs from saved test order")
                tid, gene = oracle["transcript_id"], oracle["gene_id"]
                K, H, expected = [np.asarray(oracle[name], dtype=np.float64) for name in ("K", "H", "expected_shapes")]
                n = len(K)
                if H.shape != K.shape or expected.shape != (len(plan["panels"][panel]), n):
                    raise ValueError("Unexpected oracle dimensions")
                codons = [inverse_codon[x] for x in oracle["codon_ids"]]
                features = fragment_features(codons, design)
                masks = window_masks(n, design)
                check("geometry_mask_matches_generator", masks["complete_fragment"].astype(int), features["complete_fragment_mask"].astype(int), 0.)
                # An independent index formula verifies the actual five/six-codon convention.
                check("mask_equals_first5_last6_exclusion", masks["complete_fragment"].astype(int),
                      ((np.arange(n) >= 5) & (np.arange(n) < n-6)).astype(int), 0.)
                capture = np.concatenate([capture_effects(features, m, design, coefficients)[0] for m in mechanisms], axis=0)
                check("reconstructed_expected", mean_one(K*capture), expected)
                rebuilt_H, _ = reference_profiles(expected)
                check("saved_H", H, rebuilt_H)
                check("K_H_mean_one", np.array([K.mean(), H.mean()]), np.ones(2))
                boundary = ~masks["complete_fragment"]
                for c in capture:
                    check("constant_boundary_capture", c[boundary], np.full(boundary.sum(), c[0]))
                arithmetic = expected.mean(axis=0)
                for window, mask in masks.items():
                    record = {"panel": panel, "window": window, "transcript_id": tid, "gene_id": gene,
                              "n_positions": int(mask.sum()), "n_total": n}
                    values = {name: float("nan") for name in (
                        "H_K_pcc", "H_K_rmse_saved", "H_K_rmse_window_mean_one", "arithmetic_K_pcc",
                        "arithmetic_K_rmse_saved", "bias_residual_rms", "bias_residual_fraction")}
                    if mask.sum() >= 2:
                        k, h, a = K[mask], H[mask], arithmetic[mask]
                        log_bias = log_shape(capture[:, mask]); common = log_bias.mean(0)
                        check("restricted_reference_identity", log_shape(h)-log_shape(k), common)
                        total_energy = float(np.mean(log_bias**2))
                        values.update(H_K_pcc=pcc(h,k), H_K_rmse_saved=rmse(h,k),
                            H_K_rmse_window_mean_one=rmse(mean_one(h),mean_one(k)), arithmetic_K_pcc=pcc(a,k),
                            arithmetic_K_rmse_saved=rmse(a,k), bias_residual_rms=float(np.sqrt(np.mean(common**2))),
                            bias_residual_fraction=float(np.mean(common**2)/total_energy) if total_energy>0 else float("nan"))
                    oracle_records.append({**record, **values})
                min_length, max_length = min(min_length,n), max(max_length,n)
                if panel == "all_sixteen":
                    db.execute("INSERT INTO oracle VALUES(?,?,?,?,?)", (tid,n,np.asarray(oracle["codon_ids"], dtype=np.int32).tobytes(),H.tobytes(),expected.tobytes()))
                for record, stream in zip(selected, streams, strict=True):
                    row = next(stream)
                    if row["transcript_id"] != tid or row["codon_ids"] != oracle["codon_ids"]:
                        raise ValueError("Exact prediction/oracle transcript and codon alignment failed")
                    L = np.asarray(row["L_t"], dtype=np.float64)
                    if L.shape != K.shape or not np.isfinite(L).all() or np.any(L<=0):
                        raise ValueError("Invalid shared-profile export")
                    check("saved_L_mean_one", np.array([L.mean()]), np.ones(1), 2e-4)
                    base = {"campaign": record["campaign"], "panel": panel, "mass_conservation": record["mass"],
                            "correction": record["correction"], "depth": float(record["task"]["depth"]),
                            "transcript_id": tid, "gene_id": gene}
                    for window, mask in masks.items():
                        writer.add({**base, "window":window, "n_positions":int(mask.sum()),
                                    **profile_metrics(L,K,H,arithmetic,mask)})
                    squared = (L-K)**2
                    full_sse = float(squared.sum())
                    error_records.append({**base, "n_positions":n, "boundary_positions":int(boundary.sum()),
                        "boundary_position_fraction":float(boundary.mean()),
                        "boundary_squared_error_fraction":float(squared[boundary].sum()/full_sse) if full_sse>0 else np.nan,
                        "start5_rmse":rmse(L[:5],K[:5]), "end6_rmse":rmse(L[-6:],K[-6:]),
                        "interior_rmse_saved":rmse(L[~boundary],K[~boundary]),
                        "start5_signed_error":float((L[:5]-K[:5]).mean()),
                        "end6_signed_error":float((L[-6:]-K[-6:]).mean())})
                    for side in ("start", "end"):
                        for offset in range(min(30,n)):
                            i = offset if side == "start" else n-1-offset
                            key = (record["campaign"], panel, float(record["task"]["depth"]), record["correction"], side, offset)
                            entry = edge_position_sums[key]
                            entry[0] += 1; entry[1] += squared[i]; entry[2] += L[i]-K[i]
                if (index+1)%500==0:
                    rss(f"{panel}: {index+1}/1920 transcripts")
            if index+1 != len(ids) or any(next(stream, None) is not None for stream in streams):
                raise ValueError("Oracle/prediction stream has missing or excess rows")
            panel_metadata.append({"panel":panel,"transcripts":index+1,"fits":len(selected),"minimum_length":min_length,"maximum_length":max_length})
            rss(f"Completed {panel}")
        db.commit()
        # Inspect actual gamma/shape errors at boundaries, without loading a checkpoint.
        task = next(t for t in tasks if t["campaign"]=="joint_sixteen" and t["correction"]=="learned" and float(t["task"]["depth"])==20.)
        saved = Path(task["state"]["test_count_predictions"])
        source_root = Path(plans["joint_sixteen"]["output_root"])
        full_path = roots["joint_sixteen"] / saved.relative_to(source_root)
        verify(full_path, task["state"]["output_sha256"][str(saved)])
        aggregate: dict[str, dict] = {}
        columns = ["transcript_id","dataset_id","codon_ids","mask","L_bio","gamma","normalized_shape"]
        for row in rows(full_path, columns, batch_size=4):
            tid, d = row["transcript_id"], int(row["dataset_id"])
            cached = db.execute("SELECT n,codon_ids,H,expected FROM oracle WHERE tid=?", (tid,)).fetchone()
            if cached is None: raise ValueError("Unexpected full-export transcript")
            n, codon_blob, h_blob, expected_blob = cached
            if row["codon_ids"] != np.frombuffer(codon_blob,dtype=np.int32).tolist() or row["mask"] != [True]*n:
                raise ValueError("Full-export coordinates/mask mismatch")
            j = task["task"]["dataset_ids"].index(d)
            H = np.frombuffer(h_blob); expected = np.frombuffer(expected_blob).reshape(16,n)
            _, gstar = reference_profiles(expected)
            gamma = np.asarray(row["gamma"]); shape = np.asarray(row["normalized_shape"])
            check("full_export_decoder", mean_one(np.asarray(row["L_bio"])*gamma), shape, 2e-4)
            log_error = np.log(gamma)-gstar[j]
            masks = window_masks(n,design)
            masks.update(start5=np.arange(n)<5,end6=np.arange(n)>=n-6)
            if tid not in aggregate: aggregate[tid]={"seen":set(),"sums":{name:np.zeros(3) for name in masks}}
            if d in aggregate[tid]["seen"]: raise ValueError("Duplicated full-export dataset")
            aggregate[tid]["seen"].add(d)
            for name,mask in masks.items():
                aggregate[tid]["sums"][name] += [np.mean(log_error[mask]**2),np.mean((shape[mask]-expected[j,mask])**2),np.mean(np.log(gamma[mask])**2)]
        for tid,record in aggregate.items():
            if record["seen"] != set(task["task"]["dataset_ids"]): raise ValueError("Incomplete full-export panel")
            for window, values in record["sums"].items():
                metrics = np.sqrt(values/16)
                gamma_records.append({"transcript_id":tid,"window":window,"gamma_log_rmse":metrics[0],
                                      "library_shape_rmse_saved":metrics[1],"gamma_log_rms_from_unity":metrics[2]})
        if set(aggregate)!=set(ids): raise ValueError("Full-export cohort mismatch")
        del aggregate
        rss("Joint-sixteen C=20 gamma and library boundary check complete")
    # Only compact scalar tables are read after all position-level readers close.
    profile = pd.read_parquet(output / "per_transcript.parquet")
    expected_rows = 54*len(ids)*len(WINDOWS)
    if len(profile)!=expected_rows: raise ValueError("Unexpected scalar row count")
    keys=["campaign","panel","depth","mass_conservation","correction","window"]
    summary(profile,keys,list(PROFILE_METRICS)).to_csv(output/"profile_summary.csv",index=False)
    oracle_frame=pd.DataFrame(oracle_records)
    oracle_frame.to_csv(output/"oracle_per_transcript.csv.gz",index=False)
    oracle_metrics=[name for name in oracle_frame if name not in ("panel","window","transcript_id","gene_id","n_positions","n_total")]
    summary(oracle_frame,["panel","window"],oracle_metrics).to_csv(output/"oracle_summary.csv",index=False)
    errors=pd.DataFrame(error_records)
    errors.to_csv(output/"boundary_error_per_transcript.csv.gz",index=False)
    error_metrics=[name for name in errors if name not in keys+( ["transcript_id","gene_id","n_positions","boundary_positions"])]
    summary(errors,[k for k in keys if k!="window"],error_metrics).to_csv(output/"boundary_error_summary.csv",index=False)
    gamma=pd.DataFrame(gamma_records)
    gamma.to_csv(output/"joint16_gamma_boundary_per_transcript.csv.gz",index=False)
    summary(gamma,["window"],["gamma_log_rmse","library_shape_rmse_saved","gamma_log_rms_from_unity"]).to_csv(output/"joint16_gamma_boundary_summary.csv",index=False)
    position_rows=[]
    for key,(count,sse,error) in edge_position_sums.items():
        record=dict(zip(("campaign","panel","depth","correction","side","codon_offset"),key))
        position_rows.append({**record,"transcripts":int(count),"rmse":float(np.sqrt(sse/count)),"mean_signed_error":error/count})
    pd.DataFrame(position_rows).to_csv(output/"position_error_summary.csv",index=False)
    rss("Scalar tables finalized")
    # Validate the full-support metrics against the previously saved analyses.
    for campaign,path in (("four_normalized",roots["four_normalized"] / "analyses/20261003_190207/summary.csv"),
                          ("joint_sixteen",roots["joint_sixteen"] / "analyses/20261006_025336/summary.csv")):
        verify(path)
        previous=pd.read_csv(path)
        for (panel,depth,correction),group in profile[(profile.campaign==campaign)&(profile.window=="full")].groupby(["panel","depth","correction"]):
            method="full_normalized" if correction=="learned" else "gamma_unity"
            old=previous[(previous.panel==panel)&(previous.depth==depth)&(previous.method==method)&(previous.target=="K")].iloc[0]
            check("reproduced_previous_full_PCC_RMSE",np.array([group.L_K_pcc.median(),group.L_K_rmse_saved.median()]),
                  np.array([old.pearson_median,old.rmse_median]),2e-10)
    contrasts=[]
    for index,(values,group) in enumerate(profile.groupby(["campaign","panel","depth","mass_conservation","window"],sort=False)):
        left=group[group.correction=="learned"].set_index("transcript_id").loc[ids]
        right=group[group.correction=="unity"].set_index("transcript_id").loc[ids]
        if not np.array_equal(left.gene_id,right.gene_id): raise ValueError("Gene alignment differs")
        for metric in ("L_K_pcc","L_K_rmse_saved","L_K_rmse_window_mean_one"):
            delta=left[metric].to_numpy()-right[metric].to_numpy()
            median,lo,hi,n=bootstrap(delta,left.gene_id.to_numpy(),draws,42)
            finite=delta[np.isfinite(delta)]
            contrasts.append({**dict(zip(["campaign","panel","depth","mass_conservation","window"],values)),
                "metric":metric,"n_total":len(ids),"n_valid":n,"median_learned_minus_unity":median,
                "ci95_low":lo,"ci95_high":hi,
                "fraction_learned_better":float(np.mean(finite>0 if metric=="L_K_pcc" else finite<0)) if n else np.nan})
        if (index+1)%15==0:rss(f"Paired bootstrap groups {index+1}/135")
    pd.DataFrame(contrasts).to_csv(output/"paired_contrasts.csv",index=False)
    pd.DataFrame(memory).to_csv(output/"memory_log.csv",index=False)
    write_json(output/"validation.json", {
        "test_transcripts":len(ids),"fits":len(tasks),"profile_rows":len(profile),"oracle_rows":len(oracle_frame),
        "panels":panel_metadata,"maximum_deviations":maxima,
        "undefined_profile_metrics":{name:int(profile[name].isna().sum()) for name in PROFILE_METRICS},
        "transcripts_excluded_by_window":{name:len(set(profile.loc[(profile.window==name)&(profile.n_positions<2),"transcript_id"])) for name in WINDOWS},
        "input_sha256":hashes,"sampled_peak_rss_gib":max(x["rss_gib"] for x in memory),
        "bootstrap_draws":draws,"bootstrap_seed":42,"bootstrap_unit":"whole gene; all comparisons paired; conditional on fitted models",
        "tolerances":{"oracle_identities":2e-12,"saved_L_mean_one_and_full_decoder":2e-4,"old_summary_reproduction":2e-10},
        "primary_mask":"Complete-fragment mask from all saved boundary candidates: drop first 5 and last 6 modeled positions",
        "secondary_masks":"Symmetric trims 5,10,20 fixed before inspecting results",
        "primary_rmse":"Unchanged saved values on the selected support",
        "secondary_rmse":"Divide each restricted profile separately by its restricted positional mean; not a new prediction",
        "full_gamma_scope":"Only the learned-gamma joint-sixteen C=20 selected-checkpoint export",
        "non_claims":["No training, checkpoint loading, count resampling, smoothing, clipping or pseudocounts.",
                      "Post-hoc crop sensitivity does not test retraining with interior-only loss or UTR context.",
                      "No test-selected boundary cutoff is used as a new primary benchmark."]})
    print(f"Completed boundary audit: {output}",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--bootstrap-draws",type=int,default=2000)
    parser.add_argument("--max-rss-gib",type=float,default=3.)
    args=parser.parse_args()
    if args.bootstrap_draws<2000: parser.error("Use at least 2,000 paired bootstrap draws")
    run(args.output_dir.resolve(),args.bootstrap_draws,args.max_rss_gib)
