#!/usr/bin/env python3
"""Oracle reference-weight sensitivity; not training or a deployable weight rule.

Use the 1,920 saved test-oracle transcripts to find the best fixed nonnegative
reference weights for their known centered-log capture residual. These are
deliberately optimistic, truth-informed diagnostic weights, NOT held-out model
results. The primary support is the saved complete-fragment mask. Full-support
sensitivity uses the same weights. Existing predictions and counts are untouched.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(key, "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import psutil
from scipy.optimize import minimize
import yaml

from analyses.review_synthetic_capture_results import pcc, read_json, rows, sha256, write_json
from analyses.audit_synthetic_capture_boundaries import log_shape, window_masks


def center_scores(scores: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Double-center a [datasets, positions] log-score matrix with fixed pi."""
    relative = scores - weights @ scores
    return relative - relative.mean(axis=1, keepdims=True)


def reference_shape(expected: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Positive mean-one geometric reference, with no count pseudocounts."""
    log_h = weights @ np.log(expected)
    h = np.exp(log_h - log_h.max())
    return h / h.mean()


def optimum_weights(gram: np.ndarray, minimum: float = 0.) -> tuple[np.ndarray, dict]:
    """Minimize pi.T @ gram @ pi on the simplex; verify convex KKT conditions."""
    d = len(gram)
    if minimum < 0 or d * minimum >= 1:
        raise ValueError("Infeasible weight lower bound")
    if not np.allclose(gram, gram.T, atol=1e-12, rtol=0):
        raise ValueError("Asymmetric Gram matrix")
    eigenvalues = np.linalg.eigvalsh(gram)
    if eigenvalues[0] < -1e-12:
        raise ValueError("Gram matrix is not numerically positive semidefinite")
    uniform = np.full(d, 1/d)
    result = minimize(
        lambda pi: float(pi @ gram @ pi), uniform,
        jac=lambda pi: 2 * gram @ pi, bounds=[(minimum, 1.)] * d,
        constraints={"type": "eq", "fun": lambda pi: float(pi.sum()-1),
                     "jac": lambda pi: np.ones(d)},
        method="SLSQP", options={"ftol": 1e-14, "maxiter": 1000},
    )
    pi = result.x
    gradient = 2 * gram @ pi
    active = pi > minimum + 1e-7
    lagrange = float(gradient[active].mean())
    kkt = max(float(np.max(np.abs(gradient[active]-lagrange), initial=0)),
              float(np.max(np.maximum(lagrange-gradient[~active], 0), initial=0)))
    if (not result.success or abs(pi.sum()-1)>1e-10 or pi.min()<minimum-1e-10
            or kkt>2e-6 or result.fun>float(uniform @ gram @ uniform)+1e-12):
        raise ArithmeticError(f"Oracle weight optimization failed: {result.message}; KKT={kkt}")
    return pi, {"iterations": int(result.nit), "kkt_max_error": kkt,
                "min_gram_eigenvalue": float(eigenvalues[0]),
                "max_gram_eigenvalue": float(eigenvalues[-1])}


def audit(output: Path) -> None:
    if output.exists():
        raise FileExistsError("Use a fresh output directory")
    output.mkdir(parents=True)
    root = ROOT / "results/synthetic_capture_all16_seed42_fixedalpha"
    plan = read_json(root / "experiment_manifest.json")
    split = read_json(root / "transcript_split_manifest.json")
    ids = split["common_test_ids"]
    design = yaml.safe_load((ROOT / "Datasets/Synthetic_capture_data/design.yaml").read_text())
    path = root / "oracles/all_sixteen.parquet"
    if sha256(path) != plan["prepared_sha256"]["oracles/all_sixteen.parquet"]:
        raise ValueError("Changed saved oracle")
    names = plan["panels"]["all_sixteen"]
    panels = {m["name"]: [i for i,name in enumerate(names) if name.startswith(f"artificial_{m['name']}_")]
              for m in design["mechanisms"]}
    panels["all_sixteen"] = list(range(len(names)))
    if len(ids)!=1920 or len(set(ids))!=1920 or len(names)!=16 or any(len(x)!=4 for x in list(panels.values())[:-1]):
        raise ValueError("Unexpected cohort/panel")
    gram = {panel: np.zeros((len(indices),len(indices))) for panel,indices in panels.items()}
    checks = {"saved_H_error": 0., "quadratic_objective_error": 0.}
    for number,row in enumerate(rows(path,batch_size=4)):
        if row["transcript_id"]!=ids[number]:
            raise ValueError("Changed transcript order")
        K = np.asarray(row["K"]); expected = np.asarray(row["expected_shapes"])
        if expected.shape!=(16,len(K)) or len(row["codon_ids"])!=len(K):
            raise ValueError("Misaligned expected profiles")
        mask = window_masks(len(K),design)["complete_fragment"]
        if mask.sum()<2: raise ValueError("Insufficient complete-fragment support")
        U = log_shape(expected[:,mask])-log_shape(K[mask])
        for panel,indices in panels.items():
            u = U[indices]
            gram[panel] += u @ u.T / mask.sum()
        check = float(np.max(np.abs(reference_shape(expected,np.full(16,1/16))-np.asarray(row["H"]))))
        checks["saved_H_error"] = max(checks["saved_H_error"],check)
    if number+1!=len(ids) or checks["saved_H_error"]>2e-12:
        raise ValueError("Oracle cohort/reference validation failed")
    weights, optimizations = {}, {}
    for panel,Q in gram.items():
        Q /= len(ids)
        d=len(Q)
        weights[panel] = {"equal": np.full(d,1/d)}
        optimizations[panel] = {}
        for label,minimum in (("oracle_nonnegative",0.),("oracle_minimum_0p001",.001)):
            pi,diag=optimum_weights(Q,minimum)
            weights[panel][label]=pi
            optimizations[panel][label]=diag
        eigenvalues=np.linalg.eigvalsh(Q)
        # The affine relaxation includes negative weights: a lower bound only,
        # not an allowed model configuration or proposed biological estimator.
        if eigenvalues[0]>1e-10:
            solution=np.linalg.solve(Q,np.ones(d));affine=solution/solution.sum()
            optimizations[panel]["affine_relaxation"]={
                "residual_rms":float(np.sqrt(affine@Q@affine)),
                "minimum_weight":float(affine.min()),
                "gram_rank_at_1e-10":int((eigenvalues>1e-10).sum()),
                "min_eigenvalue":float(eigenvalues[0]),
                "condition_number":float(eigenvalues[-1]/eigenvalues[0]),
            }
    records=[]
    for row in rows(path,batch_size=4):
        K=np.asarray(row["K"]);expected=np.asarray(row["expected_shapes"])
        masks=window_masks(len(K),design)
        for panel,indices in panels.items():
            for label,pi in weights[panel].items():
                H=reference_shape(expected[indices],pi)
                for window in ("full","complete_fragment"):
                    mask=masks[window];k,h=K[mask],H[mask]
                    residual=log_shape(h)-log_shape(k)
                    records.append({"transcript_id":row["transcript_id"],"panel":panel,"weight_rule":label,
                        "window":window,"H_K_pcc":pcc(h,k),"H_K_rmse_saved":float(np.sqrt(np.mean((h-k)**2))),
                        "log_bias_energy":float(np.mean(residual**2))})
    frame=pd.DataFrame(records)
    frame.to_csv(output / "oracle_per_transcript.csv.gz",index=False)
    summaries=[]
    for (panel,label,window),group in frame.groupby(["panel","weight_rule","window"],sort=False):
        pi=weights[panel][label];Q=gram[panel]
        rms=float(np.sqrt(group.log_bias_energy.mean()))
        if window=="complete_fragment":
            error=abs(rms**2-float(pi@Q@pi))
            checks["quadratic_objective_error"]=max(checks["quadratic_objective_error"],error)
            if error>2e-12:raise ValueError("Independent log-residual/objective check failed")
        summaries.append({"panel":panel,"weight_rule":label,"window":window,"n_total":len(group),
            "pcc_defined":int(group.H_K_pcc.notna().sum()),"median_H_K_pcc":group.H_K_pcc.median(),
            "median_H_K_rmse_saved":group.H_K_rmse_saved.median(),"mean_log_bias_energy":rms**2,
            "rms_log_bias_across_transcripts":rms,"effective_reference_size":float(1/(pi@pi))})
    pd.DataFrame(summaries).to_csv(output / "oracle_summary.csv",index=False)
    weight_rows=[]
    for panel,rules in weights.items():
        for rule,pi in rules.items():
            for index,value in zip(panels[panel],pi,strict=True):
                weight_rows.append({"panel":panel,"weight_rule":rule,"dataset":names[index],"pi":float(value)})
    pd.DataFrame(weight_rows).to_csv(output / "oracle_weights.csv",index=False)
    write_json(output / "checks.json",{
        "test_transcripts":len(ids),"oracle_rows":len(frame),"checks":checks,
        "optimizations":optimizations,"sampled_final_rss_gib":psutil.Process().memory_info().rss/2**30,
        "primary_support":"Complete-fragment positions; first five and last six excluded",
        "optimization":"One fixed pi per panel; average per-transcript centered-log bias energy; known test oracle",
        "non_claims":["Oracle diagnostic on the test cohort; not test-unseen weight selection or neural performance.",
                      "Does not maximize PCC or fit loss weights; pi sets the geometric reference.",
                      "No models trained, predictions changed, simulations or count samples generated.",
                      "Nonnegative weights permit omission of reference libraries; positive alternative uses minimum pi=0.001."]})
    print(pd.DataFrame(summaries).query("window=='complete_fragment'").to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,required=True)
    args=parser.parse_args()
    audit(args.output_dir.resolve())
