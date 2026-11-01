#!/usr/bin/env python3
"""Bounded, read-only reanalysis of saved RiboUnmix v2 results; no training.

Run from the repository root:
  .venv/bin/python analyses/analyze_ribounmix_v2_gpt_depth20.py

Only writes Docs/assets/ribounmix_v2_gpt_depth20_20261029/. Aggregates all
seven specified campaigns, but primary contrasts concern Depth=20. Bootstrap
units are the 1,920 distinct test genes, conditional on the saved seed-42 fits.
Two full-panel prediction exports are independently rescored and aggregated
into previously proposed, frozen arithmetic readouts. No test-driven tuning.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
import pyarrow.parquet as pq
import scipy
from scipy.signal import find_peaks
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Docs/assets/ribounmix_v2_gpt_depth20_20261029"
CAMPAIGNS = {
    "legacy": "ribounmix_v2_tasep_reformulations_123_b32_seed42",
    "composite": "ribounmix_v2_realistic_tasep_reformulations_123_b32_seed42",
    "fixed": "ribounmix_v2_realistic_tasep_reformulations_123_nb_only_b32_seed42",
    "learned": "ribounmix_v2_realistic_tasep_reformulations_123_nb_only_learned_alpha_b32_seed42",
    "coupled": "ribounmix_v2_realistic_tasep_reformulations_123_nb_only_learned_alpha_beta_sweep_b32_seed42",
    "decoupled": "ribounmix_v2_realistic_tasep_reformulations_123_nb_only_learned_alpha_beta_sweep_decoupled_b32_seed42",
    "dnso": "ribounmix_v2_realistic_tasep_reformulations_123_nb_only_learned_alpha_beta_sweep_dnso_b32_seed42",
}
METRICS = ["pcc_L_K", "pcc_L_qhat", "local_peak_recall_L_K",
           "top10_site_recall_L_K", "rmse_L_K", "nb_crossreplica",
           "rmse_log_gamma_centered"]
DOC_NAMES = """RiboUnmix_v1_v2_reformulations_side_by_side.html
RiboUnmix_v2_narrative_identifiability_and_loss_weighting_analysis.md
RiboUnmixv2_arithmetic_readout_and_validation.html
RiboUnmixv2_gemini_arithmetic_gauge_partial_results.html
RiboUnmixv2_gemini_mathematical_analysis_and_reformulation.html
RiboUnmixv2_gemini_reformulations_123_partial_results.html
RiboUnmixv2_gemini_reformulations_123_vs_v1_analysis.html
RiboUnmixv2_identifiability_and_nb_loss_analysis.html
RiboUnmixv2_K_recovery_results_20261012.md
RiboUnmixv2_learned_alpha_peak_attenuation_and_beta_analysis.html
RiboUnmixv2_model_and_experiments.html
RiboUnmixv2_model_and_experiments.md
RiboUnmixv2_model_and_experiments_20261009_historical.md
RiboUnmixv2_narrative_and_loss_weighting_proposals.html
RiboUnmixv2_realistic_tasep_reformulations_123_results.html
RiboUnmixv2_recovery_breakdown.html
RiboUnmixv2_recovery_breakdown.md
RiboUnmixv2_replica_depth_imbalance_analysis.html""".splitlines()
INPUTS: dict[str, str] = {}
OUTPUTS: list[Path] = []
CHECKS: list[str] = []


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tracked(path):
    path = Path(path)
    INPUTS.setdefault(str(path.relative_to(ROOT)), digest(path))
    return path


def write_csv(name, frame):
    path = OUT / name
    frame.to_csv(path, index=False, float_format="%.15g")
    OUTPUTS.append(path)


def write_json(name, data):
    path = OUT / name
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    OUTPUTS.append(path)


def paired(a, b, metric):
    a = a.set_index("transcript_id").sort_index()
    b = b.set_index("transcript_id").sort_index()
    assert a.index.equals(b.index)
    assert a.gene_id.equals(b.gene_id) and a.gene_id.is_unique
    x = (a[metric] - b[metric]).to_numpy()
    x = x[np.isfinite(x)]
    rng = np.random.Generator(np.random.PCG64(42))
    boot = np.median(x[rng.integers(0, len(x), size=(1000, len(x)))], axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(n=len(x), median_delta=float(np.median(x)),
                ci_low=float(lo), ci_high=float(hi),
                fraction_positive=float(np.mean(x > 0)),
                fraction_tied=float(np.mean(x == 0)))


def metrics(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    x = x / x.mean(); y = y / y.mean()
    xp = find_peaks(x, height=np.quantile(x, 0.9))[0]
    yp = find_peaks(y, height=np.quantile(y, 0.9))[0]
    hit = sum(bool(np.any(np.abs(xp - i) <= 2)) for i in yp)
    n = max(1, int(np.ceil(len(x) / 10)))
    tx = np.argsort(-x, kind="stable")[:n]
    ty = np.argsort(-y, kind="stable")[:n]
    return {"pcc": float(np.corrcoef(x, y)[0, 1]),
            "rmse": float(np.sqrt(np.mean((x-y)**2))),
            "local_peak_recall": hit / len(yp) if len(yp) else np.nan,
            "top10_site_recall": len(set(tx) & set(ty)) / n,
            "peaks_recovered": hit, "true_peaks": len(yp)}


def inspect_predictions(tag, task, cache):
    """Stream every saved codon; retain only each transcript's running sums."""
    base = ROOT / "results" / CAMPAIGNS[tag]
    path = tracked(base / "runs" / task["task_id"] / "predictions/test_predictions.parquet")
    truth = {}
    truthpath = tracked(base / "evaluation_truth.parquet")
    for batch in pq.ParquetFile(truthpath).iter_batches(batch_size=64):
        for row in batch.to_pylist():
            mask = np.asarray(row["profile_mask"], bool)
            truth[row["transcript_id"]] = {
                "mask": mask, "K": np.asarray(row["K"], float)[mask],
                "q": np.asarray(row["q_bar"], float)[mask], "gene": row["gene_id"]}
    encoding = yaml.safe_load(tracked(base / "dataset_encoding.yaml").read_text())
    inverse = {v: k for k, v in encoding.items()}
    names = set(task["datasets"]); weights = task["reference_weights"]
    pending = {}; rows = []; seen_rows = 0; norm_error = 0.; common_error = 0.; gauge_error = 0.
    selected_columns = ["transcript_id", "dataset_id", "L_bio", "log_shape", "gamma", "amplitude", "profile_mask", "alpha"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=selected_columns):
        for row in batch.to_pylist():
            tid = row["transcript_id"]; t = truth[tid]; mask = t["mask"]
            assert np.array_equal(mask, row["profile_mask"])
            d = inverse[row["dataset_id"]]; assert d in names
            L = np.asarray(row["L_bio"], float)[mask]
            shape = np.exp(np.asarray(row["log_shape"], float)[mask])
            mu = row["amplitude"] * shape
            norm_error = max(norm_error, abs(shape.mean()-1))
            if tid not in pending:
                pending[tid] = {"L": L, "raw_equal": np.zeros_like(L),
                    "raw_score": np.zeros_like(L), "shape_equal": np.zeros_like(L),
                    "shape_score": np.zeros_like(L), "gauge": np.zeros_like(L),
                    "alpha_sum": 0., "datasets": set()}
            acc = pending[tid]; assert d not in acc["datasets"]
            common_error = max(common_error, float(np.max(np.abs(acc["L"]-L))))
            acc["datasets"].add(d)
            acc["raw_equal"] += mu / len(names)
            acc["raw_score"] += mu * weights[d]
            acc["shape_equal"] += shape / len(names)
            acc["shape_score"] += shape * weights[d]
            acc["gauge"] += weights[d] * np.asarray(row["gamma"], float)[mask]**2
            acc["alpha_sum"] += float(np.asarray(row["alpha"], float)[mask].mean())
            seen_rows += 1
            if len(acc["datasets"]) == len(names):
                gauge_error = max(gauge_error, float(np.max(abs(acc["gauge"]-1))))
                for label in ["L", "raw_equal", "raw_score", "shape_equal", "shape_score"]:
                    r = {"campaign": tag, "readout": label, "transcript_id": tid, "gene_id": t["gene"]}
                    for target, y in [("K", t["K"]), ("qhat", t["q"])]:
                        r.update({f"{k}_L_{target}": v for k,v in metrics(acc[label], y).items()})
                    r["mean_alpha"] = acc["alpha_sum"] / len(names)
                    rows.append(r)
                del pending[tid]
    assert not pending and seen_rows == 1920*16
    result = pd.DataFrame(rows)
    current = result[result.readout == "L"].set_index("transcript_id").sort_index()
    saved = cache[(cache.panel == "all_sixteen") & (cache.arm == task["arm"])].set_index("transcript_id").sort_index()
    errors = {m: float((current[m]-saved[m]).abs().max()) for m in METRICS[:5] if m in current}
    assert max(errors.values()) < 1e-10, errors
    assert norm_error < 2e-5 and common_error < 2e-5 and gauge_error < 2e-5
    CHECKS.append(f"{tag}: all 30720 exported rows/1920 genes rescored; maximum cached-metric error {max(errors.values()):.3g}")
    return result, dict(campaign=tag, rows=seen_rows, genes=1920,
        normalization_max_error=norm_error, shared_L_max_error=common_error,
        tau2_gauge_max_error=gauge_error, cached_metric_max_errors=errors)


def main():
    started = time.monotonic(); startdate = datetime.now(timezone.utc).isoformat()
    OUT.mkdir(parents=True, exist_ok=True)
    tracked(Path(__file__).resolve())
    for name in DOC_NAMES: tracked(ROOT / "Docs" / name)
    for name in ["Models/RiboUnmixv2Model/RiboUnmixv2Model.py", "Models/RiboUnmixv2LightningModule.py",
        "Models/RiboUnmixModel/DatasetBiasSubmodel.py", "Models/RiboUnmixModel/SharedProfileModel.py",
        "Models/RiboUnmixModel/RiboUnmixModel.py", "Models/RiboUnmixLightningModule.py",
        "Models/RiboUnmixv2Model/amplitude.py", "Models/utils/stable_numerics.py",
        "config/config_ribounmix_v2_synthetic.yaml", "run_synthetic_realistic_tasep_capture_bias.py",
        "Datasets/Synthetic_realistic_tasep_capture_data/design.yaml", "Utils/ribounmix_v2_tasep_data.py",
        "analyses/analyze_ribounmix_v2_tasep_quality.py", "analyses/analyze_and_render_realistic_tasep_results.py"]:
        tracked(ROOT / name)
    frames = {}; summaries = []; settings = []; taskmaps = {}; validations = []
    base_ids = None
    for tag, dirname in CAMPAIGNS.items():
        base = ROOT / "results" / dirname
        frame = pd.read_csv(tracked(base / "analysis/per_transcript_metrics.csv"),
            usecols=["task_id", "panel", "depth", "arm", "transcript_id", "gene_id"] + METRICS)
        assert not frame.duplicated(["panel", "depth", "arm", "transcript_id"]).any()
        sizes = frame.groupby(["panel", "depth", "arm"]).size(); assert (sizes == 1920).all()
        sm = frame.groupby(["panel", "depth", "arm"])[METRICS].median()
        saved = pd.read_csv(tracked(base / "analysis/summary.csv"), header=[0,1], index_col=[0,1,2])
        err = float((sm-saved.xs("median", axis=1, level=1)[METRICS]).abs().max().max())
        assert err < 1e-10
        CHECKS.append(f"{tag}: {len(frame)} cached rows, {len(sm)} complete arms, summary medians match within {err:.3g}")
        sm = sm.reset_index(); sm.insert(0, "campaign", tag); summaries.append(sm)
        f = frame[frame.depth == 20].copy(); frames[tag] = f
        ids = sorted(f.transcript_id.unique()); assert len(ids) == 1920
        if base_ids is None: base_ids = ids
        assert ids == base_ids
        plan = json.loads(tracked(base / "experiment_manifest.json").read_text()); taskmaps[tag] = plan["tasks"]
        for t in plan["tasks"]:
            if t["kind"] != "training" or t["depth"] != 20: continue
            run = base / "runs" / t["task_id"]
            cfg = yaml.safe_load(tracked(run / "config.yaml").read_text())
            train = json.loads(tracked(run / "predictions/training_summary.json").read_text())
            lc = cfg["loss"]; vc = cfg["model"]["v2"]
            row = {"campaign": tag, "panel": t["panel"], "arm": t["arm"],
                "task_id": t["task_id"], "tau": vc["reference_power_tau"],
                "gauge": vc["reference_gauge"], "shape_normalized": vc["shape_orthogonalization"],
                "alpha_mode": cfg["model"]["alpha_mode"], "support": cfg["v2_data"]["support"],
                "amplitude_mode": vc["amplitude_mode"],
                "raw_pcc_weight": lc.get("consensus_raw_pcc_weight", 0),
                "vst_pcc_weight": lc.get("consensus_nb_vst_pcc_weight", 0),
                "beta": lc.get("nb_mean_gradient_beta", 0), "loss_mode": lc.get("experiment_mode"),
                "selected_val_nb": train["selected_score"],
                "selected_epoch": int(re.search(r"epoch=(\d+)",train["selected_checkpoint"])[1])}
            settings.append(row)
        print(f"audited cached metrics and settings: {tag}", flush=True)
    agg = pd.concat(summaries, ignore_index=True)
    write_csv("all_depth_summary.csv", agg)
    write_csv("depth20_summary.csv", agg[agg.depth == 20])
    write_csv("depth20_run_settings.csv", pd.DataFrame(settings))
    # Same pooling observations must be reused, not silently varied by campaign.
    keys = ["panel", "arm", "transcript_id"]
    ref = frames["fixed"].query("arm.str.startswith('pool')", engine="python").set_index(keys).sort_index()
    for tag in ["composite", "learned", "coupled", "decoupled", "dnso"]:
        other = frames[tag].query("arm.str.startswith('pool')", engine="python").set_index(keys).sort_index()
        assert np.allclose(ref[METRICS[:5]], other[METRICS[:5]], atol=1e-12, equal_nan=True)
    CHECKS.append("All six realistic campaigns use identical per-gene pooling scores at Depth=20.")
    contrasts = []
    for tag, arm in [("fixed", "predicted_gamma_score"), ("learned", "predicted_gamma_score"),
                     ("dnso", "predicted_gamma_score_beta0p4")]:
        for panel in frames[tag].panel.unique():
            a = frames[tag][(frames[tag].panel == panel) & (frames[tag].arm == arm)]
            b = frames[tag][(frames[tag].panel == panel) & (frames[tag].arm == "pool_equal")]
            for m in METRICS[:5]:
                contrasts.append(dict(campaign=tag,panel=panel,arm=arm,baseline="pool_equal",metric=m,**paired(a,b,m)))
    write_csv("paired_depth20_vs_pool.csv", pd.DataFrame(contrasts))
    meta = pd.read_csv(tracked(ROOT / "results" / CAMPAIGNS["composite"] / "analysis/biological_truth_metadata.csv"))
    assert set(meta.transcript_id) == set(base_ids)
    strata = []
    for tag, arm in [("fixed","predicted_gamma_score"), ("learned","predicted_gamma_score"), ("dnso","predicted_gamma_score_beta0p4")]:
        df = frames[tag][frames[tag].arm.isin([arm,"pool_equal"])].merge(meta,on="transcript_id",validate="many_to_one")
        for by in ["traffic_regime","epi_quartile"]:
            for (panel, group), part in df.groupby(["panel",by]):
                a=part[part.arm==arm]; b=part[part.arm=="pool_equal"]
                for metric in ["pcc_L_K","pcc_L_qhat","local_peak_recall_L_K"]:
                    strata.append(dict(campaign=tag,panel=panel,stratum_type=by,stratum=group,metric=metric,
                        model_median=a[metric].median(),pool_median=b[metric].median(),**paired(a,b,metric)))
    write_csv("stratified_depth20.csv",pd.DataFrame(strata))
    # Explicitly descriptive, test-selected best single arm per panel.
    candidates=agg[(agg.campaign != "legacy") & (agg.depth==20) & agg.arm.str.startswith("predicted_gamma")]
    best=candidates.loc[candidates.groupby("panel").pcc_L_K.idxmax()].copy()
    write_csv("retrospective_best_native_arm.csv",best)
    # Fixed readouts on two complete prediction exports; no fitting or calibration.
    readouts=[]; raw_checks=[]
    for tag, arm in [("fixed","predicted_gamma_score"),("dnso","predicted_gamma_score_beta0p4")]:
        task=next(t for t in taskmaps[tag] if t["panel"]=="all_sixteen" and t["depth"]==20 and t["arm"]==arm)
        result,check=inspect_predictions(tag,task,frames[tag]);readouts.append(result);raw_checks.append(check)
        print(f"independently rescored full prediction export: {tag}",flush=True)
    rdf=pd.concat(readouts,ignore_index=True)
    write_csv("arithmetic_readouts_per_gene.csv",rdf)
    cols=[c for c in rdf if c.endswith("_L_K") or c.endswith("_L_qhat")]
    rs=rdf.groupby(["campaign","readout"])[cols].median().reset_index()
    write_csv("arithmetic_readouts_summary.csv",rs)
    write_json("prediction_checks.json",raw_checks)
    # Exact two-position witnesses, evaluated in ordinary FP64 arithmetic.
    P=np.array([0.5,1.5]); v=np.array([0.75,-0.25]); A=20.; alpha=.1
    mu=A*P; fisher=mu/(1+alpha*mu)
    nll_residual=(mu-40*P)/(1+alpha*mu)
    projected=nll_residual-P/P.sum()*nll_residual.sum()
    math_checks={"mean_one_P":P.tolist(),"A":A,"alpha":alpha,
        "shape_log_derivative":v.tolist(),"normalization_tangent_dot":float(P@v),
        "NB_scale_shape_Fisher_cross_term":float(fisher@v),
        "Poisson_scale_shape_Fisher_cross_term":float(mu@v),
        "true_amplitude_for_misspecification_example":40.,
        "NB_shape_score_at_correct_shape_wrong_amplitude":projected.tolist(),
        "gradient_sum":float(projected.sum()),
        "interpretation":"Zero-sum shape gradients and fixed totals do not imply NB scale-shape statistical orthogonality."}
    assert abs(P@v)<1e-12 and abs(fisher@v-1.875)<1e-12
    assert np.allclose(projected,[-1.875,1.875])
    write_json("mathematical_checks.json",math_checks)
    CHECKS.append("Two-position NB witness: Fisher cross-term 1.875; shape score at wrong amplitude (-1.875, 1.875).")
    # Snapshot statistics of the already saved biological diagnostic.
    bio={"n_genes":len(meta),"regime_counts":meta.traffic_regime.value_counts().to_dict(),
        "median_Kseq_proxy_K_pcc":float(meta.pcc_K_seq_oracle.median()),
        "median_K_qbar_pcc":float(meta.pcc_K_qbar.median()),
        "median_q1_q2_pcc":float(meta.pcc_q1_q2.median())}
    # The historical biological-reference diagnostics use a different mask.
    lengths = meta.set_index("transcript_id").n_codons.to_dict()
    support_differences = []
    truthpath = tracked(ROOT / "results" / CAMPAIGNS["fixed"] / "evaluation_truth.parquet")
    for batch in pq.ParquetFile(truthpath).iter_batches(batch_size=64, columns=["transcript_id", "profile_mask"]):
        for row in batch.to_pylist():
            mask = np.asarray(row["profile_mask"], bool)
            assert mask.all()
            support_differences.append(int(mask.sum()) - lengths[row["transcript_id"]])
    assert len(support_differences) == 1920 and set(support_differences) == {11}
    bio["primary_metric_support"] = "Full CDS, all 1920 test genes"
    bio["biological_metadata_support"] = "Interior complete-fragment mask; 11 fewer codons in every test gene"
    bio["metadata_correlations_are_upper_bounds"] = False
    CHECKS.append("All 1920 full-CDS evaluation masks contain exactly 11 more codons than biological-reference metadata; those correlations are not directly comparable.")
    write_json("biological_metadata_summary.json",bio)
    yields = json.loads(tracked(ROOT / "Datasets/Synthetic_realistic_tasep_capture_data/yield_summary.json").read_text())["exposure_20"]
    yield_rows = [{"dataset": k, "expected_reads_per_codon_per_replica": v["expected_outgoing_reads_per_codon_per_replica"],
                   "expected_retained_fraction": v["expected_retained_fraction"]}
                  for k, v in yields.items() if "ground_truth" not in k]
    assert len(yield_rows) == 16
    write_csv("depth20_capture_yields.csv", pd.DataFrame(yield_rows))
    CHECKS.append("Depth=20 is the pre-capture exposure: 16 libraries and two replicas have total expected captured reads/codon "
                  + str(2 * sum(r["expected_reads_per_codon_per_replica"] for r in yield_rows)) + ", across the whole generated corpus, not a test-only estimate.")
    # Verify inputs have not changed during the audit.
    artifacts=[]
    for path,before in INPUTS.items():
        after=digest(ROOT/path);assert before==after,path
        artifacts.append({"path":path,"sha256":before,"sha256_after":after})
    manifest={"schema_version":2,"claim_id":"ribounmix_v2_gpt_depth20_20261029",
        "repository":{"commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),"dirty":True},
        "command":[".venv/bin/python","analyses/analyze_ribounmix_v2_gpt_depth20.py"],
        "environment":{"software":[{"name":n,"version":v} for n,v in [("Python",platform.python_version()),("numpy",np.__version__),("pandas",pd.__version__),("pyarrow",pyarrow.__version__),("scipy",scipy.__version__)]],"hardware":platform.platform()+"; "+platform.machine()+"; CPU only"},
        "mathematics":{"assertion_tested":"Saved Depth=20 recovery comparisons on seven seed-42 campaigns; full rescoring of two 30720-row prediction exports; finite NB orthogonality counterexample.","coefficient_domain":"IEEE-754 float64 offline arithmetic; historical trained outputs contain lower-precision rounding","conventions":"Per-transcript metrics, then medians; complete 1920-gene cohorts; exact ID pairing; local peaks >=90th percentile, tolerance +/-2 codons; no one-to-one matching.","inputs":list(INPUTS),"bounds":{"campaigns":7,"test_genes":1920,"primary_depth":20,"bootstrap_resamples":1000,"prediction_exports_rescored":2},"non_claims":["No training replay or new fit","No general upper bound on attainable correlation","No independent training-seed uncertainty","No causal attribution from one-factor correlations"]},
        "randomness":{"used":True,"generator":"numpy.PCG64","seed":42},
        "run":{"started_at":startdate,"runtime_seconds":time.monotonic()-started,"exit_status":0,"status":"completed","resource_limits":{"memory_bytes":None,"cpu_seconds":None,"max_cores":None,"max_threads":None}},
        "outputs":[{"path":str(p.relative_to(ROOT)),"sha256":digest(p),"kind":"result"} for p in OUTPUTS],
        "checks":CHECKS,"result":"Implementation and finite assertions verified in stated scope; full legacy training provenance not reconstructed.",
        "residual_risks":["Most comparisons aggregate existing metric caches; two full exports independently rescored","Historical source snapshots differ from current working tree","One training seed and simulator realization","Repeated use of same test set; candidate rankings are exploratory","Biological metadata strata reused; not independently re-simulated","Resource limits not machine-enforced; stream batches limited to 64 prediction rows"],
        "input_artifacts":artifacts,"declared_results":[str(p.relative_to(ROOT)) for p in OUTPUTS]}
    (OUT/"computation_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps({"status":"completed","seconds":round(time.monotonic()-started,2),"inputs":len(INPUTS),"outputs":len(OUTPUTS),"asset_dir":str(OUT)},indent=2))


if __name__=="__main__":
    main()
