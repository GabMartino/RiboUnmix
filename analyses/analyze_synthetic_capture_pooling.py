#!/usr/bin/env python3
"""Characterize pooling on the saved direct-K capture libraries.

Expected-profile comparisons put historical bias rules on the same K. Observed
comparisons use the actual saved counts. An explicitly simulated unbiased
four-library control matches both total depth and independent NB2 draws.
No production data or trained models are changed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from scipy.optimize import minimize
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from Utils.synthetic_capture_features import (
    capture_effects, fragment_features, mean_one, sample_nb2, stable_seed,
)

CAPTURE = ROOT / "Datasets/Synthetic_capture_data"
KINETICS = ROOT / "Datasets/Synthetic_data/artificial_ground_truth_kinetics_target_mean_one.parquet"
SEQUENCES = ROOT / "Datasets/data/sequence/MANE.selection.cds_codons.parquet"
CONTROLLED = ROOT / "results/synthetic_controlled_server_seed42_fixedalpha/controlled_bias"
OLD_CASES = [f"{end}prime_{word}" for end in (3, 5) for word in ("aa", "cc", "gg", "uu")] + [
    "au_fraction_gt_0p7", "gc_fraction_gt_0p7"]
EXAMPLE_ID = "ENST00000306954.5"  # Same transcript as the earlier ten-bias figure.
NOISE_SEED = 20261002


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def corr(x, y):
    a, b = x - x.mean(), y - y.mean()
    denominator = np.sqrt(np.dot(a, a) * np.dot(b, b))
    return float(np.dot(a, b) / denominator) if denominator > 1e-24 else float("nan")


def normalize_nonnegative(x):
    if not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("Nonfinite/negative observation")
    return x / x.mean() if x.mean() > 0 else np.full_like(x, np.nan)


def score(x, truth, rank_truth, true_peaks, *, positive):
    if not np.isfinite(x).all():
        return {key: float("nan") for key in ("pearson", "spearman", "rmse", "log_rmse",
                    "false_peak_fraction", "peak_recall", "over_1p5_fraction", "under_2over3_fraction")}
    predicted_peaks = x > np.quantile(x, .9)
    count_pred, count_true = predicted_peaks.sum(), true_peaks.sum()
    log_error = float("nan")
    if positive:
        if np.any(x <= 0):
            raise ValueError("Expected shapes must be positive")
        dx, dy = np.log(x), np.log(truth)
        log_error = float(np.sqrt(np.mean(((dx - dx.mean()) - (dy - dy.mean())) ** 2)))
    return {
        "pearson": corr(x, truth),
        "spearman": corr(rankdata(x, method="average"), rank_truth),
        "rmse": float(np.sqrt(np.mean((x - truth) ** 2))),
        "log_rmse": log_error,
        "false_peak_fraction": float((predicted_peaks & ~true_peaks).sum() / count_pred)
            if count_pred and count_true else float("nan"),
        "peak_recall": float((predicted_peaks & true_peaks).sum() / count_true)
            if count_true else float("nan"),
        "over_1p5_fraction": float(np.mean(x > 1.5 * truth)),
        "under_2over3_fraction": float(np.mean(x < (2/3) * truth)),
    }


def load_kinetics():
    target = {}
    for batch in pq.ParquetFile(KINETICS).iter_batches(batch_size=128, use_threads=False):
        for i, tid in enumerate(batch.column("transcript_id").to_pylist()):
            k = batch.column("rib_profile")[i].values.to_numpy(zero_copy_only=False).astype(float)
            if tid in target or batch.column("sample")[i].as_py() != "kinetics_target":
                raise ValueError("Duplicated or wrong kinetic target")
            if not np.isclose(k.mean(), 1, rtol=0, atol=2e-12):
                raise ValueError("K scale changed")
            target[tid] = mean_one(k)
    return target


def sequences(ids=None):
    seen = set()
    for batch in pq.ParquetFile(SEQUENCES).iter_batches(batch_size=64, use_threads=False):
        for i, tid in enumerate(batch.column("transcript_id").to_pylist()):
            if ids is not None and tid not in ids:
                continue
            if tid in seen:
                raise ValueError("Duplicate CDS")
            seen.add(tid)
            yield tid, batch.column("codons")[i].as_py()[:-1]
    if ids is not None and seen != ids:
        raise ValueError("Missing CDS")


def triplet_rows(path, column):
    """Check all three annotations/replicate rows without decoding count lists."""
    file = pq.ParquetFile(path)
    for batch in file.iter_batches(batch_size=192, columns=["transcript_id", "sample", column],
                                   use_threads=False):
        if batch.num_rows % 3:
            raise ValueError("Unexpected row grouping")
        tids, samples = batch.column("transcript_id").to_pylist(), batch.column("sample").to_pylist()
        for i in range(0, batch.num_rows, 3):
            if len(set(tids[i:i+3])) != 1:
                raise ValueError("Unaligned row triplet")
            if not samples[i].endswith("_rep1") or not samples[i+1].endswith("_rep2"):
                raise ValueError("Wrong replica ordering")
            if samples[i+2] != "mean" and not samples[i+2].endswith("_mean"):
                raise ValueError("Wrong consensus row")
            arrays = [batch.column(column)[j].values.to_numpy(zero_copy_only=False).astype(float)
                      for j in range(i, i+3)]
            yield tids[i], arrays


def read_count_means(path, target, replay=None):
    result = {}
    total = 0
    for tid, (a, b, saved) in triplet_rows(path, "rib_profile"):
        if tid in result or tid not in target or any(x.shape != target[tid].shape for x in (a,b,saved)):
            raise ValueError("Count ID or length mismatch")
        if any(np.any(x < 0) or not np.isfinite(x).all() or np.any(x != np.floor(x)) for x in (a,b)):
            raise ValueError("Invalid raw replica")
        if not np.array_equal(saved, (a+b)/2):
            raise ValueError("Saved mean is not exact")
        if replay and tid in replay:
            if not np.array_equal(a, replay[tid][0]) or not np.array_equal(b, replay[tid][1]):
                raise ValueError("Count reconstruction failed")
        result[tid] = saved
        total += int(a.sum() + b.sum())
    if result.keys() != target.keys():
        raise ValueError("Incomplete count cohort")
    return result, total


def basic_checks():
    a, b = mean_one(np.array([4.,1.,.25])), mean_one(np.array([.25,1.,4.]))
    assert np.allclose((a+b)/2, [17/14,4/7,17/14], atol=1e-14)
    assert np.allclose(mean_one(np.sqrt(a*b)), np.ones(3), atol=1e-14)
    assert np.allclose(mean_one(np.array([2.,1.])), [4/3,2/3])
    assert np.isclose(corr(rankdata([1.,2.,3.,40.]), rankdata([1.,2.,3.,4.])), 1)
    # Independent linear-algebra formula and direct objective agree.
    h = np.array([[.4,1.6],[1.4,.6]])
    w, k = np.array([.3,.7]), np.ones(2)
    Q, c = h@h.T/2, h@k/2
    assert np.isclose(np.mean((w@h-k)**2), w@Q@w-2*c@w+np.mean(k*k))
    return {"hand_computable_pool_and_reference": True, "rank_amplitude_example": True,
            "quadratic_weight_objective_independent_check": True}


def summarize(frame):
    rows = []
    columns = ["pearson","spearman","rmse","log_rmse","false_peak_fraction","peak_recall",
               "over_1p5_fraction","under_2over3_fraction"]
    for (layer, family, method, depth), group in frame.groupby(["layer","family","method","depth"], sort=False):
        cohorts = {"all":group, "test":group[group["cohort"]=="test"]}
        for cohort, selected in cohorts.items():
            if selected.empty:
                continue
            for key in columns:
                values = selected[key].to_numpy()
                finite = values[np.isfinite(values)]
                rows.append({"layer":layer,"family":family,"method":method,"depth":depth,
                    "cohort":cohort,"metric":key,"n_total":len(selected),"n_valid":len(finite),
                    "median":float(np.median(finite)) if finite.size else float("nan"),
                    "q25":float(np.quantile(finite,.25)) if finite.size else float("nan"),
                    "q75":float(np.quantile(finite,.75)) if finite.size else float("nan")})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if (out/"summary.csv").exists():
        raise FileExistsError("Use a fresh output directory")
    manifest = json.loads((CAPTURE/"manifest.json").read_text())
    if not manifest["complete"] or manifest["smoke_only"]:
        raise ValueError("Full completed collection required")
    design = yaml.safe_load((CAPTURE/"design.yaml").read_text())
    coefficients = json.loads((CAPTURE/"bias_profile/coefficients.json").read_text())
    split = json.loads((CONTROLLED/"transcript_split_manifest.json").read_text())
    train_sets = [set(v) for v in split["panel_train_eligible_ids"].values()]
    if any(s != train_sets[0] for s in train_sets):
        raise ValueError("Training split differs across previous models")
    train, validation, test = train_sets[0], set(split["common_validation_ids"]), set(split["common_test_ids"])
    if train & (validation|test) or validation & test:
        raise ValueError("Overlapping split")
    train_frequency = json.loads((CONTROLLED/"feature_definition.json").read_text())["training_frequencies"]["gc_third"]
    target = load_kinetics()
    if len(target) != manifest["transcripts"] or not (train|validation|test) <= target.keys():
        raise ValueError("Unexpected cohort")
    ranks = {t:rankdata(k,method="average") for t,k in target.items()}
    peaks = {t:k>np.quantile(k,.9) for t,k in target.items()}
    checks = basic_checks()
    records, examples = [], {}
    checks.update({"expected_shape_max_mean_error":0., "reference_identity_max_error":0.,
                   "decoder_reconstruction_max_error":0., "direct_count_replays":0,
                   "verified_count_tables":0})
    def add(tid, family, method, x, layer="expected", depth=-1.):
        records.append({"transcript_id":tid,"n_codons":len(target[tid]),
            "cohort":"train" if tid in train else "validation" if tid in validation else "test" if tid in test else "outside_old_split",
            "layer":layer,"family":family,"method":method,"depth":depth,
            **score(x,target[tid],ranks[tid],peaks[tid],positive=layer=="expected")})
    # Aggregate historical fields without retaining ten full copies of biases.
    old_pools = {key:{tid:np.zeros_like(k) for tid,k in target.items()}
                 for key in ["old_ten","old_3prime_four","old_5prime_four","old_log_reference"]}
    for case in OLD_CASES:
        seen=set()
        path=ROOT/"Datasets/Synthetic_data/bias_profile"/f"artificial_bias_{case}_compendium_added_bias_only.parquet"
        for tid,(a,b,c) in triplet_rows(path,"added_bias"):
            if tid in seen or tid not in target or a.shape!=target[tid].shape:
                raise ValueError("Historical field alignment mismatch")
            if not np.array_equal(a,b) or not np.array_equal(a,c) or np.any(a<0):
                raise ValueError("Historical replicate bias differs")
            seen.add(tid)
            h=mean_one(target[tid]*(1+a))
            old_pools["old_ten"][tid]+=h/10
            old_pools["old_log_reference"][tid]+=np.log(h)/10
            if case.startswith("3prime"): old_pools["old_3prime_four"][tid]+=h/4
            if case.startswith("5prime"): old_pools["old_5prime_four"][tid]+=h/4
        if seen != target.keys(): raise ValueError("Incomplete historical field")
        print(f"Verified historical rule: {case}",flush=True)
    for tid in target:
        for key in ("old_ten","old_3prime_four","old_5prime_four"):
            add(tid,key,"arithmetic",old_pools[key][tid])
        add(tid,"old_ten","geometric",mean_one(np.exp(old_pools["old_log_reference"][tid])))
    examples["old_ten_average"]=old_pools["old_ten"][EXAMPLE_ID].tolist()
    del old_pools
    mechanisms=design["mechanisms"]
    gram={m["name"]:{"Q":np.zeros((4,4)),"c":np.zeros(4),"n":0} for m in mechanisms}
    replay_ids=set(sorted(target,key=lambda t:hashlib.sha256(t.encode()).digest())[:4]) | {EXAMPLE_ID}
    replay_shapes={m["name"]:{} for m in mechanisms}
    examples.update({"transcript_id":EXAMPLE_ID,"K":target[EXAMPLE_ID].tolist(),
                     "selection":"Same pre-existing 100-codon transcript as synthetic_ten_biases_same_transcript.",
                     "expected":{},"counts":{}})
    seen=set()
    for tid,codons in sequences(set(target)):
        k=target[tid]
        if len(codons)!=len(k):raise ValueError("CDS/K mismatch")
        seen.add(tid)
        feature=fragment_features(codons,design)
        f=(feature["gc_third"]-train_frequency)/np.sqrt(train_frequency*(1-train_frequency))
        h_binary=mean_one(k[None,:]*np.exp(np.stack([.5*f,-.5*f])))
        add(tid,"one_rule_opposite","arithmetic",h_binary.mean(axis=0))
        for m in mechanisms:
            capture,logs=capture_effects(feature,m,design,coefficients)
            h=mean_one(k[None,:]*capture)
            P=h.mean(axis=0)
            H=mean_one(np.exp(np.log(h).mean(axis=0)))
            add(tid,m["name"],"arithmetic",P)
            add(tid,m["name"],"geometric",H)
            add(tid,m["name"],"median",mean_one(np.median(h,axis=0)))
            checks["expected_shape_max_mean_error"]=max(checks["expected_shape_max_mean_error"],float(np.max(np.abs(h.mean(axis=1)-1))))
            independent_H=mean_one(k*np.exp(np.log(capture).mean(axis=0)))
            checks["reference_identity_max_error"]=max(checks["reference_identity_max_error"],float(np.max(np.abs(H-independent_H))))
            log_h,log_H=np.log(h),np.log(H)
            g=(log_h-log_h.mean(axis=1,keepdims=True))-(log_H-log_H.mean())
            reconstruction=mean_one(H[None,:]*np.exp(g))
            checks["decoder_reconstruction_max_error"]=max(checks["decoder_reconstruction_max_error"],float(np.max(np.abs(reconstruction-h))))
            if tid in train:
                state=gram[m["name"]]
                state["Q"]+=h@h.T/len(k);state["c"]+=h@k/len(k);state["n"]+=1
            if tid in replay_ids:replay_shapes[m["name"]][tid]=h.copy()
            if tid==EXAMPLE_ID:
                examples["expected"][m["name"]]={"libraries":h.tolist(),"arithmetic":P.tolist(),"geometric":H.tolist()}
        if len(seen)%3000==0:print(f"Expected profiles: {len(seen):,}/{len(target):,}",flush=True)
    if seen!=target.keys():raise ValueError("Missing sequence")
    weights={}
    for name,state in gram.items():
        Q,c=state["Q"]/state["n"],state["c"]/state["n"]
        result=minimize(lambda w:float(w@Q@w-2*c@w),np.full(4,.25),
            jac=lambda w:2*(Q@w-c),bounds=[(0.,1.)]*4,
            constraints={"type":"eq","fun":lambda w:float(w.sum()-1),"jac":lambda w:np.ones(4)},
            method="SLSQP",options={"ftol":1e-12,"maxiter":300})
        if not result.success or np.min(result.x)<-1e-10 or not np.isclose(result.x.sum(),1,atol=1e-10):
            raise ValueError("Weight optimization failed")
        if result.fun>float(np.full(4,.25)@Q@np.full(4,.25)-2*c@np.full(4,.25))+1e-10:
            raise ValueError("Optimized weights worse than equal weights")
        weights[name]={"weights":result.x.tolist(),"train_transcripts":state["n"],
                       "test_transcripts":len(test),"success":bool(result.success),"iterations":int(result.nit)}
    for tid,codons in sequences(test):
        feature=fragment_features(codons,design)
        for m in mechanisms:
            capture,_=capture_effects(feature,m,design,coefficients)
            h=mean_one(target[tid][None,:]*capture)
            add(tid,m["name"],"optimized_fixed_weights",np.asarray(weights[m["name"]]["weights"])@h)
    print("Fixed pooling weights fitted on old training IDs; checked on old test IDs",flush=True)
    # Observations: equal-weight raw pooling, and a plainly labelled smoothed log mean.
    for depth in design["reads_per_codon"]:
        depth_folder="0p25_per_codon" if depth==.25 else f"{int(depth)}_per_codon"
        control_path=CAPTURE/depth_folder/f"artificial_ground_truth_psite_counts_{depth_folder}.parquet"
        control,observed_total=read_count_means(control_path,target)
        if observed_total!=manifest["observed_total_reads_two_replicas"][f"{depth_folder}/artificial_ground_truth"]:
            raise ValueError("Control total mismatch")
        checks["verified_count_tables"]+=1
        for tid,k in target.items():
            add(tid,"unbiased_saved_one_library","arithmetic",normalize_nonnegative(control[tid]),"counts",depth)
            clean=sum((sample_nb2(depth*k,design["nb2_alpha"],stable_seed(NOISE_SEED,"capture_pooling_noise_control",depth,tid,d,r)).astype(float)
                       for d in range(4) for r in range(2)),np.zeros_like(k))/8
            add(tid,"unbiased_matched_four_libraries","arithmetic",normalize_nonnegative(clean),"counts",depth)
            if tid==EXAMPLE_ID:
                examples["counts"][str(depth)]={"unbiased_saved":normalize_nonnegative(control[tid]).tolist(),
                                               "unbiased_matched":normalize_nonnegative(clean).tolist(),"mechanisms":{}}
        del control
        for m in mechanisms:
            libraries=[]
            for j,lib in enumerate(design["libraries"]):
                name=f"artificial_{m['name']}_{lib['name']}"
                replay={t:tuple(sample_nb2(depth*replay_shapes[m["name"]][t][j],design["nb2_alpha"],
                    stable_seed(design["count_seed"],design["study_id"],name,design["strength"],depth,t,r)) for r in (0,1))
                    for t in replay_ids}
                library,observed_total=read_count_means(CAPTURE/depth_folder/f"{name}_psite_counts_{depth_folder}.parquet",target,replay)
                if observed_total!=manifest["observed_total_reads_two_replicas"][f"{depth_folder}/{name}"]:
                    raise ValueError("Saved read total mismatch")
                checks["direct_count_replays"]+=2*len(replay_ids)
                checks["verified_count_tables"]+=1
                libraries.append(library)
            for tid,k in target.items():
                count_matrix=np.stack([lib[tid] for lib in libraries])
                arithmetic=normalize_nonnegative(count_matrix.mean(axis=0))
                add(tid,m["name"],"arithmetic",arithmetic,"counts",depth)
                # +0.5 applies to each library's SUM of its two replicas.
                geometric=mean_one(np.exp(np.log(2*count_matrix+.5).mean(axis=0)))
                add(tid,m["name"],"geometric_plus_0p5",geometric,"counts",depth)
                if tid==EXAMPLE_ID:
                    examples["counts"][str(depth)]["mechanisms"][m["name"]]={"arithmetic":arithmetic.tolist(),"geometric_plus_0p5":geometric.tolist()}
            del libraries
            print(f"Saved counts checked: {m['name']}, depth {depth}",flush=True)
    frame=pd.DataFrame(records)
    del records
    summaries=summarize(frame)
    write_csv(out/"summary.csv",summaries)
    frame.to_parquet(out/"per_transcript.parquet",index=False,compression="zstd")
    expected=frame[(frame.layer=="expected") & (frame.method=="arithmetic")]
    paired=[]
    for comparator in ("one_rule_opposite","old_ten","old_3prime_four","old_5prime_four"):
        for m in mechanisms:
            for cohort in ("all","test"):
                base=expected[expected.family==comparator].set_index("transcript_id")
                new=expected[expected.family==m["name"]].set_index("transcript_id")
                if cohort=="test":base=base[base.cohort=="test"];new=new[new.cohort=="test"]
                if set(base.index)!=set(new.index):raise ValueError("Paired cohort mismatch")
                new=new.loc[base.index]
                for metric in ("rmse","log_rmse","spearman","false_peak_fraction"):
                    a,b=base[metric].to_numpy(),new[metric].to_numpy()
                    valid=np.isfinite(a)&np.isfinite(b)
                    delta=b[valid]-a[valid]
                    paired.append({"family":m["name"],"comparator":comparator,"cohort":cohort,"metric":metric,
                        "n_valid":int(valid.sum()),"median_difference":float(np.median(delta)),
                        "fraction_more_error":float(np.mean(delta<-1e-12) if metric=="spearman" else np.mean(delta>1e-12))})
    write_csv(out/"paired_comparisons.csv",paired)
    # Orthogonal checks against scipy and raw count replays.
    for tid in sorted(replay_ids):
        k=target[tid]
        x=replay_shapes[mechanisms[0]["name"]][tid].mean(axis=0)
        own=score(x,k,ranks[tid],peaks[tid],positive=True)
        assert np.isclose(own["pearson"],np.corrcoef(x,k)[0,1],atol=2e-13)
        assert np.isclose(own["spearman"],spearmanr(x,k).statistic,atol=2e-13)
    assert checks["verified_count_tables"]==51
    assert max(checks[k] for k in ("expected_shape_max_mean_error","reference_identity_max_error","decoder_reconstruction_max_error"))<2e-12
    checks.update({"scipy_and_numpy_metric_checks":len(replay_ids),"transcripts":len(target),
        "count_positions":int(sum(len(k) for k in target.values())),
        "weight_train":len(train),"weight_validation_unused":len(validation),"weight_test":len(test),
        "outside_old_split":len(target.keys()-(train|validation|test)),
        "observed_log_error_policy":"Not computed on raw zero-containing counts. Smoothed geometric aggregation is separately labelled.",
        "historical_comparison":"Historical bias rules applied to direct K at equal expected per-library budgets; no historical counts reused.",
        "noise_control":"One independently simulated four-library/two-replica NB2 control per transcript and depth; same alpha and expected budget, PCG64 address seed 20261002.",
        "example_selection":examples["selection"],"no_model_training":True,
        "scope":"Descriptive full prepared cohort, including existing held-out IDs; not prospective generator selection.",
        "null_control_count_draws":len(target)*3*8})
    write_json(out/"checks.json",checks)
    write_json(out/"optimized_weights.json",weights)
    write_json(out/"example_profiles.json",examples)
    print(f"Completed: {len(frame):,} metric rows; {len(target):,} transcripts; 51 saved count tables",flush=True)


if __name__=="__main__":
    main()
