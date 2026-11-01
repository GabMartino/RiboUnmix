#!/usr/bin/env python3
"""Pooling all sixteen prepared biased libraries, with/without the clean control."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import rankdata

from analyze_synthetic_capture_pooling import (
    CAPTURE, CONTROLLED, load_kinetics, read_count_means, score, sequences,
    summarize, write_csv, write_json,
)
from Utils.synthetic_capture_features import capture_effects, fragment_features, mean_one


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,required=True)
    args=parser.parse_args()
    out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    if (out/"summary.csv").exists():raise FileExistsError("Use a fresh run")
    manifest=json.loads((CAPTURE/"manifest.json").read_text())
    if not manifest["complete"] or manifest["smoke_only"]:raise ValueError("Incomplete preparation")
    design=yaml.safe_load((CAPTURE/"design.yaml").read_text())
    coefficients=json.loads((CAPTURE/"bias_profile/coefficients.json").read_text())
    split=json.loads((CONTROLLED/"transcript_split_manifest.json").read_text())
    train=set(next(iter(split["panel_train_eligible_ids"].values())))
    validation,test=set(split["common_validation_ids"]),set(split["common_test_ids"])
    target=load_kinetics()
    ranks={t:rankdata(k,method="average") for t,k in target.items()}
    peaks={t:k>np.quantile(k,.9) for t,k in target.items()}
    records=[]
    def add(tid,family,method,x,layer="expected",depth=-1.):
        records.append({"transcript_id":tid,"n_codons":len(target[tid]),
            "cohort":"train" if tid in train else "validation" if tid in validation else "test" if tid in test else "outside_old_split",
            "layer":layer,"family":family,"method":method,"depth":depth,
            **score(x,target[tid],ranks[tid],peaks[tid],positive=layer=="expected")})
    checks={"transcripts":len(target),"verified_count_tables":0,
            "joint_arithmetic_identity_max_error":0.,"joint_reference_identity_max_error":0.}
    for number,(tid,codons) in enumerate(sequences(set(target)),1):
        k=target[tid]
        if len(codons)!=len(k):raise ValueError("CDS alignment changed")
        features=fragment_features(codons,design)
        captures=np.concatenate([capture_effects(features,m,design,coefficients)[0] for m in design["mechanisms"]])
        h=mean_one(k[None,:]*captures)
        for family,matrix in [("new_all_sixteen",h),("new_all_seventeen",np.concatenate([h,k[None,:]]))]:
            P=matrix.mean(axis=0)
            H=mean_one(np.exp(np.log(matrix).mean(axis=0)))
            add(tid,family,"arithmetic",P)
            add(tid,family,"geometric",H)
            add(tid,family,"median",mean_one(np.median(matrix,axis=0)))
            if family=="new_all_sixteen":
                check_P=h.reshape(4,4,len(k)).mean(axis=1).mean(axis=0)
                check_H=mean_one(k*np.exp(np.log(captures).mean(axis=0)))
            else:
                check_P=(h.mean(axis=0)*16+k)/17
                check_H=mean_one(k*np.exp(np.log(captures).sum(axis=0)/17))
            checks["joint_arithmetic_identity_max_error"]=max(checks["joint_arithmetic_identity_max_error"],float(np.max(np.abs(P-check_P))))
            checks["joint_reference_identity_max_error"]=max(checks["joint_reference_identity_max_error"],float(np.max(np.abs(H-check_H))))
        if number%3000==0:print(f"Joint expected profiles: {number:,}/{len(target):,}",flush=True)
    for depth in design["reads_per_codon"]:
        dn="0p25_per_codon" if depth==.25 else f"{int(depth)}_per_codon"
        summed={tid:np.zeros_like(k) for tid,k in target.items()}
        sum_log={tid:np.zeros_like(k) for tid,k in target.items()}
        clean=None
        for name in manifest["datasets"]:
            means,total=read_count_means(CAPTURE/dn/f"{name}_psite_counts_{dn}.parquet",target)
            if total!=manifest["observed_total_reads_two_replicas"][f"{dn}/{name}"]:
                raise ValueError("Observed totals differ")
            checks["verified_count_tables"]+=1
            if name=="artificial_ground_truth":
                clean=means
                continue
            for tid in target:
                summed[tid]+=means[tid]
                sum_log[tid]+=np.log(2*means[tid]+.5)
            del means
        if clean is None:raise ValueError("Missing unbiased control")
        for tid in target:
            for family,D,raw,logs in [
                ("new_all_sixteen",16,summed[tid],sum_log[tid]),
                ("new_all_seventeen",17,summed[tid]+clean[tid],sum_log[tid]+np.log(2*clean[tid]+.5))]:
                if raw.mean()<=0:raise ValueError("All-zero pooled transcript")
                add(tid,family,"arithmetic",raw/raw.mean(),"counts",depth)
                add(tid,family,"geometric_plus_0p5",mean_one(np.exp(logs/D)),"counts",depth)
        del summed,sum_log,clean
        print(f"Joint saved-count averages checked: depth {depth}",flush=True)
    frame=pd.DataFrame(records)
    write_csv(out/"summary.csv",summarize(frame))
    frame.to_parquet(out/"per_transcript.parquet",index=False,compression="zstd")
    assert checks["verified_count_tables"]==51
    assert checks["joint_arithmetic_identity_max_error"]<2e-12
    assert checks["joint_reference_identity_max_error"]<2e-12
    checks.update({"library_counts":{"new_all_sixteen":16,"new_all_seventeen":17},
        "total_expected_reads_per_codon":{
            "new_all_sixteen":[8.,64.,640.],"new_all_seventeen":[8.5,68.,680.]},
        "no_new_count_draws":True,"no_model_training":True,
        "non_claim":"The actual joint pools have larger total budgets than the four-library sets; they are not fixed-budget noisy comparisons across different library counts."})
    write_json(out/"checks.json",checks)
    print(f"Completed joint pooling: {len(frame):,} metric rows",flush=True)


if __name__=="__main__":main()
