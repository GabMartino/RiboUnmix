#!/usr/bin/env python3
"""Mixed-depth, fixed-panel-size hierarchy using saved counts only.

Four deterministic depth assignments; 16 settings x 2 biological replicas in
every panel. Compare raw averaging with known-exposure adjustment Y/E, not
normalization by the observed mean. Reuse verified scale-invariant individual
scores, and compute all changed pooled profiles. Never modify data or models.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time
from typing import Iterator

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from analyses.analyze_synthetic_tasep_capture_hierarchy import (
    DEFAULT_DATA, DEFAULT_SPLIT, METRICS, FAMILIES, KINETICS,
    hierarchy_metadata, hierarchy_profiles, metrics_for_targets, replica_rows,
    load_kinetics, file_hash, load_sequences, write_json,
)
from Utils.synthetic_capture_features import capture_effects, fragment_features

DEFAULT_BASELINE=ROOT/"results/synthetic_tasep_capture_hierarchy_20261010"
EXPOSURES=np.array([.25,2.,20.])
PANELS=("mixed_settings_r0","mixed_settings_r1","mixed_settings_r2","unequal_replicas")
METHODS=("raw","exposure_adjusted")
LAYERS=("counts","expected")
TARGETS=("q_hat","K")
STAGES=("single_replica","replica_pair","family_mean","all_families")
_DESIGN: dict={}
_COEFFICIENTS: dict={}


def depth_assignments() -> np.ndarray:
    """Depth indices [4 panels, 16 settings, 2 replicas], never truth-dependent.

    Panels 0..2: depth=(family_index+setting_index+rotation) mod3 for both
    replicas. Each setting visits each depth once across rotations. Panel3:
    replica2 takes the next depth cyclically; replica1 retains rotation0.
    Rotations share source data and are not independent statistical repeats.
    """
    base=(np.arange(4)[:,None]+np.arange(4)[None,:]).ravel()%3
    assigned=np.stack([np.repeat(((base+r)%3)[:,None],2,axis=1) for r in range(3)]
                      +[np.column_stack([base,(base+1)%3])])
    return assigned


def pooled_profiles(replicas: np.ndarray) -> np.ndarray:
    """[16,2,n] -> [21,n]: 16 pair means, four family means, one grand mean."""
    if replicas.ndim!=3 or replicas.shape[:2]!=(16,2):
        raise ValueError("Expected 16 biased settings with two replicas")
    pairs=replicas.mean(axis=1)
    families=pairs.reshape(4,4,-1).mean(axis=1)
    return np.concatenate([pairs,families,families.mean(axis=0,keepdims=True)])


def mix_profiles(counts: np.ndarray, assigned: np.ndarray, adjusted: bool) -> np.ndarray:
    """Select ONE depth for each input vector; no extra biological replicas.

    counts is [3 exposures,16 settings,2 replicas,n]; assigned is [16,2].
    Exposure adjustment preserves zeros and does not remove capture yield.
    """
    if counts.ndim!=4 or counts.shape[:3]!=(3,16,2) or assigned.shape!=(16,2):
        raise ValueError("Incompatible count/assignment shapes")
    selected=counts[assigned,np.arange(16)[:,None],np.arange(2)[None,:]]
    if adjusted:
        selected=selected/EXPOSURES[assigned][...,None]
    return selected


def adjusted_count_pools(raw: np.ndarray, assigned: np.ndarray) -> np.ndarray:
    """Compute Y/E hierarchy without spuriously breaking rational count ties.

    Exposures 1/4, 2, 20 have inverse weights 80,10,1 in common units 1/20.
    Sum those integer-valued numerators BEFORE the single final division.
    Every hierarchy denominator is a power of two, so pooling is exact in
    float64 while the checked numerator bound holds. The final common scalar
    is strictly monotone and gives identical values to exactly tied sums.
    """
    weights=np.array([80.,10.,1.])[assigned]
    numerator=raw*weights[...,None]
    if np.any(raw!=np.floor(raw)) or np.max(numerator)*32>=2**53:
        raise ValueError("Exact count-numerator guarantee does not hold")
    return pooled_profiles(numerator)/20.


def uniform_metric_rows(path: Path, groups: int) -> Iterator[tuple[str,np.ndarray]]:
    """Read prior metric blocks [two targets, groups, ten metrics] in source order."""
    width=2*groups
    with pq.ParquetFile(path) as source:
        for batch in source.iter_batches(batch_size=width*16,use_threads=False):
            ids=batch.column("transcript_id").to_pylist()
            targets=batch.column("target").to_pylist()
            if len(ids)%width:
                raise ValueError("Truncated prior metric block")
            matrix=np.column_stack([batch.column(m).to_numpy(zero_copy_only=False) for m in METRICS])
            for start in range(0,len(ids),width):
                if len(set(ids[start:start+width]))!=1 or targets[start:start+width]!=["q_hat"]*groups+["K"]*groups:
                    raise ValueError("Prior metric target/transcript order differs")
                yield ids[start],matrix[start:start+width].reshape(2,groups,len(METRICS)).copy()


def initialize(design: dict, coefficients: dict) -> None:
    global _DESIGN,_COEFFICIENTS
    _DESIGN,_COEFFICIENTS=design,coefficients


def compute_one(item: tuple) -> dict:
    tid,q,k,mask,dna,counts,uniform,oracle=item
    qhat=q.mean(axis=0)
    targets=np.stack([qhat[mask],k[mask]])
    features=fragment_features([dna[i:i+3] for i in range(0,len(dna),3)],_DESIGN)
    np.testing.assert_array_equal(mask,features["complete_fragment_mask"])
    capture=np.concatenate([capture_effects(features,m,_DESIGN,_COEFFICIENTS)[0]
                            for m in _DESIGN["mechanisms"]])
    expected_replicas=capture[:,None,:]*q[None,:,:]
    assignments=depth_assignments()
    scores=np.empty((4,2,2,2,21,len(METRICS)))
    stages=np.empty((4,2,2,2,4,len(METRICS)))
    zeros=np.empty((4,21,2))  # mean input zero fraction; zero fraction after pooling
    high_share=np.empty(4)
    pooled_input=[list(range(2*j,2*j+2)) for j in range(16)]
    pooled_input+=[list(range(8*j,8*j+8)) for j in range(4)]+[list(range(32))]
    new_profiles=[]
    destination=[]
    example=None
    for panel,assigned in enumerate(assignments):
        raw=mix_profiles(counts[:,1:],assigned,False)
        adjusted=mix_profiles(counts[:,1:],assigned,True)
        raw_pools=pooled_profiles(raw)
        adj_pools=adjusted_count_pools(raw,assigned)
        np.testing.assert_allclose(raw_pools[-1],raw.mean(axis=(0,1)),rtol=2e-15,atol=1e-14)
        np.testing.assert_array_equal(raw_pools==0,adj_pools==0)
        individual_zero=(raw[:,:,mask]==0).mean(axis=2).ravel()
        zeros[panel,:,0]=[individual_zero[ix].mean() for ix in pooled_input]
        zeros[panel,:,1]=(raw_pools[:,mask]==0).mean(axis=1)
        reads=raw[:,:,mask].sum(axis=2)
        high_share[panel]=reads[assigned==2].sum()/reads.sum() if reads.sum()>0 else np.nan
        # The known exposure-adjusted generating means exactly reproduce the
        # original equal-exposure expected hierarchy; reuse those scores.
        scores[panel,1,1]=oracle[:,35:56]
        mean_profiles=pooled_profiles(expected_replicas*EXPOSURES[assigned][...,None])
        if panel<3:
            for setting in range(16):
                e=assigned[setting,0]
                scores[panel,:,0,:,setting]=uniform[e,:,35+setting]
                scores[panel,0,1,:,setting]=oracle[:,35+setting]
            changed=range(16,21)
        else:
            changed=range(21)
        for method,predicted in enumerate([raw_pools,adj_pools]):
            for group in changed:
                new_profiles.append(predicted[group,mask]);destination.append((panel,method,0,group))
        for group in changed:
            new_profiles.append(mean_profiles[group,mask]);destination.append((panel,0,1,group))
        for layer in range(2):
            individual=np.stack([uniform[assigned[s,r],:,2+2*s+r] if layer==0 else oracle[:,2+2*s+r]
                                 for s in range(16) for r in range(2)],axis=1)
            stages[panel,:,layer,:,0]=individual.mean(axis=1)
        if panel==0 and 300<=len(k)<=700:
            example=dict(transcript_id=tid,q_hat=qhat.tolist(),K=k.tolist(),mask=mask.tolist(),
                         raw=raw_pools[-1].tolist(),adjusted=adj_pools[-1].tolist(),
                         expected_raw=mean_profiles[-1].tolist(),
                         expected_adjusted=pooled_profiles(expected_replicas)[-1].tolist())
    new_scores=metrics_for_targets(np.asarray(new_profiles),targets)
    for j,(panel,method,layer,group) in enumerate(destination):
        scores[panel,method,layer,:,group]=new_scores[:,j]
    for panel in range(4):
        for method in range(2):
            for layer in range(2):
                p=scores[panel,method,layer]
                stages[panel,method,layer,:,1]=p[:,:16].mean(axis=1)
                stages[panel,method,layer,:,2]=p[:,16:20].mean(axis=1)
                stages[panel,method,layer,:,3]=p[:,20]
    homogeneous_zeros=np.stack([(hierarchy_profiles(counts[e])[:,mask]==0).mean(axis=1) for e in range(3)])
    return dict(transcript_id=tid,metrics=scores,stage_metrics=stages,zero_fractions=zeros,
                homogeneous_zero_fractions=homogeneous_zeros,high_depth_read_share=high_share,example=example)


def compute_batch(items: list[tuple]) -> list[dict]:
    return [compute_one(item) for item in items]


def input_batches(data: Path, baseline: Path, manifest: dict, sequences: dict, kinetics: dict,
                  limit: int | None, batch_size: int=8) -> Iterator[list[tuple]]:
    count_readers=[]
    metric_readers=[]
    for e in EXPOSURES:
        label="exposure_"+format(e,".12g").replace(".","p")
        count_readers.append([iter(replica_rows(data/label/f"{d}_psite_counts_{label}.parquet")) for d in manifest["datasets"]])
        metric_readers.append(iter(uniform_metric_rows(baseline/f"metrics_{label}.parquet",56)))
    oracle_reader=iter(uniform_metric_rows(baseline/"metrics_expected.parquet",59))
    batch_out=[]
    n=0
    try:
        with pq.ParquetFile(data/"biological_references.parquet") as source:
            for batch in source.iter_batches(batch_size=32,use_threads=False):
                for row in batch.to_pylist():
                    if limit is not None and n>=limit:
                        break
                    tid=row["transcript_id"]
                    q=np.asarray([row["q_rep1"],row["q_rep2"]])
                    np.testing.assert_array_equal(q.mean(axis=0),row["q_bar"])
                    np.testing.assert_allclose(q.mean(axis=1),1.,rtol=2e-13,atol=2e-13)
                    mask=np.asarray(row["complete_fragment_mask"],dtype=bool)
                    k=kinetics[tid]
                    if q.shape!=(2,len(k)) or len(sequences[tid])!=3*len(k) or not mask.any():
                        raise ValueError(f"Invalid source coordinate alignment: {tid}")
                    counts=[]
                    for readers in count_readers:
                        values=[next(reader) for reader in readers]
                        if any(name!=tid or value.shape!=q.shape for name,value in values):
                            raise ValueError("Counts and biology differ in ordering/support")
                        counts.append(np.stack([v for _,v in values]))
                    metric_blocks=[next(reader) for reader in metric_readers]
                    oracle_id,oracle=next(oracle_reader)
                    if oracle_id!=tid or any(t!=tid for t,_ in metric_blocks):
                        raise ValueError("Prior metrics and count transcript order differ")
                    batch_out.append((tid,q,k,mask,sequences[tid],np.stack(counts),
                                      np.stack([v for _,v in metric_blocks]),oracle))
                    n+=1
                    if len(batch_out)==batch_size:
                        yield batch_out;batch_out=[]
                if limit is not None and n>=limit:
                    break
        if batch_out:
            yield batch_out
        if limit is None:
            if n!=manifest["transcripts"]:
                raise ValueError("Incomplete biological source")
            for reader in [r for readers in count_readers for r in readers]+metric_readers+[oracle_reader]:
                if next(reader,None) is not None:
                    raise ValueError("Unmatched extra source transcripts")
    finally:
        for reader in [r for readers in count_readers for r in readers]+metric_readers+[oracle_reader]:
            reader.close()


def stats(values: np.ndarray) -> dict:
    valid=values[np.isfinite(values)]
    q=np.quantile(valid,[.25,.5,.75]) if len(valid) else [np.nan]*3
    return dict(n_total=len(values),n_defined=len(valid),mean=valid.mean() if len(valid) else np.nan,
                q25=q[0],median=q[1],q75=q[2],fraction_positive=np.mean(valid>1e-12) if len(valid) else np.nan)


def summarize(output: Path, arrays: dict, groups: list[dict], ids: list[str], test: set[str]) -> None:
    values=arrays["metrics"]
    stage=arrays["stage_metrics"]
    rows=[]
    for cohort,take in [("all",np.ones(len(ids),bool)),("existing_test",np.isin(ids,list(test)))]:
        for p,panel in enumerate(PANELS):
            for method_idx,method in enumerate(METHODS):
                for layer_idx,layer in enumerate(LAYERS):
                    for t,target in enumerate(TARGETS):
                        base=dict(cohort=cohort,panel=panel,method=method,layer=layer,target=target)
                        for g,group in enumerate(groups):
                            for m,metric in enumerate(METRICS):
                                rows.append(dict(**base,group=group["group"],stage=group["stage"],kind="profile",metric=metric,
                                    **stats(values[take,p,method_idx,layer_idx,t,g,m])))
                        for s,label in enumerate(STAGES):
                            for m,metric in enumerate(METRICS):
                                rows.append(dict(**base,group="stage/"+label,stage=label,kind="stage_average_score",metric=metric,
                                    **stats(stage[take,p,method_idx,layer_idx,t,s,m])))
                        # Paired changes between stages use precisely the same
                        # transcripts, not differences of marginal medians.
                        for s,label in enumerate(STAGES[1:],1):
                            for m,metric in enumerate(METRICS):
                                delta=stage[take,p,method_idx,layer_idx,t,s,m]-stage[take,p,method_idx,layer_idx,t,s-1,m]
                                if metric=="rmse":delta=-delta
                                rows.append(dict(**base,group="stage/"+label,stage=label,kind="paired_stage_gain",metric=metric,**stats(delta)))
            for target_idx,target in enumerate(TARGETS):
                for group_idx,group in enumerate(groups):
                    for metric_idx,metric in enumerate(METRICS):
                        delta=values[take,p,1,0,target_idx,group_idx,metric_idx]-values[take,p,0,0,target_idx,group_idx,metric_idx]
                        if metric=="rmse":delta=-delta
                        rows.append(dict(cohort=cohort,panel=panel,method="adjusted_minus_raw",layer="counts",target=target,
                            group=group["group"],stage=group["stage"],kind="paired_method_gain",metric=metric,**stats(delta)))
    pd.DataFrame(rows).to_csv(output/"summary.csv",index=False)
    zero_rows=[]
    for p,panel in enumerate(PANELS):
        for g,group in enumerate(groups):
            for j,metric in enumerate(["input_zero_fraction","pooled_zero_fraction"]):
                zero_rows.append(dict(panel=panel,group=group["group"],metric=metric,**stats(arrays["zero_fractions"][:,p,g,j])))
        zero_rows.append(dict(panel=panel,group="cross_bias/all16",metric="high_depth_read_share",**stats(arrays["high_depth_read_share"][:,p])))
    pd.DataFrame(zero_rows).to_csv(output/"zero_summary.csv",index=False)
    homogeneous=[]
    for e,exposure in enumerate(EXPOSURES):
        for s,indices in [("single_replica",list(range(2,34))),("replica_pair",list(range(35,51))),
                          ("family_mean",list(range(51,55))),("all_families",[55])]:
            z=arrays["homogeneous_zero_fractions"][:,e,indices].mean(axis=1)
            homogeneous.append(dict(exposure=exposure,stage=s,**stats(z)))
    pd.DataFrame(homogeneous).to_csv(output/"homogeneous_zero_summary.csv",index=False)
    stratified=[]
    # Strata use identical INPUT sparsity for raw/adjusted scoring, not separate
    # method-dependent filtering or selection by a recovery metric.
    z=arrays["zero_fractions"][:,:,20,0]
    for p,panel in enumerate(PANELS):
        for lo,hi in [(0,.5),(.5,.8),(.8,.95),(.95,1.000001)]:
            take=(z[:,p]>=lo)&(z[:,p]<hi)
            for method_idx,method in enumerate(METHODS):
                for t,target in enumerate(TARGETS):
                    for m,metric in enumerate(METRICS):
                        stratified.append(dict(panel=panel,method=method,target=target,metric=metric,
                            input_zero_lower=lo,input_zero_upper=min(hi,1.),
                            **stats(values[take,p,method_idx,0,t,20,m])))
    pd.DataFrame(stratified).to_csv(output/"sparsity_stratified.csv",index=False)


def run(data: Path, baseline: Path, output: Path, split: Path, workers: int, limit: int | None) -> None:
    start=time.monotonic()
    output.mkdir(parents=True,exist_ok=True)
    if (output/"per_transcript.npz").exists() or (output/"checks.json").exists():
        raise FileExistsError("Use a fresh output directory")
    manifest=json.loads((data/"manifest.json").read_text())
    design=yaml.safe_load((data/"design.yaml").read_text())
    capture=yaml.safe_load((data/"capture_design.yaml").read_text())
    coefficients=json.loads((data/"bias_profile/coefficients.json").read_text())
    if not manifest["complete"] or manifest["smoke_only"] or manifest["post_capture_normalization"]:
        raise ValueError("Completed, unnormalized capture collection required")
    if design["exposures"]!=EXPOSURES.tolist() or design["replica_exposures"]!=[1.,1.]:
        raise ValueError("Exposure convention differs")
    if design["occupancy_scale"]!="mean_one_before_capture":
        raise ValueError("Expected pre-capture mean-one TASEP occupancy")
    expected_names=["artificial_tasep_ground_truth"]+[f"artificial_tasep_{m['name']}_{l['name']}"
                    for m in capture["mechanisms"] for l in capture["libraries"]]
    if manifest["datasets"]!=expected_names:
        raise ValueError("Library ordering differs from the capture design")
    for name,digest in manifest["output_sha256"].items():
        if name.startswith("exposure_") or name in {KINETICS,"biological_references.parquet","design.yaml","capture_design.yaml","bias_profile/coefficients.json"}:
            if file_hash(data/name)!=digest:
                raise ValueError(f"Source changed: {name}")
    previous=json.loads((baseline/"manifest.json").read_text())
    if previous["run"]["status"]!="completed":
        raise ValueError("Prior metric calculation did not complete")
    for artifact in previous["outputs"]:
        if Path(artifact["path"]).name.startswith("metrics_"):
            if file_hash(baseline/Path(artifact["path"]).name)!=artifact["sha256"]:
                raise ValueError(f"Prior metrics changed: {artifact['path']}")
    for name in ["sequences","capture_functions"]:
        path=ROOT/capture["inputs"]["sequences"] if name=="sequences" else ROOT/"Utils/synthetic_capture_features.py"
        if file_hash(path)!=manifest["source_sha256"][name]:
            raise ValueError(f"Generator source changed: {name}")
    n=min(limit or manifest["transcripts"],manifest["transcripts"])
    groups=hierarchy_metadata(capture)[35:56]
    assignment=depth_assignments()
    write_json(output/"design.json",dict(panels=list(PANELS),methods=list(METHODS),layers=list(LAYERS),
        targets=list(TARGETS),metrics=list(METRICS),groups=groups,stages=list(STAGES),exposures=EXPOSURES.tolist(),
        assigned_exposures=EXPOSURES[assignment].tolist(),
        metric_axes=["transcript","panel","method","layer","target","group","metric"],
        stage_axes=["transcript","panel","method","layer","target","stage","metric"],
        zero_axes=["transcript","panel","group","input_or_pooled"],
        zero_columns=["mean_individual_input_zero_fraction","pooled_zero_fraction"],
        normalization="Only known pre-capture exposure adjustment Y/E as an explicitly separate estimator; no observed-mean/capture normalization",
        rotation_interpretation="Three deterministic reassignments, not independent replicas or training seeds"))
    sequences=load_sequences(ROOT/capture["inputs"]["sequences"])
    kinetics=load_kinetics(data/KINETICS)
    arrays=dict(metrics=np.empty((n,4,2,2,2,21,len(METRICS))),
                stage_metrics=np.empty((n,4,2,2,2,4,len(METRICS))),
                zero_fractions=np.empty((n,4,21,2)),
                homogeneous_zero_fractions=np.empty((n,3,56)),high_depth_read_share=np.empty((n,4)))
    ids=[];example=None
    batches=iter(input_batches(data,baseline,manifest,sequences,kinetics,limit))
    print("Source checks passed. Four fixed-size mixed panels; raw and known-exposure-adjusted estimators.",flush=True)
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize,initargs=(capture,coefficients)) as pool:
        pending=deque()
        for _ in range(workers*2):
            batch=next(batches,None)
            if batch is not None:pending.append(pool.submit(compute_batch,batch))
        while pending:
            for result in pending.popleft().result():
                for key in arrays:arrays[key][len(ids)]=result[key]
                ids.append(result["transcript_id"])
                if example is None and result["example"] is not None:example=result["example"]
            batch=next(batches,None)
            if batch is not None:pending.append(pool.submit(compute_batch,batch))
            if len(ids)%400==0:
                write_json(output/"progress.json",dict(status="running",transcripts=len(ids),total=n,elapsed_seconds=time.monotonic()-start))
                print(f"{len(ids):,}/{n:,} transcripts",flush=True)
    if len(ids)!=n or len(set(ids))!=n:
        raise ValueError("Coverage/duplicate transcript failure")
    write_json(output/"progress.json",dict(status="summarizing",transcripts=n,total=n,elapsed_seconds=time.monotonic()-start))
    test=set(json.loads(split.read_text())["common_test_ids"])
    summarize(output,arrays,groups,ids,test)
    print("Saving full per-transcript arrays (axis definitions in design.json)",flush=True)
    np.savez_compressed(output/"per_transcript.npz",transcript_ids=np.asarray(ids),**arrays)
    if example is not None:write_json(output/"example.json",example)
    checks=dict(complete=True,smoke_only=limit is not None,transcripts=n,n_test=len(set(ids)&test),
        new_draws=False,count_triplets_checked=n*51,raw_count_vectors_per_mixed_panel=32,
        biological_realizations=2,panels=4,methods=2,targets=2,
        prediction_metric_records=n*4*2*2*2*21,
        oracle_adjusted_equals_uniform_expected=True,zero_masks_invariant_to_exposure_adjustment=True,
        primary_domain="Complete-fragment interior; exclude first 5 and last 6 modeled codons",
        scope="Constructed depth/sparsity stress test, not calibrated to real transcript abundance or dropout",
        runtime_seconds=time.monotonic()-start)
    write_json(output/"checks.json",checks)
    write_json(output/"progress.json",dict(status="completed",transcripts=n,total=n,elapsed_seconds=time.monotonic()-start))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=DEFAULT_DATA)
    p.add_argument("--baseline",type=Path,default=DEFAULT_BASELINE)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--split",type=Path,default=DEFAULT_SPLIT)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--limit",type=int)
    a=p.parse_args()
    if a.workers<1 or a.limit is not None and a.limit<1:p.error("workers/limit must be positive")
    run(a.data.resolve(),a.baseline.resolve(),a.output.resolve(),a.split.resolve(),a.workers,a.limit)
