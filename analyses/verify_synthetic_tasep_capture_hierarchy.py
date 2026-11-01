#!/usr/bin/env python3
"""Independent scalar scoring and reconciliation with the saved pooling audit."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import pearsonr, spearmanr
import yaml

from analyses.analyze_synthetic_tasep_capture_hierarchy import load_kinetics


def verify(analysis: Path, output: Path, previous: Path, data: Path, n: int=32) -> dict:
    """First n source-order transcripts, all exposures; no performance selection."""
    refs=next(pq.ParquetFile(data/"biological_references.parquet").iter_batches(batch_size=n)).to_pylist()
    ids=[r["transcript_id"] for r in refs]
    k=load_kinetics(data/"artificial_ground_truth_kinetics_target_mean_one.parquet")
    manifest=json.loads((data/"manifest.json").read_text())
    design=yaml.safe_load((data/"capture_design.yaml").read_text())
    expected_names=["artificial_tasep_ground_truth"]+[
        f"artificial_tasep_{family['name']}_{setting['name']}"
        for family in design["mechanisms"] for setting in design["libraries"]]
    if manifest["datasets"] != expected_names:
        raise AssertionError("Count-table order does not match family/setting labels")
    scores_checked=0
    max_errors={m:0. for m in ["pcc","spearman","rmse","top10_recall","top10_precision"]}
    for e in manifest["exposures"]:
        label="exposure_"+format(e,".12g").replace(".","p")
        # A separate reader: materialize exactly the leading count triplets.
        libraries=[]
        for dataset in manifest["datasets"]:
            path=data/label/f"{dataset}_psite_counts_{label}.parquet"
            batch=next(pq.ParquetFile(path).iter_batches(batch_size=n*3)).to_pydict()
            if batch["transcript_id"][::3] != ids:
                raise AssertionError("Raw source order differs")
            libraries.append(batch["rib_profile"])
        saved=pd.read_parquet(analysis/f"metrics_{label}.parquet", filters=[("transcript_id","in",ids)])
        saved=saved.set_index(["transcript_id","target","group"])
        for j,ref in enumerate(refs):
            tid=ref["transcript_id"]
            mask=np.asarray(ref["complete_fragment_mask"],dtype=bool)
            raw=np.asarray([[lib[3*j],lib[3*j+1]] for lib in libraries])
            pair=(raw[1,0]+raw[1,1])/2
            family=sum((raw[d,0]+raw[d,1])/2 for d in range(1,5))/4
            grand=sum(raw[d,r] for d in range(1,17) for r in range(2))/32
            cases={"proposal1_end_motifs/capture_A1/rep1":raw[1,0],
                   "proposal1_end_motifs/capture_A1/rep2":raw[1,1],
                   "proposal1_end_motifs/capture_A1":pair,
                   "proposal1_end_motifs/all4":family,"cross_bias/all16":grand}
            for target_name,target in [("q_hat",np.asarray(ref["q_bar"])),("K",k[tid])]:
                truth=target[mask]
                high_truth=truth>np.quantile(truth,.9)
                for group,p in cases.items():
                    x=p[mask]
                    if x.std()==0 or truth.std()==0:
                        continue
                    selected=x>np.quantile(x,.9)
                    correct=np.sum(selected & high_truth)
                    expected=dict(pcc=pearsonr(x,truth).statistic,
                        spearman=spearmanr(x,truth).statistic,
                        rmse=np.sqrt(np.mean((x/x.mean()-truth/truth.mean())**2)),
                        top10_recall=correct/high_truth.sum() if high_truth.any() else np.nan,
                        top10_precision=correct/selected.sum() if selected.any() else np.nan)
                    stored=saved.loc[(tid,target_name,group)]
                    for metric,v in expected.items():
                        np.testing.assert_allclose(v,stored[metric],rtol=1e-13,atol=1e-13,equal_nan=True)
                        if np.isfinite(v):
                            max_errors[metric]=max(max_errors[metric],abs(float(v-stored[metric])))
                    scores_checked+=1
    current=pd.read_csv(analysis/"summary.csv")
    current=current[(current.kind=="profile") & (current.target=="q_hat") & (current.stage.isin(["replica_pair","family_mean","all_families"]))]
    old=pd.read_csv(previous/"summary.csv")
    old=old[(old.method=="raw_arithmetic") & (old.domain=="complete_fragment")]
    keys=["layer","incoming_exposure","cohort","group","metric"]
    joined=current.merge(old,on=keys,suffixes=("_new","_old"),validate="one_to_one")
    errors={}
    for metric,rows in joined.groupby("metric"):
        errors[metric]=float(np.nanmax(np.abs(rows.median_new-rows.median_old)))
        np.testing.assert_allclose(rows.median_new,rows.median_old,atol=1e-12,rtol=1e-12,equal_nan=True)
        np.testing.assert_array_equal(rows.n_defined_new,rows.n_defined_old)
    # 22 groups, 4 conditions, 2 cohorts, 9 shared metric definitions.
    if len(joined) != 22*4*2*9:
        raise AssertionError(f"Incomplete previous-analysis reconciliation: {len(joined)}")
    result=dict(status="passed",scalar_score_cases=scores_checked,transcripts=n,
        scalar_source_selection="First reference-order transcripts; three exposures; two targets; five profile types",
        independent_implementations="scipy pearsonr/spearmanr, direct scalar RMSE and quantile sets; separate direct raw-count sums",
        max_scalar_absolute_errors=max_errors,previous_summary_rows_reconciled=len(joined),
        max_previous_median_absolute_errors=errors,
        dataset_order_matches_capture_design=True, prior_results_preserved=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analysis",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--previous",type=Path,default=ROOT/"results/synthetic_tasep_capture_pooling_20261010")
    p.add_argument("--data",type=Path,default=ROOT/"Datasets/Synthetic_tasep_capture_data")
    a=p.parse_args()
    print(json.dumps(verify(a.analysis.resolve(),a.output.resolve(),a.previous.resolve(),a.data.resolve()),indent=2))
