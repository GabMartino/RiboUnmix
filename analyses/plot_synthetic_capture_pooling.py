#!/usr/bin/env python3
"""Render pooling diagnostics from a completed, audited numerical run."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR","/tmp/ribounmix_capture_pooling_mpl")
os.environ.setdefault("RIBOUNMIX_PLOT_TEX","0")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from Utils.publication_plot_style import publication_rc

NUMERICAL=ROOT/"analyses/artifacts/synthetic/capture_pooling_20261002"
JOINT=ROOT/"analyses/artifacts/synthetic/capture_joint_pooling_20261002"
FIGURES=ROOT/"figures/synthetic_capture_pooling_20261002"
REPORT=ROOT/"Docs/TODO/RiboUnmix_capture_pooling_analysis_20261002.html"
FAMILIES=["proposal1_end_motifs","proposal2_variable_fragments","proposal3_length_gc_pair","proposal4_protocol_families"]
NAMES={
 "proposal1_end_motifs":"1. Several end motifs",
 "proposal2_variable_fragments":"2. Variable fragments",
 "proposal3_length_gc_pair":"3. Length + GC + paired ends",
 "proposal4_protocol_families":"4. Related protocol families",
 "one_rule_opposite":"One codon-ending rule",
 "old_ten":"Old ten bias rules",
 "old_3prime_four":"Old four 3′-end rules",
 "old_5prime_four":"Old four 5′-end rules",
 "new_all_sixteen":"All sixteen biased libraries",
 "new_all_seventeen":"All sixteen plus the unbiased control",
 "unbiased_matched_four_libraries":"Unbiased, same four-library budget",
 "unbiased_saved_one_library":"Unbiased saved control (one library)",
}
COLORS=["#206b76","#b26836","#7974a6","#568251"]
TRUTH,POOL,REFERENCE="#222c33","#cf5d5f","#487eaf"


def sha(path):
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):digest.update(chunk)
    return digest.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replace-render",action="store_true")
    args=parser.parse_args()
    if (FIGURES.exists() or REPORT.exists()) and not args.replace_render:
        raise FileExistsError("Use a new version or explicitly --replace-render")
    manifest=json.loads((NUMERICAL/"manifest.json").read_text())
    if manifest["run"]["status"]!="completed":raise ValueError("Incomplete numerical run")
    for record in manifest["outputs"]:
        if sha(ROOT/record["path"])!=record["sha256"]:raise ValueError("Numerical output changed")
    joint_manifest=json.loads((JOINT/"manifest.json").read_text())
    if joint_manifest["run"]["status"]!="completed":raise ValueError("Incomplete joint run")
    for record in joint_manifest["outputs"]:
        if sha(ROOT/record["path"])!=record["sha256"]:raise ValueError("Joint numerical output changed")
    checks=json.loads((NUMERICAL/"checks.json").read_text())
    df=pd.read_parquet(NUMERICAL/"per_transcript.parquet")
    summary=pd.read_csv(NUMERICAL/"summary.csv")
    paired=pd.read_csv(NUMERICAL/"paired_comparisons.csv")
    joint_df=pd.read_parquet(JOINT/"per_transcript.parquet")
    joint_summary=pd.read_csv(JOINT/"summary.csv")
    # Joint paired comparisons use the primary run's old/control metrics.
    joint_pairs=[]
    for family in ("new_all_sixteen","new_all_seventeen"):
        new=joint_df[(joint_df.layer=="expected")&(joint_df.method=="arithmetic")&
                     (joint_df.family==family)].set_index("transcript_id")
        for comparator in ("one_rule_opposite","old_ten","old_3prime_four","old_5prime_four"):
            base=df[(df.layer=="expected")&(df.method=="arithmetic")&
                    (df.family==comparator)].set_index("transcript_id")
            if set(base.index)!=set(new.index):raise ValueError("Joint paired cohort mismatch")
            aligned=new.loc[base.index]
            for key in ("rmse","log_rmse","spearman","false_peak_fraction"):
                a,b=base[key].to_numpy(),aligned[key].to_numpy()
                finite=np.isfinite(a)&np.isfinite(b);delta=b[finite]-a[finite]
                joint_pairs.append({"family":family,"comparator":comparator,"cohort":"all","metric":key,
                    "n_valid":int(finite.sum()),"median_difference":float(np.median(delta)),
                    "fraction_more_error":float(np.mean(delta<-1e-12) if key=="spearman" else np.mean(delta>1e-12))})
    df=pd.concat([df,joint_df],ignore_index=True)
    summary=pd.concat([summary,joint_summary],ignore_index=True)
    paired=pd.concat([paired,pd.DataFrame(joint_pairs)],ignore_index=True)
    all_families=FAMILIES+["new_all_sixteen","new_all_seventeen"]
    weights=json.loads((NUMERICAL/"optimized_weights.json").read_text())
    example=json.loads((NUMERICAL/"example_profiles.json").read_text())
    FIGURES.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update(publication_rc())
    plt.rcParams.update({"font.size":11,"axes.labelsize":11,"axes.titlesize":12,
                        "legend.fontsize":10,"xtick.labelsize":10,"ytick.labelsize":10})
    joint_pair_path=FIGURES/"joint_paired_comparisons.csv"
    pd.DataFrame(joint_pairs).to_csv(joint_pair_path,index=False)
    outputs=[joint_pair_path]
    def save(fig,name):
        for suffix in ("png","pdf","svg"):
            path=FIGURES/f"{name}.{suffix}"
            fig.savefig(path,dpi=180,bbox_inches="tight")
            outputs.append(path)
        plt.close(fig)
    def select(family,method="arithmetic",layer="expected",depth=-1,cohort="all"):
        x=df[(df.family==family)&(df.method==method)&(df.layer==layer)&(df.depth==depth)]
        if cohort=="test":x=x[x.cohort=="test"]
        return x
    def med(family,metric,method="arithmetic",layer="expected",depth=-1,cohort="all"):
        x=summary[(summary.family==family)&(summary.method==method)&(summary.layer==layer)&
            (summary.depth==depth)&(summary.cohort==cohort)&(summary.metric==metric)]
        if len(x)!=1:raise ValueError((family,metric,method,layer,depth,cohort))
        return float(x.iloc[0]["median"])
    # 1. Matched expected-profile comparison: true capture error without read noise.
    order=["one_rule_opposite","old_3prime_four","old_5prime_four","old_ten"]+all_families
    ticklabels=["Codon\nending rule","Old 3′\n4 libraries","Old 5′\n4 libraries","Old ten\n10 libraries",
                "New 1:\nend motifs","New 2:\nfragments","New 3:\nlength/GC","New 4:\nfamilies",
                "All 16\nbiased","All 17\nwith control"]
    fig,axes=plt.subplots(2,2,figsize=(15.6,8.4),layout="constrained")
    for ax,key,title in zip(axes.flat,["rmse","log_rmse","spearman","false_peak_fraction"],
          ["Mean-one value error (RMSE; lower is better)",
           "Relative shape error (centered-log RMSE; lower is better)",
           "Position ordering (Spearman; higher is better)",
           "Apparent peaks outside K's top positions (lower is better)"]):
        vals=[select(f)[key].dropna().to_numpy()*(100 if key=="false_peak_fraction" else 1) for f in order]
        boxes=ax.boxplot(vals,tick_labels=ticklabels,whis=(10,90),showfliers=False,patch_artist=True,widths=.56)
        for patch,color in zip(boxes["boxes"],["#7c98af"]+["#c49b68"]*3+COLORS+["#427da1","#929777"]):
            patch.set_facecolor(color);patch.set_alpha(.72)
        for line in boxes["medians"]:line.set_color("#202c33");line.set_linewidth(1.6)
        ax.set_title(title)
        ax.tick_params(axis="x",labelsize=8.5)
        ax.set_ylabel("Percent of predicted peaks" if key=="false_peak_fraction" else "Error" if "rmse" in key else "Rank correlation")
        ax.grid(axis="y",alpha=.3)
        if key!="spearman":ax.set_ylim(bottom=0)
    fig.suptitle(f"Does averaging remove the bias? Same K, all {checks['transcripts']:,} transcripts",fontsize=16)
    save(fig,"expected_pooling_difficulty")
    # 2. Real depth series with a matched no-bias count control.
    depths=[.25,2.,20.]
    fig,axes=plt.subplots(2,2,figsize=(12.4,8.3))
    for ax,key,title in zip(axes.flat,["rmse","pearson","spearman","false_peak_fraction"],
          ["Mean-one value error","Pearson correlation","Spearman rank correlation","False high-occupancy positions"]):
        for family,color in zip(FAMILIES+["unbiased_matched_four_libraries"],COLORS+["#26343e"]):
            y=[med(family,key,layer="counts",depth=c)*(100 if key=="false_peak_fraction" else 1) for c in depths]
            ax.plot(depths,y,marker="o",color=color,linestyle="--" if family.startswith("unbiased") else "-",label=NAMES[family])
            if key=="rmse" and family in FAMILIES:
                ax.axhline(med(family,key),color=color,linestyle=":",alpha=.65,linewidth=1)
        ax.set_xscale("log");ax.set_xticks(depths,labels=["0.25","2","20"])
        ax.set_xlabel("Reads/codon in one library replica")
        ax.set_ylabel("False peaks (%)" if key=="false_peak_fraction" else "RMSE" if key=="rmse" else "Correlation")
        ax.set_title(title);ax.grid(alpha=.25)
        if key in ("rmse","false_peak_fraction"):ax.set_ylim(bottom=0)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,.95),ncol=2)
    fig.suptitle("More reads reduce noise; systematic capture error can remain",fontsize=16,y=.995)
    fig.subplots_adjust(top=.79,bottom=.09,left=.075,right=.985,hspace=.38,wspace=.26)
    save(fig,"observed_depth_and_pooling")
    # 3. Stronger simple aggregation rules, all on the same held-out transcripts.
    methods=["arithmetic","geometric","median","optimized_fixed_weights"]
    labels=["Arithmetic mean","Geometric mean","Positionwise median","Training-fitted fixed weights"]
    method_colors=[POOL,REFERENCE,"#65967c","#9166a1"]
    fig,axes=plt.subplots(1,2,figsize=(12.2,4.7))
    positions=np.arange(4)
    for ax,key,title in zip(axes,["rmse","log_rmse"],["Value error","Relative shape error"]):
        for j,(method,label,color) in enumerate(zip(methods,labels,method_colors)):
            y=[med(f,key,method=method,cohort="test") for f in FAMILIES]
            ax.bar(positions+(j-1.5)*.19,y,width=.18,color=color,label=label)
        ax.set_xticks(positions,labels=["1. End\nmotifs","2. Fragment\nmixtures","3. Length/GC\ninteractions","4. Protocol\nfamilies"])
        ax.set_ylabel("RMSE" if key=="rmse" else "Centered-log RMSE")
        ax.set_title(title);ax.set_ylim(bottom=0);ax.grid(axis="y",alpha=.25)
    fig.suptitle(f"Can simple alternative pooling remove the error? {checks['weight_test']:,} existing test IDs",fontsize=15,y=1.03)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.94),ncol=2)
    fig.subplots_adjust(top=.76,bottom=.18,wspace=.25)
    save(fig,"alternative_pooling_methods")
    # 4. Paired difficulty, rather than comparing unrelated medians.
    comparators=["one_rule_opposite","old_3prime_four","old_5prime_four","old_ten"]
    fig,axes=plt.subplots(1,2,figsize=(12.1,4.7),layout="constrained")
    for ax,key,title in zip(axes,["rmse","log_rmse"],["Value error (RMSE)","Relative shape error (log RMSE)"]):
        matrix=np.array([[100*float(paired[(paired.family==f)&(paired.comparator==c)&
                (paired.cohort=="all")&(paired.metric==key)].iloc[0]["fraction_more_error"])
                for c in comparators] for f in all_families])
        im=ax.imshow(matrix,vmin=0,vmax=100,cmap="YlGnBu",aspect="auto")
        for i in range(len(all_families)):
            for j in range(4):
                ax.text(j,i,f"{matrix[i,j]:.1f}%",ha="center",va="center",color="white" if matrix[i,j]>65 else "#1c2b31",fontsize=12)
        ax.set_xticks(range(4),labels=["One ending\nrule","Old 3′\nfour rules","Old 5′\nfour rules","Old ten\nrules"])
        ax.set_yticks(range(6),labels=["New 1: end motifs","New 2: fragments","New 3: interactions","New 4: families","All 16 biased","All 17 with control"])
        ax.set_title(title)
        fig.colorbar(im,ax=ax,label="Transcripts with more error in the new library set (%)",shrink=.82)
    fig.suptitle("How often is each new library set harder to average?",fontsize=16)
    save(fig,"paired_pooling_difficulty")
    # All prepared libraries together: expected example and their own depth series.
    fig,axes=plt.subplots(1,2,figsize=(12.4,4.3),layout="constrained")
    k=np.asarray(example["K"]);x=np.arange(len(k))
    h=np.concatenate([np.asarray(example["expected"][f]["libraries"]) for f in FAMILIES])
    axes[0].plot(x,k,color=TRUTH,label="Known K")
    axes[0].plot(x,h.mean(axis=0),color=POOL,label="All 16 arithmetic average")
    H=np.exp(np.log(h).mean(axis=0));H/=H.mean()
    axes[0].plot(x,H,color=REFERENCE,linestyle="--",label="All 16 geometric reference")
    axes[0].set_title("Existing 100-codon example")
    axes[0].set_xlabel("P-site codon index (0-based)");axes[0].set_ylabel("Mean-one profile")
    axes[0].set_ylim(bottom=0);axes[0].legend(fontsize=8)
    for family,color,label in [("new_all_sixteen",POOL,"All 16 biased libraries"),("new_all_seventeen","#657b54","All 17 including unbiased control")]:
        y=[med(family,"rmse",layer="counts",depth=c) for c in depths]
        axes[1].plot(depths,y,marker="o",color=color,label=label)
        axes[1].axhline(med(family,"rmse"),color=color,linestyle=":",alpha=.8)
    axes[1].set_xscale("log");axes[1].set_xticks(depths,labels=["0.25","2","20"])
    axes[1].set_xlabel("Reads/codon in one library replica")
    axes[1].set_ylabel("Median averaging RMSE")
    axes[1].set_title("Saved counts: joint averaging across depth")
    axes[1].set_ylim(bottom=0);axes[1].legend(fontsize=8)
    for ax in axes:ax.grid(alpha=.25)
    fig.suptitle("Do all prepared libraries together remove the capture bias?",fontsize=15)
    save(fig,"all_libraries_joint_pooling")
    # 5. Same existing display transcript: no result-based example selection.
    k=np.asarray(example["K"]);x=np.arange(len(k))
    fig,axes=plt.subplots(2,2,figsize=(13.2,6.8),layout="constrained")
    for ax,family in zip(axes.flat,FAMILIES):
        e=example["expected"][family]
        for h in e["libraries"]:ax.plot(x,h,color="#b7bfc5",alpha=.6,linewidth=.8)
        ax.plot(x,k,color=TRUTH,linewidth=1.6,label="Known K")
        ax.plot(x,e["arithmetic"],color=POOL,linewidth=1.3,label="Arithmetic average")
        ax.plot(x,e["geometric"],color=REFERENCE,linewidth=1.1,linestyle="--",label="Geometric reference")
        ax.set_title(NAMES[family]);ax.set_xlabel("P-site codon index (0-based)");ax.set_ylabel("Mean-one profile")
        ax.set_xlim(0,len(k)-1);ax.set_ylim(bottom=0);ax.grid(alpha=.2)
    fig.suptitle("Expected profiles: "+example["transcript_id"],fontsize=16)
    axes[0,0].legend(fontsize=9)
    save(fig,"expected_example_profiles")
    # 6. A counterpart to the old bias-by-depth grid, now explicitly pooled.
    fig,axes=plt.subplots(4,3,figsize=(13.3,10.4),sharex=True)
    for i,family in enumerate(FAMILIES):
        for j,depth in enumerate(depths):
            ax=axes[i,j]
            actual=example["counts"][str(depth)]["mechanisms"][family]["arithmetic"]
            ax.plot(x,k,color=TRUTH,linewidth=1.25,label="Known K")
            ax.plot(x,actual,color=POOL,linewidth=1,label="Saved pooled counts")
            ax.plot(x,example["expected"][family]["arithmetic"],color=REFERENCE,linewidth=1,linestyle="--",label="Expected arithmetic average")
            ax.set_xlim(0,len(k)-1);ax.set_ylim(bottom=0);ax.grid(alpha=.2)
            if i==0:ax.set_title(f"{depth:g} reads/codon per replica")
            if j==0:ax.set_ylabel(NAMES[family].replace(" + ","\n+ ")+"\nMean-one profile")
            if i==3:ax.set_xlabel("P-site codon index (0-based)")
    fig.suptitle("Averaging four saved libraries across depth: "+example["transcript_id"],fontsize=16,y=.99)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.956),ncol=3)
    fig.subplots_adjust(top=.90,bottom=.065,left=.09,right=.985,hspace=.33,wspace=.22)
    save(fig,"observed_example_depths")
    render_report(summary,paired,checks,weights,med,outputs)


def render_report(summary,paired,checks,weights,med,outputs):
    def fmt(x):return f"{x:.3f}"
    def table(headers,rows):
        return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{html.escape(h)}</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{v}</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'
    def figure(name,caption):
        return f'<figure><a href="../../figures/synthetic_capture_pooling_20261002/{name}.pdf"><img src="../../figures/synthetic_capture_pooling_20261002/{name}.png" alt="{html.escape(caption,quote=True)}"></a><figcaption>{caption} <a href="../../figures/synthetic_capture_pooling_20261002/{name}.svg">SVG</a> · Click image for PDF.</figcaption></figure>'
    def pair(family,comparator,metric):
        x=paired[(paired.family==family)&(paired.comparator==comparator)&(paired.metric==metric)&(paired.cohort=="all")]
        if len(x)!=1:raise ValueError("Missing paired result")
        return x.iloc[0]
    expected_table=table(["Library set","Pearson","Spearman","RMSE","Log RMSE","False peaks"],
        [[NAMES[f],*[fmt(med(f,k)) for k in ("pearson","spearman","rmse","log_rmse")],
          f'{100*med(f,"false_peak_fraction"):.1f}%']
         for f in ["one_rule_opposite","old_3prime_four","old_5prime_four","old_ten"]+FAMILIES+["new_all_sixteen","new_all_seventeen"]])
    comparison_table=table(["New library set","RMSE / one-rule RMSE","More RMSE than one rule","More RMSE than old ten","Median paired RMSE difference from old ten"],
        [[NAMES[f],f'{med(f,"rmse")/med("one_rule_opposite","rmse"):.2f}×',
          f'{100*pair(f,"one_rule_opposite","rmse")["fraction_more_error"]:.1f}%',
          f'{100*pair(f,"old_ten","rmse")["fraction_more_error"]:.1f}%',
          f'{pair(f,"old_ten","rmse")["median_difference"]:+.3f}'] for f in FAMILIES+["new_all_sixteen","new_all_seventeen"]])
    weight_table=table(["Library set","Fixed weights A1, A2, B1, B2","Ordinary RMSE","Best-fixed-weight RMSE","Geometric RMSE"],
        [[NAMES[f],', '.join(f'{w:.3f}' for w in weights[f]["weights"]),
          fmt(med(f,"rmse",cohort="test")),fmt(med(f,"rmse",method="optimized_fixed_weights",cohort="test")),
          fmt(med(f,"rmse",method="geometric",cohort="test"))] for f in FAMILIES])
    weight_reductions=[100*(1-med(f,"rmse",method="optimized_fixed_weights",cohort="test")/
                          med(f,"rmse",cohort="test")) for f in FAMILIES]
    findings=[]
    for f in FAMILIES:
        b=med(f,"rmse")/med("one_rule_opposite","rmse")
        old=med(f,"rmse")/med("old_ten","rmse")
        findings.append(f'<li><strong>{NAMES[f]}:</strong> expected averaging RMSE {fmt(med(f,"rmse"))}, '
            f'{b:.2f} times the one-rule control and {old:.2f} times the old-ten average. '
            f'The new RMSE is larger than the old-ten RMSE in {100*pair(f,"old_ten","rmse")["fraction_more_error"]:.1f}% of paired transcripts.</li>')
    depth_rows=[]
    for f in FAMILIES+["unbiased_matched_four_libraries"]:
        depth_rows.append([NAMES[f],*[fmt(med(f,"rmse",layer="counts",depth=c)) for c in (.25,2.,20.)]])
    depth_table=table(["Library set","0.25 reads/codon","2 reads/codon","20 reads/codon"],depth_rows)
    joint_table=table(["Joint library set","Expected averaging RMSE","Expected geometric RMSE","Count RMSE at 0.25","Count RMSE at 2","Count RMSE at 20"],
        [[NAMES[f],fmt(med(f,"rmse")),fmt(med(f,"rmse",method="geometric")),
          *[fmt(med(f,"rmse",layer="counts",depth=c)) for c in (.25,2.,20.)]]
          for f in ("new_all_sixteen","new_all_seventeen")])
    document=r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Do the new capture biases survive averaging?</title>
<script>window.MathJax={tex:{inlineMath:[['\\(','\\)']],displayMath:[['\\[','\\]']]}};</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js"></script>
<style>body{font:16px/1.7 system-ui,sans-serif;color:#23333c;background:#f4f6f7;margin:0}main{max-width:1180px;margin:auto;padding:38px 44px 65px;background:white}h1{font-size:35px;line-height:1.25}h2{margin-top:40px;font-size:25px}a{color:#206b76}figure{margin:26px 0}img{width:100%;height:auto}figcaption,.small{font-size:14px;color:#566874}.box{padding:17px 20px;border-left:4px solid #206b76;background:#eaf3f3;margin:20px 0}.note{background:#faf1e8;border-color:#a65e2e}.scroll{overflow-x:auto;margin:22px 0}table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;padding:10px;border-bottom:1px solid #dce3e7;vertical-align:top}th{background:#eef3f5}code{font:14px ui-monospace,monospace}.equation{overflow:auto;background:#f1f4f5;padding:8px 16px}li{margin:9px 0}@media(max-width:700px){main{padding:22px 16px}h1{font-size:28px}.scroll table{min-width:680px}}</style></head><body><main>
<p class="small">2 October 2026 · Prepared capture data · All 19,290 transcripts · No neural-model training</p>
<h1>Do the new capture biases survive averaging?</h1>
<p>The figures test whether simple averaging recovers the existing programmed ribosome profile \(K\). They distinguish systematic capture error from random count noise, compare the old and new bias rules on the same target, and test simple alternatives to ordinary averaging.</p>
<div class="box"><strong>Reading the result:</strong> a larger expected-profile error means capture bias survives even before count noise. The comparison below reports each new mechanism separately. Greater complexity alone is not evidence that every new dataset is harder.</div>
<ul>{{FINDINGS}}</ul>
<p><strong>Pooling everything changes the conclusion:</strong> {{JOINT_FINDING}} The first and fourth mechanisms are individually harder than the old-ten average, while the second and third are easier. These statements concern the specified synthetic coefficients, rather than all possible instances of those bias mechanisms.</p>
<h2>1. Same target and positions: what error remains before count noise?</h2>
<p>For each library \(d\), \(c_d\) is its reconstructed capture probability and \(\mathcal N\) divides a profile by its mean. Each expected library has the same total read budget. The ordinary average is</p>
<div class="equation">\[
h_d=\mathcal N(K\odot c_d),\qquad P=\frac{1}{D}\sum_{d=1}^{D}h_d.
\]</div>
<p>Here \(D=4\) for each new mechanism, \(D=2\) for the recent codon-ending control, and \(D=10\) for the old-ten comparison. All use the same \(K\) and the same full transcript positions. The historical multiplier is \(1+\text{saved added bias}\), applied to this \(K\); historical sampled counts and TASEP occupancy are not compared with the new direct-\(K\) counts. The four 3′-end and four 5′-end historical comparisons also match the new library count.</p>
{{EXPECTED_TABLE}}
{{EXPECTED_FIGURE}}
<p><strong>Metrics:</strong> Pearson checks linear agreement; Spearman checks ordering; RMSE checks mean-one values. Centered-log RMSE subtracts each profile's mean log value before comparing, so it measures relative fold-change distortion. “False peaks” is the fraction of positions strictly above the average's 90th percentile that are not strictly above \(K\)'s 90th percentile. Undefined peak metrics or constant-profile correlations are reported with valid counts in the source table rather than replaced by zero. There is no clipping or log floor in expected-profile comparisons.</p>
<h2>What if all the prepared libraries are averaged together?</h2>
<p>The joint comparison pools all sixteen biased libraries, and separately also includes the saved unbiased control. The expected-profile comparison removes count noise. The actual-count depth series has total expected budgets of 8, 64, and 640 reads/codon for sixteen libraries, or 8.5, 68, and 680 with the control. These larger noisy budgets differ from the four-library experiments and must not be presented as a matched-budget comparison between different library counts.</p>
{{JOINT_TABLE}}
{{JOINT_FIGURE}}
<h2>2. Is the difference widespread across transcripts?</h2>
<p>The next comparison pairs each new and old averaging error on the same transcript. “More error” means a strictly larger error beyond \(10^{-12}\); numerical ties do not count as harder. Ratios compare medians; the signed difference is the median of per-transcript differences.</p>
{{COMPARISON_TABLE}}
{{PAIRED_FIGURE}}
<h2>3. Do additional reads remove the error?</h2>
<p>These curves use the saved raw replicates, summed across four libraries and two replicates, then divided by the pooled mean. Zeros and peaks remain. Per-library/per-replicate depths are 0.25, 2, and 20; total expected budgets are therefore 2, 16, and 160 reads per codon. The unbiased comparison uses four independently simulated libraries with two NB2 draws each, matching both budget and dispersion \(\alpha=0.1\). It is an analysis-only noise control, not another prepared dataset or a trained model. The one-library saved control is also scored in the source results, but it has a smaller total budget.</p>
{{DEPTH_TABLE}}
{{DEPTH_FIGURE}}
<p>Dotted horizontal lines in the RMSE panel show expected-profile errors. These identify persistent bias levels; they are not rigorous lower bounds on every finite random sample. Increasing depth reduces sampling error, but it cannot generally remove a repeatable capture distortion.</p>
<p>The noise-only control also retains error at high depth: with fixed NB2 dispersion, \(\operatorname{Var}(Y)/\mu^2=1/\mu+\alpha\). More reads reduce the first term, while averaging a fixed number of independent samples leaves some overdispersion. Expected-profile comparisons isolate capture bias from both components.</p>
<h2>4. Can simple alternatives solve the problem?</h2>
<p>This comparison uses the same 1,920 existing test IDs for every method. A fixed library-weight vector is fitted by minimizing mean per-transcript squared error using the existing training IDs only; no validation or test truth enters the weight fit. It is an optimistic truth-assisted diagnostic of how well one global mixture can work, not a method whose training truth is available in real data. The positionwise median and geometric mean are also evaluated.</p>
{{WEIGHT_TABLE}}
{{METHODS_FIGURE}}
<p>{{WEIGHT_FINDING}}</p>
<p>The geometric reference is \(H=\mathcal N(\prod_dh_d^{1/D})=\mathcal N(K\odot\prod_dc_d^{1/D})\). The generated libraries are <strong>not forced to have canceling log effects</strong>, so \(H\) can retain common technical bias. In all four individual mechanisms, its median error is greater than the arithmetic average's error. A full model that accurately learns this reference therefore does not automatically recover \(K\) better. The saved-count source table additionally scores a geometric estimator after adding 0.5 to each library's two-replicate count sum; this is a labelled smoothing choice, not proof that it is the best possible geometric estimator.</p>
<div class="box note"><strong>What these plots establish:</strong> measured difficulty for these aggregation rules on the prepared data. <strong>What requires another experiment:</strong> whether the learned RiboUnmix profile improves over a retrained \(\gamma=1\) sequence model. Arithmetic averaging is not identical to that neural model's optimization problem. Common bias and the reference convention remain relevant even when averaging fails.</div>
<p>For an explicit test of unbiased \(K\) recovery, a follow-up can use the known clean control as a predeclared reference, or a separate constructed version whose weighted log biases cancel. Those reference choices should be stated before model comparisons. The current files characterize the unbalanced case, in which common capture effects remain.</p>
<h2>5. The same transcript used in the earlier figure</h2>
<p>The example is <code>ENST00000306954.5</code>, the 100-codon transcript already displayed in <a href="../../figures/synthetic_ten_biases_same_transcript.png">the earlier ten-bias figure</a>. It was reused before assessing the new results. Every position is shown, with no smoothing or example selection for a desired outcome. New boundary positions remain in the analysis under the generator's neutral-capture convention.</p>
{{EXAMPLE_FIGURE}}
{{OBSERVED_EXAMPLE_FIGURE}}
<p class="small">Gray curves: individual expected libraries. Black: known \(K\). Expected-profile figure: red arithmetic average, blue geometric reference. Depth grid: red saved pooled counts, blue expected arithmetic average. All displayed curves are mean-one shapes; unlike the earlier raw-count grid, their amplitudes are depth-normalized. Each subplot's tick values define its scale, and no peaks are clipped.</p>
<h2>Checks, scope, and reproduction</h2>
<p>All 51 count tables were checked for complete IDs, aligned lengths, integer raw replicas, exact fractional consensus, and recorded read totals. {{REPLAY_CHECKS}} individual replicate profiles were replayed exactly from the saved generation seeds and reconstructed capture probabilities. Independent NumPy/SciPy comparisons check the correlations; hand-computable examples check pooling and the fixed-weight objective. Reference and normalized-decoder reconstruction errors were below {{MAX_CHECK}}.</p>
<p>The analysis describes the full prepared cohort, including already held-out IDs, and one fixed coefficient set. It is not prospective generator selection or evidence of empirical calibration. The added matched-budget noise control has one fixed random realization per transcript/depth. Weights use the existing split, with {{OUTSIDE}} source transcripts outside that split included only in the full-cohort description. No model checkpoint or production dataset was changed.</p>
<p><a href="../../analyses/analyze_synthetic_capture_pooling.py">Numerical analysis</a> · <a href="../../analyses/analyze_synthetic_capture_joint_pooling.py">Joint-pooling analysis</a> · <a href="../../analyses/plot_synthetic_capture_pooling.py">Figure/report builder</a> · <a href="../../analyses/configs/synthetic_capture_pooling_20261002.json">Computation contract</a> · <a href="../../analyses/artifacts/synthetic/capture_pooling_20261002/manifest.json">Input/output hashes and bounded execution</a> · <a href="../../analyses/artifacts/synthetic/capture_joint_pooling_20261002/manifest.json">Joint-pooling run</a> · <a href="../../analyses/artifacts/synthetic/capture_joint_pooling_20261002/summary.csv">Joint-pooling summaries</a> · <a href="../../analyses/artifacts/synthetic/capture_pooling_20261002/checks.json">Checks and limits</a> · <a href="../../analyses/artifacts/synthetic/capture_pooling_20261002/summary.csv">Metric summaries and valid counts</a> · <a href="../../analyses/artifacts/synthetic/capture_pooling_20261002/per_transcript.parquet">Per-transcript metrics</a> · <a href="../../analyses/artifacts/synthetic/capture_pooling_20261002/paired_comparisons.csv">Paired comparisons</a> · <a href="../../analyses/artifacts/synthetic/capture_pooling_20261002/optimized_weights.json">Fixed weights</a> · <a href="RiboUnmix_synthetic_capture_data_manual.html">Data generation manual</a>.</p>
<p>Regenerate the numerical analysis into a fresh output directory with <code>.venv/bin/python analyses/analyze_synthetic_capture_pooling.py --output-dir NEW_DIRECTORY</code>. The validated manifest records the exact bounded run, software, inputs and seeds. Render with <code>.venv/bin/python analyses/plot_synthetic_capture_pooling.py</code>, using <code>--replace-render</code> only for deliberate regeneration. Each figure is available as PNG, PDF and SVG. MathJax needs an internet connection to load.</p>
</main></body></html>'''
    values={"FINDINGS":''.join(findings),"EXPECTED_TABLE":expected_table,"COMPARISON_TABLE":comparison_table,
      "WEIGHT_TABLE":weight_table,"DEPTH_TABLE":depth_table,
      "WEIGHT_FINDING":f"Training-fitted fixed weights reduce held-out median RMSE by only {min(weight_reductions):.1f}–{max(weight_reductions):.1f}% across the four mechanisms. A single global mixture of libraries leaves most of the measured error.",
      "JOINT_FINDING":f"The arithmetic average of all sixteen biased libraries has expected-profile median RMSE {fmt(med('new_all_sixteen','rmse'))}, close to the old-ten average's {fmt(med('old_ten','rmse'))}. Adding the unbiased control gives {fmt(med('new_all_seventeen','rmse'))}. The sixteen-library average is still {med('new_all_sixteen','rmse')/med('one_rule_opposite','rmse'):.2f} times worse than the one-rule control, but it is not a large increase over the old ten cases.",
      "JOINT_TABLE":joint_table,
      "JOINT_FIGURE":figure("all_libraries_joint_pooling","All sixteen biased libraries together, with a separately scored version including the unbiased control. Dotted lines show expected-profile RMSE; joint count budgets differ from the four-library comparisons."),
      "EXPECTED_FIGURE":figure("expected_pooling_difficulty","Expected profiles only: boxes show quartiles and medians; whiskers span the 10th–90th percentiles. Extreme values are omitted from this distribution display but retained in the source data."),
      "PAIRED_FIGURE":figure("paired_pooling_difficulty","Percent of transcripts with greater error under the new mechanism than the indicated control; every comparison uses the same transcript."),
      "DEPTH_FIGURE":figure("observed_depth_and_pooling","Median recovery of saved pooled counts versus K. Dashed dark line: simulated unbiased control with the same four-library budget. Dotted colored lines: expected-profile RMSE."),
      "METHODS_FIGURE":figure("alternative_pooling_methods","Expected-profile errors on identical existing test IDs. Global library weights were fitted only on the existing training IDs."),
      "EXAMPLE_FIGURE":figure("expected_example_profiles","The four mechanisms on the same pre-existing display transcript, before sampling counts."),
      "OBSERVED_EXAMPLE_FIGURE":figure("observed_example_depths","Actual saved counts averaged across four libraries and two replicates, across the three prepared depths."),
      "REPLAY_CHECKS":str(checks["direct_count_replays"]),"MAX_CHECK":f'{max(checks["reference_identity_max_error"],checks["decoder_reconstruction_max_error"]):.2e}',
      "OUTSIDE":str(checks["outside_old_split"])}
    for key,value in values.items():
        token="{{"+key+"}}"
        if token not in document:raise ValueError("Unused report value")
        document=document.replace(token,value)
    if "{{" in document:raise ValueError("Unresolved template")
    REPORT.write_text(document)
    outputs.append(REPORT)
    provenance={"kind":"capture_pooling_figure_build","built_at":datetime.now(timezone.utc).isoformat(),
      "numerical_manifest":"analyses/artifacts/synthetic/capture_pooling_20261002/manifest.json",
      "inputs":[{"path":str(p.relative_to(ROOT)),"sha256":sha(p)} for p in [Path(__file__),ROOT/"Utils/publication_plot_style.py",
          NUMERICAL/"manifest.json",NUMERICAL/"summary.csv",NUMERICAL/"per_transcript.parquet",
          NUMERICAL/"paired_comparisons.csv",NUMERICAL/"checks.json",NUMERICAL/"optimized_weights.json",NUMERICAL/"example_profiles.json",
          JOINT/"manifest.json",JOINT/"summary.csv",JOINT/"per_transcript.parquet",JOINT/"checks.json"]],
      "software":{"matplotlib":matplotlib.__version__},
      "outputs":[{"path":str(p.relative_to(ROOT)),"sha256":sha(p)} for p in outputs]}
    (FIGURES/"build_manifest.json").write_text(json.dumps(provenance,indent=2)+"\n")
    (FIGURES/"README.md").write_text("Capture pooling diagnostics, 2 October 2026.\n\n"
      "See ../../Docs/TODO/RiboUnmix_capture_pooling_analysis_20261002.html for interpretation.\n"
      "Numerical results: ../../analyses/artifacts/synthetic/capture_pooling_20261002/.\n"
      "Seven figures are supplied as PNG, PDF and SVG. No model training is represented.\n")
    print(REPORT)
    print(FIGURES)


if __name__=="__main__":
    main()
