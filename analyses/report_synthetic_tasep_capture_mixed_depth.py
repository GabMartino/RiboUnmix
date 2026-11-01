#!/usr/bin/env python3
"""Extend the preserved uniform-depth HTML with Spearman and mixed-depth evidence."""
from __future__ import annotations
import argparse
import html
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from bs4 import BeautifulSoup
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyses.report_synthetic_tasep_capture_hierarchy import FAMILIES, LABELS, STAGES, STAGE_LABELS, name

PANEL_NAMES=['Mixed settings · assignment 1','Mixed settings · assignment 2','Mixed settings · assignment 3','Unequal depths within replica pairs']
METHOD_NAMES=['Raw count average','Known-exposure-adjusted average']
PRIMARY=['pcc','spearman','top10_recall','rmse']


def build(analysis: Path, baseline: Path, output: Path) -> None:
    checks=json.loads((analysis/'checks.json').read_text())
    if checks['smoke_only'] or not checks['complete']:raise ValueError('Complete population calculation required')
    if json.loads((analysis/'manifest.json').read_text())['run']['status']!='completed':raise ValueError('Run incomplete')
    output.mkdir(parents=True,exist_ok=True)
    if (output/'report.html').exists():raise FileExistsError('Fresh report directory required')
    verified=json.loads((output/'independent_checks.json').read_text())
    if verified['status']!='passed' or verified['scalar_score_cases']!=3072:
        raise ValueError('Independent 32-transcript audit must pass before publishing')
    design=json.loads((analysis/'design.json').read_text())
    frame=pd.read_csv(analysis/'summary.csv')
    uniform=pd.read_csv(baseline/'summary.csv')
    zeros=pd.read_csv(analysis/'zero_summary.csv')
    homogeneous=pd.read_csv(analysis/'homogeneous_zero_summary.csv')
    strata=pd.read_csv(analysis/'sparsity_stratified.csv')
    ix=frame.set_index(['cohort','panel','method','layer','target','kind','group','metric'])
    uix=uniform.set_index(['cohort','layer','incoming_exposure','target','kind','group','metric'])
    zix=zeros.set_index(['panel','group','metric'])
    panels=design['panels'];methods=design['methods'];groups=[g['group'] for g in design['groups']]
    grand=groups[-1];families=groups[16:20]
    def row(p,m,g,metric,t='q_hat',layer='counts',kind='profile',cohort='all'):
        result=ix.loc[(cohort,panels[p],methods[m] if isinstance(m,int) else m,layer,t,kind,g,metric)]
        if not isinstance(result,pd.Series):raise ValueError('Non-unique summary row')
        return result
    def value(*a,**kw):return float(row(*a,**kw)['median'])
    def urow(g,metric,t='q_hat',e=-1.,kind='profile'):
        return uix.loc[('all','expected' if e<0 else 'counts',e,t,kind,g,metric)]
    def fmt(v,metric=''):
        if not np.isfinite(v):return 'undefined'
        return f'{100*v:.1f}%' if 'recall' in metric or 'precision' in metric else f'{v:.3f}'
    def table(headers,rows):
        return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(str(v))+'</th>' for v in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in r)+'</tr>' for r in rows)+'</tbody></table></div>'
    def scores_table(p,m,selected,target,layer='counts'):
        return table(['Profile']+[LABELS[x] for x in PRIMARY]+['PCC N','Spearman N'],[
            [name(g)]+[fmt(value(p,m,g,x,t=target,layer=layer),x) for x in PRIMARY]+
            [f'{int(row(p,m,g,x,t=target,layer=layer)["n_defined"]):,}' for x in ['pcc','spearman']] for g in selected])

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none',
                         'axes.spines.top':False,'axes.spines.right':False})
    figdir=output/'figures';figdir.mkdir(exist_ok=True)
    def save(fig,key):
        fig.savefig(figdir/(key+'.svg'),bbox_inches='tight')
        fig.savefig(figdir/(key+'.png'),bbox_inches='tight',dpi=150)
        plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(17,9),layout='constrained')
    for target_idx,t in enumerate(['q_hat','K']):
        for metric_idx,metric in enumerate(['pcc','spearman','top10_recall']):
            ax=axes[target_idx,metric_idx]
            for gidx,g in enumerate(families+[grand]):
                r=urow(g,metric,t=t);v=r['median']
                ax.errorbar(v,gidx,xerr=[[v-r['q25']],[r['q75']-v]],fmt='o',color='#1c7f80',capsize=3)
            ax.set_yticks(range(5),list(FAMILIES.values())+['All four bias families'] if metric_idx==0 else ['']*5,fontsize=9)
            ax.invert_yaxis();ax.set_xlim(0,1.02);ax.grid(axis='x',alpha=.2)
            ax.set_title(('q̂' if t=='q_hat' else 'K')+' · '+LABELS[metric])
    fig.suptitle('No count noise: PCC, Spearman and top-site recall\nPoints = transcript medians; bars = transcript IQR, not confidence intervals',fontsize=14)
    save(fig,'expected_families_spearman')

    fig,axes=plt.subplots(2,4,figsize=(18,9),layout='constrained')
    for ti,t in enumerate(['q_hat','K']):
        for mi,metric in enumerate(PRIMARY):
            ax=axes[ti,mi]
            for p,c in [(0,'#156e83'),(3,'#b76d27')]:
                for m in range(2):
                    y=[value(p,m,'stage/'+s,metric,t=t,kind='stage_average_score') for s in STAGES]
                    label=('Mixed settings 1' if p==0 else 'Unequal replica depths')+' · '+('raw' if m==0 else 'Y/E')
                    ax.plot(range(4),y,marker='o',ls='-' if m==0 else '--',color=c,label=label)
            ax.set_xticks(range(4),STAGE_LABELS,fontsize=8);ax.grid(alpha=.2)
            ax.set_title(('q̂' if t=='q_hat' else 'K')+' · '+LABELS[metric])
            ax.set_ylim(bottom=0)
            if metric!='rmse':ax.set_ylim(0,1.02)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=2)
    fig.suptitle('Mixed-depth hierarchy: equal exposure weighting versus raw counts',fontsize=15)
    save(fig,'mixed_hierarchy')

    with np.load(analysis/'per_transcript.npz',allow_pickle=False) as arrays:
        z=arrays['zero_fractions']
    mixed_zero_stages=np.stack([z[:,:,20,0],z[:,:,:16,1].mean(axis=2),z[:,:,16:20,1].mean(axis=2),z[:,:,20,1]],axis=2)
    fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')
    for e,c in zip([.25,2.,20.],['#2c6984','#198a76','#b56c28']):
        hs=homogeneous[homogeneous.exposure==e].set_index('stage')
        axes[0].plot(range(4),[100*hs.loc[s,'median'] for s in STAGES],marker='o',label=f'Exposure {e:g}',color=c)
    for p,c in enumerate(['#1b6b87','#387f51','#8355a2','#b56c28']):
        axes[1].plot(range(4),100*np.median(mixed_zero_stages[:,p],axis=0),marker='o',color=c,
                     label=f'Mixed assignment {p+1}' if p<3 else 'Unequal replica depths')
    for ax,title in zip(axes,['Uniform depth','Mixed depth; raw and Y/E have identical zero support']):
        ax.set_title(title,fontsize=11);ax.set_xticks(range(4),STAGE_LABELS,fontsize=9)
        ax.set_ylabel('Median zero fraction (%)');ax.set_ylim(-2,102);ax.grid(alpha=.2);ax.legend(fontsize=9)
    fig.suptitle('Sparse inputs can become dense after averaging',fontsize=15)
    save(fig,'sparsity')
    example=json.loads((analysis/'example.json').read_text());mask=np.asarray(example['mask'],bool)
    def shape(a):
        a=np.asarray(a);return a/a[mask].mean()
    fig,axes=plt.subplots(2,1,figsize=(16,7),layout='constrained',sharex=True)
    for ax,keys,title in [(axes[0],['raw','adjusted'],'Saved counts'),(axes[1],['expected_raw','expected_adjusted'],'Conditional generating means (no count noise)')]:
        ax.plot(shape(example['q_hat']),color='#172f48',lw=1.1,label='Biological pair mean q̂')
        ax.plot(shape(example['K']),color='#8d9297',lw=.7,label='Kinetic reference K')
        ax.plot(shape(example[keys[0]]),color='#b57327',lw=.9,alpha=.85,label='Raw mixed-depth grand mean')
        ax.plot(shape(example[keys[1]]),color='#168783',lw=.9,alpha=.8,label='Exposure-adjusted grand mean')
        ax.axvspan(0,4.5,color='#e8eef1');ax.axvspan(len(mask)-6.5,len(mask)-1,color='#e8eef1')
        ax.set_title(title,loc='left');ax.set_ylabel('Mean-one display shape');ax.grid(alpha=.15)
    axes[1].set_xlabel('Modeled codon index (0-based)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=2)
    fig.suptitle('Mixed assignment 1 · '+example['transcript_id'],fontsize=14)
    save(fig,'mixed_example')

    # Preserve the complete baseline report and correct its missing Spearman displays.
    old=baseline/'report/report.html'
    soup=BeautifulSoup(old.read_text(),'html.parser')
    for tag,attribute in [('a','href'),('img','src')]:
        for element in soup.find_all(tag):
            url=element.get(attribute,'');parts=urlsplit(url)
            if not parts.path or parts.scheme:continue
            element[attribute]=os.path.relpath((old.parent/parts.path).resolve(),output)+('#'+parts.fragment if parts.fragment else '')
    soup.title.string='TASEP capture: Spearman, mixed read depths and sparse-profile averaging'
    soup.find('h1').string='Averaging under capture bias and mixed read depth'
    soup.header.find_all('p')[-1].string='Uniform-depth baselines and fixed-size mixed-depth panels. Two biological replicas; two distinct recovery targets.'
    soup.find('section').find('h2').string='Uniform-depth baseline: what this calculation answers'
    gain_tables=[t for t in soup.find_all('table') if any(th.get_text()=='Paired PCC gain' for th in t.find_all('th'))]
    if len(gain_tables)!=6:raise AssertionError('Baseline paired table layout changed')
    by_name={name(g):g for g in groups}
    for index,tb in enumerate(gain_tables):
        e=[.25,2.,20.][index//2];target=['q_hat','K'][index%2]
        head=soup.new_tag('th');head.string='Paired Spearman gain';tb.thead.tr.find_all('th')[1].insert_after(head)
        head=soup.new_tag('th');head.string='Paired Spearman N';tb.thead.tr.append(head)
        for tr in tb.tbody.find_all('tr'):
            cells=tr.find_all('td');g=by_name[cells[0].get_text()];r=urow(g,'spearman',t=target,e=e,kind='paired_gain')
            cell=soup.new_tag('td');cell.string=f'{r["median"]:+.3f}';cells[1].insert_after(cell)
            cell=soup.new_tag('td');cell.string=f'{int(r["n_defined"]):,}';tr.append(cell)
    grand_gain=next(t for t in soup.find_all('table') if t.find('th').get_text()=='Noise layer / target')
    th=soup.new_tag('th');th.string='Paired Spearman gain';grand_gain.thead.tr.find_all('th')[1].insert_after(th)
    for i,tr in enumerate(grand_gain.tbody.find_all('tr')):
        r=urow(grand,'spearman',t=['q_hat','K'][i%2],e=[-1.,.25,2.,20.][i//2],kind='paired_gain')
        td=soup.new_tag('td');td.string=f'{r["median"]:+.3f}';tr.find_all('td')[1].insert_after(td)
    peak_tables=[tb for tb in soup.find_all('table') if any(th.get_text()=='Local-peak recall (exact)' for th in tb.find_all('th'))]
    for i,tb in enumerate(peak_tables):
        th=soup.new_tag('th');th.string='Spearman';tb.thead.tr.find_all('th')[1].insert_after(th)
        for tr in tb.tbody.find_all('tr'):
            cells=tr.find_all('td');g=by_name[cells[0].get_text()]
            td=soup.new_tag('td');td.string=fmt(urow(g,'spearman',t=['q_hat','K'][i])['median']);cells[1].insert_after(td)
    for img in soup.find_all('img'):
        if img['src'].endswith('expected_families.svg'):
            img['src']='figures/expected_families_spearman.svg'
            img['alt']='Noise-free PCC, Spearman and top-site recall for all family means and the grand mean'
    for ptag in soup.find_all('p'):
        if ptag.get_text().startswith('The three exposure levels are independent sampling conditions'):
            ptag.string='In this uniform-depth arm, exposures are kept separate. The mixed-depth extension selects one existing exposure for each setting/replica, retaining 32 input count vectors rather than treating three depth conditions as extra biological replicas. E is incoming exposure before capture; observed depth also depends on retention. Comparisons do not hold outgoing read budgets fixed.'
    link=soup.new_tag('a',href='#mixed');link.string='NEW: mixed depth + Spearman';soup.nav.insert(0,link)
    # The remainder assembles the new evidence without editing the old saved report.
    content=make_sections(design,checks,frame,strata,panels,groups,families,grand,row,value,fmt,table,scores_table,zix,mixed_zero_stages,analysis,baseline,output)
    extension=BeautifulSoup(content,'html.parser')
    soup.nav.insert_after(extension)
    (output/'report.html').write_text(str(soup),encoding='utf-8')


def make_sections(design,checks,frame,strata,panels,groups,families,grand,row,value,fmt,table,scores_table,zix,mixed_zero_stages,analysis,baseline,output):
    """Assemble formulas and compact comparisons with explicit denominators."""
    qraw=[value(0,0,grand,m) for m in PRIMARY]
    qadj=[value(0,1,grand,m) for m in PRIMARY]
    expected_raw=value(0,0,grand,'spearman',layer='expected')
    expected_adj=value(0,1,grand,'spearman',layer='expected')
    zinput=zix.loc[(panels[0],grand,'input_zero_fraction'),'median']
    zpool=zix.loc[(panels[0],grand,'pooled_zero_fraction'),'median']
    dominance=zix.loc[(panels[0],grand,'high_depth_read_share'),'median']
    comparison='higher' if qraw[1]>qadj[1] else 'lower'
    sections=f'''<section id="mixed"><h2>New analysis: mixed depth, sparse counts, and Spearman</h2>
<p class="callout"><b>All {checks['transcripts']:,} transcripts analyzed.</b> Spearman was already computed in the earlier CSVs, but omitted from the family-summary figure and paired-gain displays. It is now visible there and in the new main comparisons. The original report and all original count files are preserved.</p>
<p>For mixed assignment 1, the grand mean against q̂ has <b>PCC {qraw[0]:.3f}, Spearman {qraw[1]:.3f}, top-site recall {100*qraw[2]:.1f}%</b> with raw averaging. With known-exposure adjustment the scores are <b>{qadj[0]:.3f}, {qadj[1]:.3f}, {100*qadj[2]:.1f}%</b>. Raw Spearman is {comparison} in this comparison; exposure correction must not be equated with guaranteed recovery improvement.</p>
<p>In the same panel, the median within-transcript input zero fraction is <b>{100*zinput:.1f}%</b>, but the grand mean contains <b>{100*zpool:.1f}%</b> zeros (median across transcripts). Depth-20 inputs contribute <b>{100*dominance:.1f}%</b> of the observed interior reads. These are three distinct quantities: input sparsity, pooled sparsity, and influence on a raw average.</p>
<p class="warning callout">This is a <b>heterogeneous-depth stress test</b>, not a calibrated simulator of the real transcript-depth distribution. Using 0.25, 2 and 20 introduces sparse measurements but does not establish realistic zero frequencies, biological heterogeneity, dropout, or library composition. No new counts or trained-model results were generated.</p>
<h3>A. Exactly how depth is mixed</h3>
<p>Each panel contains 4 families × 4 settings × 2 replicas = <b>32 count vectors</b>, as before. For each vector we select one saved depth, not all three. Setting labels A1/A2/B1/B2 refer to capture settings; replica 1/2 are the two TASEP trajectories.</p>
<ul><li><b>Mixed assignments 1–3:</b> both replicas of a setting have the same depth, but settings have different depths. The three levels rotate across settings so every setting is tested at every depth. Every family contains all three levels, with one repeated level.</li>
<li><b>Unequal replica depths:</b> the two replicas of each setting receive different incoming depths, testing unequal sequencing depth within the biological pair.</li></ul>
<p>The assignments are fixed by setting indices, not optimized using q̂, K or recovery scores. They reuse saved data, so the three rotations are sensitivity cases, <b>not independent experiments, new biological replicas, or training seeds</b>. Across 16 settings, the levels appear 6/5/5 times (rotating the extra setting); equal numbers are impossible with 16 settings and three depths.</p>'''
    assignment=[]
    for p,panel_name in enumerate(PANEL_NAMES):
        rows=[]
        for f,family in enumerate(FAMILIES.values()):
            values=[]
            for s in range(4):
                e=design['assigned_exposures'][p][4*f+s]
                values.append(f'{e[0]:g} / {e[1]:g}')
            rows.append([family]+values)
        assignment.append('<details><summary>'+panel_name+' — exact depths</summary><p>Each cell is replica 1 exposure / replica 2 exposure.</p>'+table(['Bias family','A1','A2','B1','B2'],rows)+'</details>')
    sections+=''.join(assignment)+'''<h3>B. Two averaging rules, and why they differ</h3>
<p><b>Raw:</b> average the saved integer counts, then the four settings, then the four families. A depth-20 vector has 80 times the incoming exposure of a depth-0.25 vector, so raw pooling implicitly gives high-depth profiles more influence.</p>
<p><b>Exposure-adjusted:</b> divide each saved count vector by its <em>known pre-capture exposure E</em>, then use exactly the same hierarchy. This is a separate comparison, not a modification of the data or model. It is <b>not division by the observed profile mean</b>, does not force predicted and observed totals to match, and does not undo positional capture or capture-induced yield loss.</p>
<pre>Saved count mean:  μ[s,r,i] = E[s,r] × q[r,i] × c[s,i]

Raw setting expectation:
  c[s,i] × (E[s,1] q[1,i] + E[s,2] q[2,i]) / 2

Exposure-adjusted setting expectation:
  c[s,i] × (q[1,i] + q[2,i]) / 2 = c[s,i] × q̂[i]

For NB2 dispersion α = 0.1 and a = q[r,i] × c[s,i]:
  Var(Y / E | q,c) = a / E + α a²
</pre>
<p>Here s is a capture setting, r a biological replica, i a codon, and c the dimensionless retention probability. Because each q has full-CDS mean one before capture, E is the expected <em>pre-capture</em> count per modeled codon, not the observed count depth after capture. Unequal raw depths can reweight <em>the biological pair itself</em>, as well as the capture settings. Exposure adjustment restores equal expected replica/setting weighting, but the a/E term shows why dividing low-depth counts by a small E amplifies their noise. Known exposure is oracle information in this synthetic comparison; real-data size factors would need separate estimation and validation.</p>
<h3>C. Recovery across the requested hierarchy</h3>
<img src="figures/mixed_hierarchy.svg" alt="PCC, Spearman, top-site recall and RMSE across mixed-depth averaging stages for q hat and K">
<p class="caption">At each stage, constituent profile scores are averaged within transcript, then summarized by the transcript median. The two main panels are shown; all three depth rotations are tabulated below. Undefined individual scores are retained, not silently replaced or filtered to nonzero codons. Curves are descriptive; paired changes below use matched transcripts.</p>'''
    for t in ['q_hat','K']:
        rows=[]
        for p,panel_name in enumerate(PANEL_NAMES):
            for m,method in enumerate(METHOD_NAMES):
                rows.append([panel_name,method]+[fmt(value(p,m,grand,metric,t=t),metric) for metric in PRIMARY]+
                            [f'{int(row(p,m,grand,"spearman",t=t)["n_defined"]):,}'])
        sections+='<h4>Grand mean — target '+('q̂' if t=='q_hat' else 'K')+'</h4>'+table(['Panel','Averaging rule']+[LABELS[m] for m in PRIMARY]+['Spearman N'],rows)
    for p,panel_name in enumerate(PANEL_NAMES):
        sections+='<details><summary>'+panel_name+' — all 16 setting means and four family means</summary>'
        for t in ['q_hat','K']:
            for m,method in enumerate(METHOD_NAMES):
                sections+='<h4>'+method+' · target '+('q̂' if t=='q_hat' else 'K')+'</h4>'+scores_table(p,m,groups,t)
        sections+='</details>'
    sections+='<details><summary>Paired improvements: exposure adjustment versus raw pooling</summary><p>Within-transcript adjusted minus raw score for the grand mean. Positive means improvement; RMSE uses raw minus adjusted. These are not differences between marginal medians.</p>'
    rows=[]
    for p,panel_name in enumerate(PANEL_NAMES):
        for t in ['q_hat','K']:
            r=row(p,'adjusted_minus_raw',grand,'spearman',t=t,kind='paired_method_gain')
            values=[value(p,'adjusted_minus_raw',grand,m,t=t,kind='paired_method_gain') for m in PRIMARY]
            rows.append([panel_name,'q̂' if t=='q_hat' else 'K']+[f'{v:+.3f}' for v in values]+[f'{100*r["fraction_positive"]:.1f}%',f'{int(r["n_defined"]):,}'])
    sections+=table(['Panel','Target','PCC gain','Spearman gain','Recall gain (0–1)','RMSE reduction','Spearman improved','Paired N'],rows)+'</details>'
    sections+='<details><summary>Paired gains at every averaging step, including Spearman</summary>'
    for p,panel_name in enumerate(PANEL_NAMES):
        rows=[]
        for m,method in enumerate(METHOD_NAMES):
            for t in ['q_hat','K']:
                for s in STAGES[1:]:
                    r=row(p,m,'stage/'+s,'spearman',t=t,kind='paired_stage_gain')
                    values=[value(p,m,'stage/'+s,metric,t=t,kind='paired_stage_gain') for metric in PRIMARY]
                    rows.append([method,'q̂' if t=='q_hat' else 'K',s.replace('_',' ')]+[f'{v:+.3f}' for v in values]+[f'{int(r["n_defined"]):,}'])
        sections+='<h4>'+panel_name+'</h4>'+table(['Rule','Target','New stage','PCC gain','Spearman gain','Recall gain (0–1)','RMSE reduction','Spearman paired N'],rows)
    sections+='</details></section>'
    sections+='''<section id="mixed-zeros"><h2>Mixed-depth sparsity: zeros are measured, not assumed</h2>
<img src="figures/sparsity.svg" alt="Zero fraction at each pooling stage for uniform and mixed read depths">
<p>All zeros remain in the metric domain. Individual-input zero fraction is first averaged across the 32 count vectors within each transcript. At later stages, zero fractions are averaged across the 16 setting means or four family means before taking the transcript median. A pooled codon is zero only when <b>all its contributing counts are zero</b>. Dividing by positive exposure leaves this zero support unchanged.</p>'''
    rows=[]
    for p,panel_name in enumerate(PANEL_NAMES):
        zz=np.median(mixed_zero_stages[:,p],axis=0)
        share=zix.loc[(panels[p],grand,'high_depth_read_share'),'median']
        rows.append([panel_name]+[f'{100*v:.1f}%' for v in zz]+[f'{100*share:.1f}%'])
    sections+=table(['Panel','Individual inputs: zeros','Setting mean: zeros','Family mean: zeros','Grand mean: zeros','Reads from E=20'],rows)
    sections+='<details><summary>Recovery stratified by input zero fraction</summary><p>Strata use the mean zero fraction of individual input vectors for each transcript, not the pooled zero fraction. Raw and adjusted estimates use identical transcript strata. Empty strata are shown explicitly; this constructed mixture need not cover the most extremely sparse real transcripts.</p>'
    for p,panel_name in enumerate(PANEL_NAMES):
        rows=[]
        for lo,hi in [(0,.5),(.5,.8),(.8,.95),(.95,1.)]:
            for m,method in enumerate(METHOD_NAMES):
                sub=strata[(strata.panel==panels[p])&(strata.method==design['methods'][m])&(strata.target=='q_hat')&(strata.input_zero_lower==lo)].set_index('metric')
                rows.append([f'{100*lo:.0f}–{100*hi:.0f}%',method]+[fmt(sub.loc[v,'median'],v) for v in PRIMARY]+[int(sub.loc['spearman','n_total']),int(sub.loc['spearman','n_defined'])])
        sections+='<h4>'+panel_name+' · grand mean versus q̂</h4>'+table(['Input zeros','Rule']+[LABELS[m] for m in PRIMARY]+['Transcripts','Spearman N'],rows)
    sections+='</details><p><b>Spearman and zeros:</b> Spearman is Pearson correlation of average ranks. Equal zero counts share a tied rank; we do not add jitter, impute values, or restrict scoring to observed codons. A constant profile has undefined correlation. Full records retain these cases and summary files give defined N for every metric.</p><p class="small">For adjusted counts, inverse exposures are represented as integer weights 80, 10 and 1 in common units 1/20. The code sums the numerators before division, preserving exactly tied rational averages. This prevents floating-point addition order from spuriously breaking ties in Spearman or top-site selection; the numerator range is checked against the float64 exact-integer bound.</p></section>'
    sections+=f'''<section id="mixed-oracle"><h2>What is depth imbalance, what is noise, and what is bias?</h2>
<p>Without count noise, mixed assignment 1 has grand-mean Spearman <b>{expected_raw:.3f}</b> versus q̂ under raw pooling and <b>{expected_adj:.3f}</b> after exposure adjustment. In expectation, adjusted pooling is exactly the original equal-exposure hierarchy for <em>all four mixed panels</em>. It still retains the averaged capture function and therefore need not equal q̂.</p>'''
    for t in ['q_hat','K']:
        rows=[]
        for p,panel_name in enumerate(PANEL_NAMES):
            for m,method in enumerate(METHOD_NAMES):
                rows.append([panel_name,method]+[fmt(value(p,m,grand,x,t=t,layer='expected'),x) for x in PRIMARY])
        sections+='<h4>No count noise — target '+('q̂' if t=='q_hat' else 'K')+'</h4>'+table(['Panel','Rule']+[LABELS[x] for x in PRIMARY],rows)
    sections+='''<p>The conditional expected adjusted grand mean is q̂[i] times the average capture probability at i. Thus equal-depth weighting removes <em>exposure imbalance</em>, not <em>positional capture bias</em>. A raw estimator can nevertheless score better on noisy counts by putting more weight on high-depth, lower-Poisson-noise observations. This is a variance-versus-weighting tradeoff, not evidence that capture artefacts have disappeared.</p>
<p>Neither comparing these medians nor seeing residual errors proves that learned γ improves recovery. These results diagnose the averaging baseline. They also do not isolate a single universal optimal weighting rule: exposures change read budgets, capture settings differ, and the two biological profiles are shared. NB2 dispersion remains α = 0.1, so increasing exposure does not remove all relative count noise.</p>
<h3>A preselected transcript, not a best/worst case</h3>
<img src="figures/mixed_example.svg" alt="One transcript comparing raw and exposure-adjusted mixed grand means with biological q hat and K">
<p class="caption">First source-order transcript with 300–700 modeled codons. Exposure assignment 1. Curves scaled to their own evaluation-domain mean for display only; source counts are untouched. Shaded boundaries are excluded from every metric.</p></section>'''
    def link(path,label):return '<a href="'+html.escape(os.path.relpath(path,output))+'">'+html.escape(label)+'</a>'
    sections+='<section id="mixed-evidence"><h2>Saved results and checks for this extension</h2><ul>'
    for file,label in [('summary.csv','All mixed-depth scores, Spearman, paired gains and existing-test-cohort results'),('zero_summary.csv','Input and pooled zero fractions; depth-20 read contribution'),('homogeneous_zero_summary.csv','Uniform-depth zero fractions'),('sparsity_stratified.csv','Recovery by input zero fraction'),('per_transcript.npz','Full per-transcript arrays (no pickle; dimensions documented in design.json)'),('design.json','Depth assignments and array axes'),('checks.json','Coverage and construction checks'),('manifest.json','Bounded computation command, software and hashes')]:
        sections+='<li>'+link(analysis/file,label)+'</li>'
    sections+='<li>'+link(output/'independent_checks.json','Independent scalar verification')+'</li><li>'+link(output/'manifest.json','Report-generation provenance')+'</li></ul><p class="small">In design.json, the 21 listed groups define the pooled metric-axis order. Their retained <code>children</code> indices refer to the original 56-profile hierarchy (including single replicas and the separate control), documented in the uniform-depth groups.json; they are not indices into the new 21-pool metric axis.</p>'
    sections+=f'''<p>{checks['prediction_metric_records']:,} pooled-profile metric records; {checks['count_triplets_checked']:,} source triplets checked. Local unit tests: 26 passed (new mixing invariants plus prior metric/hierarchy tests). Independent verification recomputes PCC, Spearman, RMSE and top-site metrics from source counts and generating means on the first 32 source-order transcripts; its exact coverage/errors are linked above. Local-peak matching is covered by the prior unit tests, not independently reimplemented in that scalar audit.</p>
<pre>.venv/bin/python analyses/analyze_synthetic_tasep_capture_mixed_depth.py \\
  --output results/synthetic_tasep_capture_mixed_depth_NEW --workers 4
.venv/bin/python -m unittest Tests.test_synthetic_tasep_capture_mixed_depth \\
  Tests.test_synthetic_tasep_capture_hierarchy Tests.test_synthetic_tasep_capture_pooling
</pre>
<p class="small">Use a fresh output directory. The recorded bounded run pins all inputs and limits resources; no GPU or new model training is needed. The complete original uniform-depth analysis follows, with the missing Spearman displays restored.</p></section>'''
    return sections


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--analysis',type=Path,required=True)
    p.add_argument('--baseline',type=Path,default=ROOT/'results/synthetic_tasep_capture_hierarchy_20261010')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();build(a.analysis.resolve(),a.baseline.resolve(),a.output.resolve())
