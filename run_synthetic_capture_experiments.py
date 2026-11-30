#!/usr/bin/env python3
"""Prepare matched multi-dataset fits on saved capture counts; never resample them.

Every fit uses a complete panel (four libraries by default), two raw count
replicates per library, and the earlier fixed transcript folds. Preparation is
CPU-only. --run-task/--resume-task execute one fit on one visible CUDA GPU.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(key, '1')
os.environ.setdefault('MPLCONFIGDIR','/tmp/ribounmix_capture_training_mpl')
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from run_synthetic_capture_bias import depth_name, file_hash, load_K
from Utils.reliability_references import transcript_id_hash
from Utils.synthetic_capture_features import capture_effects, fragment_features, mean_one
from analyses.analyze_synthetic_capture_pooling import triplet_rows

ROOT = Path(__file__).resolve().parent
DEFAULT_DESIGN = ROOT/'config/experiment_designs/synthetic_capture_experiments.yaml'
DEFAULT_OUTPUT = ROOT/'results/synthetic_capture_seed42_fixedalpha'
ARMS = ('full_normalized', 'gamma_unity', 'full_original')
DATA_SCHEMA = pa.schema([
    ('id', pa.string()), ('ribo', pa.list_(pa.float32())),
    ('ribo_cds_replicas', pa.list_(pa.list_(pa.int32()))),
    ('replica_ids', pa.list_(pa.string())), ('weight', pa.float32()),
])
ORACLE_SCHEMA = pa.schema([
    ('transcript_id', pa.string()), ('gene_id', pa.string()),
    ('codon_ids', pa.list_(pa.int32())), ('K', pa.list_(pa.float64())),
    ('H', pa.list_(pa.float64())), ('expected_shapes', pa.list_(pa.list_(pa.float64()))),
])


def write_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')


def read_json(path):
    return json.loads(Path(path).read_text())


def resolve(value):
    p=Path(value).expanduser()
    return (p if p.is_absolute() else ROOT/p).resolve()


def load_design(path, panels=None, depths=None, arms=None):
    d=yaml.safe_load(Path(path).read_text())
    if d.get('study_id')!='synthetic_capture_experiments_v1':
        raise ValueError('Unexpected experiment design')
    for key, value in (('panels',panels),('depths',depths),('arms',arms)):
        if value is not None:d[key]=value
        if not d[key] or len(d[key])!=len(set(d[key])):raise ValueError(f'Invalid {key}')
    if set(d['arms'])-set(ARMS):raise ValueError('Unknown model arm')
    if any(not np.isfinite(c) or c<=0 for c in d['depths']):raise ValueError('Invalid depths')
    if d['selection_metric'] not in ('val_loss','val_nb_nll_raw'):raise ValueError('Invalid selection metric')
    if d['correction_head_dropout']!=0:raise ValueError('This design requires deterministic correction scores')
    inputs={k:resolve(v) for k,v in d['inputs'].items()}
    for k,p in inputs.items():
        if not (p.is_dir() if k=='capture_root' else p.is_file()):raise FileNotFoundError(p)
    return d,inputs


def panel_definitions(capture_design):
    panels={m['name']:[f"artificial_{m['name']}_{lib['name']}"
                      for lib in capture_design['libraries']] for m in capture_design['mechanisms']}
    panels['all_sixteen']=[x for v in panels.values() for x in v]
    panels['all_seventeen_with_control']=panels['all_sixteen']+['artificial_ground_truth']
    return panels


def frozen_folds(path, *, smoke_transcripts=None):
    source=read_json(path);folds=source['folds']
    if set(folds)!={'train','validation','test'}:raise ValueError('Need three saved folds')
    for fold,ids in folds.items():
        if not ids or len(ids)!=len(set(ids)):raise ValueError('Empty/duplicated fold')
        if transcript_id_hash(ids)!=source['fold_id_hashes'][fold]:raise ValueError('Saved ID hash mismatch')
    if any(set(folds[a])&set(folds[b]) for a,b in [('train','validation'),('train','test'),('validation','test')]):
        raise ValueError('Fold overlap')
    if smoke_transcripts is not None:
        if smoke_transcripts<15:raise ValueError('Smoke preparation needs at least 15 transcripts')
        n=min(smoke_transcripts//5,len(folds['test']),len(folds['validation']))
        folds={'train':folds['train'][:smoke_transcripts-2*n],
               'validation':folds['validation'][:n],'test':folds['test'][:n]}
    return folds


def make_config(base, design, root, task, all_datasets):
    cfg=copy.deepcopy(base);cfg.pop('defaults',None)
    cfg['name']=task['task_id']
    cfg['dataset_config']={'_name_':task['panel'], 'dataset_path':{
        name:str(root/'data'/depth_name(task['depth'])/f'{name}.parquet') for name in task['datasets']}}
    cfg['experiment'].update(seed=design['training_seed'],dataset=task['datasets'],
        from_checkpoint=False,train=True,predict=True,resume_training_state=False,
        resume_checkpoint_path=None,allow_weights_only_resume=False)
    cfg['split'].update(master_dataset_universe=task['datasets'],
        external_manifest=str(root/'transcript_split_manifest.json'),external_panel_name=task['task_id'])
    cfg['paths']['sequences_path']=str(root/'sequences.parquet')
    for k,v in cfg['paths']['encodings'].items():
        cfg['paths']['encodings'][k]=str(root/'dataset_encoding.yaml') if k=='datasets' else str(resolve(v))
    for k,folder in [('checkpoints','checkpoints'),('logs','logs'),('results','predictions')]:
        cfg['paths'][k]=str(Path(task['root'])/folder)
    cfg['data'].update(max_cds_codons=design['max_cds_codons'],multiprocessing_context='spawn',
        train_sampling_strategy='transcript_grouped_multidataset_pairs',minimum_positive_datasets_per_transcript=2)
    cfg['data']['dataset_quality_ranking']['path']=''
    cfg['model'].update(mean_correction='unity' if task['arm']=='gamma_unity' else 'learned',
        mass_conservation=task['arm']!='full_original',alpha_mode='fixed',fixed_alpha=task['alpha'])
    bias=cfg['model']['dataset_bias_params'];bias['num_datasets']=len(all_datasets)
    bias['dataset_multiplicative_allocation_bias_submodule_params']['dropout']=0.0
    cfg['model']['gamma_centering']['mode']='fixed_reference'
    cfg['model']['gamma_centering']['dataset_constant_scale_gauge']='geometric_mean_one'
    cfg['model']['gamma_centering']['reference'].update(dataset_names=None,weighting='equal',
        quality_rank_power=0.0,minimum_datasets=2)
    cfg['loss'].update(experiment_mode='fixed_alpha',nb_mean_gradient_beta=0.0,
                       sample_reduction='transcript_balanced')
    cfg['optim']['scheduler'].update(monitor=design['selection_metric'],mode='min')
    cfg['callbacks'].update(save_best_pcc_checkpoint=False,best_validation_monitor=design['selection_metric'])
    cfg['prediction'].update(checkpoint_variants=['best_val_loss'],sequence_only_shared_profile=False)
    cfg['trainer'].update(devices=[0],use_distributed_sampler=False,max_epochs=design['max_epochs'],log_every_n_steps=25)
    cfg['metrics'].update(log_example_plot=False,log_validation_transcript_mu_pcc_distribution=False)
    cfg['synthetic_ground_truth']={'enabled':False,'latent_path':None,'observed_path':None}
    return cfg


def model_preflight(configs, encoding):
    """Production constructors, shared initialization, and a small gradient probe."""
    import torch
    import lightning as pl
    from omegaconf import OmegaConf
    from torch.nn.utils.rnn import pack_padded_sequence
    from Models.RiboUnmix import RiboUnmix
    from Models.RiboUnmixLightningModule import RiboUnmixLightningModule
    from main_ribounmix_multidataset import resolve_gamma_reference_panel
    torch.set_num_threads(1)
    results={};shared_hashes={}
    for key,cfg in configs.items():
        group=(tuple(cfg['experiment']['dataset']),cfg['model']['mean_correction'],cfg['model'].get('mass_conservation', False))
        if group in results:continue
        pl.seed_everything(int(cfg['experiment']['seed']),workers=True)
        enc={k:yaml.safe_load(Path(v).read_text()) for k,v in cfg['paths']['encodings'].items() if k!='datasets'}
        ref=resolve_gamma_reference_panel(cfg=OmegaConf.create(cfg),experiment_datasets=cfg['experiment']['dataset'],dataset_encoding=encoding)
        model=RiboUnmix(model_configs=cfg['model'],selected_dataset_names=ref['selected_names'],
            selected_dataset_ids=ref['selected_ids'],reference_dataset_names=ref['reference_names'],
            reference_dataset_ids=ref['reference_ids'],reference_dataset_quality_weights=ref['reference_quality'],
            nt_encoding=enc['nt'],codon_encoding=enc['codon'],codon_to_aa_encoding=enc['codon_to_aa'],aa_encoding=enc['aa'])
        RiboUnmixLightningModule(model,OmegaConf.create(cfg),dataset_encoding=encoding)
        h=hashlib.sha256()
        for name,p in model.biological_model.named_parameters():h.update(name.encode());h.update(p.detach().numpy().tobytes())
        shared_hash=h.hexdigest();panel=tuple(cfg['experiment']['dataset'])
        if panel in shared_hashes and shared_hashes[panel]!=shared_hash:raise ValueError('Shared initialization differs between arms')
        shared_hashes[panel]=shared_hash
        D=len(panel);mask=torch.ones(D,8,dtype=torch.bool)
        x=torch.linspace(-1,1,8*model.biological_model.input_size).reshape(1,8,-1)
        target=torch.tensor([[1.,2.,3.,1.,4.,2.,1.,3.]]).expand(D,-1)
        model.train()
        _,_,extra=model(x_packed=pack_padded_sequence(x,[8],batch_first=True),mask=mask,
            codon_ids=torch.full((D,8),int(enc['codon']['AAA'])),id_datasets=torch.tensor(ref['selected_ids']),
            target=target,sample_ids=['capture_probe']*D,transcript_group_index=torch.zeros(D,dtype=torch.long))
        extra['log_mu'].square().mean().backward()
        if not all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()):raise ValueError('Nonfinite gradient')
        shared_gradient=any(p.grad is not None and bool((p.grad!=0).any()) for p in model.biological_model.parameters())
        if not shared_gradient:raise ValueError('Shared model has no data gradient')
        if cfg['model']['mean_correction']=='unity' and not torch.equal(extra['gamma'],torch.ones_like(extra['gamma'])):
            raise ValueError('gamma=1 is not exact')
        gauge_error=float(extra['log_gamma'].detach().mean(0).abs().max())
        if gauge_error>2e-5:raise ValueError(f'Training-mode reference centering failed: {gauge_error}')
        results[group]={'example_task':key,'shared_parameter_sha256':shared_hash,
            'shared_gradient':shared_gradient,'training_mode_gauge_max_error':gauge_error,
            'scope':'CPU eight-codon production-constructor probe; no performance claim'}
    return list(results.values())


def trim_sequences(source, gene_map, target, folds, base, destination, max_codons):
    """Match the generator support exactly; no added zero-count stop position."""
    ids=set().union(*map(set,folds.values()));genes={};codons={}
    for batch in pq.ParquetFile(gene_map).iter_batches(batch_size=128,columns=['transcript_id','gene_id','codons']):
        for r in batch.to_pylist():
            tid=r['transcript_id']
            if tid not in ids:continue
            if tid in genes:raise ValueError('Duplicate gene-map ID')
            genes[tid]=r['gene_id'];codons[tid]=r['codons']
    if set(genes)!=ids or any(not x for x in genes.values()):raise ValueError('Missing gene-map IDs')
    gene_folds=[{genes[t] for t in folds[f]} for f in ('train','validation','test')]
    if any(gene_folds[i]&gene_folds[j] for i,j in [(0,1),(0,2),(1,2)]):raise ValueError('Genes cross folds')
    features=[k for k,v in base['model'].get('additional_sequence_features',{}).items() if v.get('route','none')!='none']
    columns=['transcript_id','codons','conserved_stalling_sites']+features
    schema=pq.read_schema(source);schema=pa.schema([schema.field(c) for c in columns])
    seen=set()
    with pq.ParquetWriter(destination,schema,compression='zstd') as writer:
        for batch in pq.ParquetFile(source).iter_batches(batch_size=32,columns=columns,use_threads=False):
            rows=[]
            for r in batch.to_pylist():
                tid=r['transcript_id']
                if tid not in ids:continue
                if tid in seen or r['codons']!=codons[tid]:raise ValueError('Sequence identity mismatch')
                k=target[tid];n=len(k)
                if len(r['codons'])!=n+1 or n>max_codons:raise ValueError('Saved fold has an incompatible length')
                # This is the single final entry omitted by the existing generator.
                r['codons']=r['codons'][:-1]
                for feature in features:
                    if r[feature] is None or len(r[feature])!=n+1:raise ValueError('Sequence feature length mismatch')
                    r[feature]=r[feature][:-1]
                css=r['conserved_stalling_sites'] or []
                r['conserved_stalling_sites']=[int(p) for p in css if 0<=int(p)<n]
                rows.append(r);seen.add(tid)
            if rows:writer.write_table(pa.Table.from_pylist(rows,schema=schema))
    if seen!=ids:raise ValueError('Sequence preparation lost saved fold IDs')
    return genes,{t:codons[t][:-1] for t in folds['test']}


def convert_counts(source, destination, ids, target):
    """Copy the exact two replicas and their consensus into the training schema."""
    seen=set();rows=[];total=0;destination.parent.mkdir(parents=True,exist_ok=True)
    with pq.ParquetWriter(destination,DATA_SCHEMA,compression='zstd') as writer:
        for tid,(a,b,saved) in triplet_rows(source,'rib_profile'):
            if tid not in ids:continue
            if tid in seen or any(v.shape!=target[tid].shape for v in (a,b,saved)):raise ValueError('Count support mismatch')
            if any(not np.isfinite(v).all() or np.any(v<0) or np.any(v!=np.floor(v)) or np.any(v>np.iinfo(np.int32).max) for v in (a,b)):
                raise ValueError('Invalid integer counts')
            if not np.array_equal(saved,(a+b)/2):raise ValueError('Inexact consensus')
            if saved.sum()==0:raise ValueError('Zero-information cell would be dropped by training')
            rows.append({'id':tid,'ribo':saved.astype(np.float32).tolist(),
                'ribo_cds_replicas':[a.astype(np.int32).tolist(),b.astype(np.int32).tolist()],
                'replica_ids':['rep1','rep2'],'weight':1.0})
            if not np.array_equal(saved,saved.astype(np.float32)):raise ValueError('Float32 consensus loses count precision')
            seen.add(tid);total+=int(a.sum()+b.sum())
            if len(rows)==64:writer.write_table(pa.Table.from_pylist(rows,schema=DATA_SCHEMA));rows=[]
        if rows:writer.write_table(pa.Table.from_pylist(rows,schema=DATA_SCHEMA))
    if seen!=ids:raise ValueError('Prepared count table misses split IDs')
    return {'transcripts':len(seen),'raw_reads':total,'added_positions':0,'resampled_counts':False}


def verify_prepared(root, task=None):
    p=read_json(root/'experiment_manifest.json')
    if p['study_id']!='synthetic_capture_experiments_v1':raise ValueError('Wrong prepared study')
    for name,digest in p['code_sha256'].items():
        if file_hash(ROOT/name)!=digest:raise ValueError(f'Code changed after preparation: {name}')
    for name,digest in p['input_sha256'].items():
        if file_hash(Path(name))!=digest:raise ValueError(f'Input changed after preparation: {name}')
    paths=p['prepared_sha256']
    if task is not None:
        needed={'sequences.parquet','dataset_encoding.yaml','transcript_split_manifest.json',
            str(Path(task['config']).relative_to(root)),f"oracles/{task['panel']}.parquet"}
        needed.update(f"data/{depth_name(task['depth'])}/{d}.parquet" for d in task['datasets'])
        paths={name:paths[name] for name in needed}
    for name,digest in paths.items():
        if file_hash(root/name)!=digest:raise ValueError(f'Prepared file changed: {name}')
    return p


def prepare(design_path, root, *, panels=None, depths=None, arms=None, smoke_transcripts=None, dry_run=False):
    d,inputs=load_design(design_path,panels,depths,arms)
    if root.exists():
        p=verify_prepared(root)
        if p['design']!=d or p['smoke_transcripts']!=smoke_transcripts:raise ValueError('Choose a new root for changed settings')
        print(f'Existing verified campaign: {root}');return p
    capture=inputs['capture_root'];m=read_json(capture/'manifest.json')
    if m.get('study_id')!='synthetic_capture_on_existing_K_v1' or not m.get('complete') or m.get('smoke_only'):
        raise ValueError('Need the full completed capture generation')
    gen=yaml.safe_load((capture/'design.yaml').read_text());coeff=read_json(capture/'bias_profile/coefficients.json')
    if file_hash(capture/'design.yaml')!=m['source_sha256']['design']:raise ValueError('Capture design changed')
    if file_hash(capture/'bias_profile/coefficients.json')!=m['output_sha256']['bias_profile/coefficients.json']:
        raise ValueError('Capture coefficients changed')
    if file_hash(ROOT/'Utils/synthetic_capture_features.py')!=m['source_sha256']['features']:
        raise ValueError('Capture feature definitions changed')
    available=panel_definitions(gen)
    if set(d['panels'])-set(available):raise ValueError('Unknown panel')
    if set(d['depths'])-set(m['depths']):raise ValueError('Depth was not generated')
    panels={name:available[name] for name in d['panels']}
    datasets=sorted(set(x for v in panels.values() for x in v));encoding={name:i for i,name in enumerate(datasets)}
    folds=frozen_folds(inputs['split'],smoke_transcripts=smoke_transcripts);ids=set().union(*map(set,folds.values()))
    K=load_K(resolve(gen['inputs']['kinetics']))
    if ids-set(K):raise ValueError('Saved split IDs missing from K')
    for tid in ids:
        if not np.isfinite(K[tid]).all() or np.any(K[tid]<=0) or abs(K[tid].mean()-1)>2e-12:raise ValueError('Invalid K')
    base=yaml.safe_load(inputs['training_config'].read_text());tasks=[];configs={}
    for panel,names in panels.items():
        for depth in d['depths']:
            for arm in d['arms']:
                task_id=f"capture_{panel}_depth{format(depth,'.12g').replace('.','p')}_{arm}_seed{d['training_seed']}"
                task_root=root/'runs'/task_id
                task={'index':len(tasks),'task_id':task_id,'panel':panel,'depth':float(depth),'arm':arm,
                    'datasets':names,'dataset_ids':[encoding[n] for n in names],'alpha':float(gen['nb2_alpha']),
                    'root':str(task_root),'config':str(task_root/'config.yaml'),
                    'command':['python','-u',str(ROOT/'main_ribounmix_synthetic.py'),f'--config-path={task_root}',
                        '--config-name=config',f'hydra.run.dir={task_root / "hydra"}','hydra.job.chdir=false']}
                configs[task_id]=make_config(base,d,root,task,datasets);tasks.append(task)
    print(f"{len(tasks)} fits; {dict((k,len(v)) for k,v in folds.items())}; every fit uses at least two datasets")
    for t in tasks:print(f"[{t['index']:02d}] {t['panel']} | depth={t['depth']} | {t['arm']} | D={len(t['datasets'])}")
    if dry_run:return {'tasks':tasks,'split_sizes':{k:len(v) for k,v in folds.items()}}
    root.parent.mkdir(parents=True,exist_ok=True)
    with (root.parent/f'.{root.name}.prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if root.exists():raise FileExistsError(root)
        with tempfile.TemporaryDirectory(prefix=f'.{root.name}.prepare-',dir=root.parent) as temp:
            stage=Path(temp)
            inputs_to_hash=[design_path,capture/'manifest.json',capture/'design.yaml',capture/'bias_profile/coefficients.json',
                resolve(gen['inputs']['kinetics']),*list(p for k,p in inputs.items() if k!='capture_root')]
            for k,v in base['paths']['encodings'].items():
                if k!='datasets':inputs_to_hash.append(resolve(v))
            input_hashes={str(p):file_hash(p) for p in inputs_to_hash}
            for key in ('kinetics','sequences'):
                source=resolve(gen['inputs'][key])
                if file_hash(source)!=m['source_sha256'][key]:raise ValueError(f'Capture source changed: {key}')
            genes,test_codons=trim_sequences(inputs['sequences'],inputs['gene_map'],K,folds,base,
                stage/'sequences.parquet',int(d['max_cds_codons']))
            split={'manifest_version':1,'study_id':d['study_id'],
                'panels':{t['task_id']:t['datasets'] for t in tasks},
                'panel_train_eligible_ids':{t['task_id']:folds['train'] for t in tasks},
                'common_validation_ids':folds['validation'],'common_test_ids':folds['test'],
                'fold_id_hashes':{k:transcript_id_hash(v) for k,v in folds.items()}}
            write_json(stage/'transcript_split_manifest.json',split)
            (stage/'dataset_encoding.yaml').write_text(yaml.safe_dump(encoding,sort_keys=False))
            diagnostics={}
            for depth in d['depths']:
                dn=depth_name(depth)
                for name in datasets:
                    rel=f'{dn}/{name}_psite_counts_{dn}.parquet';source=capture/rel
                    if file_hash(source)!=m['output_sha256'][rel]:raise ValueError(f'Generated counts changed: {rel}')
                    input_hashes[str(source)]=m['output_sha256'][rel]
                    diagnostics[f'{dn}/{name}']=convert_counts(source,stage/'data'/dn/f'{name}.parquet',ids,K)
                print(f'Converted saved counts at depth {depth}; no resampling',flush=True)
            oracle_rows={p:[] for p in panels};codon_encoding=yaml.safe_load(resolve(base['paths']['encodings']['codon']).read_text())
            for tid in folds['test']:
                k=mean_one(K[tid]);features=fragment_features(test_codons[tid],gen)
                expected={'artificial_ground_truth':k}
                for mechanism in gen['mechanisms']:
                    shapes=mean_one(k*capture_effects(features,mechanism,gen,coeff)[0])
                    for lib,h in zip(gen['libraries'],shapes,strict=True):expected[f"artificial_{mechanism['name']}_{lib['name']}"]=h
                for panel,names in panels.items():
                    h=np.stack([expected[n] for n in names]);logs=np.log(h).mean(0);H=mean_one(np.exp(logs-logs.max()))
                    oracle_rows[panel].append({'transcript_id':tid,'gene_id':genes[tid],
                        'codon_ids':[codon_encoding[c] for c in test_codons[tid]],'K':k.tolist(),
                        'H':H.tolist(),'expected_shapes':h.tolist()})
            (stage/'oracles').mkdir()
            for p,rows in oracle_rows.items():pq.write_table(pa.Table.from_pylist(rows,schema=ORACLE_SCHEMA),stage/'oracles'/f'{p}.parquet',compression='zstd')
            audit=model_preflight(configs,encoding)
            write_json(stage/'initialization_audit.json',audit)
            for t in tasks:
                cfg_path=stage/Path(t['config']).relative_to(root);cfg_path.parent.mkdir(parents=True)
                cfg_path.write_text(yaml.safe_dump(configs[t['task_id']],sort_keys=False))
            code_paths=[Path(__file__),ROOT/'main_ribounmix_synthetic.py',ROOT/'main_ribounmix_multidataset.py',
                ROOT/'run_synthetic_capture_bias.py',ROOT/'analyses/analyze_synthetic_capture_pooling.py']
            for folder in ('Models','Dataloaders','Utils'):code_paths.extend(sorted((ROOT/folder).rglob('*.py')))
            p={'study_id':d['study_id'],'prepared_at':datetime.now(timezone.utc).isoformat(),'output_root':str(root),
                'design':d,'tasks':tasks,'smoke_only':smoke_transcripts is not None,'smoke_transcripts':smoke_transcripts,
                'panels':panels,'encoding':encoding,'split_sizes':{k:len(v) for k,v in folds.items()},
                'input_sha256':input_hashes,'code_sha256':{str(x.relative_to(ROOT)):file_hash(x) for x in code_paths},
                'prepared_sha256':{str(x.relative_to(stage)):file_hash(x) for x in sorted(stage.rglob('*')) if x.is_file()},
                'count_conversion_checks':diagnostics,'alpha':float(gen['nb2_alpha']),
                'selection_metric':d['selection_metric'],'support':'Exact existing K positions; omitted final CDS entry; no appended zero stop',
                'limitations':['Constructed capture coefficients; not empirically calibrated.',
                    'Shared capture bias survives in H; recovering H does not establish K recovery.',
                    'One initialization and one saved count realization; no across-seed inference.',
                    'Gene-disjoint original IDs; cross-gene homology not excluded.']}
            write_json(stage/'experiment_manifest.json',p)
            stage.rename(root)
    print(f'Prepared campaign: {root}');return p


def export_shared(prediction, output, ids, task, oracle_path):
    rows=pq.read_table(prediction,columns=['transcript_id','dataset_id','length','mask','codon_ids','L_bio','gamma']).to_pylist()
    expected=set(ids);grouped=defaultdict(dict)
    oracle={r['transcript_id']:r for r in pq.read_table(oracle_path,columns=['transcript_id','codon_ids']).to_pylist()}
    for r in rows:
        tid=r['transcript_id'];d=int(r['dataset_id'])
        if tid not in expected or d not in task['dataset_ids'] or d in grouped[tid]:raise ValueError('Unexpected/duplicate test row')
        grouped[tid][d]=r
    if set(grouped)!=expected:raise ValueError('Test export misses saved IDs')
    result=[]
    for tid in ids:
        group=grouped[tid]
        if set(group)!=set(task['dataset_ids']):raise ValueError('Missing dataset prediction')
        first=group[task['dataset_ids'][0]];values=np.asarray(first['L_bio']);n=first['length']
        if values.shape!=(n,) or not np.isfinite(values).all() or np.any(values<=0) or abs(values.mean()-1)>2e-4:
            raise ValueError('Invalid shared profile')
        for r in group.values():
            if r['length']!=n or r['mask']!=[True]*n or r['codon_ids']!=oracle[tid]['codon_ids']:
                raise ValueError('Test prediction coordinates differ from exact K support')
            if not np.allclose(r['L_bio'],values,atol=1e-6,rtol=1e-6):raise ValueError('L depends on dataset at inference')
            if task['arm']=='gamma_unity' and not np.array_equal(r['gamma'],np.ones(n)):raise ValueError('Test gamma is not one')
        result.append({'transcript_id':tid,'codon_ids':first['codon_ids'],'L_t':values.tolist(),'run_id':task['task_id']})
    pq.write_table(pa.Table.from_pylist(result),output,compression='zstd')
    return len(result)


def run_task(root,index,*,resume=False):
    plan=read_json(root/'experiment_manifest.json')
    if plan['smoke_only']:raise ValueError('Smoke artifacts cannot be used for scientific GPU training')
    if not 0<=index<len(plan['tasks']):raise ValueError('Task index outside prepared plan')
    task=plan['tasks'][index];verify_prepared(root,task);folder=Path(task['root'])
    with (folder/'execution.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status_path=folder/'execution_status.json';previous=read_json(status_path) if status_path.exists() else None
        identity=file_hash(root/'experiment_manifest.json')
        if previous and previous.get('experiment_manifest_sha256')!=identity:raise ValueError('Task status belongs to a different plan')
        if previous and previous['status']=='complete':
            if not resume:raise FileExistsError('Completed fit; use --resume-task to verify and skip')
            for p,h in previous['output_sha256'].items():
                if file_hash(Path(p))!=h:raise ValueError(f'Completed output changed: {p}')
            print(f"[skip complete] {task['task_id']}");return
        checkpoints=list((folder/'checkpoints').rglob('*.ckpt'))
        if (previous or checkpoints) and not resume:raise FileExistsError('Use --resume-task for an attempted fit')
        last=list((folder/'checkpoints').rglob('last.ckpt'))
        if resume and (previous or checkpoints) and len(last)!=1:raise ValueError('Exact resume requires one full-state last.ckpt')
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise ValueError('Expose exactly one CUDA GPU per fit')
        if not torch.cuda.is_bf16_supported():raise ValueError('The prepared BF16 configuration needs GPU support')
        command=[sys.executable,*task['command'][1:]]
        if last:
            payload=torch.load(last[0],map_location='cpu',weights_only=False)
            if not payload.get('optimizer_states') or not payload.get('lr_schedulers'):raise ValueError('Weights-only resume is forbidden')
            del payload
            command+=['experiment.from_checkpoint=true','experiment.resume_training_state=true',
                f'experiment.resume_checkpoint_path={last[0]}','experiment.allow_weights_only_resume=false']
        attempt=1 if previous is None else previous['attempt_index']+1;log=folder/f'train_attempt_{attempt:02d}.log'
        state={'status':'running','task_id':task['task_id'],'attempt_index':attempt,'command':command,
            'experiment_manifest_sha256':identity,'started_at':datetime.now(timezone.utc).isoformat(),'log_path':str(log)}
        write_json(status_path,state)
        child=None
        def interrupt(signum,frame):raise KeyboardInterrupt(f'Interrupted by signal {signum}')
        old=signal.signal(signal.SIGTERM,interrupt)
        try:
            with log.open('w') as stream:
                child=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                code=child.wait()
            state['exit_code']=code
            pattern='val-nb-*.ckpt' if plan['selection_metric']=='val_nb_nll_raw' else 'val-loss-*.ckpt'
            best=list((folder/'checkpoints').rglob(pattern))
            predictions=list((folder/'predictions').rglob('predictions_main_test_best_val_loss_*.parquet'))
            if code or len(best)!=1 or len(predictions)!=1:raise RuntimeError(f'Training/export failed; inspect {log}')
            shared=folder/'common_test_L_profiles.parquet';test_ids=read_json(root/'transcript_split_manifest.json')['common_test_ids']
            export_shared(predictions[0],shared,test_ids,task,root/'oracles'/f"{task['panel']}.parquet")
            state.update(status='complete',best_val_checkpoint=str(best[0]),test_count_predictions=str(predictions[0]),
                common_test_L_profiles=str(shared),output_sha256={str(p):file_hash(p) for p in [best[0],predictions[0],shared]})
        except BaseException as exc:
            if child is not None and child.poll() is None:
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
            state.update(status='failed_or_interrupted',error=str(exc));raise
        finally:
            signal.signal(signal.SIGTERM,old);state['ended_at']=datetime.now(timezone.utc).isoformat();write_json(status_path,state)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--design',type=Path,default=DEFAULT_DESIGN)
    p.add_argument('--output-root',type=Path,default=DEFAULT_OUTPUT)
    p.add_argument('--panels',help='Comma-separated mechanism names, all_sixteen, or all_seventeen_with_control')
    p.add_argument('--depths',help='Comma-separated prepared depths, e.g. 2 or 0.25,2,20')
    p.add_argument('--arms',help='Comma-separated full_normalized,gamma_unity,full_original')
    p.add_argument('--smoke-transcripts',type=int,help='CPU preparation check only; cannot train')
    a=p.add_mutually_exclusive_group(required=True)
    a.add_argument('--dry-run',action='store_true');a.add_argument('--prepare',action='store_true')
    a.add_argument('--run-task',type=int);a.add_argument('--resume-task',type=int);a.add_argument('--status',action='store_true')
    args=p.parse_args(argv);root=args.output_root.expanduser().resolve()
    if args.status:
        plan=read_json(root/'experiment_manifest.json')
        for t in plan['tasks']:
            path=Path(t['root'])/'execution_status.json';s=read_json(path)['status'] if path.exists() else 'not_started'
            print(f"{t['index']:02d} {s:22s} D={len(t['datasets'])} {t['task_id']}")
    elif args.run_task is not None or args.resume_task is not None:
        if any(v is not None for v in (args.panels,args.depths,args.arms,args.smoke_transcripts)):p.error('Task execution uses the frozen preparation settings')
        run_task(root,args.run_task if args.run_task is not None else args.resume_task,resume=args.resume_task is not None)
    else:
        prepare(args.design.resolve(),root,panels=args.panels.split(',') if args.panels else None,
            depths=list(map(float,args.depths.split(','))) if args.depths else None,
            arms=args.arms.split(',') if args.arms else None,smoke_transcripts=args.smoke_transcripts,dry_run=args.dry_run)
    return 0


if __name__=='__main__':raise SystemExit(main())
