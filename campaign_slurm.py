#!/usr/bin/env python3
"""Leonardo submission adapter for immutable, already prepared campaign tasks.

No design builder is imported or invoked. Submission records are additional
execution provenance, not replacements for approved scientific manifests.
"""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import html
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parent
ACTIVE = {'PENDING','RUNNING','CONFIGURING','COMPLETING','SUSPENDED','REQUEUED','RESIZING'}
TERMINAL = {'COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','BOOT_FAIL','DEADLINE','REVOKED'}


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''): h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(stream.name, path)


def load_plan(root, approved_hash, approved_partition, cap):
    from Utils.reference_campaign import check_execution_gate
    from Utils.campaign_training import verify_campaign_execution
    manifest = read(root/'campaign_manifest.json')
    check_execution_gate(manifest, approved_plan_hash=approved_hash,
        approved_partition_manifest=approved_partition, max_new_trainings=cap,
        authorize_training=True)  # --submit is explicit authorization; dry-run never executes.
    plan = verify_campaign_execution(root, manifest)
    import csv
    with (root/'task_matrix.csv').open() as stream:
        ids = [row['task_id'] for row in csv.DictReader(stream)]
    if ids != [t['task_id'] for t in plan['execution_tasks']]:
        raise ValueError('Task matrix does not match immutable execution plan.')
    return manifest, plan


def choose(tasks, requested, cap):
    by_id = {t['task_id']: (i,t) for i,t in enumerate(tasks)}
    ids = requested.split(',') if requested else [t['task_id'] for t in tasks[:cap]]
    if len(ids) != len(set(ids)) or any(i not in by_id for i in ids):
        raise ValueError('Task IDs must be unique exact IDs from the frozen matrix.')
    if not 0 < len(ids) <= cap:
        raise ValueError('Selected task count exceeds the explicitly approved cap.')
    return [dict(global_index=by_id[i][0], task=by_id[i][1]) for i in ids]


def training_finished(state):
    """Successful process, or production's post-fit checkpoint-loading marker.

    The latter covers a crash during prediction after Trainer.fit returned.
    Never infer training completion from checkpoint existence or epoch number.
    """
    attempts=state.get('attempts',[])
    for attempt in reversed(attempts):
        if attempt.get('action')=='export_only': continue
        if attempt.get('exit_code')==0: return True
        path=attempt.get('log')
        if path and Path(path).is_file():
            with Path(path).open(errors='replace') as stream:
                return any(line.startswith('Loading best_val_loss checkpoint for prediction: ') for line in stream)
        return False
    return False


def scheduler_state(job):
    result = subprocess.run(['squeue','--noheader','--array','--jobs',job,'--format=%i|%T'],
                            check=True, capture_output=True, text=True)
    rows = [line.split('|') for line in result.stdout.splitlines() if '|' in line]
    states = [state.strip().split()[0] for identity,state in rows if identity.strip() == job]
    if not states:
        result = subprocess.run(['sacct','--noheader','--parsable2','--jobs',job,'--format=JobID%64,State%40'],
                                check=True,capture_output=True,text=True)
        states = [line.split('|')[1].split()[0].rstrip('+') for line in result.stdout.splitlines()
                  if line.split('|')[0].strip() == job]
    if len(states) != 1 or states[0] not in ACTIVE | TERMINAL:
        raise ValueError(f'Scheduler state unresolved for {job}; refusing a duplicate submission.')
    return states[0]


def reconcile(selected, submissions, resume, plan_hash=None):
    history = {}
    records=[(path,read(path)) for path in submissions.glob('*/submission.json')]
    for path,record in sorted(records,key=lambda item:item[1].get('created_ns',item[0].stat().st_mtime_ns)):
        if record.get('submission_uncertain'):
            raise ValueError(f'Uncertain prior sbatch result: {path}; reconcile with scheduler first.')
        if not record.get('smoke'):
            for row in record.get('workers', []): history[row['task_id']] = row['job_id']
    todo, dependencies, statuses = [], set(), []
    for row in selected:
        task = row['task']; state_path = Path(task['root'])/'execution_status.json'
        state = read(state_path) if state_path.exists() else {}
        if state and plan_hash is not None and state.get('plan_hash')!=plan_hash:
            raise ValueError(f'{task["task_id"]}: stale or incompatible recorded plan.')
        job = history.get(task['task_id'])
        # Scheduler wins over stale local status: do not duplicate a live job.
        if job and scheduler_state(job) in ACTIVE:
            dependencies.add(job)
            statuses.append(dict(task_id=task['task_id'], status='already_active', job_id=job)); continue
        if state.get('status') == 'completed_native_L_validated':
            validation=state['prediction_validation']
            for path_key,sha_key in [('prediction_path','prediction_sha256'),
                                    ('source_manifest','source_manifest_sha256'),('checkpoint_path','checkpoint_sha256')]:
                if digest(validation[path_key])!=validation[sha_key]:
                    raise ValueError(f'{task["task_id"]}: previously validated artifacts changed.')
            statuses.append(dict(task_id=task['task_id'], status='validated_skip')); continue
        if (state or job) and not resume:
            raise ValueError(f'{task["task_id"]}: prior attempt requires --resume.')
        row = dict(row)
        row['action'] = 'export' if training_finished(state) else 'train'
        todo.append(row)
    return todo, sorted(dependencies), statuses


def resource_args(args, analysis=False):
    if analysis:
        if not all((args.analysis_partition,args.analysis_cpus,args.analysis_mem,args.analysis_time)):
            raise ValueError('CPU analysis resources are not verified by GPU launchers: specify --analysis-partition, --analysis-cpus, --analysis-mem, --analysis-time (and QoS if needed).')
        values = ['--partition',args.analysis_partition,
                  '--cpus-per-task',str(args.analysis_cpus),'--mem',args.analysis_mem,'--time',args.analysis_time]
        if args.analysis_qos: values += ['--qos',args.analysis_qos]
    else:
        values = ['--partition',args.partition,
                  '--cpus-per-task',str(args.cpus),'--mem',args.mem,'--time',args.time,'--gres','gpu:1']
        if args.qos: values += ['--qos',args.qos]
    if args.account: values += ['--account',args.account]
    if args.exclude: values += ['--exclude',args.exclude]
    return ['--nodes','1','--ntasks','1',*values]


def batch_script(args, analysis=False):
    prefix='analyze' if analysis else 'run'
    suffix='_mapped_univie' if args.site=='univie' else ''
    return f'{prefix}_reproducibility_reference_campaign{suffix}.slurm'


def batch_script_path(args, analysis=False):
    script = Path(batch_script(args, analysis))
    return Path('analyses') / 'launchers' / script if analysis else script


def sbatch_command(args, mapping, sha, count, analysis=False, dependencies=()):
    script_path = ROOT / batch_script_path(args, analysis)
    cmd = ['sbatch','--parsable',*resource_args(args,analysis),'--chdir',str(ROOT),
        '--output',str(mapping.parent/'logs'/('%A_%a.out' if not analysis else 'analysis_%j.out')),
        '--error',str(mapping.parent/'logs'/('%A_%a.err' if not analysis else 'analysis_%j.err'))]
    if not analysis: cmd += ['--array',f'0-{count-1}%{args.max_concurrent}']
    if dependencies: cmd += ['--dependency','afterok:'+':'.join(dependencies)]
    return cmd + [str(script_path),str(ROOT),str(Path(sys.executable).absolute().parent.parent),str(mapping),sha]


def submit(args):
    root = args.campaign_root.resolve()
    manifest, plan = load_plan(root,args.approved_plan_hash,args.approved_partition_manifest,args.max_new_trainings)
    selected = choose(plan['execution_tasks'],args.task_ids,args.max_new_trainings)
    if args.max_concurrent < 1: raise ValueError('Concurrency must be positive.')
    if args.smoke and (len(selected)!=1 or args.with_analysis):
        raise ValueError('Smoke requires exactly one selected task and no scientific analysis.')
    if args.submit and str(root).startswith('/home/gabriele-martino/'):
        raise ValueError(f'Workstation campaign path cannot be submitted to {args.site}; no implicit relocation allowed.')
    import yaml
    for row in selected:
        cfg = yaml.safe_load(Path(row['task']['config']).read_text())
        if max(int(cfg['data'].get(k,0)) for k in ('num_workers','predict_num_workers')) > args.cpus:
            raise ValueError('Frozen loader workers exceed allocated CPUs; request more CPUs, do not change config.')
    submissions = root/'slurm_submissions'
    submissions.mkdir(exist_ok=True)
    # Prevent overlapping submission clients from allocating the same tasks.
    with (submissions/'submission.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        todo, dependencies, statuses = ( ([dict(selected[0],action='smoke')],[],[]) if args.smoke
                                       else reconcile(selected,submissions,args.resume,manifest['plan_hash']))
        folder = submissions/(time.strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8])
        mapping = folder/'mapping.json'
        payload = dict(site=args.site,campaign_root=str(root),plan_hash=manifest['plan_hash'],
            approved_partition_manifest=str(args.approved_partition_manifest.resolve()),
            max_new_trainings=args.max_new_trainings,resume=args.resume,authorize_training=bool(args.submit),
            selected=selected,workers=[dict(array_index=i,**row) for i,row in enumerate(todo)],
            planned_count=len(plan['execution_tasks']),smoke=args.smoke,
            infrastructure_sha256={str(ROOT/p):digest(ROOT/p) for p in ('campaign_slurm.py',
                batch_script_path(args),batch_script_path(args,True),
                *(['Utils/univie_campaign_environment.sh'] if args.site=='univie' else []))})
        if args.with_analysis: resource_args(args,True)
        print(json.dumps(dict(selected=[r['task']['task_id'] for r in selected],reconciled=statuses,
            resource_args=resource_args(args),smoke=args.smoke),indent=2))
        folder.mkdir(); (folder/'logs').mkdir()
        atomic_json(mapping,payload); sha=digest(mapping)
        if args.dry_run:
            if todo: print(shlex.join(sbatch_command(args,mapping,sha,len(todo))))
            if args.with_analysis: print(shlex.join(sbatch_command(args,mapping,sha,0,True,
                [*dependencies,*(['<returned-array-job-id>'] if todo else [])])))
            print('DRY RUN: no job submitted, no model launched.'); return 0
        record=dict(mapping=str(mapping),mapping_sha256=sha,workers=[],job_ids=[],statuses=statuses,
                    smoke=args.smoke,created_ns=time.time_ns())
        def send(command):
            print(shlex.join(command),flush=True)
            # Persist intention first; an ambiguous connection failure must not auto-retry.
            record.update(submission_uncertain=True,last_command=command); atomic_json(folder/'submission.json',record)
            result=subprocess.run(command,capture_output=True,text=True)
            if result.returncode:
                record['error']=result.stderr; atomic_json(folder/'submission.json',record)
                raise RuntimeError(f'sbatch failed ({result.returncode}): {result.stderr}')
            job=result.stdout.strip().split(';')[0]
            if not job.isdigit(): raise ValueError(f'Unrecognized sbatch response: {result.stdout!r}')
            record['job_ids'].append(job)
            return job
        if todo:
            job=send(sbatch_command(args,mapping,sha,len(todo)))
            record['workers']=[dict(task_id=r['task']['task_id'],job_id=f'{job}_{i}') for i,r in enumerate(todo)]
            record['submission_uncertain']=False
            atomic_json(folder/'submission.json',record); dependencies.append(job)
        if args.with_analysis:
            record['analysis_job_id']=send(sbatch_command(args,mapping,sha,0,True,dependencies))
            record['submission_uncertain']=False
            atomic_json(folder/'submission.json',record)
        print('Submitted job IDs:',','.join(record['job_ids']) or '(none: all selected tasks already complete/active)')
        if record['job_ids']:
            print('squeue -j '+','.join(record['job_ids']))
            print('sacct -j '+','.join(record['job_ids'])+' --format=JobID,State,ExitCode,Elapsed,AllocTRES')
        return 0


def verified_mapping(args):
    if digest(args.mapping)!=args.mapping_sha256: raise ValueError('Submission mapping changed.')
    mapping=read(args.mapping)
    for path,sha in mapping['infrastructure_sha256'].items():
        if digest(path)!=sha: raise ValueError(f'Submission infrastructure changed: {path}')
    root=Path(mapping['campaign_root'])
    _,plan=load_plan(root,mapping['plan_hash'],Path(mapping['approved_partition_manifest']),mapping['max_new_trainings'])
    for row in mapping['selected']:
        if row['task']!=plan['execution_tasks'][row['global_index']]: raise ValueError('Mapped task differs from frozen plan.')
    return mapping


def worker(args):
    mapping=verified_mapping(args)
    if not mapping['authorize_training']: raise ValueError('Dry-run mapping does not authorize execution; use --submit.')
    rows=mapping['workers']
    if not 0<=args.array_index<len(rows): raise ValueError('Array index outside immutable mapping.')
    row=rows[args.array_index]; task=row['task']
    import yaml
    import torch
    cfg=yaml.safe_load(Path(task['config']).read_text())
    if cfg['trainer']['devices'] != [0] or int(cfg['trainer'].get('num_nodes',1))!=1:
        raise ValueError('Prepared trainer must use logical device 0 and one node.')
    if int(os.environ.get('WORLD_SIZE','1'))!=1 or int(os.environ.get('SLURM_NTASKS','1'))!=1:
        raise ValueError('Campaign worker world size must be one.')
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1: raise ValueError('Worker needs exactly one visible GPU.')
    if 'bf16' in str(cfg['trainer'].get('precision','')) and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError('Frozen BF16 precision requires a native-BF16-capable GPU.')
    allocated=int(os.environ.get('SLURM_CPUS_PER_TASK','1'))
    if max(int(cfg['data'].get(k,0)) for k in ('num_workers','predict_num_workers'))>allocated:
        raise ValueError('Frozen data-loader workers exceed allocation.')
    metadata=dict(hostname=socket.gethostname(),task_id=task['task_id'],python=sys.executable,
        production_python=task['command'][0],
        plan_hash=mapping['plan_hash'],config_sha256=digest(task['config']),world_size=1,
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),gpu_name=torch.cuda.get_device_name(0),
        slurm={k:os.environ.get(k) for k in ('SLURM_JOB_ID','SLURM_ARRAY_JOB_ID','SLURM_ARRAY_TASK_ID',
               'SLURM_STEP_ID','SLURM_NTASKS','SLURM_CPUS_PER_TASK','SLURM_JOB_NODELIST')},action=row['action'])
    logroot=args.mapping.parent/'logs'
    atomic_json(logroot/f'worker_{args.array_index}_{uuid.uuid4().hex}.json',metadata)
    if mapping['smoke']:
        # Isolated infrastructure/GPU smoke, not a shortened scientific training.
        x=torch.arange(16,device='cuda',dtype=torch.float32,requires_grad=True)
        x.square().mean().backward(); torch.cuda.synchronize()
        if not torch.isfinite(x.grad).all(): raise ValueError('CUDA smoke gradients failed.')
        atomic_json(logroot/f'smoke_{args.array_index}.json',dict(metadata,passed=True)); return 0
    import Utils.campaign_training as training
    # Same single-task executor, with crash-safe per-task JSON persistence.
    training.write_json=atomic_json
    try:
        if row['action']=='export': return export_only(task,mapping['plan_hash'])
        state_path=Path(task['root'])/'execution_status.json'
        if mapping['resume'] and state_path.exists() and read(state_path).get('status')!='completed_native_L_validated':
            from resume_real_experiment_from_checkpoints import _select_resume_checkpoint
            checkpoint,_,_=_select_resume_checkpoint(Path(task['root']))
            if checkpoint is None or checkpoint.name!='last.ckpt':
                raise ValueError('Interrupted task has no compatible last-state checkpoint; refusing best-checkpoint or fresh fallback.')
        training.run_task(task,mapping['plan_hash'],resume=mapping['resume'])
        return 0
    except Exception as exc:
        print(f'{task["task_id"]}: {exc}',file=sys.stderr)
        state=read(Path(task['root'])/'execution_status.json') if (Path(task['root'])/'execution_status.json').exists() else {}
        code=state.get('attempts',[{}])[-1].get('exit_code',1) or 1
        if code<0: code=128-code
        raise ChildFailure(code)


class ChildFailure(Exception):
    def __init__(self,code): self.code=code


def export_only(task,plan_hash):
    """Only retry exports after a recorded successful production process."""
    from Utils.campaign_training import validate_predictions
    root=Path(task['root'])
    with (root/'execution.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=read(root/'execution_status.json')
        if state['plan_hash']!=plan_hash or not training_finished(state):
            raise ValueError('Export-only requires a proven successful training process under the same plan.')
        import torch
        import yaml
        from main_ribounmix_multidataset import find_prediction_checkpoint
        checkpoint=find_prediction_checkpoint(root/'checkpoints','best_val_loss')
        if checkpoint is None: raise ValueError('No best_val_loss checkpoint for export-only retry.')
        cfg=yaml.safe_load(Path(task['config']).read_text())
        payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if payload.get('hyper_parameters',{}).get('campaign_task_contract_sha256')!=cfg['orchestrator']['task_contract_sha256']:
            raise ValueError('Export checkpoint belongs to a different task/configuration.')
        del payload
        command=[*task['command'],'experiment.train=false','experiment.predict=true','experiment.from_checkpoint=true']
        number=len(state['attempts'])+1
        attempt=dict(number=number,action='export_only',command=command,started_unix=time.time())
        state['attempts'].append(attempt); state['status']='exporting'; atomic_json(root/'execution_status.json',state)
        with (root/f'attempt_{number:03d}_export.log').open('x') as log:
            result=subprocess.run(command,cwd=Path(command[2]).parent,stdout=log,stderr=subprocess.STDOUT)
        attempt.update(exit_code=result.returncode,ended_unix=time.time(),log=str(root/f'attempt_{number:03d}_export.log'))
        state['status']='failed'; atomic_json(root/'execution_status.json',state)
        if result.returncode: return result.returncode if result.returncode>0 else 128-result.returncode
        state['prediction_validation']=validate_predictions(task)
        state['status']='completed_native_L_validated'; atomic_json(root/'execution_status.json',state)
        return 0


def analyze(args):
    mapping=verified_mapping(args)
    if not mapping['authorize_training']: raise ValueError('Dry-run mapping is not an executed selection.')
    if mapping['smoke']: raise ValueError('Smoke allocation is not scientific analysis input.')
    from Utils.campaign_training import validate_predictions
    rows=[]
    for selected in mapping['selected']:
        task=selected['task']; state=read(Path(task['root'])/'execution_status.json')
        if state.get('status')!='completed_native_L_validated': raise ValueError(f'Incomplete prerequisite: {task["task_id"]}')
        validation=validate_predictions(task)
        if validation!=state['prediction_validation']: raise ValueError('Validated artifacts changed.')
        rows.append(dict(task_id=task['task_id'],**validation))
    out=args.mapping.parent/'analysis'; out.mkdir(exist_ok=True)
    atomic_json(out/'availability.json',dict(selected_count=len(rows),planned_count=mapping['planned_count'],
        all_campaign_trainings_complete=len(rows)==mapping['planned_count'],validated=rows,
        scope='Native L checks; complete factor and robustness analyses remain pending.'))
    matched_analysis(mapping,out)
    return 0


def matched_analysis(mapping,out):
    """Reuse existing per-seed matched analysis; never imply full campaign coverage."""
    import pandas as pd
    from analyses.analyze_real_panel_convergence import _locate_panel_prediction,_extract_panel_profiles
    from analyses.compare_real_panel_weighting import paired_rows,summarize,plot_comparison,plot_pairs,plot_paired_effects
    groups={}
    for row in mapping['selected']:
        task=row['task']
        if task['arm'] in ('equal','ranked'):
            groups.setdefault((task['partition'],task['training_seed']),[]).append(task)
    completed=[]
    for (partition,seed),tasks in groups.items():
        if len(tasks)!=8 or any(sum(t['arm']==arm for t in tasks)!=4 for arm in ('equal','ranked')): continue
        profiles={'equal':{},'ranked':{}}; ids=None
        for task in tasks:
            expected=sorted(read(Path(task['root'])/'split_manifest.json')['test_ids'])
            if ids is not None and ids!=expected: raise ValueError('Matched test IDs differ.')
            ids=expected; path,_,_=_locate_panel_prediction(Path(task['root']))
            profiles[task['arm']][task['panel']],_=_extract_panel_profiles(panel_name=task['panel'],
                run_identifier=task['task_id'],prediction_path=path,expected_ids=set(ids),mean_one_tolerance=1e-4)
        panels=sorted(profiles['equal'])
        if panels!=sorted(profiles['ranked']): raise ValueError('Matched panels differ.')
        values,sensitivity=paired_rows(profiles,ids,panels)
        analysis_seed=read(Path(mapping['campaign_root'])/'plan_definition.json')['seeds']['analysis']
        summary=summarize(values,ids,5000,analysis_seed)
        directory=out/f'{partition}_seed{seed}'; directory.mkdir(exist_ok=True)
        for name,table in [('metrics',values),('sensitivity',sensitivity),('summary',summary)]:
            table['partition']=partition; table['training_seed']=seed
            table.to_csv(directory/f'{name}.csv',index=False)
        plot_comparison(summary,directory,4,4); plot_pairs(summary,directory); plot_paired_effects(summary,directory)
        completed.append(f'{partition}, seed {seed}: matched equal/ranked, full CDS and interior-20')
    atomic_json(out/'analysis_scope.json',dict(completed=completed,
        pending=['cross-seed','gamma=1','shuffled','factor exports','peak/residual diagnostics'],
        inference='Conditional on fitted models; QC rank and reproducibility are not biological correctness.'))
    (out/'report.html').write_text('<html><body><h1>Partial campaign analysis</h1><pre>'+html.escape(json.dumps(read(out/'analysis_scope.json'),indent=2))+'</pre></body></html>')


def parser():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='stage',required=True)
    s=sub.add_parser('submit'); s.add_argument('--campaign-root',type=Path,required=True)
    s.add_argument('--site',choices=['leonardo','univie'],default='leonardo')
    mode=s.add_mutually_exclusive_group(required=True); mode.add_argument('--dry-run',action='store_true'); mode.add_argument('--submit',action='store_true')
    s.add_argument('--approved-plan-hash',default=os.environ.get('APPROVED_PLAN_HASH'))
    s.add_argument('--approved-partition-manifest',type=Path,default=os.environ.get('APPROVED_PARTITION_MANIFEST'))
    s.add_argument('--max-new-trainings',type=int,required=True)
    s.add_argument('--max-concurrent',type=int,default=4); s.add_argument('--task-ids'); s.add_argument('--resume',action='store_true')
    s.add_argument('--smoke',action='store_true',help='Isolated GPU/environment smoke only; never starts or shortens scientific training.')
    s.add_argument('--with-analysis',action='store_true')
    for name in ('account','partition','qos','exclude','mem','time'): s.add_argument('--'+name)
    s.add_argument('--cpus',type=int,default=8)
    for name in ('partition','qos','mem','time'): s.add_argument('--analysis-'+name)
    s.add_argument('--analysis-cpus',type=int)
    for stage in ('worker','analyze'):
        w=sub.add_parser(stage); w.add_argument('--mapping',type=Path,required=True); w.add_argument('--mapping-sha256',required=True)
        if stage=='worker': w.add_argument('--array-index',type=int,required=True)
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    if args.stage=='submit':
        site_defaults(args)
    try: return {'submit':submit,'worker':worker,'analyze':analyze}[args.stage](args)
    except ChildFailure as exc: return exc.code
    except (ValueError,RuntimeError,OSError,KeyError,subprocess.CalledProcessError) as exc:
        print(str(exc),file=sys.stderr); return 2


def site_defaults(args):
    """Infrastructure only. Scientific configurations remain immutable."""
    defaults=dict(mem='128G',time='4-00:00:00')
    if args.site=='leonardo':
        defaults.update(account='euhpc_d35_089',partition='boost_usr_prod',qos='boost_qos_lprod')
    else:
        # CPU defaults copied from the existing UNIVIE preparation batch file.
        defaults.update(partition='p_csunivie_gres',exclude='dgx1',
            analysis_partition='p_csunivie_gres',analysis_cpus=8,
            analysis_mem='128G',analysis_time='1-00:00:00')
    for key,value in defaults.items():
        if getattr(args,key) is None: setattr(args,key,value)


if __name__=='__main__': raise SystemExit(main())
