#!/usr/bin/env python3
"""Two bounded CDS-only controls. Historical models/data are never modified.

prepare writes NEW integer NB2 counts and oracle generation diagnostics.
train reads only CDS and K labels (supervised exception) OR new count targets.
The count model never receives q, capture, K, or the constructed row scale.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime, timezone
import json
import os
import shutil
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.nn.utils.rnn import pack_sequence
import lightning as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, Timer
from lightning.pytorch.loggers import CSVLogger
import yaml
from analyses.ribounmix_v2_feasibility_common import context, oracle_rows, digest
from Models.RiboUnmixModel.SharedProfileModel import SharedProfileModel
from Models.RiboUnmixv2Model import RiboUnmixv2Model
from Models.RiboUnmixv2LightningModule import RiboUnmixv2LightningModule
from Models.utils.stable_numerics import masked_logmeanexp
from Utils.synthetic_capture_features import stable_seed
from run_synthetic_tasep_capture_bias import generating_means, sample_counts

def write_json(path: Path,value: dict) -> None:
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def prepare(ctx: dict, out: Path) -> None:
    """Generate expected-total-matched counts; store float64 audit separately."""
    target=out/'controls_data'; target.mkdir(parents=True,exist_ok=False)
    ids=set().union(*map(set,ctx['folds'].values()))
    schema=pa.schema([('transcript_id',pa.string()),('counts',pa.list_(pa.list_(pa.list_(pa.int32()))))])
    records=[]; pending=[]; seen=set(); addresses=set()
    with pq.ParquetWriter(target/'unbiased_counts.parquet',schema,compression='zstd') as w:
        for row in oracle_rows(ctx,ids):
            tid,q,c,mask=row['transcript_id'],row['q'],row['capture'],row['mask']
            assert tid not in seen; seen.add(tid)
            counts=[]
            for d,name in enumerate(ctx['names']):
                original=generating_means(q,c[d],20,[1.,1.])
                scale=original[:,mask].mean(1)
                # The average is on the common interior mask, not full CDS.
                unbiased=scale[:,None]*q/q[:,mask].mean(1,keepdims=True)
                replicas=[]
                for r in range(2):
                    seed=stable_seed(ctx['cfg']['controls']['unbiased_counts']['count_seed'],
                        ctx['cfg']['study_id'],'unbiased_NB_counts',tid,name,r)
                    assert seed not in addresses; addresses.add(seed)
                    y=sample_counts(unbiased[r],.1,seed)
                    replicas.append(y.tolist())
                    records.append(dict(transcript_id=tid,dataset=name,replica=r,seed=str(seed),
                        original_expected_total=float(original[r,mask].sum()),
                        new_expected_total=float(unbiased[r,mask].sum()),
                        relative_total_residual=float(abs(unbiased[r,mask].sum()/original[r,mask].sum()-1)),
                        observed_total=int(y[mask].sum())))
                counts.append(replicas)
            pending.append(dict(transcript_id=tid,counts=counts))
            if len(pending)==16:
                w.write_table(pa.Table.from_pylist(pending,schema=schema));pending=[]
            if len(seen)%1000==0: print('Prepared unbiased counts',len(seen),flush=True)
        if pending:w.write_table(pa.Table.from_pylist(pending,schema=schema))
    assert seen==ids
    df=pd.DataFrame(records);df.to_parquet(target/'generation_audit.parquet',index=False)
    assert df.relative_total_residual.max()<1e-12
    write_json(target/'manifest.json',dict(transcripts=len(seen),rows=len(df),alpha=.1,
        convention='lambda_new=mean_mask(lambda_original)*q/mean_mask(q)',
        rng='NumPy PCG64; existing sample_counts; SHA256 stable_seed per transcript/dataset/replica',
        count_seed=ctx['cfg']['controls']['unbiased_counts']['count_seed'],
        count_sha256=digest(target/'unbiased_counts.parquet'),
        max_relative_total_residual=float(df.relative_total_residual.max())))

def encodings(ctx:dict) -> dict:
    cfg=yaml.safe_load((ctx['snapshot']/'runs'/ctx['tasks']['predicted_unity']['task_id']/'config.yaml').read_text())
    return {k:yaml.safe_load((ROOT/'Datasets/encodings'/Path(v).name).read_text())
            for k,v in cfg['paths']['encodings'].items() if k!='datasets'}

def sequence_lookup(enc: dict) -> torch.Tensor:
    """Exactly the legacy 97-d base representation, all derived from codons."""
    table=np.empty((64,97),np.float32)
    for codon,cid in enc['codon'].items():
        table[cid]=np.concatenate([*(np.asarray(enc['nt'][b]) for b in codon),
            np.eye(64)[cid],np.eye(len(enc['aa']))[enc['aa'][enc['codon_to_aa'][codon]]]])
    return torch.from_numpy(table)

class ControlData:
    """No synthetic truth is loaded by the unbiased-count training branch."""
    def __init__(self,ctx:dict,out:Path,kind:str):
        self.ctx,self.kind=ctx,kind; enc=encodings(ctx);self.lookup=sequence_lookup(enc)
        self.seq={r['transcript_id']:torch.tensor([enc['codon'][c] for c in r['codons']],dtype=torch.long)
                  for r in pq.read_table(ctx['snapshot']/'sequences.parquet',columns=['transcript_id','codons']).to_pylist()}
        self.labels={}
        path=(ROOT/ctx['cfg']['capture']/'artificial_ground_truth_kinetics_target_mean_one.parquet'
              if kind=='supervised_K' else out/'controls_data/unbiased_counts.parquet')
        # Test labels are deliberately excluded from both control trainers.
        allowed=set(ctx['folds']['train'])|set(ctx['folds']['validation'])
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
            for r in batch.to_pylist():
                if r['transcript_id'] in allowed:
                    self.labels[r['transcript_id']]=torch.tensor(r['rib_profile'] if kind=='supervised_K' else r['counts'],dtype=torch.float32)
        self.dataset_ids=torch.tensor([ctx['encoding'][n] for n in ctx['names']],dtype=torch.long)
    def collate(self,ids:list[str]) -> dict:
        # Return compact sequences; construct dense one-hots per execution chunk.
        return {'ids':ids,'codons':[self.seq[t] for t in ids],
                'labels':[self.labels[t] for t in ids]}
    def loader(self,fold:str):
        return torch.utils.data.DataLoader(self.ctx['folds'][fold],batch_size=32,shuffle=fold=='train',
            num_workers=0,collate_fn=self.collate,generator=torch.Generator().manual_seed(42))

class ControlModule(pl.LightningModule):
    """Same shared GRU and v2 NB objective, with exact logical-batch accumulation."""
    def __init__(self,ctx:dict,kind:str,lookup:torch.Tensor):
        super().__init__();self.ctx,self.kind=ctx,kind;self.automatic_optimization=False
        cfg=yaml.safe_load((ctx['snapshot']/'runs'/ctx['tasks']['predicted_unity']['task_id']/'config.yaml').read_text())
        self.cfg=cfg; self.register_buffer('lookup',lookup)
        self.register_buffer('dataset_ids',torch.tensor([ctx['encoding'][n] for n in ctx['names']]))
        enc=encodings(ctx)
        if kind=='supervised_K':self.net=SharedProfileModel(cfg['model']['biological_params'])
        else:
            model=RiboUnmixv2Model(cfg['model'],selected_dataset_names=ctx['names'],
                selected_dataset_ids=self.dataset_ids.tolist(),reference_dataset_names=ctx['names'],
                reference_dataset_ids=self.dataset_ids.tolist(),reference_dataset_quality_weights=[1.]*16,
                nt_encoding=enc['nt'],codon_encoding=enc['codon'],codon_to_aa_encoding=enc['codon_to_aa'],aa_encoding=enc['aa'])
            run_cfg=copy.deepcopy(cfg);run_cfg['training']['execution_microbatching']['enabled']=False
            self.net=RiboUnmixv2LightningModule(model,run_cfg,lambda x:x)
        self.save_hyperparameters({'control':kind,'design':ctx['cfg'],'frozen_parent_config':cfg})
    def transfer_batch_to_device(self,batch,device,dataloader_idx):
        return batch  # Transfer only each chunk; do not hold the logical batch on GPU.
    def chunks(self,batch:dict):
        current=[];maximum=0;opts=self.ctx['cfg']['training']
        for j,c in enumerate(batch['codons']):
            candidate=max(maximum,len(c))
            if current and (candidate*(len(current)+1)>opts['max_unique_tokens_per_forward'] or len(current)>=opts['max_groups_per_forward']):
                yield current;current=[];maximum=0
            current.append(j);maximum=max(maximum,len(c))
        if current:yield current
    def evaluate_chunk(self,batch:dict,idx:list[int],*,labels:bool=True):
        codons=[batch['codons'][j].to(self.device) for j in idx];lengths=[len(c) for c in codons]
        n=max(lengths);G=len(idx)
        seqmask=torch.arange(n,device=self.device)[None,:]<torch.tensor(lengths,device=self.device)[:,None]
        domain=seqmask.clone();domain[:,:5]=False
        for k,length in enumerate(lengths):domain[k,length-6:]=False
        packed=pack_sequence([self.lookup[c] for c in codons],enforce_sorted=False)
        if self.kind=='supervised_K':
            logL=self.net(packed,seqmask)['log_L_bio']
            logL=logL-masked_logmeanexp(logL,domain);L=logL.exp()
            if not labels:return L,domain
            losses=[]
            for k,j in enumerate(idx):
                y=batch['labels'][j].to(self.device);m=domain[k,:len(y)]
                target=y[m]/y[m].mean();losses.append((L[k,:len(y)][m]-target).square().mean())
            return torch.stack(losses).mean(),L,domain
        D=16;groups=torch.arange(G,device=self.device).repeat_interleave(D)
        cm=torch.zeros(G,n,dtype=torch.long,device=self.device)
        for k,c in enumerate(codons):cm[k,:len(c)]=c
        kwargs=dict(x_packed=packed,mask=seqmask.repeat_interleave(D,0),
            profile_mask=domain.repeat_interleave(D,0),codon_ids=cm.repeat_interleave(D,0),
            id_datasets=self.dataset_ids.repeat(G),transcript_group_index=groups,
            sample_ids=[batch['ids'][j] for j in idx for _ in range(D)],
            exposure=torch.full((G*D,1),20.,device=self.device))
        # Only CDS, dataset IDs, mask and the same global exposure as the parent.
        output=self.net.model(**kwargs)
        L=output[2]['L_bio'][::D]
        if not labels:return L,domain
        y=torch.zeros(G,D,2,n,device=self.device)
        for k,j in enumerate(idx):y[k,:,:,:lengths[k]]=batch['labels'][j].to(self.device)
        target_batch=dict(replica_profiles=y.reshape(G*D,2,n),replica_mask=torch.ones(G*D,2,dtype=torch.bool,device=self.device),
            transcript_group_index=groups,sample_weights=torch.ones(G*D,device=self.device))
        loss,_=self.net.objective(target_batch,output)
        return loss,L,domain
    def training_step(self,batch,batch_idx):
        opt=self.optimizers();opt.zero_grad();total=0.;G=len(batch['ids'])
        for idx in self.chunks(batch):
            loss,_,_=self.evaluate_chunk(batch,idx);fraction=len(idx)/G
            self.manual_backward(loss*fraction);total+=float(loss.detach())*fraction
        self.clip_gradients(opt,gradient_clip_val=1.,gradient_clip_algorithm='norm');opt.step()
        self.log('train_objective',total,on_step=False,on_epoch=True,batch_size=G)
    def validation_step(self,batch,batch_idx):
        value=0.;G=len(batch['ids'])
        for idx in self.chunks(batch):
            loss,_,_=self.evaluate_chunk(batch,idx);value+=loss.detach()*len(idx)/G
        self.log('val_objective',value,on_epoch=True,batch_size=G)
    def on_validation_epoch_end(self):
        if not self.trainer.sanity_checking:
            val=self.trainer.callback_metrics['val_objective'];self.lr_schedulers().step(val)
            print(f'[{self.kind}] epoch={self.current_epoch} val={float(val):.9f}',flush=True)
    def configure_optimizers(self):
        if self.kind=='supervised_K':
            opt=torch.optim.AdamW(self.net.parameters(),lr=self.cfg['optim']['lr_biological'],weight_decay=self.cfg['optim']['weight_decay_bio'])
            s=self.cfg['optim']['scheduler']
            scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=s['factor'],patience=s['patience'],min_lr=s['min_lr'])
        else:
            result=self.net.configure_optimizers();opt=result['optimizer'];scheduler=result['lr_scheduler']['scheduler']
        return {'optimizer':opt,'lr_scheduler':{'scheduler':scheduler,'monitor':'val_objective'}}

def train(ctx:dict,out:Path,kind:str,*,resume:bool=False) -> None:
    folder=out/'controls'/kind;folder.mkdir(parents=True,exist_ok=resume)
    resume_path=folder/'checkpoints/last.ckpt' if resume else None
    if resume and (not resume_path.is_file() or (folder/'training_summary.json').exists()):
        raise ValueError('Resume requires an unfinished control and its last checkpoint')
    start=time.monotonic();pl.seed_everything(42,workers=True)
    torch.set_num_threads(ctx['cfg']['training']['threads'])
    data=ControlData(ctx,out,kind);module=ControlModule(ctx,kind,data.lookup)
    cfg={'control':kind,'design':ctx['cfg'],'parent':module.cfg,'inputs':'CDS only; categorical IDs for count amplitude; labels never forward inputs'}
    if resume:
        assert yaml.safe_load((folder/'config.yaml').read_text())==cfg
        archive=folder/'interruptions'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        archive.mkdir(parents=True,exist_ok=False)
        for p in (folder/'checkpoints').glob('*.ckpt'):shutil.copy2(p,archive/p.name)
        if (folder/'logs').exists():shutil.copytree(folder/'logs',archive/'logs')
        write_json(archive/'resume.json',dict(checkpoint_sha256=digest(resume_path),
            note='Same fit resumed after session interruption; optimizer, scheduler, stopping and Timer state restored. Dropout RNG is reseeded: not bitwise-equivalent uninterrupted training.'))
    else:
        (folder/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    checkpoint=ModelCheckpoint(dirpath=folder/'checkpoints',filename='best-{epoch:03d}-{val_objective:.7f}',monitor='val_objective',mode='min',save_last=True,save_top_k=1)
    opts=ctx['cfg']['training'];timer=Timer(duration=dict(seconds=opts['max_seconds_per_control']))
    trainer=pl.Trainer(accelerator='gpu',devices=1,precision=opts['precision'],max_epochs=opts['max_epochs'],
        num_sanity_val_steps=1,enable_progress_bar=False,log_every_n_steps=50,
        callbacks=[checkpoint,EarlyStopping(monitor='val_objective',mode='min',patience=opts['early_stopping_patience']),timer],
        logger=CSVLogger(str(folder/'logs'),name='control',version=''),enable_model_summary=False)
    train_loader=data.loader('train')
    if resume:
        prior=torch.load(resume_path,map_location='cpu',weights_only=False)
        # Restore the epoch-addressed permutation stream without training on it.
        for _ in range(int(prior['epoch'])+1):
            for _batch in train_loader:pass
    trainer.fit(module,train_dataloaders=train_loader,val_dataloaders=data.loader('validation'),
                ckpt_path=str(resume_path) if resume else None)
    assert checkpoint.best_model_path
    # Evaluation is after validation-based selection. No test labels loaded here.
    state=torch.load(checkpoint.best_model_path,map_location='cpu',weights_only=False)
    module.load_state_dict(state['state_dict']);module.to('cuda');module.eval()
    rows=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for fold in ('validation','test'):
            ids=ctx['folds'][fold]
            for begin in range(0,len(ids),32):
                current=ids[begin:begin+32];batch={'ids':current,'codons':[data.seq[t] for t in current]}
                for idx in module.chunks(batch):
                    L,mask=module.evaluate_chunk(batch,idx,labels=False)
                    for k,j in enumerate(idx):
                        n=len(batch['codons'][j]);rows.append(dict(transcript_id=current[j],fold=fold,L=L[k,:n].float().cpu().tolist()))
    pq.write_table(pa.Table.from_pylist(rows),folder/'predictions.parquet',compression='zstd')
    write_json(folder/'training_summary.json',dict(control=kind,selected_epoch=int(state['epoch']),
        completed_epoch=int(trainer.current_epoch),selected_validation=float(checkpoint.best_model_score),
        selected_checkpoint=checkpoint.best_model_path,selected_checkpoint_sha256=digest(Path(checkpoint.best_model_path)),
        runtime_seconds=time.monotonic()-start,wall_cap_seconds=opts['max_seconds_per_control'],
        accumulated_training_seconds=timer.time_elapsed('train'),resumed=resume,
        timer_exhausted=timer.time_elapsed('train')>=opts['max_seconds_per_control'],
        prediction_sha256=digest(folder/'predictions.parquet'),test_truth_used_for_selection=False))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['prepare','supervised_K','unbiased_counts'])
    p.add_argument('--resume',action='store_true',help='Resume the same interrupted control, without resetting its budget')
    args=p.parse_args();ctx=context();out=ROOT/ctx['cfg']['output'];out.mkdir(parents=True,exist_ok=True)
    if args.mode=='prepare':prepare(ctx,out)
    else:train(ctx,out,args.mode,resume=args.resume)

if __name__=='__main__':main()
