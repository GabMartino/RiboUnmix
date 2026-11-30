#!/usr/bin/env python3
"""Four synthetic biases on the EXISTING K; raw count Parquets only."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import uuid
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
import yaml
from Utils.synthetic_capture_features import capture_effects, fragment_features, make_coefficients, mean_one, sample_nb2, stable_seed

ROOT = Path(__file__).resolve().parent
DEFAULT_DESIGN = ROOT/"config/experiment_designs/synthetic_capture_bias.yaml"
DEFAULT_OUTPUT = ROOT/"Datasets/Synthetic_capture_data"
SCHEMA = pa.schema([("sample",pa.string()),("transcript_id",pa.string()),("rib_profile",pa.list_(pa.float64()))])


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n")


def depth_name(depth):
    return f"{format(depth,'.12g').replace('.','p')}_per_codon"


def load_design(path):
    d=yaml.safe_load(Path(path).read_text())
    if d["study_id"] != "synthetic_capture_on_existing_K_v1": raise ValueError("Unexpected study_id")
    if d["count_replicas"] != 2: raise ValueError("Exactly two replicas required")
    if not np.isfinite(d["nb2_alpha"]) or d["nb2_alpha"]<=0: raise ValueError("Positive finite alpha required")
    if not np.isfinite(d["strength"]) or d["strength"]<0: raise ValueError("Invalid strength")
    if len(d["libraries"]) != 4 or len({x['name'] for x in d['libraries']})!=4: raise ValueError("Four distinct libraries required")
    if len(d["mechanisms"]) != 4 or {x["kind"] for x in d["mechanisms"]}!={"end_motifs","variable_fragments","interactions","protocol_families"}: raise ValueError("Exactly the four proposals required")
    for x in d["libraries"]+d["mechanisms"]:
        if not x["name"] or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_" for c in x["name"]): raise ValueError("Unsafe name")
    if len({x['name'] for x in d['mechanisms']})!=4: raise ValueError("Repeated mechanism name")
    if d["motif_length"] not in (3,4): raise ValueError("Motifs must have 3 or 4 bases")
    pairs=d["candidate_boundaries"]
    if not pairs or len({tuple(p) for p in pairs})!=len(pairs): raise ValueError("Duplicate/empty boundary list")
    for p in pairs+[d["fixed_boundary"]]:
        if len(p)!=2 or any(not isinstance(x,int) or x<0 for x in p) or not 28<=sum(p)+3<=31: raise ValueError("Invalid 28..31-nt boundary")
    depths=d["reads_per_codon"]
    if not depths or len(set(depths))!=len(depths) or any(not np.isfinite(x) or x<=0 for x in depths): raise ValueError("Invalid depths")
    if not 0<d["feature_frequencies"]["a_first"]<1: raise ValueError("Invalid fixed feature frequency")
    r=d["retention"]
    if any(not isinstance(x,(float,int)) or not np.isfinite(x) for x in r.values()): raise ValueError("Invalid retention setting")
    if r["mixture_concentration"]<=0 or r["pair_rank"] not in (1,2): raise ValueError("Invalid mixture or interaction rank")
    if any(r[k]<0 for k in ("motif_sd","length_motif_sd","gc_sd","pair_sd","shared_strength","family_strength")): raise ValueError("Negative coefficient scale")
    if set(d["inputs"])!={"sequences","kinetics"}: raise ValueError("Only sequence and existing K inputs are needed")
    paths={k:(ROOT/Path(v)).resolve() for k,v in d["inputs"].items()}
    for p in paths.values():
        if not p.is_file(): raise FileNotFoundError(p)
    return d,paths


class CountWriter:
    """Build Arrow list columns from NumPy buffers, without per-count Python objects."""
    def __init__(self,path,metadata):
        path.parent.mkdir(parents=True,exist_ok=True)
        schema=SCHEMA.with_metadata({k:str(v).encode() for k,v in metadata.items()})
        self.writer=pq.ParquetWriter(path,schema,compression="zstd")
        self.schema=schema
        self.samples,self.ids,self.profiles=[],[],[]

    def add(self,tid,prefix,a,b):
        self.samples.extend([prefix+"_rep1",prefix+"_rep2","mean" if prefix=="gt" else prefix+"_mean"])
        self.ids.extend([tid]*3)
        self.profiles.extend([a,b,(a.astype(np.float64)+b)/2])

    def flush(self):
        if not self.ids:return
        offsets=np.cumsum([0]+[len(x) for x in self.profiles],dtype=np.int64)
        if offsets[-1]>np.iinfo(np.int32).max: raise OverflowError("Write batch too large")
        values=pa.array(np.concatenate(self.profiles),type=pa.float64())
        profiles=pa.ListArray.from_arrays(pa.array(offsets.astype(np.int32)),values)
        table=pa.Table.from_arrays([pa.array(self.samples),pa.array(self.ids),profiles],schema=self.schema)
        self.writer.write_table(table)
        self.samples.clear();self.ids.clear();self.profiles.clear()

    def close(self):
        self.flush();self.writer.close()


def load_K(path):
    data={}
    with pq.ParquetFile(path) as f:
        for batch in f.iter_batches(batch_size=128,columns=["transcript_id","rib_profile"],use_threads=False):
            for tid,profile in zip(batch.column(0),batch.column(1)):
                key=tid.as_py()
                if key in data: raise ValueError(f"Duplicate K: {key}")
                data[key]=profile.values.to_numpy(zero_copy_only=False)
    return data


def prepare(design_path=DEFAULT_DESIGN,output=DEFAULT_OUTPUT,limit=None,flush_transcripts=128):
    if flush_transcripts<1 or limit is not None and limit<1: raise ValueError("Invalid write batch or subset limit")
    output=Path(output).resolve();output.parent.mkdir(parents=True,exist_ok=True)
    with (output.parent/f".{output.name}.prepare.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if output.exists(): raise FileExistsError(f"Refusing to overwrite {output}")
        d,paths=load_design(design_path)
        sources={**paths,"design":Path(design_path).resolve(),"generator":Path(__file__).resolve(),"features":ROOT/"Utils/synthetic_capture_features.py"}
        hashes={k:file_hash(p) for k,p in sources.items()}
        stage=output.parent/f".{output.name}.preparing-{uuid.uuid4().hex[:10]}";stage.mkdir()
        writers={};start=time.monotonic()
        try:
            K=load_K(paths["kinetics"])
            selected=set(K) if limit is None else set(sorted(K)[:limit])
            coeff=make_coefficients(d,d["feature_frequencies"])
            (stage/"bias_profile").mkdir()
            write_json(stage/"bias_profile/coefficients.json",coeff)
            (stage/"design.yaml").write_text(Path(design_path).read_text())
            # Reuse the actual K file; no copied/recomputed biological target.
            (stage/paths["kinetics"].name).symlink_to(os.path.relpath(paths["kinetics"],output))
            datasets=[("artificial_ground_truth", "gt",None,None)]
            datasets += [(f"artificial_{m['name']}_{lib['name']}",f"{m['name']}_{lib['name']}",m,j)
                         for m in d["mechanisms"] for j,lib in enumerate(d["libraries"])]
            for C in d["reads_per_codon"]:
                dn=depth_name(C)
                for name,prefix,m,j in datasets:
                    writers[C,name]=CountWriter(stage/dn/f"{name}_psite_counts_{dn}.parquet",
                        {b"study_id":d["study_id"],b"biological_source":"existing K; no occupancy simulation",
                         b"reads_per_codon_per_replica":C,b"alpha":d["nb2_alpha"],b"positions":"same support as existing K; no appended stop",
                         b"consensus":"exact arithmetic mean; float64 storage"})
            totals,zeros=Counter(),Counter();seen=set();codon_count=0;special_terminals=[];internal_stops=0
            with pq.ParquetFile(paths["sequences"]) as f:
                for batch in f.iter_batches(batch_size=32,columns=["transcript_id","codons"],use_threads=False):
                    for row in batch.to_pylist():
                        tid=row["transcript_id"]
                        if tid not in selected:continue
                        if tid in seen: raise ValueError(f"Duplicate sequence: {tid}")
                        k=K.pop(tid);codons=row["codons"]
                        if len(codons)!=len(k)+1: raise ValueError(f"K/CDS support mismatch: {tid}")
                        if codons[-1] not in {"TAA","TAG","TGA"}:
                            if len(codons[-1]) not in (1,2) or set(codons[-1])-set("ACGT"): raise ValueError(f"Invalid terminal record: {tid}")
                            special_terminals.append({"transcript_id":tid,"omitted_terminal_fragment":codons[-1]})
                        codons=codons[:-1]
                        internal_stops+=int(any(c in {"TAA","TAG","TGA"} for c in codons))
                        features=fragment_features(codons,d)
                        h={m["name"]:mean_one(k*capture_effects(features,m,d,coeff)[0]) for m in d["mechanisms"]}
                        unbiased=mean_one(k)
                        for name,prefix,m,j in datasets:
                            shape=unbiased if m is None else h[m["name"]][j]
                            for C in d["reads_per_codon"]:
                                mu=C*shape
                                a,b=[sample_nb2(mu,d["nb2_alpha"],stable_seed(d["count_seed"],d["study_id"],name,d["strength"],C,tid,r)) for r in (0,1)]
                                writers[C,name].add(tid,prefix,a,b)
                                key=f"{depth_name(C)}/{name}"
                                totals[key]+=int(a.sum(dtype=np.int64)+b.sum(dtype=np.int64))
                                zeros[key]+=int(not (a.any() or b.any()))
                        seen.add(tid);codon_count+=len(k)
                        if len(seen)%flush_transcripts==0:
                            for w in writers.values():w.flush()
                        if len(seen)%1000==0:print(f"[capture/K] {len(seen):,}/{len(selected):,}",flush=True)
            if seen!=selected: raise ValueError(f"Missing sequence IDs: {sorted(selected-seen)[:5]}")
            for w in writers.values():w.close()
            writers.clear()
            if hashes!={k:file_hash(p) for k,p in sources.items()}: raise RuntimeError("Generation inputs changed")
            (stage/"README.txt").write_text("Four synthetic capture mechanisms applied directly to the existing K.\n"
                "See ../../Docs/TODO/RiboUnmix_synthetic_capture_data_manual.html.\n"
                "The K file is a relative symlink to ../Synthetic_data/; keep that source available.\n"
                "Depths are per dataset and per replica. Raw means retain fractional values.\n"
                "bias_profile/coefficients.json reconstructs biases; no full per-codon copies are stored.\n")
            outputs={str(p.relative_to(stage)):file_hash(p) for p in sorted(stage.rglob('*')) if p.is_file()}
            result={"complete":True,"study_id":d["study_id"],"created_at":datetime.now(timezone.utc).isoformat(),
                "runtime_seconds":time.monotonic()-start,"command":sys.argv,"transcripts":len(seen),"codon_positions":codon_count,
                "smoke_only":len(seen)<len(selected|set(K)),"datasets":[x[0] for x in datasets],"count_files":len(datasets)*len(d["reads_per_codon"]),
                "depths":d["reads_per_codon"],"observed_total_reads_two_replicas":dict(totals),"all_zero_pairs_retained":dict(zeros),
                "expected_reads_per_dataset_two_replicas":{depth_name(C):2*C*codon_count for C in d["reads_per_codon"]},
                "internal_stop_transcripts_retained":internal_stops,"partial_terminal_records":special_terminals,
                "source_paths":{k:str(p) for k,p in sources.items()},"source_sha256":hashes,"output_sha256":outputs,
                "software":{"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"pyarrow":pa.__version__,"yaml":yaml.__version__},
                "physical_bytes_excluding_K_link":sum(p.stat().st_size for p in stage.rglob('*') if p.is_file() and not p.is_symlink()),
                "limitations":["Constructed capture coefficients, not empirical efficiencies.","Existing K is used directly; TASEP occupancy and count trajectories are not reused.","Shared capture effects remain in the geometric reference.","No model training performed."]}
            write_json(stage/"manifest.json",result)
            stage.rename(output)
            print(f"[capture/K] Complete: {len(seen):,} transcripts, {result['count_files']} count files, {result['physical_bytes_excluding_K_link']/1e9:.3f} GB",flush=True)
            return result
        except BaseException as exc:
            for w in writers.values():
                try:w.close()
                except Exception:pass
            write_json(stage/"generation_failed.json",{"complete":False,"error":str(exc)})
            print(f"[capture/K] Incomplete stage: {stage}",file=sys.stderr)
            raise


def verify(root=DEFAULT_OUTPUT,check_sources=True):
    root=Path(root);m=json.loads((root/"manifest.json").read_text())
    if not m["complete"]:raise ValueError("Incomplete collection")
    for name,h in m["output_sha256"].items():
        if file_hash(root/name)!=h:raise ValueError(f"Changed output: {name}")
        if "_psite_counts_" in name:
            with pq.ParquetFile(root/name) as f:
                if f.metadata.num_rows!=3*m["transcripts"]:raise ValueError(f"Wrong row count: {name}")
    if check_sources:
        for name,path in m["source_paths"].items():
            if file_hash(path)!=m["source_sha256"][name]:raise ValueError(f"Changed source: {name}")
    print(f"[capture/K] Verified {m['count_files']} count tables and all recorded hashes",flush=True)
    return m


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","verify"])
    p.add_argument("--design",type=Path,default=DEFAULT_DESIGN)
    p.add_argument("--output-root",type=Path,default=DEFAULT_OUTPUT)
    p.add_argument("--max-transcripts",type=int)
    p.add_argument("--flush-transcripts",type=int,default=128)
    p.add_argument("--outputs-only",action="store_true")
    a=p.parse_args()
    if a.action=="prepare":
        if a.outputs_only:p.error("--outputs-only is for verify")
        prepare(a.design,a.output_root,a.max_transcripts,a.flush_transcripts)
    else:
        if a.max_transcripts is not None:p.error("--max-transcripts is for prepare")
        verify(a.output_root,not a.outputs_only)
