#!/usr/bin/env python3
"""Keep the same two controls alive across a UI timeout, then finalize evidence.

No new configuration or seed is tried. One recovery of a stopped, unfinished
control is allowed per supervisor execution. Existing processes are never killed.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analyses.ribounmix_v2_feasibility_common import settings

def active(kind: str) -> list[int]:
    result=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            args=(p/'cmdline').read_bytes().split(b'\0')
            if (str(ROOT)==os.readlink(p/'cwd') and kind.encode() in args and
                    any(a.endswith(b'/run_ribounmix_v2_feasibility_controls.py') for a in args)):
                result.append(int(p.name))
        except (OSError,PermissionError):continue
    return result

def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--detach',action='store_true')
    args=parser.parse_args();out=ROOT/settings()['output'];log=out/'supervisor.log'
    if args.detach:
        with log.open('a') as stream:
            p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve())],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        print(f'Supervisor PID {p.pid}; log {log}',flush=True)
        return
    import fcntl
    lock=(out/'supervisor.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    recovered=set();children={};started=time.monotonic()
    while True:
        status={}
        for kind in ('supervised_K','unbiased_counts'):
            folder=out/'controls'/kind
            if (folder/'training_summary.json').is_file():status[kind]='completed';continue
            if kind in children and children[kind].poll() is not None:
                raise RuntimeError(f'{kind}: recovery process exited without completion; inspect its log')
            pids=active(kind)
            if not pids:
                if kind in recovered:raise RuntimeError(f'{kind} stopped a second time; no automatic retry')
                recovered.add(kind)
                name='supervisor_resume_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.log'
                with (folder/name).open('w') as stream:
                    env=os.environ.copy();env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2')
                    child=subprocess.Popen([sys.executable,'-u','analyses/run_ribounmix_v2_feasibility_controls.py',kind,'--resume'],
                        cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                children[kind]=child;pids=[child.pid]
            status[kind]={'active_pids':pids}
        print(datetime.now(timezone.utc).isoformat(),json.dumps(status),flush=True)
        (out/'supervisor_status.json').write_text(json.dumps(status,indent=2)+'\n')
        if all(value=='completed' for value in status.values()):break
        if time.monotonic()-started>6*3600:raise TimeoutError('Supervisor limit reached; controls are not stopped')
        time.sleep(30)
    for script in ('analyses/report_ribounmix_v2_cds_feasibility.py',
                   'analyses/verify_ribounmix_v2_cds_feasibility.py',
                   'analyses/report_ribounmix_v2_cds_feasibility.py'):
        subprocess.run([sys.executable,script],cwd=ROOT,check=True)
    print('Completed controls and final report written.',flush=True)

if __name__=='__main__':main()
