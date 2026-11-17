"""Five independent input groups inside one Slurm allocation, one GPU each."""
import argparse
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from moe_prediction.grouped import project_output
from train_group import read_group

GROUPS=('P0','P1_B','P2_B','P3_B','P4_B')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);p.add_argument('--dry-run',action='store_true')
    args=p.parse_args();root=project_output(args.output)
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    if len(devices)!=5 or len(set(devices))!=5 or any(not d.strip() for d in devices):
        raise RuntimeError('Expected exactly five GPUs assigned by Slurm in CUDA_VISIBLE_DEVICES')
    processes=[];logs=[]
    def terminate(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    try:
        for group,gpu in zip(GROUPS,devices):
            cfg=PROJECT/f'configs/b_only/groups/{group}.yaml';read_group(cfg)
            output=root/group
            if (output/'summary.json').exists():
                print(json.dumps({'group':group,'event':'already_complete'}),flush=True);continue
            command=[sys.executable,'-u','train_group.py','--config',str(cfg),'--output',str(output)]
            if (output/'last.pt').exists():command.extend(['--resume','--allow-loader-settings-change'])
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='1',NUMPY_MADVISE_HUGEPAGE='0',PYTHONPATH=str(PROJECT))
            print(json.dumps({'group':group,'gpu':gpu,'numpy_madvise_hugepage':env['NUMPY_MADVISE_HUGEPAGE'],'command':command}),flush=True)
            if args.dry_run:continue
            (root/'logs').mkdir(parents=True,exist_ok=True)
            log=(root/'logs'/f'{group}.log').open('a',buffering=1);logs.append(log)
            processes.append((group,subprocess.Popen(command,cwd=PROJECT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)))
        if args.dry_run:return
        while processes:
            for group,proc in list(processes):
                code=proc.poll()
                if code is None:continue
                if code:raise RuntimeError(f'{group} failed with exit {code}; see {root}/logs/{group}.log')
                print(json.dumps({'group':group,'event':'complete'}),flush=True)
                processes.remove((group,proc))
            if processes:time.sleep(5)
    finally:
        # Each group has its own process group, including DataLoader workers.
        for _,proc in processes:
            try:os.killpg(proc.pid,signal.SIGTERM)
            except ProcessLookupError:pass
        deadline=time.monotonic()+5
        for _,proc in processes:
            try:proc.wait(timeout=max(0,deadline-time.monotonic()))
            except subprocess.TimeoutExpired:
                try:os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:pass
        for _,proc in processes:
            if proc.poll() is None:
                try:proc.wait(timeout=5)
                except subprocess.TimeoutExpired:pass
        for log in logs:log.close()


if __name__=='__main__':main()
