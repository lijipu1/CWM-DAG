"""24 independent CPU workers plus four persistent device shards; no route edits."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse, os, subprocess, sys, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage10_benchmark import CASES,TRAIN_RL,OUT,EVIDENCE,case_name,write
CPU=('FCFS-AIM','VP-DFST','A1_Dynamic_ICV_ROW','A2_CPDAG_NoNRCE','A3_CPDAG_NRCE_DefaultOp','A4_CPDAG_NRCE_Random6','A5_CPDAG_NRCE_LLM6')

def invoke(args,name,gpu=None):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    path=EVIDENCE/'logs'/(name+'.log');path.parent.mkdir(exist_ok=True)
    with path.open('x') as log:
        result=subprocess.run([sys.executable,str(ROOT/'scripts/stage10_benchmark.py'),*args],stdout=log,stderr=subprocess.STDOUT,env=env)
    print(name,result.returncode,flush=True)
    return dict(job=name,returncode=result.returncode,log=str(path))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dev',action='store_true');a=ap.parse_args()
    jobs=[];cases=TRAIN_RL if a.dev else CASES
    prefix='dev' if a.dev else 'official';extra=['--train'] if a.dev else []
    with ThreadPoolExecutor(max_workers=28) as pool:
        # Exactly four workers hold a single visible device; cases are sharded 9 each.
        for gpu in range(4):
            def shard(gpu=gpu):
                results=[]
                for method in ('Ours','A_NoOccWM'):
                    results.append(invoke(['--method',method,'--all','--shard-index',str(gpu),'--shard-count','4',*extra],f'{prefix}_{method}_device{gpu}',gpu))
                return results
            jobs.append(pool.submit(shard))
        for m in CPU:
            for c in cases:
                target=(OUT/'training'/m/'epoch0'/case_name(c)) if a.dev else OUT/case_name(c)/m
                if (target/'complete.json').exists():continue
                jobs.append(pool.submit(invoke,['--method',m,'--case',*map(str,c),*extra],f'{prefix}_{m}_{case_name(c)}'))
        results=[]
        for j in as_completed(jobs):
            r=j.result();results.extend(r if isinstance(r,list) else [r])
    write(EVIDENCE/(prefix+'_batch.json'),results)
    if any(r['returncode'] for r in results):raise SystemExit(1)
if __name__=='__main__':main()
