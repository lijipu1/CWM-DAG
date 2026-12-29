"""Frozen one-shot official matrix; each arm/case is claimed atomically."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import subprocess
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.stage8_frozen_eval import verify_freeze,inputs,flow_reports,ARMS,FROZEN,run_pair,directory
from scripts.stage8_train_benchmark import environment
from scripts.stage7_tail_diagnosis import sha,write
CASES=tuple((f,p,s) for f in (800,1200,1400) for p in (.1,.2,.4,.6,.8,1.) for s in (42,73))
OUT=ROOT/'outputs/stage8_official_validation'
JOURNAL=ROOT/'stage8_evidence/official_one_shot_started.json'

def prerequisites():
    frozen=verify_freeze()
    assert frozen['training_qualified']
    return dict(frozen_sha256=sha(FROZEN))

def claim_official_case(case,arm):
    if case not in CASES or arm not in (ARMS[0],ARMS[6]):
        raise ValueError('Unregistered official case or arm')
    permit=prerequisites();journal=json.loads(JOURNAL.read_text())
    assert all(journal[k]==v for k,v in permit.items())
    claims=OUT/'claims';claims.mkdir(exist_ok=True)
    with (claims/('f%d_p%g_s%d_'%case+arm+'.json')).open('x') as f:
        json.dump(dict(case=case,arm=arm,started_at=time.time(),**permit),f)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker',action='store_true')
    parser.add_argument('--arm');parser.add_argument('--partition',type=int,default=0)
    args=parser.parse_args()
    if args.worker:
        prerequisites();environment(args.arm==ARMS[6])
        from src.wmrl.counterfactual_passby_scorer import LiveDreamerRanker
        raw,operator,checkpoint=inputs(args.arm)
        ranker=LiveDreamerRanker(checkpoint,ROOT,platform='cuda',expected_sha256=sha(checkpoint)) if checkpoint else None
        for flow,pen,seed in CASES[args.partition::3]:
            run_pair(OUT,flow,seed,args.arm,operator,pen,overrides=raw,live_ranker=ranker)
            print(json.dumps(dict(case=(flow,pen,seed),arm=args.arm,complete=True)),flush=True)
        return
    permit=prerequisites()
    with JOURNAL.open('x') as f:
        json.dump(dict(**permit,started_at=time.time(),expected_g5_pairs=36,expected_g0_pairs=36,attempts=1),f,indent=2)
    OUT.mkdir(exist_ok=False)
    for arm in (ARMS[0],ARMS[6]):
        def batch(i):
            with (OUT/(arm+f'_batch{i}.log')).open('x') as f:
                subprocess.run([sys.executable,__file__,'--worker','--arm',arm,'--partition',str(i)],
                    stdout=f,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(batch,range(3)))
        flow_reports(OUT,arm,CASES)
    from scripts.stage8_statistics import matrix_table
    write(OUT/'native_g0_g5_comparison.json',matrix_table(OUT,CASES,(ARMS[0],ARMS[6])))
    verify_freeze();write(OUT/'complete.json',dict(g5_pairs=36,g0_pairs=36,finished_at=time.time()))
if __name__=='__main__':main()
