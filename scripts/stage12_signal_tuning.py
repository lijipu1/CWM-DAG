"""Full 1,280-tuple per-tier search on two disjoint development seeds."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker,wait_for_memory,worker_environment
from scripts.stage11_native_ssm import launch_environment
from scripts.stage12_benchmark import EVIDENCE,OUT,write,sha,case_name
from scripts.stage12_resources import ResourceMonitor
from scripts.stage12_signal import GRID,phase_verification

LOCK=threading.Lock()
CASES=tuple((q,.6,s) for q in range(800,3001,200) for s in (2101,2102))


def summarize():
    trials=[];selected={}
    for q in range(800,3001,200):
        rows=[]
        for index,parameters in enumerate(GRID):
            runs=[]
            for seed in (2101,2102):
                p=OUT/'signal_tuning'/case_name((q,.6,seed))/'Signal-Control'/str(index)/'complete.json'
                if p.exists():runs.append(json.loads(p.read_text()))
            eligible=len(runs)==2 and all(r['eligible'] for r in runs)
            row=dict(flow=q,index=index,parameters=parameters,eligible=eligible,runs=runs,
                     mean_time_loss=sum(r['All']['time_loss'] for r in runs)/2 if len(runs)==2 else None)
            trials.append(row)
            if eligible:rows.append(row)
        if rows:
            selected[str(q)]=min(rows,key=lambda r:(r['mean_time_loss'],r['index']))
    full=all(len(r['runs'])==2 for r in trials)
    report=dict(complete=full,trials=trials,selected=selected,
        tuning_penetration=.6,tuning_seeds=[2101,2102],selection='equal-seed mean all-vehicle time loss; zero collisions; all generated vehicles arrived')
    write(EVIDENCE/'signal_tuning_table.json',report)
    lines=['# CWM-DAG Stage 12 signal tuning','',f'Complete grid: {full}. 1,280 tuples per tier; 2 disjoint seeds; penetration fixed at 60%.',
           '', '| Flow | min T | min L | max T | max L | gap | Mean loss (s) |','|---|---|---|---|---|---|---|']
    for q,r in selected.items():lines.append('| '+' | '.join(map(str,[q,*r['parameters'],round(r['mean_time_loss'],6)]))+' |')
    lines+=['','All individual trials, failed eligibility and both seed outcomes are retained in the accompanying JSON.']
    (EVIDENCE/'signal_tuning_table.md').write_text('\n'.join(lines)+'\n')
    return report


def main():
    protect_worker();wait_for_memory()
    frozen=EVIDENCE/'signal_tuning_protocol.json'
    sources={str(p.relative_to(ROOT)):sha(p) for p in
        [ROOT/'scripts/stage12_native.py',ROOT/'scripts/stage12_signal.py',Path(__file__)]}
    if frozen.exists():assert json.loads(frozen.read_text())['sources']==sources
    else:write(frozen,dict(time=time.time(),cases=CASES,grid=GRID,episodes=len(CASES)*len(GRID),
        sources=sources,phase_verification=phase_verification(),
        design='Fixed 60% mixed composition; no evaluation outcomes used for selection. Explicit 3 s yellow + 1 s all-red.'))
    native=launch_environment()
    def launch(case):
        env=dict(os.environ,**worker_environment(),**native)
        path=EVIDENCE/'logs'/('tune_'+case_name(case)+'.log');path.parent.mkdir(exist_ok=True)
        with path.open('a') as log,LOCK:
            wait_for_memory()
            child=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts/stage12_native.py'),
                '--case',*map(str,case),'--method','Signal-Control','--group','signal_tuning','--tune'],
                stdout=log,stderr=subprocess.STDOUT,env=env)
        code=child.wait();print(json.dumps(dict(case=case,returncode=code)),flush=True)
        return dict(case=case,returncode=code)
    with ResourceMonitor(EVIDENCE/'resource_samples.jsonl'):
        with ThreadPoolExecutor(max_workers=12) as pool:results=list(pool.map(launch,CASES))
    write(EVIDENCE/'signal_tuning_processes.json',results)
    summarize()


if __name__=='__main__':main()
