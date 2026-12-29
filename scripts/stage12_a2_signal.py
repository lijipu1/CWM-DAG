"""Pilot signal comparator after every tuning tuple at each peak tier finishes."""
from pathlib import Path
import json
import os
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker,wait_for_memory,worker_environment
from scripts.stage12_resources import ResourceMonitor
from scripts.stage12_benchmark import EVIDENCE,OUT,case_name,write,sha
from scripts.stage12_signal import GRID


def main():
    protect_worker();wait_for_memory()
    if '--worker' not in sys.argv:
        from scripts.stage11_native_ssm import launch_environment
        env=dict(os.environ,**worker_environment(),**launch_environment())
        with ResourceMonitor(EVIDENCE/'resource_samples.jsonl'):
            with (EVIDENCE/'a2_signal_worker.log').open('x') as log:
                child=subprocess.Popen([sys.executable,'-u',str(Path(__file__)),'--worker'],
                    env=env,stdout=log,stderr=subprocess.STDOUT)
            raise SystemExit(child.wait())
    from scripts.stage12_native import run
    selected={}
    for q in (2400,2600,2800,3000):
        eligible=[]
        for i,params in enumerate(GRID):
            paths=[OUT/'signal_tuning'/case_name((q,.6,s))/'Signal-Control'/str(i)/'complete.json' for s in (2101,2102)]
            assert all(p.exists() for p in paths),'Full tier tuning must finish first'
            runs=[json.loads(p.read_text()) for p in paths]
            if all(r['eligible'] for r in runs):
                eligible.append(dict(index=i,parameters=params,
                    mean_time_loss=sum(r['All']['time_loss'] for r in runs)/2,
                    tuning_sha256={str(p.relative_to(ROOT)):sha(p) for p in paths}))
        assert eligible
        selected[str(q)]=min(eligible,key=lambda r:(r['mean_time_loss'],r['index']))
    write(EVIDENCE/'pilot_a2_signal_selection.json',dict(selected=selected,
        complete_tuples_per_tier=len(GRID),tuning_seeds=[2101,2102],evaluation_is_pilot=True))
    for q in (2400,2600,2800,3000):
        row=selected[str(q)]
        for seed in (42,73):
            print(json.dumps(run((q,1.,seed),'Signal-Control',row['parameters'],
                'pilot_a2_v4',row['index'])),flush=True)


if __name__=='__main__':main()
