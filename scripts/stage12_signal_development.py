"""Check frozen selected signal plans over every penetration on a tuning seed."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker,wait_for_memory,worker_environment
from scripts.stage11_native_ssm import launch_environment
from scripts.stage12_resources import ResourceMonitor,worker_admission
from scripts.stage12_benchmark import EVIDENCE,OUT,case_name,write,sha


def main():
    protect_worker();wait_for_memory()
    path=EVIDENCE/'signal_plans_frozen.json';frozen=json.loads(path.read_text())
    assert sha(EVIDENCE/'signal_tuning_table.json')==frozen['table_sha256']
    env=dict(os.environ,**worker_environment(),**launch_environment())
    jobs=[(q,p,2102) for q in range(800,3001,200) for p in (.1,.2,.4,.6,.8,1.)]
    def launch(case):
        index=frozen['plans'][str(case[0])]['index']
        log=EVIDENCE/'logs'/f'signal_selected_development_{case_name(case)}.log'
        with log.open('x') as f,worker_admission():
            child=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts/stage12_native.py'),
                '--case',*map(str,case),'--method','Signal-Control','--group','signal_selected_development',
                '--index',str(index)],env=env,stdout=f,stderr=subprocess.STDOUT)
        code=child.wait()
        result=OUT/'signal_selected_development'/case_name(case)/'Signal-Control'/str(index)/'complete.json'
        return dict(case=case,returncode=code,result=json.loads(result.read_text()) if result.exists() else None)
    with ResourceMonitor(EVIDENCE/'resource_samples.jsonl'):
        with ThreadPoolExecutor(max_workers=6) as pool:rows=list(pool.map(launch,jobs))
    write(EVIDENCE/'signal_selected_development_gate.json',dict(
        passed=all(r['returncode']==0 and r['result'] and r['result']['eligible']
            and r['result']['command_audit']=={'ICV':0,'HDV':0} for r in rows),
        selected_plans_sha256=sha(path),development_only=True,runs=rows))


if __name__=='__main__':main()
