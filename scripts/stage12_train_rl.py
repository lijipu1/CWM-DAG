"""Three fresh 24-episode curricula with one exclusive trainer per device."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage12_benchmark import EVIDENCE,sha,write
from scripts.stage11_resources import protect_worker,wait_for_memory,worker_environment
from scripts.stage12_resources import ResourceMonitor,worker_admission


def freeze():
    environment=EVIDENCE/'environment_freeze.json'
    if not environment.exists():
        packages=sorted((d.metadata.get('Name','unknown'),d.version) for d in importlib.metadata.distributions())
        write(environment,dict(executable=sys.executable,python=sys.version,platform=platform.platform(),packages=packages))
    files=list((ROOT/'src').rglob('*.py'))
    files += [ROOT/p for p in ('scripts/stage12_benchmark.py','scripts/stage12_m2_benchmark.py',
        'scripts/stage12_config.py','scripts/stage12_resources.py','scripts/stage12_signal_runtime.py',
        'scripts/stage11_resources.py','scripts/stage11_accelerators.py','scripts/stage11_native_ssm.py',
        'stage12_evidence/calibrated_model_inputs.json','stage12_evidence/training_plan.json',
        'stage12_evidence/training_audit_routes_prepared.json','stage12_evidence/environment_freeze.json')]
    models=json.loads((EVIDENCE/'calibrated_model_inputs.json').read_text())
    for entry in models.values():
        p=ROOT/entry['path'];files += [p,p.with_suffix('.json')]
    for directory in ('data/sumo','data/metadata'):
        files += [p for p in (ROOT/directory).iterdir() if p.is_file()]
    record=dict(time=time.time(),controller_sha256=sha(ROOT/'src/control/conflict_gap_controller.py'),
        files={str(p.relative_to(ROOT)):sha(p) for p in files},episodes_per_algorithm=24,
        training_seeds=list(range(2101,2125)),evaluation_seeds_excluded=[42,73],
        source_of_model_offsets='Twelve disjoint development seeds 2201 through 2212')
    path=EVIDENCE/'training_frozen_inputs.json'
    if path.exists():
        old=json.loads(path.read_text());assert old['files']==record['files']
    else:write(path,record)
    return record


def main():
    protect_worker();wait_for_memory();record=freeze()
    from scripts.stage11_native_ssm import launch_environment
    native=launch_environment()
    def launch(job):
        device,method=job
        env=dict(os.environ,**worker_environment(device),**native)
        log=EVIDENCE/'logs'/f'training_{method}.log'
        with log.open('a') as f,worker_admission(device,training=True):
            child=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts/stage12_m2_benchmark.py'),
                '--method',method,'--train'],env=env,stdout=f,stderr=subprocess.STDOUT)
        return dict(method=method,returncode=child.wait(),device=device)
    with ResourceMonitor(EVIDENCE/'resource_samples.jsonl'):
        with ThreadPoolExecutor(max_workers=3) as pool:results=list(pool.map(launch,[(1,'PPO'),(2,'MAPPO'),(3,'SAC')]))
    write(EVIDENCE/'rl_training_processes.json',dict(results=results,
        frozen_inputs_sha256=sha(EVIDENCE/'training_frozen_inputs.json'),
        all_processes_succeeded=all(r['returncode']==0 for r in results)))


if __name__=='__main__':main()
