"""Disjoint simulator evaluation of six immutable symbolic proposals and A3."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import os
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage12_benchmark import EVIDENCE,OUT,sha,write,case_name
from scripts.stage11_resources import protect_worker,wait_for_memory,worker_environment
from scripts.stage12_resources import ResourceMonitor,worker_admission


def registration():
    path=EVIDENCE/'operator_evolution_registration.json'
    if path.exists():return json.loads(path.read_text())
    fit=json.loads((EVIDENCE/'recalibration_fit.json').read_text())
    proposals=json.loads((EVIDENCE/'models/operator_evolution_candidates/registration.json').read_text())
    randoms=json.loads((EVIDENCE/'models/random_evolution_candidates/registration.json').read_text())
    candidates=[dict(entry,family='assistant') for entry in proposals['candidates']]
    candidates += [dict(entry,family='random') for entry in randoms['candidates']]
    cases=json.loads((EVIDENCE/'development_plan.json').read_text())['cases']
    files=['src/control/conflict_gap_controller.py','src/control/reciprocal_passby.py',
           'src/control/compatible_platoon.py','src/control/upstream_hold_certificate.py',
           'src/control/live_swept_guard.py','scripts/stage12_m2_benchmark.py','scripts/stage12_benchmark.py',
           'scripts/stage12_operator_evolution.py','stage12_evidence/recalibration_fit.json']
    for entry in fit['models'].values():files += [entry['path'],str(Path(entry['path']).with_suffix('.json'))]
    files += [entry['path'] for entry in candidates]
    record=dict(time=time.time(),cases=cases,models=fit['models'],candidates=candidates,
        sources={p:sha(ROOT/p) for p in files},
        criterion='All arrivals and zero ICV collisions on every run; per-demand mean waiting and time loss no worse than A3; strictly lower equally weighted overall time loss.',
        evaluation_seeds_used=False)
    write(path,record);return record


def check(record):
    assert all(sha(ROOT/p)==h for p,h in record['sources'].items()),'Search dependencies changed'


def worker(case,index):
    record=registration();check(record)
    from scripts import stage12_m2_benchmark as benchmark
    from scripts.stage10_benchmark import gap_config
    group='operator_dev_e2_'+('analytical' if index<0 else str(index))
    method=('A3_CPDAG_NRCE_DefaultOp' if index<0 else
            'A5_CPDAG_NRCE_LLM6' if record['candidates'][index]['family']=='assistant' else 'A4_CPDAG_NRCE_Random6')
    def selected_config(name):
        raw=gap_config(name)
        for key,model in (('occupancy_model_path','occupancy'),('ncf_model_path','ncf')):
            if raw.get(key):raw[key]=str(ROOT/record['models'][model]['path'])
        raw['dynamic_row_operator_path']=None if index<0 else str(ROOT/record['candidates'][index]['path'])
        return raw
    benchmark.gap_config=selected_config
    original=benchmark.registered_cases
    benchmark.registered_cases=lambda g:tuple(tuple(c) for c in record['cases']) if g==group else original(g)
    benchmark.environment(False)
    result=benchmark.run(tuple(case),method,group=group)
    if result is None:raise RuntimeError('An incomplete attempt already exists; preserve and resume explicitly')
    print(json.dumps(result),flush=True)


def summarize(record):
    tables={};valid={}
    for index in range(-1,len(record['candidates'])):
        name='analytical' if index<0 else str(index)
        method=('A3_CPDAG_NRCE_DefaultOp' if index<0 else
                'A5_CPDAG_NRCE_LLM6' if record['candidates'][index]['family']=='assistant' else 'A4_CPDAG_NRCE_Random6')
        runs=[]
        for case in record['cases']:
            path=OUT/('operator_dev_e2_'+name)/case_name(case)/method/'complete.json'
            if path.exists():runs.append(json.loads(path.read_text()))
        valid[name]=len(runs)==len(record['cases']) and all(r['completed']==r['generated_population']
            and r['icv_collisions']==0 and r['hdv_control_commands']==0 for r in runs)
        tables[name]={str(q):{k:sum(r['All'][k] for r in runs if r['case'][0]==q)/2
                             for k in ('waiting_time','time_loss')}
                      for q in (800,1200,1600,2000,2400,2800)} if len(runs)==len(record['cases']) else None
    eligible=[]
    if valid['analytical']:
        base=tables['analytical']
        for index,entry in enumerate(record['candidates']):
            if entry['family']!='assistant':continue
            name=str(index)
            if not valid[name]:continue
            row=tables[name]
            if all(row[q][k]<=base[q][k]+1e-10 for q in base for k in ('waiting_time','time_loss')):
                gain=sum(base[q]['time_loss']-row[q]['time_loss'] for q in base)/len(base)
                if gain>1e-8:eligible.append((gain,index))
    chosen=max(eligible)[1] if eligible else None
    random_valid=[i for i,entry in enumerate(record['candidates']) if entry['family']=='random' and valid[str(i)]]
    random_choice=min(random_valid,key=lambda i:sum(row['time_loss'] for row in tables[str(i)].values())) if random_valid else None
    result=dict(valid=valid,per_demand=tables,selected_candidate=chosen,
        selected_random_candidate=random_choice,
        genuine_consistent_gain=chosen is not None,criterion=record['criterion'],official_evaluation=False)
    write(EVIDENCE/'operator_evolution_results.json',result)
    if chosen is not None:
        source=ROOT/record['candidates'][chosen]['path'];payload=json.loads(source.read_text())
        payload.update(evaluated=True,selected=True,development_result_sha256=sha(EVIDENCE/'operator_evolution_results.json'))
        target=EVIDENCE/'models/L12_opt.json'
        assert not target.exists(),'Selected operator is immutable'
        write(target,payload)
    if random_choice is not None:
        payload=json.loads((ROOT/record['candidates'][random_choice]['path']).read_text())
        payload.update(evaluated=True,selected=True,development_result_sha256=sha(EVIDENCE/'operator_evolution_results.json'))
        target=EVIDENCE/'models/R12_evolution_opt.json';assert not target.exists()
        write(target,payload)
    return result


def main():
    protect_worker();wait_for_memory()
    parser=argparse.ArgumentParser();parser.add_argument('--worker',action='store_true')
    parser.add_argument('--case',nargs=3,type=float);parser.add_argument('--candidate',type=int)
    args=parser.parse_args()
    if args.worker:
        worker((int(args.case[0]),args.case[1],int(args.case[2])),args.candidate);return
    record=registration();check(record)
    from scripts.stage11_native_ssm import launch_environment
    env=dict(os.environ,**worker_environment(),**launch_environment())
    jobs=[(tuple(case),index) for index in range(-1,len(record['candidates'])) for case in record['cases']]
    def launch(job):
        case,index=job;check(record)
        log=EVIDENCE/'logs'/f'operator_e2_{index}_{case_name(case)}.log'
        with log.open('x') as f,worker_admission():
            child=subprocess.Popen([sys.executable,'-u',str(Path(__file__)),'--worker',
                '--case',*map(str,case),'--candidate',str(index)],env=env,stdout=f,stderr=subprocess.STDOUT)
        return dict(case=case,candidate=index,returncode=child.wait())
    with ResourceMonitor(EVIDENCE/'resource_samples.jsonl'):
        with ThreadPoolExecutor(max_workers=12) as pool:processes=list(pool.map(launch,jobs))
    write(EVIDENCE/'operator_evolution_processes.json',processes)
    summarize(record)


if __name__=='__main__':main()
