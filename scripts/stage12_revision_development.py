"""Revalidate fixed learned settings after the execution-authority correction."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from queue import Queue,Empty
import argparse,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage12_benchmark import EVIDENCE,OUT,case_name,sha,write
from scripts.stage11_resources import protect_worker,wait_for_memory,worker_environment
from scripts.stage12_resources import ResourceMonitor,worker_admission
GROUP='operator_dev_guard_authority_v2'
METHODS=('A3_CPDAG_NRCE_DefaultOp','A5_CPDAG_NRCE_LLM6','CWM-DAG')


def worker(case,method):
    from scripts import stage12_m2_benchmark as b
    from scripts.stage12_config import calibrated_gap_config
    cases=json.loads((EVIDENCE/'development_plan.json').read_text())['cases']
    b.registered_cases=lambda group:tuple(map(tuple,cases)) if group==GROUP else ()
    b.gap_config=lambda name:calibrated_gap_config('CWM-DAG' if name=='Ours' else name)
    ranker=None
    if method=='CWM-DAG':
        from src.wmrl.counterfactual_passby_scorer import LiveDreamerRanker
        cp=ROOT/'outputs/stage2_scorer/production_checkpoint.pkl'
        ranker=LiveDreamerRanker(cp,ROOT,platform='cpu',expected_sha256=sha(cp))
    b.run(case,method,ranker=ranker,group=GROUP)


def main():
    protect_worker();wait_for_memory();p=argparse.ArgumentParser()
    p.add_argument('--case',nargs=3,type=float);p.add_argument('--method',choices=METHODS);args=p.parse_args()
    cases=json.loads((EVIDENCE/'development_plan.json').read_text())['cases']
    registration=EVIDENCE/'guard_authority_development_registration.json'
    if args.case:
        record=json.loads(registration.read_text());assert all(sha(ROOT/n)==h for n,h in record['files'].items())
        worker((int(args.case[0]),args.case[1],int(args.case[2])),args.method);return
    assert not registration.exists()
    files=list((ROOT/'src').rglob('*.py'))+[Path(__file__),ROOT/'scripts/stage12_config.py',ROOT/'scripts/stage12_m2_benchmark.py']
    write(registration,dict(time=time.time(),cases=cases,methods=METHODS,
        files={str(f.relative_to(ROOT)):sha(f) for f in files},
        criterion='All completed and zero ICV collisions; A5 and full model must be noninferior to A3 for both demand means, with strictly lower overall mean time loss. Existing models and expression are fixed; no new outcome-dependent fitting.'))
    from scripts.stage11_native_ssm import launch_environment
    jobs=Queue();processes=[]
    for case in cases:
        for method in METHODS:jobs.put((case,method))
    def consume():
        while True:
            try:case,method=jobs.get_nowait()
            except Empty:return
            log=EVIDENCE/'logs'/f'{GROUP}_{case_name(case)}_{method}.log'
            with log.open('x') as f,worker_admission():
                child=subprocess.Popen([sys.executable,'-u',str(Path(__file__)),'--method',method,'--case',*map(str,case)],
                    env=dict(os.environ,**worker_environment(None),**launch_environment(),JAX_PLATFORMS='cpu'),stdout=f,stderr=subprocess.STDOUT)
            result=dict(case=case,method=method,returncode=child.wait());processes.append(result)
            print(json.dumps(result),flush=True);assert result['returncode']==0
    with ResourceMonitor(EVIDENCE/'resource_samples.jsonl'):
        with ThreadPoolExecutor(max_workers=4) as pool:
            for future in [pool.submit(consume) for _ in range(4)]:future.result()
    records={m:[json.loads((OUT/GROUP/case_name(c)/m/'complete.json').read_text()) for c in cases] for m in METHODS}
    means={m:{str(q):{key:sum(r['All'][key] for r in records[m] if r['case'][0]==q)/2
        for key in ('waiting_time','time_loss')} for q in (800,1200,1600,2000,2400,2800)} for m in METHODS}
    valid=all(r['completed']==r['generated_population'] and r['icv_collisions']==0 and r['hdv_control_commands']==0
              for rows in records.values() for r in rows)
    base=means[METHODS[0]];gates={}
    for m in METHODS[1:]:
        gain=sum(base[q]['time_loss']-means[m][q]['time_loss'] for q in base)/len(base)
        gates[m]=dict(mean_time_loss_gain_s=gain,passed=valid and gain>1e-8 and all(
            means[m][q][key]<=base[q][key]+1e-10 for q in base for key in ('waiting_time','time_loss')))
    activity={}
    for case in cases:
        audit=json.loads((OUT/GROUP/case_name(case)/'CWM-DAG/pair/controlled/runtime/conflict_gap_audit.json').read_text())
        for key,value in audit['reciprocal_passby'].items():
            if key.startswith('wm_'):activity[key]=activity.get(key,0)+value
    selected=json.loads((EVIDENCE/'full_model_config.json').read_text())['configuration']
    result=dict(passed=all(v['passed'] for v in gates.values()),safety_and_completion=valid,
        per_demand=means,method_gates=gates,runs=records,world_model_activity=activity,
        registration_sha256=sha(registration),fixed_configuration=selected,processes=processes)
    write(EVIDENCE/'guard_authority_development_gate.json',result)
    assert result['passed'],'Fixed learned settings did not retain the development gain gate'


if __name__=='__main__':main()
