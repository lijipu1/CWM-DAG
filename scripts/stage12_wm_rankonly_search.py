"""Disjoint finite search of bounded world-model influence, preserving all failures."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from queue import Queue,Empty
import argparse,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage12_benchmark import EVIDENCE,OUT,case_name,sha,write
from scripts.stage11_resources import protect_worker,wait_for_memory,worker_environment
from scripts.stage12_resources import ResourceMonitor,worker_admission
OPTIONS=tuple(dict(wm_seconds_weight=w,wm_candidate_margin=0.,wm_net_benefit_relax_s=0.) for w in (.10,))


def main():
    protect_worker();wait_for_memory();p=argparse.ArgumentParser()
    p.add_argument('--worker',action='store_true');p.add_argument('--case',nargs=3,type=float);p.add_argument('--candidate',type=int)
    args=p.parse_args()
    registered=json.loads((EVIDENCE/'development_plan.json').read_text())['cases']
    inputs=['src/control/conflict_gap_controller.py','src/control/reciprocal_passby.py',
        'src/wmrl/counterfactual_passby_scorer.py','scripts/stage12_config.py',
        'scripts/stage12_m2_benchmark.py','scripts/stage12_wm_rankonly_search.py','stage12_evidence/model_inputs.json']
    registration=EVIDENCE/'wm_rankonly_search_registration.json'
    if not registration.exists():
        write(registration,dict(time=time.time(),cases=registered,candidates=OPTIONS,
            files={name:sha(ROOT/name) for name in inputs},
            motivation='The original complete model regressed at low/moderate development demands. A zero allowance previously left a fixed tail-benefit relaxation active. After correcting that configuration defect and excluding zero-benefit commitments in zero-margin mode, use a nonzero 0.10-second model weight to rank strictly improving analytical candidates, without letting the model veto the decision to improve. The two completed conservative candidates regressed through three incumbent vetoes at 2000 veh/h; those results remain archived. Retain nonzero model weights, identical physical certificates and the full development set.',
            criterion='All generated vehicles finish, zero ICV collisions, zero HDV commands; both metrics noninferior to A3 in every demand mean and strict overall mean time-loss gain. Choose the lowest mean time loss among eligible candidates. No official or audit outcomes used.'))
    frozen=json.loads(registration.read_text());assert all(sha(ROOT/n)==h for n,h in frozen['files'].items())
    if args.worker:
        from scripts import stage12_m2_benchmark as benchmark
        from scripts.stage12_config import calibrated_gap_config
        from src.wmrl.counterfactual_passby_scorer import LiveDreamerRanker
        candidate=args.candidate;assert 0<=candidate<len(OPTIONS)
        group=f'operator_dev_wm_rankonly_{candidate}'
        case=(int(args.case[0]),args.case[1],int(args.case[2]));assert list(case) in registered
        benchmark.registered_cases=lambda name:tuple(tuple(c) for c in registered) if name==group else ()
        benchmark.gap_config=lambda method:dict(calibrated_gap_config('CWM-DAG'),**OPTIONS[candidate])
        benchmark.environment(True)
        cp=json.loads((ROOT/'stage8_evidence/frozen_before_eval.json').read_text())['checkpoint']
        ranker=LiveDreamerRanker(Path(cp['path']),ROOT,platform='cuda',expected_sha256=cp['sha256'])
        benchmark.run(case,'CWM-DAG',ranker=ranker,group=group);return
    with ResourceMonitor(EVIDENCE/'resource_samples.jsonl'):
        while not (EVIDENCE/'full_development_gate.json').exists():time.sleep(5)
        if json.loads((EVIDENCE/'full_development_gate.json').read_text())['passed']:
            write(EVIDENCE/'wm_rankonly_search_not_needed.json',dict(reason='Original full model passed.'));return
        from scripts.stage11_native_ssm import launch_environment
        queue=Queue()
        for i in range(len(OPTIONS)):
            for case in registered:queue.put((i,tuple(case)))
        def consume(device):
            while True:
                try:i,case=queue.get_nowait()
                except Empty:return
                group=f'operator_dev_wm_rankonly_{i}'
                if (OUT/group/case_name(case)/'CWM-DAG/complete.json').exists():continue
                with (EVIDENCE/'logs'/f'{group}_{case_name(case)}.log').open('x') as log,worker_admission(device):
                    child=subprocess.Popen([sys.executable,'-u',str(Path(__file__)),'--worker','--candidate',str(i),'--case',*map(str,case)],
                        env=dict(os.environ,**worker_environment(device),**launch_environment()),stdout=log,stderr=subprocess.STDOUT)
                assert child.wait()==0
        with ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(consume,[1,2,3,1,2,3]))
    base=json.loads((EVIDENCE/'operator_search_results.json').read_text())['per_demand']['analytical'];results=[]
    for i,option in enumerate(OPTIONS):
        rows=[json.loads((OUT/f'operator_dev_wm_rankonly_{i}'/case_name(c)/'CWM-DAG/complete.json').read_text()) for c in registered]
        means={q:{k:sum(r['All'][k] for r in rows if str(r['case'][0])==q)/2 for k in ('waiting_time','time_loss')} for q in base}
        valid=all(r['completed']==r['generated_population'] and r['icv_collisions']==0 and r['hdv_control_commands']==0 for r in rows)
        gain=sum(base[q]['time_loss']-means[q]['time_loss'] for q in base)/len(base)
        passed=valid and gain>1e-8 and all(means[q][k]<=base[q][k]+1e-10 for q in base for k in ('waiting_time','time_loss'))
        results.append(dict(index=i,configuration=option,passed=passed,safety_and_completion=valid,per_demand=means,mean_time_loss_gain_s=gain,runs=rows))
    eligible=[r for r in results if r['passed']]
    best=max(eligible,key=lambda r:r['mean_time_loss_gain_s']) if eligible else None
    write(EVIDENCE/'wm_rankonly_search_results.json',dict(passed=bool(best),selected_index=best['index'] if best else None,
        candidates=results,analytical_per_demand=base,registration_sha256=sha(registration)))


if __name__=='__main__':main()
