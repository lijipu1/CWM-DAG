"""Verify the complete learned configuration on the disjoint development set."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from queue import Queue,Empty
import argparse,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage12_benchmark import EVIDENCE,OUT,case_name,sha,write
from scripts.stage11_resources import protect_worker,wait_for_memory,worker_environment
from scripts.stage12_resources import ResourceMonitor,worker_admission
GROUP='operator_dev_full_final'


def worker(case):
    from scripts import stage12_m2_benchmark as benchmark
    from scripts.stage12_config import calibrated_gap_config
    from src.wmrl.counterfactual_passby_scorer import LiveDreamerRanker
    registered=json.loads((EVIDENCE/'development_plan.json').read_text())['cases']
    benchmark.registered_cases=lambda group:tuple(tuple(c) for c in registered) if group==GROUP else ()
    benchmark.gap_config=lambda method:calibrated_gap_config('CWM-DAG')
    benchmark.environment(True)
    checkpoint=json.loads((ROOT/'stage8_evidence/frozen_before_eval.json').read_text())['checkpoint']
    ranker=LiveDreamerRanker(Path(checkpoint['path']),ROOT,platform='cuda',expected_sha256=checkpoint['sha256'])
    benchmark.run(case,'CWM-DAG',ranker=ranker,group=GROUP)


def main():
    protect_worker();wait_for_memory();parser=argparse.ArgumentParser();parser.add_argument('--case',nargs=3,type=float);args=parser.parse_args()
    files=['src/control/conflict_gap_controller.py','scripts/stage12_m2_benchmark.py','scripts/stage12_config.py',
           'scripts/stage12_full_development.py','stage12_evidence/model_inputs.json']
    record=EVIDENCE/'full_development_registration.json'
    if not record.exists():write(record,dict(files={p:sha(ROOT/p) for p in files},cases=json.loads((EVIDENCE/'development_plan.json').read_text())['cases']))
    frozen=json.loads(record.read_text());assert all(sha(ROOT/p)==h for p,h in frozen['files'].items())
    if args.case:
        worker((int(args.case[0]),args.case[1],int(args.case[2])));return
    from scripts.stage11_native_ssm import launch_environment
    native=launch_environment();queue=Queue()
    for c in frozen['cases']:queue.put(tuple(c))
    def consume(device):
        while True:
            try:case=queue.get_nowait()
            except Empty:return
            target=OUT/GROUP/case_name(case)/'CWM-DAG/complete.json'
            if target.exists():continue
            with (EVIDENCE/'logs'/f'full_development_{case_name(case)}.log').open('x') as log,worker_admission(device):
                child=subprocess.Popen([sys.executable,'-u',str(Path(__file__)),'--case',*map(str,case)],
                    env=dict(os.environ,**worker_environment(device),**native),stdout=log,stderr=subprocess.STDOUT)
            assert child.wait()==0
    with ResourceMonitor(EVIDENCE/'resource_samples.jsonl'):
        with ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(consume,[1,2,3,1,2,3]))
    rows=[json.loads((OUT/GROUP/case_name(c)/'CWM-DAG/complete.json').read_text()) for c in frozen['cases']]
    base=json.loads((EVIDENCE/'operator_search_results.json').read_text())['per_demand']['analytical']
    means={str(q):{k:sum(r['All'][k] for r in rows if r['case'][0]==q)/2 for k in ('waiting_time','time_loss')} for q in (800,1200,1600,2000,2400,2800)}
    valid=all(r['completed']==r['generated_population'] and r['icv_collisions']==0 and r['hdv_control_commands']==0 for r in rows)
    gain=sum(base[q]['time_loss']-means[q]['time_loss'] for q in base)/len(base)
    passed=valid and gain>1e-8 and all(means[q][k]<=base[q][k]+1e-10 for q in base for k in ('waiting_time','time_loss'))
    write(EVIDENCE/'full_development_gate.json',dict(passed=passed,safety_and_completion=valid,
        per_demand=means,analytical_per_demand=base,mean_time_loss_gain_s=gain,runs=rows,
        criterion='Same per-demand waiting/time-loss noninferiority and strictly lower overall mean time loss as the symbolic development gate.'))
    assert passed,'The full configuration did not achieve the required consistent development gain'


if __name__=='__main__':main()
