"""Observe why compatible queue proposals are accepted or rejected; no policy edits."""
from pathlib import Path
from collections import Counter
import json
import os
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker,wait_for_memory,worker_environment
from scripts.stage12_resources import worker_admission,ResourceMonitor


def main():
    protect_worker();wait_for_memory()
    if '--worker' not in sys.argv:
        from scripts.stage11_native_ssm import launch_environment
        env=dict(os.environ,**worker_environment(1),**launch_environment())
        with ResourceMonitor(ROOT/'stage12_evidence/resource_samples.jsonl'):
            with (ROOT/'stage12_evidence/burst_profile_worker.log').open('x') as log,worker_admission(1):
                child=subprocess.Popen([sys.executable,'-u',str(Path(__file__)),'--worker'],env=env,
                    stdout=log,stderr=subprocess.STDOUT)
            raise SystemExit(child.wait())
    from scripts import stage12_benchmark as benchmark
    from scripts.stage12_native import prepare
    from src.control import reciprocal_passby as reciprocal
    from src.wmrl.counterfactual_passby_scorer import LiveDreamerRanker
    benchmark.environment(True)
    case=(2600,1.,2207);prepare(case);benchmark.CASES=benchmark.CASES+(case,)
    frozen=json.loads((ROOT/'stage8_evidence/frozen_before_eval.json').read_text())
    ranker=LiveDreamerRanker(Path(frozen['checkpoint']['path']),ROOT,platform='cuda',expected_sha256=frozen['checkpoint']['sha256'])
    counts=Counter();original=reciprocal.dynamic_order_safe
    def observed(controller,order,trial,shadow,vehicles,now):
        result=original(controller,order,trial,shadow,vehicles,now)
        members=getattr(controller,'_burst_members',())
        label='burst' if members else 'ordinary'
        counts[label+'_proposed']+=1;counts[label+'_accepted']+=int(result)
        if not result:
            for key,index in [('lost_certificate',2),('lost_hard_check',3)]:
                counts[label+'_'+key]+=int(any(old[index] and not trial[k][index] for k,old in shadow.items()))
            counts[label+'_lost_feasibility']+=int(any(old[0].feasible and not trial[k][0].feasible for k,old in shadow.items()))
        if members:
            for movement in {vehicles[k].connection.movement for k in members if k in vehicles}:
                counts[label+'_'+movement+'_proposed']+=1
                counts[label+'_'+movement+'_accepted']+=int(result)
        if sum(counts.values())%100<20:
            benchmark.write(ROOT/'stage12_evidence/burst_profile_progress.json',dict(time=now,counts=counts))
        return result
    reciprocal.dynamic_order_safe=observed
    try:benchmark.run(case,'CWM-DAG',ranker,'burst_profile_v4')
    finally:
        benchmark.write(ROOT/'stage12_evidence/burst_profile.json',dict(case=case,counts=counts,
            controller_sha256=benchmark.sha(ROOT/'src/control/conflict_gap_controller.py'),
            instrumentation_sha256=benchmark.sha(Path(__file__))))


if __name__=='__main__':main()
