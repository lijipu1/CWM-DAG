"""Continue only through passed empirical gates; preserve a concrete stop reason."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker,wait_for_memory,worker_environment
from scripts.stage12_resources import ResourceMonitor,worker_admission
from scripts.stage12_benchmark import EVIDENCE,write


def call(script,*arguments):
    wait_for_memory()
    log=EVIDENCE/'logs'/('pipeline_'+script.replace('.py','')+'_'+str(time.time_ns())+'.log')
    with log.open('x') as f,worker_admission():
        child=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts'/script),*arguments],
            env=dict(os.environ,**worker_environment()),stdout=f,stderr=subprocess.STDOUT)
    code=child.wait()
    if code:raise RuntimeError(f'{script} returned {code}; see {log.relative_to(ROOT)}')


def main():
    protect_worker();wait_for_memory()
    with ResourceMonitor(EVIDENCE/'resource_samples.jsonl'):
        while not (EVIDENCE/'operator_search_results.json').exists():time.sleep(5)
        first=json.loads((EVIDENCE/'operator_search_results.json').read_text())
        if not first['genuine_consistent_gain']:
            while not (EVIDENCE/'operator_evolution_dispatch_result.json').exists():time.sleep(5)
            second=json.loads((EVIDENCE/'operator_evolution_results.json').read_text())
            while not (EVIDENCE/'operator_pressure_results.json').exists():time.sleep(5)
            third=json.loads((EVIDENCE/'operator_pressure_results.json').read_text())
            if not (second['genuine_consistent_gain'] or third['genuine_consistent_gain']):
                write(EVIDENCE/'pipeline_stop.json',dict(stage='symbolic_gain_gate',
                    reason='None of the three preregistered rounds achieved the required consistent per-demand improvement. No unverified operator was promoted, and no official grid was started.',
                    requires_scientific_resolution=True,time=time.time()))
                return
        try:
            call('stage12_freeze.py','--prepare-models')
            call('stage12_full_development.py')
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures=[pool.submit(call,'stage12_pilot.py','pilot_a1_final'),
                         pool.submit(call,'stage12_a2_pilot.py','pilot_a2_final')]
                for future in futures:future.result()
            call('stage12_pilot_gates.py','--group','pilot_a2_final')
            call('stage12_freeze.py')
            call('stage12_batch.py','--group','scan')
            call('stage12_metrics.py','--workers','4')
            call('stage12_m2_plan.py')
            call('stage12_opportunities.py')
            call('stage12_m2_metrics.py','--cache-reused','--workers','4')
            call('stage12_batch.py','--group','m2_sota')
            call('stage12_batch.py','--group','m2_calibration')
            call('stage12_conformal.py')
            call('stage12_latency.py')
            call('stage12_m2_metrics.py','--workers','4')
            write(EVIDENCE/'pipeline_complete.json',dict(empirical_matrix_completed=True,time=time.time(),figures_pending=True))
        except BaseException as error:
            write(EVIDENCE/'pipeline_stop.json',dict(stage='empirical_pipeline',reason=repr(error),time=time.time()))
            raise


if __name__=='__main__':main()
