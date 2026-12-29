"""Resume from the corrected full-model study without overwriting failed gates."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage12_continue_pipeline import call
from scripts.stage12_benchmark import EVIDENCE,write
from scripts.stage12_resources import ResourceMonitor
from scripts.stage11_resources import protect_worker,wait_for_memory


def main():
    protect_worker();wait_for_memory()
    with ResourceMonitor(EVIDENCE/'resource_samples.jsonl'):
        result=EVIDENCE/'wm_rankonly_search_results.json'
        while not result.exists():time.sleep(5)
        if not json.loads(result.read_text())['passed']:
            write(EVIDENCE/'pipeline_rankonly_stop.json',dict(time=time.time(),stage='full_model_development',
                reason='The preregistered ranking-only full-model configuration did not meet the unchanged per-demand benefit criterion. No official evaluation or promotion was performed.'))
            return
        try:
            call('stage12_activate_full_model.py')
            call('stage12_freeze.py','--prepare-models')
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
            call('stage12_comparison_tables.py')
            write(EVIDENCE/'pipeline_complete.json',dict(empirical_matrix_completed=True,time=time.time(),figures_pending=True))
        except BaseException as error:
            write(EVIDENCE/'pipeline_rankonly_stop.json',dict(time=time.time(),stage='selected_empirical_pipeline',reason=repr(error)))
            raise


if __name__=='__main__':main()
