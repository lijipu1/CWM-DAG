"""Revalidation and fresh evaluation after a disclosed physical-authority fix."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage12_continue_pipeline import call
from scripts.stage12_benchmark import EVIDENCE,sha,write
from scripts.stage12_resources import ResourceMonitor
from scripts.stage11_resources import protect_worker,wait_for_memory


def main():
    protect_worker();wait_for_memory()
    assert (EVIDENCE/'guard_authority_revision.json').exists()
    try:
        with ResourceMonitor(EVIDENCE/'resource_samples.jsonl'):
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures=[pool.submit(call,'stage12_train_rl.py'),pool.submit(call,'stage12_revision_development.py')]
                for future in futures:future.result()
            result=json.loads((EVIDENCE/'guard_authority_development_gate.json').read_text());assert result['passed']
            own=result['method_gates']['CWM-DAG']
            write(EVIDENCE/'full_development_selected_gate.json',dict(passed=True,safety_and_completion=result['safety_and_completion'],
                configuration=result['fixed_configuration'],per_demand=result['per_demand']['CWM-DAG'],
                analytical_per_demand=result['per_demand']['A3_CPDAG_NRCE_DefaultOp'],mean_time_loss_gain_s=own['mean_time_loss_gain_s'],
                runs=result['runs']['CWM-DAG'],world_model_activity=result['world_model_activity'],
                validation_sha256=sha(EVIDENCE/'guard_authority_development_gate.json'),revision='guard_authority_v2'))
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures=[pool.submit(call,'stage12_pilot.py','pilot_a1_guard_v2'),
                         pool.submit(call,'stage12_a2_pilot.py','pilot_a2_guard_v2')]
                for future in futures:future.result()
            call('stage12_pilot_gates.py','--group','pilot_a2_guard_v2')
            for a in ('a1','a2'):
                source=EVIDENCE/f'pilot_{a}_guard_v2_gate.json';gate=json.loads(source.read_text());assert gate['passed']
                write(EVIDENCE/f'pilot_{a}_final_gate.json',dict(**gate,source_gate_sha256=sha(source)))
            call('stage12_revision_freeze.py')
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
            write(EVIDENCE/'pipeline_complete.json',dict(empirical_matrix_completed=True,time=time.time(),figures_pending=True,revision='guard_authority_v2'))
    except BaseException as error:
        write(EVIDENCE/'pipeline_revision_stop.json',dict(time=time.time(),reason=repr(error)))
        raise


if __name__=='__main__':main()
