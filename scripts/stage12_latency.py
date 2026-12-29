"""Isolated warm-run decision latency, with native simulation timing excluded."""
from pathlib import Path
import json,os,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage12_benchmark import EVIDENCE,OUT,case_name,sha,write
from scripts.stage12_batch import invoke,ACCELERATED
from scripts.stage12_resources import ResourceMonitor
from scripts.stage11_resources import protect_worker,wait_for_memory


def assert_isolated():
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        if p.parent.name==str(os.getpid()):continue
        try:args=[a.decode() for a in p.read_bytes().split(b'\0') if a]
        except (OSError,UnicodeError):continue
        if args and Path(args[0]).name.startswith('python') and any(Path(a).name in (
            'stage12_benchmark.py','stage12_m2_benchmark.py','stage12_operator_search.py',
            'stage12_native.py','stage12_batch.py','stage12_train_rl.py') for a in args):
            raise RuntimeError('Latency requires all simulation dispatchers and workers to finish: '+p.parent.name)


def main():
    protect_worker();wait_for_memory();assert_isolated()
    import numpy as np
    from scripts.stage12_m2_metrics import SOTA,archive_trajectory
    from scripts.stage12_metrics import individual
    plan=dict(latency=[(q,1.,42) for q in (800,1200,1600,2000,2400,2800,3000)])
    path=EVIDENCE/'latency_plan.json'
    if path.exists():assert json.loads(path.read_text())==json.loads(json.dumps(plan))
    else:write(path,plan)
    results={}
    with ResourceMonitor(EVIDENCE/'resource_samples.jsonl'):
        for method in SOTA:
            results[method]={}
            for case in plan['latency']:
                assert_isolated();wait_for_memory()
                if method in ('NonCoop-Rule','Signal-Control'):
                    results[method][str(case[0])]=dict(n=0,not_applicable=True,
                        reason='Native embedded signal/vehicle logic is outside the external decision timer; no zero latency is imputed.')
                    continue
                result=invoke(case,method,'m2_latency',1 if method in ACCELERATED else None)
                assert result['returncode']==0
                directory=OUT/'m2_latency'/case_name(case)/method
                ticks={}
                for row in json.loads((directory/'latency.json').read_text()):
                    ticks[row['t']]=ticks.get(row['t'],0.)+row['ms']
                values=[v for t,v in sorted(ticks.items()) if t>=60.];assert values
                results[method][str(case[0])]=dict(case=case,n=len(values),mean_ms=float(np.mean(values)),
                    p50_ms=float(np.quantile(values,.5)),p95_ms=float(np.quantile(values,.95)),
                    p99_ms=float(np.quantile(values,.99)),max_all_ticks_ms=max(ticks.values()),
                    exceed_200ms_pct=100*sum(v>200 for v in values)/len(values),samples_ms=values,
                    source_sha256=sha(directory/'latency.json'),isolated=True)
                individual((case,method,'m2_latency'));archive_trajectory(directory/'pair/controlled')
                write(EVIDENCE/'latency_progress.json',results)
    write(EVIDENCE/'latency_s12.json',dict(results=results,warmup_seconds=60,roadside_budget_ms=200,
        case_plan=plan['latency'],scope='Observe, roadside and vehicle decisions, execute; synchronous model work included. Simulation stepping and serialization excluded. Max-Pressure measures the external signal decision and command only.',
        scenario='One process at a time, no concurrent simulations.'))


if __name__=='__main__':main()
