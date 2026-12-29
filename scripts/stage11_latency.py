"""Sequential, isolated warm controller timing over six demand tiers."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_benchmark import OUT,EVIDENCE,case_name,sha,write
from scripts.stage11_resources import protect_worker,wait_for_memory


def assert_isolated():
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:args=(proc/'cmdline').read_bytes().split(b'\0')
        except OSError:continue
        if any(Path(a.decode(errors='replace')).name in ('stage11_benchmark.py','stage11_m2_benchmark.py') for a in args):
            raise RuntimeError(f'Latency requires no other simulation worker; live PID {proc.name}')


def main():
    protect_worker();wait_for_memory();assert_isolated()
    import numpy as np
    from scripts.stage11_m2_batch import invoke,GPU_METHODS
    from scripts.stage11_m2_metrics import SOTA
    plan=json.loads((EVIDENCE/'m2_plan.json').read_text());results={}
    for method in SOTA:
        results[method]={}
        for c in plan['latency']:
            case=tuple(c);flow=str(case[0])
            if method in ('NonCoop-Rule','Signal-Control'):
                results[method][flow]=dict(n=0,not_applicable=True,
                    reason='No external roadside decision process; native SUMO dynamics are outside the controller timing scope.')
                continue
            directory=OUT/'m2_latency'/case_name(case)/method
            if not (directory/'complete.json').exists():
                assert_isolated()
                if directory.exists():
                    import shutil
                    shutil.rmtree(directory)
                invoke(['--method',method,'--case',*map(str,case),'--group','m2_latency'],
                       f'm2_latency_{method}_{case_name(case)}',1 if method in GPU_METHODS else None)
            ticks={}
            for row in json.loads((directory/'latency.json').read_text()):
                ticks[row['t']]=ticks.get(row['t'],0)+row['ms']
            values=[v for t,v in ticks.items() if t>=60.]
            assert values
            results[method][flow]=dict(case=case,n=len(values),mean_ms=float(np.mean(values)),
                p50_ms=float(np.quantile(values,.5)),p95_ms=float(np.quantile(values,.95)),
                p99_ms=float(np.quantile(values,.99)),max_all_ticks_ms=max(ticks.values()),
                exceed_200ms_pct=100*sum(v>200 for v in values)/len(values),samples_ms=values,
                source_sha256=sha(directory/'latency.json'),isolated=True)
            from scripts.stage11_metrics import individual
            from scripts.stage11_m2_metrics import archive_trajectory
            individual((case,method,'m2_latency'))
            archive_trajectory(directory/'pair/controlled')
            write(EVIDENCE/'latency_progress.json',results)
    write(EVIDENCE/'latency.json',dict(results=results,
          scope='Observe + roadside decision + vehicle decision + execute; synchronous model work included. SUMO simulationStep and output serialization excluded.',
          warmup_seconds=60,roadside_budget_ms=200,case_plan=plan['latency'],
          scenario='Single isolated process per full frozen episode; physical GPU 1 for GPU methods, no concurrent simulations.'))


if __name__=='__main__':main()
