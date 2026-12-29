"""Sequential warm/cold end-to-end controller profiling; cached unchanged arms."""
from pathlib import Path
import sys,subprocess,os,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage10_benchmark import OUT,EVIDENCE,case_name,write,sha
CHANGED=('FCFS-AIM','VP-DFST','A5_CPDAG_NRCE_LLM6','Ours')
def main():
    old=json.loads((ROOT/'stage9_evidence/latency.json').read_text());results={k:v for k,v in old['results'].items() if k not in CHANGED}
    for method in CHANGED:
        results[method]={}
        for flow in (800,1200,1400):
            case=(flow,.6,42);d=OUT/'latency_profile'/case_name(case)/method
            if not (d/'complete.json').exists():
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='0' if method=='Ours' else '')
                with (EVIDENCE/'logs'/f'latency_{method}_{flow}.log').open('x') as log:
                    subprocess.run([sys.executable,str(ROOT/'scripts/stage10_benchmark.py'),'--method',method,'--case',*map(str,case),'--profile'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            ticks={}
            for r in json.loads((d/'latency.json').read_text()):ticks[r['t']]=ticks.get(r['t'],0)+r['ms']
            values=[v for t,v in ticks.items() if t>=60.]
            results[method][str(flow)]=dict(n=len(values),mean_ms=float(np.mean(values)),p50_ms=float(np.quantile(values,.5)),p95_ms=float(np.quantile(values,.95)),p99_ms=float(np.quantile(values,.99)),max_all_ticks_ms=max(ticks.values()),exceed_200ms_pct=100*sum(v>200 for v in values)/len(values),samples_ms=values,source_sha256=sha(d/'latency.json'))
    write(EVIDENCE/'latency.json',dict(results=results,scope=old['scope'],scenario='Sequential Stage 10 full p=.6 seed42 episodes at each flow; changed arms freshly profiled. Unchanged arm timings cached from Stage 9.',cached_source_sha256=sha(ROOT/'stage9_evidence/latency.json')))
if __name__=='__main__':main()
