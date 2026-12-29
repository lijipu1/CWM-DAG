import sys,subprocess,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage9_benchmark import OUT,EVIDENCE,case_name,write
METHODS=('VTL-Phase','FCFS-AIM','VP-DFST','PPO','MAPPO','SAC','A5_CPDAG_NRCE_LLM6','Ours')

def main():
    for method in METHODS:
        for flow in (800,1200,1400):
            case=(flow,.6,42);p=OUT/'latency_profile'/case_name(case)/method/'complete.json'
            if p.exists():continue
            log=EVIDENCE/('latency_'+method+f'_{flow}.log')
            with log.open('w') as f:
                subprocess.run([sys.executable,str(ROOT/'scripts/stage9_benchmark.py'),'--method',method,'--case',*map(str,case),'--profile'],stdout=f,stderr=subprocess.STDOUT,check=True)
    results={}
    for method in METHODS:
        results[method]={}
        for flow in (800,1200,1400):
            rows=json.loads((OUT/'latency_profile'/case_name((flow,.6,42))/method/'latency.json').read_text())
            ticks={}
            for r in rows:ticks[r['t']]=ticks.get(r['t'],0)+r['ms']
            cold=max(ticks.values());times=[v for t,v in ticks.items() if t>=60.]
            results[method][str(flow)]=dict(n=len(times),mean_ms=float(np.mean(times)),p50_ms=float(np.quantile(times,.5)),p95_ms=float(np.quantile(times,.95)),p99_ms=float(np.quantile(times,.99)),max_all_ticks_ms=cold,exceed_200ms_pct=100*sum(v>200 for v in times)/len(times),samples_ms=times)
    write(EVIDENCE/'latency.json',dict(results=results,scope='observe + roadside + vehicle decision + execute, synchronized action/scorer outputs and latent posterior carry; excludes SUMO simulationStep and runner CSV logging; controller-internal bookkeeping included; warm samples t>=60 s',scenario='p=.6, seed=42, full episode per method and flow; profiling episodes sequential; independent benchmark/QA jobs may overlap; co-tenant GPU workload not interrupted'))
if __name__=='__main__':main()
