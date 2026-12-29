from concurrent.futures import ThreadPoolExecutor
import subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.stage9_benchmark import CASES,OUT,case_name
METHODS=('VTL-Phase','FCFS-AIM','VP-DFST','A1_Courtesy_1D','A2_CPDAG_NoNRCE','A3_CPDAG_NRCE_DefaultOp','A4_CPDAG_NRCE_Random6','A5_CPDAG_NRCE_LLM6')
def job(item):
    method,case=item
    if (OUT/case_name(case)/method/'complete.json').exists():return
    log=ROOT/'stage9_evidence'/('run_'+method+'_'+case_name(case)+'.log')
    with log.open('x') as f:
        result=subprocess.run([sys.executable,str(ROOT/'scripts/stage9_benchmark.py'),'--method',method,'--case',*map(str,case)],stdout=f,stderr=subprocess.STDOUT)
    print(method,case,result.returncode,flush=True)
    if result.returncode:raise RuntimeError(str(log))
if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(job,[(m,c) for m in METHODS for c in CASES]))
