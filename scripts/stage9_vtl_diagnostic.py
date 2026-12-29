from concurrent.futures import ThreadPoolExecutor
import sys,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage9_benchmark import CASES,case_name

def job(case):
    with (ROOT/'stage9_evidence'/('vtl_full_'+case_name(case)+'.log')).open('x') as log:
        p=subprocess.run([sys.executable,str(ROOT/'scripts/stage9_benchmark.py'),'--method','VTL-Phase','--case',*map(str,case)],stdout=log,stderr=subprocess.STDOUT)
    print(case,p.returncode,flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(job,CASES))
