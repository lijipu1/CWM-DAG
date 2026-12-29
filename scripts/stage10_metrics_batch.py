from concurrent.futures import ProcessPoolExecutor
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.stage10_metrics import individual,ALL_METHODS,CASES,EVIDENCE,case_name,folder

def job(item):
    case,m=item;r=individual(case,m)
    return (case,m,r is not None)
if __name__=='__main__':
    jobs=[(c,m) for m in ALL_METHODS for c in CASES if not (EVIDENCE/'metrics'/case_name(c)/(m+'.json')).exists() and (folder(c,m)/'episode_summary.json').exists()]
    with ProcessPoolExecutor(max_workers=24) as pool:
        for r in pool.map(job,jobs):print(r,flush=True)
