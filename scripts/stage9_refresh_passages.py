"""Recompute conservative, path-matched rolling passages; preserve prior caches."""
from pathlib import Path
import sys,json,shutil
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage9_metrics import passages,read_rows,folder,source_pair
from scripts.stage9_benchmark import EVIDENCE,write

def refresh(p):
    d=json.loads(p.read_text())
    if d.get('passage_metric_version')==3:return str(p),'cached'
    old=EVIDENCE/'metrics_superseded_passage_v1'/p.relative_to(EVIDENCE/'metrics');old.parent.mkdir(parents=True,exist_ok=True)
    if not old.exists():shutil.copyfile(p,old)
    case=tuple(d['case']);ledger=json.loads((source_pair(case)/'controlled/runtime/passby_passages.json').read_text());opp=ledger['opportunities']
    ps=passages(read_rows(folder(case,d['method'])/'vehicle_trajectory.csv'),opp);roll=missing=0
    for u,v,a,b,i in opp:
        pair=[ps[(u,a,b,i)],ps[(v,b,a,i)]]
        complete=all(r['entered'] and r['cleared'] and r['minimum_speed_mps'] is not None for r in pair)
        missing+=not complete;roll+=complete and all(r['minimum_speed_mps']>=3. for r in pair)
    d.update(rolling_count=int(roll),rolling_missing=missing,passages=[dict(key=list(k),**r) for k,r in ps.items()],passage_metric_version=3)
    write(p,d);return str(p),roll
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=6) as pool:
        for p,r in pool.map(refresh,sorted((EVIDENCE/'metrics').glob('*/*.json'))):print(p,r,flush=True)
