#!/usr/bin/env python3
"""Verify short teacher forecasts against actual original future observations."""
from pathlib import Path
import argparse,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--responses',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    summary=json.loads((a.responses/'summary.json').read_text())
    if summary['failures'] or summary['completed']!=summary['submitted']:raise ValueError('Collection incomplete')
    rows=[]
    for split in ('train','development'):
        for path in sorted((a.responses/split).rglob('done.json')):
            done=json.loads(path.read_text());pair=Path(done['pair']);runtime=pair/'controlled/runtime'
            registry=json.loads((runtime/'rl_vehicle_ids.json').read_text())
            with np.load(runtime/'rl_transitions.npz') as z:
                for line in (path.parent/'forks.jsonl').read_text().splitlines():
                    record=json.loads(line);teacher=next(b for b in record['branches'] if b['option']=='teacher');diff=[]
                    for frame in teacher['policy_forecast_trace']:
                        indices=np.flatnonzero(np.isclose(z['time'],frame['time'],atol=1e-4,rtol=0))
                        if len(indices)!=1:raise ValueError('Missing original teacher time')
                        i=indices[0]
                        for key,source in [('x','tokens'),('mask','mask'),('ctrl','controllable'),('action','action'),('lane','lane')]:
                            got=np.asarray(frame[key]);expected=z[source][i]
                            if not np.array_equal(got,expected):diff.append(dict(time=frame['time'],field=key,entries=int((got!=expected).sum())))
                        ids=[registry[v] for v in z['vid'][i] if v>=0]
                        if ids!=frame['ids']:diff.append(dict(time=frame['time'],field='entity_ids'))
                    rows.append(dict(split=split,source=str(path.parent),pair=str(pair),exact=not diff,differences=diff))
    result=dict(groups=len(rows),exact=sum(r['exact'] for r in rows),by_split={s:dict(groups=sum(r['split']==s for r in rows),exact=sum(r['split']==s and r['exact'] for r in rows)) for s in ('train','development')},rows=rows,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='rows'}))
    for row in rows:
        if not row['exact']:print(json.dumps(dict(row,differences=row['differences'][:3])))


if __name__=='__main__':main()
