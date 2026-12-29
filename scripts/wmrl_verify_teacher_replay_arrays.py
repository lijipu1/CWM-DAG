#!/usr/bin/env python3
"""Audit every retained teacher observation, entity and action against its source."""
from pathlib import Path
import argparse,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_build_intervention_replay import join_runtime,read_runtime,canonical_identity as canonical
from src.wmrl import fork_credit as F


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--completion',type=Path,required=True);ap.add_argument('--proposal',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    proposal=json.loads(a.proposal.read_text());cases={c['card']['case_id']:c for c in F.cases(proposal['fork_sources'],F.TRAIN,.4)}
    rows=[]
    for path in sorted(a.completion.glob('*/completion_report.json')):
        report=json.loads(path.read_text());case=cases[report['results'][0]['case_id']]
        pair=Path(json.loads((Path(case['source']).parent/'done.json').read_text())['pair'])
        record=json.loads((path.parent/'forks.jsonl').read_text());teacher=next(b for b in record['branches'] if b['option']=='teacher')
        branch=Path(record['policy_replays'][teacher['name']]['path'])
        joined,ids,contract,audit=join_runtime(pair/'controlled/runtime',branch,record['fork_time'],teacher['remaining_ids'])
        got=canonical(joined,ids,contract);original=canonical(*read_runtime(pair/'controlled/runtime'));diff={}
        for k in got:
            if got[k].shape!=original[k].shape:diff[k]=dict(shape=[list(got[k].shape),list(original[k].shape)]);continue
            bad=got[k]!=original[k]
            if bad.any():
                d=dict(entries=int(bad.sum()),first_frame=int(np.argwhere(bad)[0,0]))
                if got[k].dtype.kind not in ('O','U','S','b'):d['maximum_absolute']=float(np.abs(got[k].astype(float)-original[k].astype(float)).max())
                diff[k]=d
        rows.append(dict(group=path.parent.name,source=str(pair),backend=record['backend'],exact=not diff,differences=diff,join=audit))
    result=dict(groups=len(rows),exact=sum(r['exact'] for r in rows),rows=rows,
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='rows'}))
    for row in rows:
        if not row['exact']:print(json.dumps(row))


if __name__=='__main__':main()
