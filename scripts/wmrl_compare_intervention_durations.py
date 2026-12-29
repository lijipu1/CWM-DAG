#!/usr/bin/env python3
"""Compare all short and sustained training interventions without winner selection."""
from pathlib import Path
import argparse,json,hashlib,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from src.wmrl import action_response as R


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--short',type=Path,required=True);ap.add_argument('--sustained',type=Path,required=True)
    ap.add_argument('--short-completion',type=Path,required=True);ap.add_argument('--sustained-completion',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    report={}
    for name,root,completion in [('short',a.short,a.short_completion),('sustained',a.sustained,a.sustained_completion)]:
        rows,manifest=R.load(root,'train');outcomes=json.loads((completion/'completion_summary.json').read_text())
        if len(rows)!=600 or len(outcomes)!=600 or not all(v['accepted'] for v in outcomes):raise ValueError('Full fixed intervention pool required')
        metadata={c['case_id']:c for p in completion.glob('*/completion_report.json') for c in json.loads(p.read_text())['source_cases']}
        groups={}
        for opt in sorted({r['metadata']['option'] for r in rows}):
            cases=[r for r in rows if r['metadata']['option']==opt];effects=[r['full_episode']['time_loss_effect'] for r in outcomes if metadata[r['case_id']]['option']==opt]
            assert len(cases)==len(effects)
            motion={}
            for h in (5,20):
                changed=0;squared=np.zeros(2);contexts=0
                for r in cases:
                    alive=r['prefix_mask'][-1]*r['target_alive'][1:h+1,0]*r['target_alive'][1:h+1,1]
                    diff=(r['target_x'][1:h+1,1]-r['target_x'][1:h+1,0])[...,[15,16]]*np.array([100,14])
                    changed+=int(np.any((np.abs(diff)>np.array([.1,.1]))&alive[...,None].astype(bool)))
                    squared+=(diff**2*alive[...,None]).sum((0,1));contexts+=alive.sum()
                motion[str(h)]=dict(cases_with_motion_over_0p1m_or_0p1mps=changed,rms_distance_m=float(np.sqrt(squared[0]/max(contexts,1))),rms_speed_mps=float(np.sqrt(squared[1]/max(contexts,1))))
            groups[opt]=dict(cases=len(cases),full_return_better=sum(e<-.001 for e in effects),full_return_worse=sum(e>.001 for e in effects),mean_absolute_full_time_loss_effect=float(np.mean(np.abs(effects))),motion=motion)
        report[name]=dict(source=str(root),completion=str(completion),cases=manifest,options=groups)
    result=dict(domains=report,no_outcome_filtering=True,formal_acceptance_evaluated=False,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    for name,r in report.items():print(json.dumps(dict(domain=name,options=r['options'])),flush=True)


if __name__=='__main__':main()
