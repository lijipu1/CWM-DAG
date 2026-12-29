#!/usr/bin/env python3
"""Add complete teacher-array verification without overwriting source evidence.

Tripinfo rounding can conceal a replay divergence. Rejected groups stay in the
complete manifest so the independent-from-origin repair must rerun every option.
"""
from pathlib import Path
import argparse,hashlib,json,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from src.wmrl import fork_credit as F
from scripts.wmrl_build_intervention_replay import read_runtime,join_runtime,canonical_identity


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('completion','proposal','output'):ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    proposal=json.loads(a.proposal.read_text());protocol=json.loads((a.completion/'protocol.json').read_text())
    if protocol['proposal_sha256']!=hashlib.sha256(a.proposal.read_bytes()).hexdigest():raise ValueError('Proposal changed')
    expected={c['case_id'] for c in proposal['training_cards']}
    summaries=json.loads((a.completion/'completion_summary.json').read_text())
    if len(summaries)!=len(expected) or {r['case_id'] for r in summaries}!=expected:raise ValueError('Incomplete full collection')
    cases={c['card']['case_id']:c for c in F.cases(proposal['fork_sources'],F.TRAIN,.4)}
    a.output.mkdir(parents=True);results=[];audits=[]
    for path in sorted(a.completion.glob('*/completion_report.json')):
        report=json.loads(path.read_text());record=json.loads((path.parent/'forks.jsonl').read_text())
        ids=[r['case_id'] for r in report['results']]
        pairs={json.loads((Path(cases[c]['source']).parent/'done.json').read_text())['pair'] for c in ids}
        if len(pairs)!=1:raise ValueError('A completion group mixes source pairs')
        pair=Path(next(iter(pairs)))
        teacher=next(b for b in record['branches'] if b['option']=='teacher')
        retained=record['policy_replays'][teacher['name']];runtime=Path(retained['path'])
        for name,digest in retained['sha256'].items():
            if hashlib.sha256((runtime/name).read_bytes()).hexdigest()!=digest:raise ValueError('Retained teacher bytes changed')
        error=None
        try:
            joined=join_runtime(pair/'controlled/runtime',runtime,record['fork_time'],teacher['remaining_ids'])
            old=canonical_identity(*read_runtime(pair/'controlled/runtime'))
            new=canonical_identity(*joined[:3])
            if set(old)!=set(new):raise ValueError('Teacher replay schema differs')
            for key in old:np.testing.assert_array_equal(old[key],new[key],err_msg='Full teacher trajectory: '+key)
        except (AssertionError,ValueError) as e:error=str(e)
        exact=error is None
        audit=dict(group=path.parent.name,teacher_arrays_exact=exact,error=error,
                   source_report_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        report['whole_teacher_array_verification']=audit
        if not exact:
            report['teacher_continuation_matches_full_original']=False
            for row in report['results']:
                row.update(accepted=False,reason='Complete teacher arrays differ; independent origin repair required')
        else:report['validation']['whole_teacher_arrays_equal']=True
        target=a.output/path.parent.name;target.mkdir()
        (target/'completion_report.json').write_text(json.dumps(report,indent=2)+'\n')
        shutil.copyfile(path.parent/'forks.jsonl',target/'forks.jsonl')
        results.extend({k:v for k,v in r.items() if k!='rows'} for r in report['results']);audits.append(audit)
    if len(results)!=len(expected) or {r['case_id'] for r in results}!=expected:raise ValueError('Group population changed')
    protocol.update(complete_teacher_array_audit=str(a.output/'trajectory_audit.json'),
        original_completion=str(a.completion),trajectory_auditor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (a.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    (a.output/'completion_summary.json').write_text(json.dumps(results,indent=2)+'\n')
    (a.output/'trajectory_audit.json').write_text(json.dumps(audits,indent=2)+'\n')
    print(json.dumps(dict(groups=len(audits),exact=sum(r['teacher_arrays_exact'] for r in audits),
                          cases=len(results),accepted=sum(r['accepted'] for r in results))),flush=True)


if __name__=='__main__':main()
