#!/usr/bin/env python3
"""Replace every training response with its verified full-episode continuation."""
from pathlib import Path
import argparse,hashlib,json,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.wmrl import fork_credit as F,action_response as R


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('responses','completion','output'):ap.add_argument('--'+n,type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    summary=json.loads((a.completion/'completion_summary.json').read_text())
    if not all(r['accepted'] and r['all_vehicles_accounted'] for r in summary):raise ValueError('Incomplete population verification')
    original=F.cases([a.responses/'train'],F.TRAIN,.4);lookup={c['card']['case_id']:c for c in original}
    if {r['case_id'] for r in summary}!=set(lookup):raise ValueError('Training intervention population changed')
    a.output.mkdir(parents=True)
    protocol=json.loads((a.responses/'protocol.json').read_text())
    protocol.update(verified_full_completion=True,original_response_source=str(a.responses),
        completion_source=str(a.completion),completion_summary_sha256=hashlib.sha256((a.completion/'completion_summary.json').read_bytes()).hexdigest(),
        training_target_scope='first twenty steps of verified complete continuations; full outcomes not input',
        repair_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for split in ('train','development'):
        for name in ('done.json','no_candidate.json','forks.jsonl'):
            for p in (a.responses/split).rglob(name):
                out=a.output/p.relative_to(a.responses);out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,out)
    replaced=[]
    for report_path in sorted(a.completion.glob('*/completion_report.json')):
        report=json.loads(report_path.read_text());record=json.loads((report_path.parent/'forks.jsonl').read_text())
        ids=[r['case_id'] for r in report['results']];sources={lookup[c]['source'] for c in ids}
        if len(sources)!=1:raise ValueError('Group joins different original opportunities')
        dest=a.output/Path(next(iter(sources))).relative_to(a.responses)
        done_path=dest.parent/'done.json';done=json.loads(done_path.read_text())
        done['backend']=record['backend'];done['validation'].update(teacher_continuation_matches_full_original=True,
            all_vehicles_accounted=True)
        if record['backend']=='independent_from_origin_v1':done['validation']['complete_prefix_checked']=True
        done['completion_report_sha256']=hashlib.sha256(report_path.read_bytes()).hexdigest()
        done['horizon_s']=max(b['end_time'] for b in record['branches'])-record['fork_time']
        dest.write_text(json.dumps(record)+'\n');done_path.write_text(json.dumps(done,indent=2)+'\n');replaced+=ids
    if set(replaced)!=set(lookup) or len(replaced)!=len(lookup):raise ValueError('Incomplete training replacement')
    (a.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    shutil.copyfile(a.responses/'summary.json',a.output/'summary.json')
    train,tm=R.load(a.output,'train')
    if protocol.get('training_only'):
        if protocol.get('development_seeds') or any((a.output/'development').rglob('done.json')):
            raise ValueError('Training-only merge contains development cases')
        dev=[];dm=dict(cases=0,scope='training-only collection; development pools unchanged')
    else:dev,dm=R.load(a.output,'development')
    result=dict(training_cases=len(train),development_cases=len(dev),training=tm,development=dm,
        all_original_interventions_retained=True,no_outcome_selection=True)
    (a.output/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(training_cases=len(train),development_cases=len(dev))),flush=True)


if __name__=='__main__':main()
