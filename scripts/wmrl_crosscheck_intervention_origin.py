#!/usr/bin/env python3
"""Independently cross-check all options at two already verified opportunities.

Select the first fitting opportunity per flow by seed/time, never by outcome.
This checks the counterfactual branches, beyond the unchanged teacher replay.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,hashlib,json,multiprocessing as mp,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from src.wmrl import fork_credit as F
from scripts.wmrl_repair_fork_from_origin import run_branch
from scripts.wmrl_build_intervention_replay import read_runtime,canonical_identity,completion_prefix


def canonical_completed(retained,remaining):
    path=Path(retained['path'])
    for name,digest in retained['sha256'].items():
        if hashlib.sha256((path/name).read_bytes()).hexdigest()!=digest:raise ValueError('Source bytes changed')
    data,ids,contract=read_runtime(path)
    data,_=completion_prefix(data,path/'tripinfo.xml',remaining)
    return canonical_identity(data,ids,contract)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('completion','proposal','output'):ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--workers',type=int,default=4);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    proposal=json.loads(a.proposal.read_text())
    cases={c['card']['case_id']:c for c in F.cases(proposal['fork_sources'],F.TRAIN,.4)}
    eligible=[]
    for path in a.completion.glob('*/completion_report.json'):
        report=json.loads(path.read_text());first=cases[report['results'][0]['case_id']]['card']
        if (report['teacher_continuation_matches_full_original'] and
            report['whole_teacher_array_verification']['teacher_arrays_exact'] and
            first['seed'] not in {1006,1012,1018,1024,1054,1060}):
            eligible.append((first['flow'],first['seed'],first['time_s'],path))
    selected=[min(row for row in eligible if row[0]==flow)[3] for flow in (1000,1400)]
    protocol=dict(selection='first fitting seed/time opportunity per flow; every action; no outcome selection',
        selected=[str(p) for p in selected],proposal_sha256=hashlib.sha256(a.proposal.read_bytes()).hexdigest(),
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                     [Path(__file__),ROOT/'scripts/wmrl_repair_fork_from_origin.py',ROOT/'scripts/wmrl_build_intervention_replay.py']})
    (a.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    reports=[]
    for path in selected:
        report=json.loads(path.read_text());source=json.loads((path.parent/'forks.jsonl').read_text())
        chosen=[cases[r['case_id']] for r in report['results']]
        pair=Path(json.loads((Path(chosen[0]['source']).parent/'done.json').read_text())['pair'])
        jobs=[(pair,a.output/c['card']['case_id'],ROOT/'configs/wmrl/entity_graph_zero.yaml',c['card']['time_s'],c) for c in chosen]
        with ProcessPoolExecutor(a.workers,mp_context=mp.get_context('spawn'),max_tasks_per_child=1) as pool:
            for case,result in zip(chosen,pool.map(run_branch,jobs)):
                cid=case['card']['case_id'];old=next(b for b in source['branches'] if b.get('case_id')==cid)
                left=canonical_completed(source['policy_replays'][cid],old['remaining_ids'])
                right=canonical_completed(result['policy_replay'],result['branch']['remaining_ids'])
                differences={}
                for name in left:
                    if not np.array_equal(left[name],right[name]):
                        differences[name]=dict(old_shape=list(left[name].shape),new_shape=list(right[name].shape),
                            differing_entries=int(np.sum(left[name]!=right[name])) if left[name].shape==right[name].shape else None)
                before=old['final_outcomes'];after=result['branch']['final_outcomes']
                if set(before)!=set(after):raise ValueError('Full outcome population differs')
                outcome_errors=[]
                for vehicle in before:
                    for name in ('time_loss','waiting_time','arrival'):
                        if abs(before[vehicle][name]-after[vehicle][name])>.0055+1e-9:
                            outcome_errors.append(dict(vehicle=vehicle,field=name,before=before[vehicle][name],after=after[vehicle][name]))
                row=dict(case_id=cid,flow=case['card']['flow'],seed=case['card']['seed'],time=case['card']['time_s'],
                         option=case['card']['option'],arrays_exact=not differences,differences=differences,
                         full_outcomes_agree=not outcome_errors,outcome_errors=outcome_errors)
                reports.append(row);(a.output/'results.json').write_text(json.dumps(reports,indent=2)+'\n')
                print(json.dumps({k:v for k,v in row.items() if k not in ('differences','outcome_errors')}),flush=True)
    if not all(r['arrays_exact'] and r['full_outcomes_agree'] for r in reports):
        raise RuntimeError('Restored counterfactuals disagree with independent origin runs; preserve evidence and repair')


if __name__=='__main__':main()
