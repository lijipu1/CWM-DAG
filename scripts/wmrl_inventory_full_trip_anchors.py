#!/usr/bin/env python3
"""Inventory every existing training intervention for full-trip anchor evidence.

Retain all failures/neutral outcomes and the entire original vehicle population.
Apply the existing strict full-trip and both-role nonworsening criteria. A2.4s
intervention is never relabeled as a0.4s imitation target. This creates evidence
only, not Actor updates, a deployed policy or a formal traffic acceptance claim.
"""
from pathlib import Path
import argparse,hashlib,json,sys
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.wmrl_atomic_json import write
from src.wmrl.fork_credit import TRAIN


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def aggregate(rows):
    return dict(vehicles=len(rows),time_loss_effect=sum(r['time_loss_effect'] for r in rows),
        waiting_effect=sum(r['waiting_effect'] for r in rows),
        maximum_time_loss_effect=max((r['time_loss_effect'] for r in rows),default=0),
        maximum_waiting_effect=max((r['waiting_effect'] for r in rows),default=0),
        unfinished=sum(r['unfinished'] for r in rows))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--training-protocol',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    load=lambda p:json.loads(Path(p).read_text());training=load(a.training_protocol)
    if set(training['training_seeds'])!=set(TRAIN):raise ValueError('Original36 training seeds required')
    files=[a.training_protocol,Path(__file__),ROOT/'scripts/wmrl_atomic_json.py',ROOT/'src/wmrl/fork_credit.py',ROOT/'scripts/wmrl_verify_fork_completion.py']
    hashes={str(p.resolve()):sha(p) for p in files}
    result=dict(status='running',scope=__doc__,source_sha256=hashes,cases=[],roots=[],model_updated=False,
        actor_trained=False,formal_acceptance_evaluated=False,blind_used=False,development_used=False,
        criteria='Existing full_episode_weights(require_role_nonworsening=True), plus explicit collision-free teacher and complete executed-action lineage; duration0.4s required for single-action data')
    write(a.output,result)
    try:
        for folder,manifest in training['response_manifest'].items():
            root=Path(folder);protocol_path=root/'protocol.json';protocol=load(protocol_path)
            if not protocol.get('verified_full_completion'):raise ValueError('Full continuation required')
            completion=Path(protocol['completion_source']);summary_path=completion/'completion_summary.json'
            if sha(summary_path)!=protocol['completion_summary_sha256']:raise ValueError('Completion summary changed')
            summary={r['case_id']:r for r in load(summary_path)}
            reports={sha(p):p for p in sorted(completion.glob('*/completion_report.json'))}
            if len(reports)!=len(list(completion.glob('*/completion_report.json'))):raise ValueError('Duplicate report digest')
            hashes[str(protocol_path)]=sha(protocol_path);hashes[str(summary_path)]=sha(summary_path)
            used=set();root_cases=[]
            for done_path in sorted((root/'train').rglob('done.json')):
                done=load(done_path);source=done_path.parent/'forks.jsonl';pair=Path(done['pair']);seed=int(pair.name.split('_')[1])
                if seed not in TRAIN or done['backend'] not in ('isolated_restart_v1','independent_from_origin_v1') or not all(done['validation'].values()):
                    raise ValueError('Invalid training intervention')
                if done['backend']=='independent_from_origin_v1' and not done['validation'].get('complete_prefix_checked'):
                    raise ValueError('From-origin continuation lacks complete prefix verification')
                if manifest['source_sha256'].get(str(source))!=sha(source):raise ValueError('Original full training source changed')
                report_path=reports[done['completion_report_sha256']];report=load(report_path)
                if report.get('teacher_continuation_matches_full_original') is not True or not all(report['validation'].get(k) is True for k in
                    ('teacher_replays_equal','main_tripinfo_equal','complete_vehicle_outcomes','action_observation_aligned')):
                    raise ValueError('Unverified full population')
                full_source=report_path.parent/'forks.jsonl';record=load(source)
                if record!=load(full_source):raise ValueError('Merged record differs from verified complete continuation')
                for p in [done_path,source,report_path,full_source]:hashes[str(p)]=sha(p)
                teachers=[r for r in record['branches'] if r['option']=='teacher']
                if len(teachers)!=2 or {k:v for k,v in teachers[0].items() if k!='name'}!={k:v for k,v in teachers[1].items() if k!='name'}:
                    raise ValueError('Teacher repetitions differ')
                cards={r['case_id']:r for r in report['source_cases']};rows={r['case_id']:r for r in report['results']}
                branches={r['case_id']:r for r in record['branches'] if r['option']!='teacher'}
                if set(rows)!=set(cards) or set(rows)!=set(branches):raise ValueError('Incomplete branch lineage')
                for cid,row in rows.items():
                    if cid in used:raise ValueError('Duplicate training case')
                    used.add(cid);card=cards[cid];branch=branches[cid]
                    if {k:v for k,v in row.items() if k!='rows'}!=summary[cid]:raise ValueError('Summary/report mismatch')
                    if seed!=row['seed'] or seed!=card['seed'] or card['time_s']!=record['fork_time'] or card['option']!=branch['option']:
                        raise ValueError('Changed case identity')
                    if card['intervention_s']!=done['intervention_s'] or branch['intervention_s']!=done['intervention_s']:
                        raise ValueError('Changed intervention duration')
                    population=row['rows'];ids=[v['vehicle_id'] for v in population]
                    if len(set(ids))!=len(ids):raise ValueError('Repeated vehicle outcome')
                    for label,group in [('full_episode',population),('icv',[v for v in population if v['type']=='ICV']),('hdv',[v for v in population if v['type']!='ICV'])]:
                        if aggregate(group)!=row[label]:raise ValueError('Full-population aggregates did not reproduce')
                    whole=row['full_episode']
                    valid=(row['accepted'] is True and row['all_vehicles_accounted'] is True and row['all_completed'] is True
                        and not row['remaining_ids'] and whole['unfinished']==0)
                    win=bool(valid and not row['collisions'] and not teachers[0]['collisions'] and whole['time_loss_effect']<-.001
                        and max(whole['maximum_time_loss_effect'],whole['maximum_waiting_effect'])<=2
                        and row['icv']['time_loss_effect']<=0 and row['hdv']['time_loss_effect']<=0)
                    item=dict(case_id=cid,source=str(source),completion_report=str(report_path),branch_name=branch['name'],
                        seed=seed,flow=row['flow'],penetration=row['penetration'],time_s=record['fork_time'],
                        intervention_s=card['intervention_s'],option=branch['option'],full_episode=whole,icv=row['icv'],hdv=row['hdv'],
                        original_window_win=row['original_window_win'],original_window_effect=row['original_window_effect'],
                        complete_population=valid,collisions=row['collisions'],teacher_collisions=teachers[0]['collisions'],
                        full_trip_eligible=win,single_decision_eligible=win and card['intervention_s']==.4,
                        source_sha256=hashes[str(source)],completion_report_sha256=hashes[str(report_path)])
                    root_cases.append(item);result['cases'].append(item)
            if set(summary)!=used or len(root_cases)!=manifest['cases']:raise ValueError('Original training intervention population not retained')
            result['roots'].append(dict(root=str(root),cases=len(root_cases),full_trip_eligible=sum(r['full_trip_eligible'] for r in root_cases),
                single_decision_eligible=sum(r['single_decision_eligible'] for r in root_cases)))
            write(a.output,result);print(json.dumps(result['roots'][-1]),flush=True)
        if len(result['cases'])!=4968:raise ValueError('Complete4968 training interventions required')
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen evidence changed')
        eligible=[r for r in result['cases'] if r['single_decision_eligible']]
        result.update(status='complete',total_cases=len(result['cases']),frozen_files_verified=len(hashes),
            single_decision_cases=len(eligible),single_decision_seeds=sorted({r['seed'] for r in eligible}),
            single_decision_options=dict(Counter(r['option'] for r in eligible)),
            multi_decision_eligible=sum(r['full_trip_eligible'] and not r['single_decision_eligible'] for r in result['cases']))
        write(a.output,result);print(json.dumps({k:result[k] for k in ['status','total_cases','single_decision_cases','single_decision_seeds','multi_decision_eligible']}))
    except BaseException as exc:
        result.update(status='failed',error=repr(exc));write(a.output,result);raise


if __name__=='__main__':main()
