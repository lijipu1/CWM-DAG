#!/usr/bin/env python3
"""Extend every preselected training card to the original episode end.

Replays the exact recorded action intervention. This is offline evidence about
these interventions, not a trained policy or a full safety acceptance run.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse, hashlib, json, shutil, sys
import multiprocessing
import xml.etree.ElementTree as ET
import numpy as np
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.wmrl import fork_credit as C


def trips(path):
    return {r.attrib['id']:r.attrib for r in ET.parse(path).getroot().findall('tripinfo')}


def verify_group(job):
    from scripts.cf_fork_probe import run_probe
    from scripts.wmrl_fork_collect import validate_collection, ENTITY_OPTIONS
    from src.evaluation.counterfactual_fork import Branch
    pair,out,config,cases,verify_existing,state_precision=job[:6];pair=Path(pair);out=Path(out)
    retention=dict(retain_policy_replay=True) if len(job)>6 and job[6] else {}
    if (out/'completion_report.json').exists():raise FileExistsError('Preserve existing validation')
    if not verify_existing:
        if out.exists():raise FileExistsError(out)
        out.mkdir(parents=True)
    cfg=yaml.safe_load((pair/'controlled_config.yaml').read_text())
    end=sum(float(cfg[k]) for k in ('warmup_seconds','simulation_seconds','cooldown_seconds'))
    start=cases[0]['card']['time_s']
    def planner(controller,now,_lib):
        if abs(now-start)>1e-6:return []
        branches=[Branch('teacher',meta=dict(cand=None,option='teacher',**retention))]
        for case in cases:
            old=case['branch'];cid=case['card']['case_id'];vid=old['cand']
            act=ENTITY_OPTIONS[old['option']];hold=old['intervention_s']
            def prepare(twin,_lib,_now,vid=vid,act=act):
                twin.rl_override={vid:act};twin._rl_updated=-1e9
            def expire(twin,_lib,now,deadline=start+hold):
                if now>=deadline-1e-6:twin.rl_override={}
            branches.append(Branch(cid,prepare=prepare,before_decision=expire,
                meta=dict(cand=vid,option=old['option'],intervention_s=hold,case_id=cid,**retention)))
        branches.append(Branch('teacher_repeat',meta=dict(cand=None,option='teacher',**retention)))
        return branches
    if not verify_existing:
        run_probe(pair,out,yaml.safe_load(Path(config).read_text()),planner=planner,horizon_s=end-start,state_precision=state_precision)
    validation=validate_collection(pair,out,1)
    record=json.loads((out/'forks.jsonl').read_text())
    if abs(record['fork_time']-start)>1e-6:raise ValueError('Fork time changed')
    reference=next(b for b in record['branches'] if b['option']=='teacher')
    original=trips(pair/'controlled/tripinfo.xml');native=trips(pair/'native_baseline/tripinfo.xml')
    demand=ET.parse(cfg['paths']['route_file']).getroot()
    vehicle_types={r.attrib['id']:r.attrib.get('type','') for r in demand.findall('vehicle')}
    if set(original)!=set(native) or set(original)!=set(vehicle_types):
        raise ValueError('Original full demand or outcome population differs')
    # Everyone not yet arrived at the fork must have an explicit branch outcome.
    expected={v for v,r in original.items() if float(r['arrival'])>=start or float(r['arrival'])<0}
    if set(reference['final_outcomes'])!=expected:
        raise ValueError('Teacher restart omitted or added future vehicles')
    mismatches=[]
    for vid,row in reference['final_outcomes'].items():
        for dest,source in [('time_loss','timeLoss'),('waiting_time','waitingTime'),('arrival','arrival')]:
            # Main XML uses two decimals; restarted XML uses three. Compare
            # their represented intervals, not unrounded floats as exact values.
            text=original[vid][source];places=len(text.partition('.')[2])
            tolerance=.5*10**(-places)+.0005+1e-9
            if abs(row[dest]-float(text))>tolerance:
                mismatches.append(dict(vehicle_id=vid,field=dest,main=float(text),restart=row[dest],tolerance=tolerance))
    if mismatches:
        rejected=[dict(case_id=c['card']['case_id'],accepted=False,reason='Unchanged teacher continuation diverged',
                       teacher_mismatched_fields=len(mismatches),formal_acceptance_evaluated=False) for c in cases]
        (out/'completion_report.json').write_text(json.dumps(dict(validation=validation,
            teacher_continuation_matches_full_original=False,mismatches=mismatches,results=rejected),indent=2)+'\n')
        return rejected
    report=[]
    for case in cases:
        cid=case['card']['case_id'];branch=next(b for b in record['branches'] if b.get('case_id')==cid)
        if branch['executed_first_action']!=case['branch']['executed_first_action']:
            raise ValueError('The action changed relative to the original short fork')
        outcomes=branch['final_outcomes']
        if set(outcomes)!=expected:raise ValueError('Candidate full population differs')
        rows=[]
        for vid,old in original.items():
            b=outcomes.get(vid,dict(time_loss=float(old['timeLoss']),waiting_time=float(old['waitingTime']),
                                   arrival=float(old['arrival']),unfinished=float(old['arrival'])<0))
            # Equal-precision branch-vs-branch deltas; completed prefix is shared.
            ref=reference['final_outcomes'].get(vid,b)
            rows.append(dict(vehicle_id=vid,type=vehicle_types[vid],
                time_loss_effect=b['time_loss']-ref['time_loss'],
                waiting_effect=b['waiting_time']-ref['waiting_time'],
                time_loss_vs_native=b['time_loss']-float(native[vid]['timeLoss']),
                waiting_vs_native=b['waiting_time']-float(native[vid]['waitingTime']),unfinished=b['unfinished']))
        def aggregate(rows):
            return dict(vehicles=len(rows),time_loss_effect=sum(r['time_loss_effect'] for r in rows),
                waiting_effect=sum(r['waiting_effect'] for r in rows),
                maximum_time_loss_effect=max((r['time_loss_effect'] for r in rows),default=0),
                maximum_waiting_effect=max((r['waiting_effect'] for r in rows),default=0),
                unfinished=sum(r['unfinished'] for r in rows))
        whole=aggregate(rows)
        if branch['end_time']<end-1e-5 and (whole['unfinished'] or branch['remaining_ids']):
            raise ValueError('Truncated continuation before complete demand arrival')
        result=dict(case_id=cid,accepted=True,flow=case['card']['flow'],seed=case['card']['seed'],penetration=case['card']['penetration'],
            original_window_effect=case['card']['total_time_loss_effect'],original_window_win=case['card']['verified_window_win'],
            full_episode=whole,icv=aggregate([r for r in rows if r['type']=='ICV']),
            hdv=aggregate([r for r in rows if r['type']!='ICV']),
            end_time=branch['end_time'],remaining_ids=branch['remaining_ids'],collisions=branch['collisions'],
            all_vehicles_accounted=True,all_completed=not whole['unfinished'] and not branch['remaining_ids'],
            formal_acceptance_evaluated=False,rows=rows)
        report.append(result)
    evidence=dict(scope='entire original demand through the unchanged episode end',
        validation=validation,teacher_continuation_matches_full_original=True,
        source_cases=[c['card'] for c in cases],config_sha256=hashlib.sha256(Path(config).read_bytes()).hexdigest(),
        route_sha256=hashlib.sha256(Path(cfg['paths']['route_file']).read_bytes()).hexdigest(),results=report)
    (out/'completion_report.json').write_text(json.dumps(evidence,indent=2)+'\n')
    # Raw records and main tripinfo remain; remove only disposable SUMO state/FCD.
    for path in (out/'state',out/'controlled/fcd.xml'):
        if path.is_dir():shutil.rmtree(path)
        elif path.exists():path.unlink()
    return [{k:v for k,v in r.items() if k!='rows'} for r in report]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--proposal',type=Path,required=True)
    ap.add_argument('--config',type=Path,default=ROOT/'configs/wmrl/entity_graph_zero.yaml')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=2)
    ap.add_argument('--verify-existing',action='store_true',help='Validate already completed raw simulations; never rerun or overwrite them')
    ap.add_argument('--state-precision',type=int,choices=[15,17],default=17)
    ap.add_argument('--retain-policy-replay',action='store_true',help='Keep all branch policy trajectories for independent full-return supervised learning')
    a=ap.parse_args()
    if a.output.exists() and not a.verify_existing:raise FileExistsError('Keep earlier completion evidence')
    if a.workers<1:raise ValueError('Positive workers required')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(a.output.parent).free<50*1024**3:raise RuntimeError('Requires 50 GiB free storage')
    proposal=json.loads(a.proposal.read_text());selected={c['case_id'] for c in proposal['training_cards']}
    cases=[c for c in C.cases(proposal['fork_sources'],C.TRAIN,proposal['action_interval_s']) if c['card']['case_id'] in selected]
    if {c['card']['case_id'] for c in cases}!=selected:raise ValueError('Missing preselected cases')
    a.output.mkdir(exist_ok=a.verify_existing);groups={}
    for c in cases:
        done=json.loads((Path(c['source']).parent/'done.json').read_text())
        groups.setdefault((done['pair'],c['card']['time_s']),[]).append(c)
    manifest=dict(proposal_sha256=hashlib.sha256(a.proposal.read_bytes()).hexdigest(),state_precision=a.state_precision,retain_policy_replay=a.retain_policy_replay,
        all_preselected_cases=sorted(selected),selection='Every original card, including failures and neutral; no new outcome selection',
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),ROOT/'scripts/cf_fork_probe.py',ROOT/'src/evaluation/counterfactual_fork.py',ROOT/'src/evaluation/counterfactual_worker.py']})
    if a.verify_existing:
        previous=json.loads((a.output/'protocol.json').read_text())
        if any(previous[k]!=manifest[k] for k in ('proposal_sha256','all_preselected_cases')):
            raise ValueError('Existing raw simulations belong to a different protocol')
    signature=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    manifest_path=a.output/(f'verification_protocol_{signature}.json' if a.verify_existing else 'protocol.json')
    if manifest_path.exists():raise FileExistsError(manifest_path)
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    jobs=[(pair,a.output/f'group_{i:02d}',a.config,cases,a.verify_existing,a.state_precision,a.retain_policy_replay) for i,((pair,t),cases) in enumerate(groups.items())]
    with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context('spawn'),max_tasks_per_child=1) as pool:
        results=[]
        for rows in pool.map(verify_group,jobs):
            results+=rows;print(json.dumps(rows),flush=True)
    (a.output/'completion_summary.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':main()
