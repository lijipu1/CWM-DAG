#!/usr/bin/env python3
"""Repair rejected saved-state forks by independent complete episode execution.

No simulator state is restored. Verify the entire pre-action trajectory, both
independent teacher episodes, the exact requested action and all demand outcomes.
Keep the original rejected evidence and publish a new merged evidence directory.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,hashlib,json,multiprocessing,shutil,sys
import numpy as np
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.wmrl import fork_credit as F,arrivals as A
from scripts.wmrl_build_intervention_replay import read_runtime,canonical_identity as canonical
from scripts.wmrl_verify_fork_completion import trips,verify_group


def verify_prefix(original,candidate,start,teacher=False):
    old,oi,oc=read_runtime(original);new,ni,nc=read_runtime(candidate)
    for key in ('schema','execution_schema','interval_s','bilateral','delay_max_s','rush_max_s','geometry_sha256'):
        if oc[key]!=nc[key]:raise ValueError('Online controller contract differs')
    old=canonical(old,oi,oc);new=canonical(new,ni,nc)
    if set(old)!=set(new):raise ValueError('Replay fields differ')
    if teacher:
        for key in old:np.testing.assert_array_equal(old[key],new[key],err_msg='Teacher whole replay: '+key)
    else:
        old_keep=old['time']<start-1e-5;new_keep=new['time']<start-1e-5
        for key in old:np.testing.assert_array_equal(old[key][old_keep],new[key][new_keep],err_msg='Pre-intervention prefix: '+key)
        i=np.flatnonzero(np.isclose(old['time'],start,rtol=0,atol=1e-5));j=np.flatnonzero(np.isclose(new['time'],start,rtol=0,atol=1e-5))
        if len(i)!=1 or len(j)!=1:raise ValueError('Missing intervention clock')
        for key in ('tokens','mask','vid','movement','controllable','lane'):
            np.testing.assert_array_equal(old[key][i[0]],new[key][j[0]],err_msg='First observation: '+key)
    return int((old['time']<start-1e-5).sum())


def run_branch(job):
    pair,out,config,start,case=job;pair=Path(pair);out=Path(out);out.mkdir(parents=True)
    from scripts.cf_fork_probe import probe_config
    from scripts.wmrl_fork_collect import ENTITY_OPTIONS
    from src.baselines.rule_episode_runner import RuleEpisodeRunner
    from src.control.conflict_gap_controller import ConflictGapConfig,ConflictGapController
    from src.evaluation.counterfactual_worker import forecast_frames,policy_frame
    gap=ConflictGapConfig.from_mapping(yaml.safe_load(Path(config).read_text()))
    teacher=case is None;old=case['branch'] if case else None
    class Hook:
        def on_start(self,**kw):self.controller=kw['controller'];self.last=0.;self.triggered=False
        def before_observe(self,**kw):
            now=kw['simulation_time'];self.last=now
            if not teacher and abs(now-start)<1e-6:
                self.controller.rl_override={old['cand']:ENTITY_OPTIONS[old['option']]}
                self.controller._rl_updated=-1e9;self.triggered=True
            if self.triggered and now>=start+old['intervention_s']-1e-6:self.controller.rl_override={}
        def audit(self):return dict(backend='independent_from_origin_v1',intervention_applied=self.triggered)
    hook=Hook()
    def factory(**kw):return ConflictGapController(project_root=ROOT,gap_config=gap,audit_dir=out/'controlled/runtime',**kw)
    summary=RuleEpisodeRunner(ROOT).run(probe_config(pair,out),controller_factory=factory,scenario_hook=hook,reuse_existing_route=True)
    if summary.get('training_terminated_early') or summary.get('supervision_failure'):
        raise ValueError('Normal episode stopped before its original completion condition')
    prefix_frames=verify_prefix(pair/'controlled/runtime',out/'controlled/runtime',start,teacher)
    original=trips(pair/'controlled/tripinfo.xml');actual=trips(out/'controlled/tripinfo.xml')
    demand=ET_parse_demand(pair)
    if set(actual)!=set(demand) or set(actual)!=set(original):raise ValueError('Full demand outcome population differs')
    if teacher and actual!=original:raise ValueError('Independent teacher full tripinfo differs')
    if not teacher and not hook.triggered:raise ValueError('Intervention was never applied')
    log=[r for r in hook.controller.rl_log if r[0]>=start-1e-6]
    if not log or abs(log[0][0]-start)>1e-6:raise ValueError('Incorrect intervention frame')
    action=log[0][5].tolist()
    if not teacher and action!=old['executed_first_action']:raise ValueError('Actual action differs from original short fork')
    frame=policy_frame(log[0]);observation={k:v for k,v in frame.items() if k!='action'}
    expected={v for v,r in original.items() if float(r['arrival'])>=start or float(r['arrival'])<0}
    final={v:dict(time_loss=float(actual[v]['timeLoss']),waiting_time=float(actual[v]['waitingTime']),
        arrival=float(actual[v]['arrival']),unfinished=float(actual[v]['arrival'])<0) for v in expected}
    remaining=[v for v,r in final.items() if r['unfinished']]
    end=hook.last+float(yaml.safe_load((pair/'controlled_config.yaml').read_text())['simulation_step'])
    branch=dict(option='teacher' if teacher else old['option'],cand=None if teacher else old['cand'],
        initial_time_loss={},arrived=sorted(v for v,r in final.items() if not r['unfinished']),remaining_ids=sorted(remaining),
        final_outcomes=final,executed_first_action=action,policy_forecast_trace=forecast_frames(log,start),
        policy_action_trace=[dict(time=r[0],action=r[5].tolist(),ids=r[3]) for r in log if r[0]<start+(0 if teacher else old['intervention_s'])+1e-6],
        collisions=sorted(hook.controller.collided_ids) if hasattr(hook.controller,'collided_ids') else [],
        collision_count=summary['collision_count'],teleport_count=summary['teleport_count'],end_time=end)
    if branch['collision_count'] and not branch['collisions']:raise ValueError('Cannot identify branch collision population')
    if not teacher:branch.update(case_id=case['card']['case_id'],intervention_s=old['intervention_s'])
    # Preserve the complete run; assembler consumes only its post-intervention suffix.
    retained=out/'policy_suffix';retained.mkdir()
    raw,ids,contract=read_runtime(out/'controlled/runtime');keep=raw['time']>=start-1e-5
    np.savez_compressed(retained/'rl_transitions.npz',**{k:v[keep] for k,v in raw.items()})
    for name in ('rl_vehicle_ids.json','rl_contract.json'):shutil.copyfile(out/'controlled/runtime'/name,retained/name)
    shutil.copyfile(out/'controlled/tripinfo.xml',retained/'tripinfo.xml')
    result=dict(branch=branch,observation=observation,prefix_frames_exact=prefix_frames,
        policy_replay=dict(path=str(retained),sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in retained.iterdir()}))
    (out/'result.json').write_text(json.dumps(result)+'\n')
    # Full policy and tripinfo remain; FCD is an unneeded duplicate trajectory.
    if (out/'controlled/fcd.xml').exists():(out/'controlled/fcd.xml').unlink()
    return result


def ET_parse_demand(pair):
    import xml.etree.ElementTree as ET
    cfg=yaml.safe_load((pair/'controlled_config.yaml').read_text())
    return {r.attrib['id']:r.attrib for r in ET.parse(cfg['paths']['route_file']).getroot().findall('vehicle')}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--completion',type=Path,required=True);ap.add_argument('--proposal',type=Path,required=True)
    ap.add_argument('--config',type=Path,default=ROOT/'configs/wmrl/entity_graph_zero.yaml')
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--workers',type=int,default=4);a=ap.parse_args()
    if a.output.exists():raise FileExistsError('Keep failed repair evidence')
    a.output.mkdir(parents=True)
    proposal=json.loads(a.proposal.read_text());protocol=json.loads((a.completion/'protocol.json').read_text())
    if protocol['proposal_sha256']!=hashlib.sha256(a.proposal.read_bytes()).hexdigest():raise ValueError('Proposal changed')
    cases={c['card']['case_id']:c for c in F.cases(proposal['fork_sources'],F.TRAIN,.4)}
    required={c['case_id'] for c in proposal['training_cards']};results=[];source_hashes={}
    for report_path in sorted(a.completion.glob('*/completion_report.json')):
        report=json.loads(report_path.read_text());group=a.output/report_path.parent.name;group.mkdir()
        source_hashes[str(report_path)]=hashlib.sha256(report_path.read_bytes()).hexdigest()
        if report['teacher_continuation_matches_full_original']:
            shutil.copyfile(report_path,group/'completion_report.json');shutil.copyfile(report_path.parent/'forks.jsonl',group/'forks.jsonl')
            results.extend({k:v for k,v in r.items() if k!='rows'} for r in report['results']);continue
        cards=[cases[r['case_id']] for r in report['results']]
        pair=Path(json.loads((Path(cards[0]['source']).parent/'done.json').read_text())['pair']);start=cards[0]['card']['time_s']
        jobs=[(pair,group/'runs'/str(i),a.config,start,c) for i,c in enumerate([None,*cards,None])]
        with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context('spawn'),max_tasks_per_child=1) as pool:
            values=[]
            for v in pool.map(run_branch,jobs):
                values.append(v);print(json.dumps(dict(group=group.name,completed=len(values),total=len(jobs))),flush=True)
        record=dict(fork_time=start,backend='independent_from_origin_v1',branches=[],policy_replays={},observation=values[0]['observation'])
        for i,v in enumerate(values):
            if v['observation']!=record['observation']:raise ValueError('Branch initial observations differ')
            name='teacher' if i==0 else 'teacher_repeat' if i==len(values)-1 else cards[i-1]['card']['case_id']
            record['branches'].append(dict(v['branch'],name=name));record['policy_replays'][name]=v['policy_replay']
        (group/'forks.jsonl').write_text(json.dumps(record)+'\n')
        (group/'controlled').mkdir();shutil.copyfile(group/'runs/0/controlled/tripinfo.xml',group/'controlled/tripinfo.xml')
        repaired=verify_group((pair,group,a.config,cards,True,17,True));results.extend(repaired)
        if not all(r['accepted'] for r in repaired):raise ValueError('From-origin repair failed unchanged full-outcome verification')
    if {r['case_id'] for r in results}!=required or len(results)!=len(required):raise ValueError('Merged case population changed')
    (a.output/'completion_summary.json').write_text(json.dumps(results,indent=2)+'\n')
    protocol.update(repair_backend='independent_from_origin_v1',source_completion=str(a.completion),
        source_report_sha256=source_hashes,repair_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        complete_prefix_checked=True,outcome_filtering=False)
    (a.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print(json.dumps(dict(cases=len(results),accepted=sum(r['accepted'] for r in results))),flush=True)


if __name__=='__main__':main()
