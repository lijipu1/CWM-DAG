#!/usr/bin/env python3
"""Join real causal prefixes and verified full intervention continuations.

Every measured vehicle receives its completed or unfinished recorded outcome.
This is sequence-training evidence, explicitly ineligible for formal aggregate
acceptance. Native outcomes are offline labels only and never observation input.
"""
from pathlib import Path
import argparse,csv,hashlib,json,sys,xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from src.wmrl import arrivals as A,sequence_data as D,fork_credit as F


def read_runtime(path):
    with np.load(path/'rl_transitions.npz') as z:data={k:z[k] for k in z.files}
    return data,json.loads((path/'rl_vehicle_ids.json').read_text()),json.loads((path/'rl_contract.json').read_text())


def canonical_identity(data,ids,contract):
    """Comparable observations independent of per-file entity/lane indices."""
    result=dict(data);names=np.asarray(ids,dtype=object)
    result['vid']=np.where(data['vid']>=0,names[np.maximum(data['vid'],0)],'')
    lane=A.canonical_lane_lookup(contract['lane_ids'])
    result['lane']=np.where(data['lane']>=0,lane[np.maximum(data['lane'],0)],-1)
    return result


def completion_prefix(branch,trip_path,remaining_ids):
    """Remove only clock frames after verified completion of the entire demand."""
    rows=ET.parse(trip_path).getroot().findall('tripinfo')
    arrivals=[float(r.attrib['arrival']) for r in rows]
    if remaining_ids or not arrivals or min(arrivals)<0:
        return branch,dict(trimmed_empty_frames=0,all_demand_completed=False)
    end=max(arrivals)
    # SUMO tripinfo stamps arrival at the beginning of the final integration
    # step. A policy observation at that same time still contains the vehicle.
    # Replay clocks are float32; allow only their representation roundoff.
    keep=branch['time']<=end+1e-4
    if np.any(branch['mask'][~keep]):
        raise ValueError('Nonempty policy frames after purported full demand completion')
    return {k:v[keep] for k,v in branch.items()},dict(trimmed_empty_frames=int((~keep).sum()),
        all_demand_completed=True,last_demand_arrival=end)


def join_runtime(teacher_path,branch_path,start,remaining_ids=()):
    teacher,old_ids,old_contract=read_runtime(teacher_path)
    branch,new_ids,new_contract=read_runtime(branch_path)
    branch,completion_audit=completion_prefix(branch,branch_path/'tripinfo.xml',remaining_ids)
    if set(teacher)!=set(branch):raise ValueError('Branch replay fields differ from teacher')
    for key in ('schema','execution_schema','interval_s','bilateral','delay_max_s','rush_max_s','geometry_sha256'):
        if old_contract[key]!=new_contract[key]:raise ValueError('Branch policy contract changed')
    at=np.flatnonzero(np.isclose(teacher['time'],start,rtol=0,atol=1e-5))
    if len(at)!=1 or abs(float(branch['time'][0])-start)>1e-5:raise ValueError('Incorrect replay join clock')
    for key in ('tokens','mask','controllable','movement'):
        np.testing.assert_array_equal(teacher[key][at[0]],branch[key][0])
    def entity_names(data,registry,t):return [registry[i] for i in data['vid'][t,data['mask'][t]]]
    if entity_names(teacher,old_ids,at[0])!=entity_names(branch,new_ids,0):raise ValueError('Join entity identities differ')
    ids=sorted(set(old_ids)|set(new_ids));lookup={name:i for i,name in enumerate(ids)}
    def canonical(data,registry,contract):
        result=dict(data);remap=np.array([lookup[name] for name in registry],np.int32)
        result['vid']=np.where(data['vid']>=0,remap[np.maximum(data['vid'],0)],-1)
        lanes=A.canonical_lane_lookup(contract['lane_ids'])
        result['lane']=np.where(data['lane']>=0,lanes[np.maximum(data['lane'],0)],-1)
        return result
    teacher=canonical(teacher,old_ids,old_contract);branch=canonical(branch,new_ids,new_contract)
    np.testing.assert_array_equal(teacher['lane'][at[0]],branch['lane'][0])
    joined={k:np.concatenate([teacher[k][:at[0]],branch[k]]) for k in teacher}
    if not np.allclose(np.diff(joined['time']),.4,atol=1e-4):raise ValueError('Joined policy clock has a gap or overlap')
    contract=dict(old_contract,lane_ids={name:i for i,name in enumerate(A.physical_lanes())})
    return joined,ids,contract,dict(prefix_frames=int(at[0]),branch_frames=len(branch['time']),
        joined_frames=len(joined['time']),starting_observation_equal=True,entity_and_lane_join_equal=True,**completion_audit)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--completion',type=Path,required=True);ap.add_argument('--proposal',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    proposal=json.loads(a.proposal.read_text());protocol=json.loads((a.completion/'protocol.json').read_text())
    if protocol['proposal_sha256']!=hashlib.sha256(a.proposal.read_bytes()).hexdigest() or not protocol.get('retain_policy_replay'):
        raise ValueError('Completion source does not retain the requested interventions')
    summary=json.loads((a.completion/'completion_summary.json').read_text())
    expected={c['case_id'] for c in proposal['training_cards']}
    if {r['case_id'] for r in summary}!=expected or not all(r['accepted'] and r['all_vehicles_accounted'] for r in summary):
        raise ValueError('Every requested full intervention must be verified, including harmful/unfinished cases')
    cases={c['card']['case_id']:c for c in F.cases(proposal['fork_sources'],F.TRAIN,.4) if c['card']['case_id'] in expected}
    if set(cases)!=expected:raise ValueError('Missing original intervention identity')
    a.output.mkdir(parents=True);manifest=[]
    for path in sorted(a.completion.glob('*/completion_report.json')):
        report=json.loads(path.read_text())
        if not report['teacher_continuation_matches_full_original'] or not all(report['validation'].values()):
            raise ValueError('Unverified full continuation')
        record=json.loads((path.parent/'forks.jsonl').read_text())
        first_case=cases[report['results'][0]['case_id']]
        pair=Path(json.loads((Path(first_case['source']).parent/'done.json').read_text())['pair'])
        teacher=next(b for b in record['branches'] if b['option']=='teacher')
        teacher_suffix=Path(record['policy_replays'][teacher['name']]['path'])
        teacher_join=join_runtime(pair/'controlled/runtime',teacher_suffix,record['fork_time'],teacher['remaining_ids'])
        original=canonical_identity(*read_runtime(pair/'controlled/runtime'))
        replay=canonical_identity(*teacher_join[:3])
        for key in original:np.testing.assert_array_equal(original[key],replay[key],err_msg='Full teacher trajectory: '+key)
        for row in report['results']:
            cid=row['case_id'];case=cases[cid]
            pair=Path(json.loads((Path(case['source']).parent/'done.json').read_text())['pair'])
            branch=next(b for b in record['branches'] if b.get('case_id')==cid)
            retained=record['policy_replays'][cid];suffix=Path(retained['path'])
            for name,digest in retained['sha256'].items():
                if hashlib.sha256((suffix/name).read_bytes()).hexdigest()!=digest:raise ValueError('Retained replay changed')
            joined,ids,contract,join_audit=join_runtime(pair/'controlled/runtime',suffix,record['fork_time'],branch['remaining_ids'])
            output=a.output/cid/pair.parents[1].name/pair.parent.name/pair.name
            runtime=output/'controlled/runtime';runtime.mkdir(parents=True)
            np.savez_compressed(runtime/'rl_transitions.npz',**joined)
            (runtime/'rl_vehicle_ids.json').write_text(json.dumps(ids)+'\n')
            (runtime/'rl_contract.json').write_text(json.dumps(contract)+'\n')
            spec=json.loads((pair.parents[1]/'run_spec.json').read_text())
            spec['counterfactual_intervention']=dict(case_id=cid,option=case['card']['option'],
                time_s=record['fork_time'],hold_s=branch['intervention_s'],source_pair=str(pair))
            (output.parents[1]/'run_spec.json').write_text(json.dumps(spec,indent=2)+'\n')
            with (pair/'paired_vehicle_deltas.csv').open() as f:
                reader=csv.DictReader(f);fieldnames=reader.fieldnames;labels=list(reader)
            original={r.attrib['id']:r.attrib for r in ET.parse(pair/'controlled/tripinfo.xml').getroot().findall('tripinfo')}
            actual={r.attrib['id']:r.attrib for r in ET.parse(suffix/'tripinfo.xml').getroot().findall('tripinfo')}
            for label in labels:
                vid=label['vehicle_id']
                if vid in actual:
                    for field,xml in [('waiting_time','waitingTime'),('time_loss','timeLoss'),('duration','duration')]:
                        places=len(original[vid][xml].partition('.')[2])
                        value=round(float(actual[vid][xml]),places)
                        label['controlled_'+field]=value;label[field+'_delta']=value-float(label['native_'+field])
                elif float(original[vid]['arrival'])<0 or float(original[vid]['arrival'])>=record['fork_time']:
                    raise ValueError('An affected measured vehicle is missing from the branch')
                # Branch SSM history is not a formal whole-episode certificate.
                label['safety_justified_regression']=False
                label['safety_justification_reason']='counterfactual_training_only_not_formal_safety_evidence'
            with (output/'paired_vehicle_deltas.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=fieldnames);writer.writeheader();writer.writerows(labels)
            comp=dict(artifact_kind='counterfactual_supervised_replay_v1',eligible_for_aggregate=False,
                eligible_for_sequence_training=True,formal_acceptance_evaluated=False,
                all_vehicles_accounted=True,teacher_continuation_verified=True,replay_join_verified=True,
                controlled=dict(measurement_cohort_count=len(labels)),native=dict(measurement_cohort_count=len(labels)),
                unfinished_ids=branch['remaining_ids'],collisions=branch['collisions'],
                outcome_precision='controlled fields rounded to the original teacher XML precision; original native CSV values unchanged')
            (output/'paired_comparison.json').write_text(json.dumps(comp,indent=2)+'\n')
            episode=D.episode(output,.4)
            manifest.append(dict(case_id=cid,path=str(output),seed=episode['seed'],vehicles=episode['vehicles'],
                unobserved=episode['unobserved'],paired_sum=episode['paired_sum'].tolist(),join=join_audit,
                full_time_loss_effect=row['full_episode']['time_loss_effect'],full_hdv_time_loss_effect=row['hdv']['time_loss_effect'],
                completion_report_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),retained_sha256=retained['sha256']))
        (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print(json.dumps(dict(group=path.parent.name,episodes=len(manifest),expected=len(expected))),flush=True)
    if len(manifest)!=len(expected):raise ValueError('Missing assembled intervention')
    (a.output/'protocol.json').write_text(json.dumps(dict(proposal_sha256=protocol['proposal_sha256'],
        episodes=len(manifest),selection='all verified interventions, no outcome filtering',
        formal_acceptance_evaluated=False,code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__),ROOT/'src/wmrl/sequence_data.py',ROOT/'src/wmrl/curriculum.py']}),indent=2)+'\n')


if __name__=='__main__':main()
