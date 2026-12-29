#!/usr/bin/env python3
"""Add validated causal exit reachability to the complete v13 model, without promotion."""
from pathlib import Path
import argparse,hashlib,json,pickle,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.wmrl import rssm as M,causal_rewards as C


def migrate(parent):
    if parent['policy_kind']!=C.PROGRESS_POLICY_KIND or C.kind(parent['params'])!=C.PROGRESS_POLICY_KIND:
        raise ValueError('Explicit migration requires the complete v13 model')
    C.validate(parent['params']);params=M.with_exit_support(parent['params']);C.validate(params)
    for name,value in parent['params'].items():
        if value.tobytes()!=params[name].tobytes():raise AssertionError('Original network changed')
    result=dict(parent,params=params,policy_kind=C.kind(params),joint_qualified=False,
        report=dict(migration_only=True,actor_trained=False,joint_qualified=False,
                    formal_acceptance_evaluated=False,prior_audits_invalidated=True),
        inherited_parent_report=parent.get('report'))
    result.pop('dynamics_adaptation',None)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    data=args.parent.read_bytes();parent=pickle.loads(data);model=migrate(parent);args.output.mkdir(parents=True)
    sources=[Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]
    protocol=dict(parent_sha256=hashlib.sha256(data).hexdigest(),original_parameters_byte_equal=True,
        added_parameters=sorted(set(model['params'])-set(parent['params'])),
        path_progress_schema='signed_observed_prefix_two_substeps_v1',
        exit_support_schema='causal_path_reachable_exit_v1',exit_clearance_m=6.5,position_slack_m=.03,
        change='Necessary current-position reachability for outgoing event; full learned hazard and conditional cost heads retained; unknown origins retain original outputs; no forced departures, no future labels, no controller/safety changes',
        action_interval_s=.4,simulator_substep_s=.2,actor_trained=False,joint_qualified=False,formal_acceptance_evaluated=False,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    model['inherited_parent_protocol']=parent.get('protocol');model['protocol']=protocol
    with (args.output/'world_model.pkl').open('wb') as stream:pickle.dump(model,stream)
    protocol['checkpoint_sha256']=hashlib.sha256((args.output/'world_model.pkl').read_bytes()).hexdigest()
    (args.output/'migration.json').write_text(json.dumps(protocol,indent=2)+'\n')
    for name in protocol['source_sha256']:
        path=args.output/'code_snapshot'/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,path)
    print(json.dumps({k:v for k,v in protocol.items() if k!='source_sha256'}),flush=True)


if __name__=='__main__':main()
