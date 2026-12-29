#!/usr/bin/env python3
"""Explicit complete v7 -> v8 physical-lane graph migration; no promotion."""
from pathlib import Path
import argparse,hashlib,json,pickle,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from src.wmrl import rssm as M,causal_rewards as C,graph as G


def migrate(parent):
    if parent['policy_kind']!=C.SIGNED_POLICY_KIND or M.uses_lane_geometry(parent['params']):
        raise ValueError('Explicit migration requires a complete signed-history v7 model')
    C.validate(parent['params']);params=M.with_lane_geometry(parent['params']);C.validate(params)
    for key,value in parent['params'].items():
        if value.dtype!=params[key].dtype or value.shape!=params[key].shape or value.tobytes()!=params[key].tobytes():
            raise AssertionError('Original weight changed during graph migration')
    result=dict(parent,params=params,policy_kind=C.kind(params),joint_qualified=False,
                report=dict(migration_only=True,actor_trained=False,formal_acceptance_evaluated=False,
                            joint_qualified=False,prior_audits_invalidated=True),
                inherited_parent_report=parent.get('report'))
    result.pop('dynamics_adaptation',None)
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--parent',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    data=a.parent.read_bytes();parent=pickle.loads(data);result=migrate(parent);a.output.mkdir(parents=True)
    sources=[Path(__file__),ROOT/'src/control/conflict_gap_controller.py',*sorted((ROOT/'src/wmrl').glob('*.py'))]
    protocol=dict(parent_checkpoint=str(a.parent.resolve()),parent_sha256=hashlib.sha256(data).hexdigest(),
        original_parameters_byte_equal=True,added_parameter=M.LANE_GEOMETRY_KEY,
        graph_semantics='CGC full physical-lane conflict and directed legal yielding; following graph unchanged',
        canonical_lane_names=G.geometry_contract()['lane_names'],geometry_sha256=G.geometry_contract()['sha256'],
        all_original_modules_retained=True,lane_identity_schema='canonical_physical_v1',
        action_interval_s=.4,preceding_history=32,actor_trained=False,joint_qualified=False,formal_acceptance_evaluated=False,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    result['inherited_parent_protocol']=parent.get('protocol');result['protocol']=protocol
    with (a.output/'world_model.pkl').open('wb') as f:pickle.dump(result,f)
    protocol['checkpoint_sha256']=hashlib.sha256((a.output/'world_model.pkl').read_bytes()).hexdigest()
    (a.output/'migration.json').write_text(json.dumps(protocol,indent=2)+'\n')
    for name in protocol['source_sha256']:
        target=a.output/'code_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    print(json.dumps(protocol),flush=True)


if __name__=='__main__':main()
