#!/usr/bin/env python3
"""Explicit v10 -> v11 observed boundary clock migration, retaining every learned weight."""
from pathlib import Path
import argparse,hashlib,json,pickle,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.wmrl import rssm as M,causal_rewards as C


def migrate(parent):
    if parent['policy_kind']!=C.CUMULATIVE_POLICY_KIND or M.uses_recorded_clock(parent['params']):
        raise ValueError('Explicit migration requires a complete bounded-motion v10 model')
    C.validate(parent['params']);params=M.with_recorded_clock(parent['params']);C.validate(params)
    for key,value in parent['params'].items():
        if value.dtype!=params[key].dtype or value.shape!=params[key].shape or value.tobytes()!=params[key].tobytes():
            raise AssertionError('Original weight changed during motion migration')
    result=dict(parent,params=params,policy_kind=C.kind(params),joint_qualified=False,
        report=dict(migration_only=True,actor_trained=False,formal_acceptance_evaluated=False,joint_qualified=False,prior_audits_invalidated=True),
        inherited_parent_report=parent.get('report'))
    result.pop('dynamics_adaptation',None)
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--parent',type=Path,required=True);ap.add_argument('--evidence',type=Path,required=True)
    ap.add_argument('--dtype-evidence',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    evidence=json.loads(a.evidence.read_text())
    dtype=json.loads(a.dtype_evidence.read_text())
    if evidence['episodes']!=2592 or evidence['totals']['contexts']!=21392622 or evidence['totals']['reset_to_zero'] or evidence['totals']['beyond_float16_rounding']:
        raise ValueError('Complete observed-clock progression audit required')
    if not dtype['all_float16'] or dtype['certificate_sha256']!=hashlib.sha256(a.evidence.read_bytes()).hexdigest():
        raise ValueError('Verified original storage quantization required')
    data=a.parent.read_bytes();parent=pickle.loads(data);model=migrate(parent);a.output.mkdir(parents=True)
    sources=[Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]
    protocol=dict(parent_checkpoint=str(a.parent.resolve()),parent_sha256=hashlib.sha256(data).hexdigest(),
        evidence_sha256=hashlib.sha256(a.evidence.read_bytes()).hexdigest(),original_parameters_byte_equal=True,
        added_parameter=M.RECORDED_CLOCK_KEY,action_interval_s=.4,simulator_substep_s=.2,distance_residual_bound_m=.2,
        distance_cumulative_bound_m=M.CUMULATIVE_DISTANCE_BOUND_M,motion_horizon_steps=M.CUMULATIVE_MOTION_HORIZON,
        boundary_clock_schema='observed_positive_prefix_v1',unknown_clock_head_retained=True,
        dtype_evidence_sha256=hashlib.sha256(a.dtype_evidence.read_bytes()).hexdigest(),
        full_networks_and_distance_head_retained=True,existing_physical_projections_retained=True,
        actor_trained=False,joint_qualified=False,formal_acceptance_evaluated=False,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    model['inherited_parent_protocol']=parent.get('protocol');model['protocol']=protocol
    with (a.output/'world_model.pkl').open('wb') as f:pickle.dump(model,f)
    protocol['checkpoint_sha256']=hashlib.sha256((a.output/'world_model.pkl').read_bytes()).hexdigest()
    (a.output/'migration.json').write_text(json.dumps(protocol,indent=2)+'\n')
    for name in protocol['source_sha256']:
        target=a.output/'code_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    print(json.dumps(protocol),flush=True)


if __name__=='__main__':main()
