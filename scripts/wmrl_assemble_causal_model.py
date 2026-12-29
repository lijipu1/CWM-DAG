#!/usr/bin/env python3
"""Assemble a versioned causal decoder without changing any v4 backbone weight.

This does not promote an Actor. The exact assembled checkpoint still requires
reward, physical-rollout and population audits; module metrics are inherited
only as provenance, never as joint-model qualification.
"""
from pathlib import Path
import argparse,pickle,json,hashlib,sys,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from src.wmrl import rssm as M,causal_rewards as C


def assemble_params(parent,readout):
    """Replace a causal readout while retaining every complete v4 parameter.

    Nonzero learned graph corrections require a joint fit; silently resetting
    them during a readout swap would discard a trained module.
    """
    original=parent['params']
    if parent['policy_kind'] in C.KINDS:
        C.validate(original)
        if parent['policy_kind']!=C.kind(original):
            raise ValueError('Parent policy kind disagrees with its physical architecture')
        if np.any(original['causal_graph_w']) or np.any(original['causal_graph_b']):
            raise ValueError('Learned graph correction requires joint integration; refusing to erase it')
        # Physical version markers select different transition equations. Keep
        # every validated backbone key instead of rebuilding the v4 key set and
        # accidentally stripping kinematic, cumulative-motion or clock modules.
        base={k:v for k,v in original.items() if not k.startswith('causal_')}
    elif parent['policy_kind']==M.POLICY_KIND:
        base=original
    else:raise ValueError('Complete v4 or validated causal parent required')
    members=readout if isinstance(readout,(list,tuple)) else [readout]
    params=C.upgrade(base,members);C.validate(params)
    if not all(np.array_equal(params[k],v) for k,v in base.items()):
        raise AssertionError('Original model module changed during readout integration')
    return params,sorted(base)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',type=Path,required=True);ap.add_argument('--readout',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    source=a.model.read_bytes();parent=pickle.loads(source)
    with np.load(a.readout) as z:readout={k:z[k] for k in z.files}
    params,frozen=assemble_params(parent,readout)
    module=json.loads((a.readout.parent/'reward_audit.json').read_text())
    protocol=dict(parent_checkpoint=str(a.model),parent_sha256=hashlib.sha256(source).hexdigest(),
        readout=str(a.readout),readout_sha256=hashlib.sha256(a.readout.read_bytes()).hexdigest(),
        policy_kind=C.kind(params),causal_history=C.history_mode(params),action_interval_s=.4,preceding_history=32,
        original_weights_byte_equal=all(np.array_equal(params[k],parent['params'][k]) for k in frozen),
        frozen_parameter_keys=frozen,changed_module='observable-history causal readout only; original v4 graph/event/RSSM/auxiliary modules retained',
        parent_policy_kind=parent['policy_kind'],
        actor_trained=False,population_complete=False,joint_qualified=False,
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in [Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]})
    if not protocol['original_weights_byte_equal']:raise AssertionError('Backbone changed')
    (a.output/'parent.pkl').write_bytes(source)
    result=dict(parent,params=params,policy_kind=C.kind(params),protocol=protocol,
        report=dict(module_reward_audit=module,inherited_auxiliary_report=parent.get('report'),
                    architecture_assembled=True,joint_qualified=False,actor_trained=False))
    with (a.output/'world_model.pkl').open('wb') as f:pickle.dump(result,f)
    (a.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    for name in protocol['code_sha256']:
        p=a.output/'code_snapshot'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    print(json.dumps(dict(policy_kind=C.kind(params),module_gate=module['reward_gate'],joint_qualified=False)),flush=True)


if __name__=='__main__':main()
