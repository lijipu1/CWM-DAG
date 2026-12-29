#!/usr/bin/env python3
"""Reverify a completed full-model training run and its unfiltered evidence.

This is a read-only integrity check, not another selection rule or a grant of
qualification. Preserve every periodic checkpoint and adverse audit result.
"""
from pathlib import Path
import argparse,hashlib,json,pickle,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.wmrl_atomic_json import write


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('state','summary','positions','initial','curve','output'):
        ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    documents={k:json.loads(getattr(a,k).read_text()) for k in ('state','summary','positions','initial','curve')}
    state=documents['state'];summary=documents['summary'];positions=documents['positions']
    if any(documents[k]['status']!='complete' for k in ('state','summary','positions','initial')):
        raise ValueError('Full training, summary, positions and initial snapshot must be complete')
    if state['steps']!=4000 or len(state['completed_audits'])!=4 or positions['cases']!=4968:
        raise ValueError('All predeclared training and evaluation populations required')
    if documents['curve']['last_step']!=4000 or summary['draws']!=8:
        raise ValueError('Full training curve and explicitly diagnostic eight-draw scope required')
    if any(summary.get(k) for k in ('joint_qualified','actor_trained','formal_acceptance_evaluated')):
        raise ValueError('This verifier cannot grant model, Actor or traffic qualification')
    hashes={}
    def remember(path,digest=None):
        path=str(Path(path).absolute());digest=sha(path) if digest is None else digest
        if path in hashes and hashes[path]!=digest:raise ValueError('Conflicting frozen evidence: '+path)
        hashes[path]=digest
    for key,document in documents.items():
        remember(getattr(a,key))
        for field in ('source_sha256','input_sha256'):
            for path,digest in document.get(field,{}).items():remember(path,digest)
    remember(__file__);remember(ROOT/'scripts/wmrl_atomic_json.py')
    training=a.state.parent/'training'
    for filename in ('training.log','protocol_preservation.json'):
        remember(a.state.parent/filename)
    parent=pickle.loads(Path(state['parent']).read_bytes());base=parent['params']
    if len(base)!=102:raise ValueError('Complete 102-array model required')
    parameter_inventory={}
    checkpoints={f'step_{step:05d}':training/f'step_{step:05d}.pkl' for step in range(100,4001,100)}
    checkpoints.update({k:Path(v) for k,v in state['model_roles'].items()})
    for role,path in checkpoints.items():
        remember(path);model=pickle.loads(path.read_bytes());params=model['params']
        if set(params)!=set(base) or any(np.shape(params[k])!=np.shape(v) for k,v in base.items()):
            raise ValueError('Incomplete or changed model architecture: '+role)
        if any(not np.isfinite(v).all() for v in params.values()):raise ValueError('Nonfinite model: '+role)
        if any(not np.array_equal(model[k],parent[k]) for k in ('mean','scale')):
            raise ValueError('Normalization changed: '+role)
        parameter_inventory[role]=dict(path=str(path.absolute()),sha256=hashes[str(path.absolute())],arrays=len(params),
            changed_arrays=sum(not np.array_equal(params[k],v) for k,v in base.items()),mean_scale_byte_equal=True)
    for role,model in summary['models'].items():
        if model['sha256']!=parameter_inventory[role]['sha256']:raise ValueError('Summary model identity differs')
    selected=summary['selection']['step']
    if selected==0 and parameter_inventory['selected']['changed_arrays']:
        raise ValueError('Step-zero selection differs from actual parent')
    result=dict(status='verifying',scope=__doc__,source_sha256=hashes,verified=0,
        checkpoint_count=40,parameter_inventory=parameter_inventory,selected_step=selected,
        diagnostic_screen_pass={k:v['diagnostic_screen_pass'] for k,v in summary['models'].items()},
        original_initial_tolerance_passed=documents['initial']['all_within_original_local_probe_tolerance'],
        joint_qualified=False,actor_trained=False,formal_acceptance_evaluated=False,default_policy_replaced=False,
        position_domains={})
    for name,domain in positions['domains'].items():
        models={}
        for role,path in positions['model_roles'].items():
            record=domain['models'][path]['H20/all'];groups=record['groups']
            models[role]=dict(unknown_contexts=record['unknown_contexts'],
                approach_rmse_m=groups['approach']['position_rmse_m'],inside_rmse_m=groups['inside']['position_rmse_m'],
                approach_effect_to_zero=groups['effect_both_approach']['effect_to_zero'],
                inside_effect_to_zero=groups['effect_both_inside']['effect_to_zero'])
        result['position_domains'][name]=dict(cases=domain['cases'],models=models)
    write(a.output,result)
    try:
        for path,digest in hashes.items():
            if sha(path)!=digest:raise ValueError('Frozen evidence changed: '+path)
            result['verified']+=1
        result.update(status='complete',frozen_files_verified=len(hashes));write(a.output,result)
        print(json.dumps({k:result[k] for k in ('status','frozen_files_verified','checkpoint_count','selected_step','diagnostic_screen_pass')}))
    except BaseException as error:
        result.update(status='failed',error=repr(error));write(a.output,result);raise


if __name__=='__main__':main()
