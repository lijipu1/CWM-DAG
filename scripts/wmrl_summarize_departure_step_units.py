#!/usr/bin/env python3
"""Summarize complete equal-budget training with all original audit gates.

Only confirmed first-arrival reachability supervision is added in fixed
physical-step units; all original objectives and the complete model remain. Compare all six model roles under identical
inference. Eight-draw screening never grants qualification; all adverse results
and the original selector remain visible.
"""
from pathlib import Path
import argparse,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_compare_audit_members import compare as compare_response
from scripts.wmrl_compare_reward_members import compare as compare_reward


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--state',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();a.state=a.state.resolve()
    if a.output.exists():raise FileExistsError(a.output)
    load=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    state=load(a.state);folder=a.state.parent
    if state['status']!='complete' or len(state['completed_audits'])!=4 or state['steps']!=4000:
        raise ValueError('Complete4000 steps and all four independent audits required')
    if any(sha(p)!=h for p,h in state['source_sha256'].items()):raise ValueError('Frozen execution inputs changed')
    paths=state.get('model_roles',dict(final=str(folder/'training/final_model.pkl'),selected=str(folder/'training/selected_model.pkl'),parent=state['parent']))
    comparisons={name:('parent',name) for name in ('final','selected')}
    equal_budget=state.get('equal_total_budget_complete_model_comparison',False)
    if equal_budget:
        if set(paths)!={'final','selected','parent','reference_final','reference_selected','reference_parent'}:
            raise ValueError('Complete two-arm final/selected/parent comparison required')
        comparisons.update({name:('reference_parent',name) for name in ('reference_final','reference_selected')})
        comparisons.update({name+'_vs_reference':('reference_'+name,name) for name in ('final','selected','parent')})
    elif set(paths)!={'final','selected','parent'}:
        raise ValueError('Unexpected continuation model roles')
    for p in paths.values():
        if state['models_sha256'].get(p)!=sha(p):raise ValueError('Fixed complete model changed')
    files=[a.state,folder/'training/protocol.json',folder/'training/selection.json',
        Path(__file__).resolve(),ROOT/'scripts/wmrl_compare_audit_members.py',ROOT/'scripts/wmrl_compare_response_audits.py',
        ROOT/'scripts/wmrl_compare_reward_members.py',*map(Path,paths.values())]
    result=dict(status='complete',scope=__doc__,training_protocol=load(files[1]),selection=load(files[2]),
        models={k:dict(path=p,sha256=sha(p),responses={},rewards={}) for k,p in paths.items()},
        paired_comparisons={},joint_qualified=False,actor_trained=False,formal_acceptance_evaluated=False,
        additional_steps=4000,equal_total_budget_comparison=equal_budget,isolated_single_factor=True,draws=8)
    preservation=load(folder/'protocol_preservation.json')
    if preservation['changed_fields']!=['code_sha256','confirmed_departure_scope','confirmed_departure_targets','confirmed_departure_weight']:
        raise ValueError('Unexpected confirmed departure supervision protocol change')
    files.append(folder/'protocol_preservation.json')
    if equal_budget:
        result['comparison_model_roles']={k:dict(baseline=left,candidate=right) for k,(left,right) in comparisons.items()}
    for label in ('short','sustained'):
        audit=folder/(label+'_dev8');protocol=load(audit/'protocol.json');report=load(audit/'response_report.json')['models']
        if protocol['draws']!=8 or protocol['horizons']!=[1,5,20] or set(protocol['models'])!=set(paths.values()):
            raise ValueError('Unexpected fixed response-audit contract')
        files.extend([audit/'protocol.json',audit/'response_report.json']);rows={}
        for name,p in paths.items():
            file=audit/f"cases_{list(protocol['models']).index(p)}.json";files.append(file);rows[name]=load(file)
            if len(rows[name])!=176 or report[p]['cases']!=176 or protocol['models'][p]!=sha(p):
                raise ValueError('Incomplete or changed response population/model')
            ratios={}
            for field in ('initial_cohort','population'):
                r=report[p]['results'][field];mse=np.asarray(r['effect_mse']);zero=np.asarray(r['zero_effect_mse'])
                ratio=np.divide(mse,zero,out=np.full_like(mse,np.nan),where=zero>0)
                ratios[field]=[[float(v) if np.isfinite(v) else None for v in row] for row in ratio]
            icv=report[p]['results']['initial_cohort'];pop=report[p]['results']['population']
            passes=report[p]['overflow']==0 and np.all(np.asarray(icv['effect_mse'])[1:]<=np.asarray(icv['zero_effect_mse'])[1:]) and np.all(np.asarray(pop['effect_mse'])[-1]<=np.asarray(pop['zero_effect_mse'])[-1])
            result['models'][name]['responses'][label]=dict(ratios=ratios,overflow=report[p]['overflow'],
                diagnostic_point_gates_pass=bool(passes),formal64_draw_qualification=False)
        result['paired_comparisons'][label]={name:compare_response(rows[left],rows[right]) for name,(left,right) in comparisons.items()}
    for label in ('old','new'):
        audit=folder/(label+'_reward1024');protocol=load(audit/'protocol.json');rows=load(audit/'reward_audit.json')
        if protocol['batches']!=1024 or protocol['sampling_seed']!=29021 or protocol['validation_seeds']!=list(range(1061,1073)):
            raise ValueError('Original complete reward audit required')
        files.extend([audit/'protocol.json',audit/'reward_audit.json']);rows={r['model']:r for r in rows}
        if set(rows)!=set(paths.values()):raise ValueError('Missing complete reward model')
        for name,p in paths.items():
            if protocol['model_sha256'].get(p)!=sha(p):raise ValueError('Reward model changed')
            roles=rows[p]['roles'];passes=all(r['ratio']<=.9 and r['bootstrap95_ratio'][1]<1 for r in roles.values())
            result['models'][name]['rewards'][label]=dict(roles=roles,original_reward_gate_pass=passes)
        result['paired_comparisons'][label+'_reward']={name:compare_reward(rows[paths[left]],rows[paths[right]]) for name,(left,right) in comparisons.items()}
    for model in result['models'].values():
        model['diagnostic_screen_pass']=all(v['diagnostic_point_gates_pass'] for v in model['responses'].values()) and all(v['original_reward_gate_pass'] for v in model['rewards'].values())
    result['input_sha256']={str(p.resolve()):sha(p) for p in files}
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(output=str(a.output),selection=result['selection']['step'],
        diagnostic_screen_pass={k:v['diagnostic_screen_pass'] for k,v in result['models'].items()})))


if __name__=='__main__':main()
