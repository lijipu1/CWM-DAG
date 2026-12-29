#!/usr/bin/env python3
"""Paired seed-cluster comparison of completed, fixed response audit checkpoints.

This summarizes existing predictions only. Eight draws remain diagnostic;
bootstrap intervals do not replace the required64-draw model qualification.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np

GRAPH_FILES={'src/wmrl/graph.py','src/wmrl/rssm.py','src/wmrl/causal_rewards.py',
             'src/wmrl/rssm_training.py','src/wmrl/policy_runtime.py'}
IDENTITY=('seed','flow','time','option','source','name')


def paired_rows(before,after):
    key=lambda row:tuple(row[k] for k in IDENTITY)
    left={key(r):r for r in before};right={key(r):r for r in after}
    if len(left)!=len(before) or len(right)!=len(after) or left.keys()!=right.keys():
        raise ValueError('Audit case population differs or contains duplicates')
    return [(left[k],right[k]) for k in sorted(left)]


def verify_protocols(old,new,allow_graph_change=False,allow_arrival_change=False):
    if allow_graph_change and allow_arrival_change:raise ValueError('Only one controlled factor may change')
    ignored={'models','code_sha256'}
    if allow_arrival_change:
        if old['models']!=new['models']:raise ValueError('Arrival comparison requires identical complete world checkpoints')
        if old['arrival_sha256']==new['arrival_sha256']:raise ValueError('Arrival comparison requires an actual arrival-model change')
        ignored.add('arrival_sha256')
    for k in old.keys()|new.keys():
        if k not in ignored and old.get(k)!=new.get(k):raise ValueError('Audit protocol differs: '+k)
    codes=old['code_sha256'],new['code_sha256']
    changed={k for k in codes[0].keys()|codes[1].keys() if codes[0].get(k)!=codes[1].get(k)}
    if changed!=(GRAPH_FILES if allow_graph_change else set()):raise ValueError('Uncontrolled inference source changes')
    return changed


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('baseline','candidate','output'):ap.add_argument('--'+n,type=Path,required=True)
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--allow-graph-change',action='store_true')
    mode.add_argument('--allow-arrival-change',action='store_true')
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    load=lambda p:json.loads(p.read_text())
    old,new=load(a.baseline/'protocol.json'),load(a.candidate/'protocol.json')
    changed=verify_protocols(old,new,a.allow_graph_change,a.allow_arrival_change)
    get_models=lambda p:{Path(k).name:k for k in p['models']}
    left,right=get_models(old),get_models(new)
    if set(left)!=set(right) or len(left)!=len(old['models']) or len(right)!=len(new['models']):
        raise ValueError('Audit must compare the same predeclared checkpoint labels')
    paths=[a.baseline/'protocol.json',a.candidate/'protocol.json'];reports={}
    for label in left:
        i=list(old['models']).index(left[label]);j=list(new['models']).index(right[label])
        lp=a.baseline/f'cases_{i}.json';rp=a.candidate/f'cases_{j}.json';paths.extend([lp,rp])
        pairs=paired_rows(load(lp),load(rp));seeds=np.array([x['seed'] for x,_ in pairs])
        if not set(seeds)<=set(range(1061,1073)):raise ValueError('Expected fixed development population')
        count=np.array([(seeds==s).sum() for s in range(1061,1073)])
        ix=np.random.default_rng(89153).integers(12,size=(4000,12));denom=count[ix].sum(1)
        if not np.all(denom>0):raise ValueError('Empty bootstrap population')
        fields={}
        for field in ('initial_cohort','population','start_population','arrival_population'):
            before=np.array([x[field]['effect_mse'] for x,_ in pairs]);after=np.array([y[field]['effect_mse'] for _,y in pairs])
            zero=np.array([x[field]['zero_effect_mse'] for x,_ in pairs])
            if not np.array_equal(zero,np.array([y[field]['zero_effect_mse'] for _,y in pairs])):
                raise ValueError('Identical audit cases have different targets')
            delta=after-before;sums=np.stack([delta[seeds==s].sum(0) for s in range(1061,1073)])
            draws=sums[ix].sum(1)/denom[:,None,None]
            ratio=lambda x:np.divide(x.mean(0),zero.mean(0),out=np.full(zero.shape[1:],np.nan),where=zero.mean(0)>0)
            nullable=lambda x:[[None if not np.isfinite(v) else float(v) for v in row] for row in x]
            fields[field]=dict(baseline_mse=before.mean(0).tolist(),candidate_mse=after.mean(0).tolist(),
                zero_mse=zero.mean(0).tolist(),baseline_to_zero=nullable(ratio(before)),candidate_to_zero=nullable(ratio(after)),
                paired_mean_mse_difference=delta.mean(0).tolist(),seed_bootstrap95_mse_difference=np.quantile(draws,[.025,.975],axis=0).tolist())
        reports[label]=dict(cases=len(pairs),baseline_sha256=old['models'][left[label]],candidate_sha256=new['models'][right[label]],
            baseline_overflow=sum(x['overflow'] for x,_ in pairs),candidate_overflow=sum(y['overflow'] for _,y in pairs),fields=fields)
    result=dict(scope=__doc__,horizons=old['horizons'],draws=old['draws'],bootstrap_seed=89153,bootstrap_replicates=4000,
        bootstrap_unit='all12 development seeds, paired case-weighted means, including zero-case seeds',
        source_changes=sorted(changed),input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),models=reports,
        checkpoint_selection_changed=False,formal_acceptance_evaluated=False)
    if a.allow_arrival_change:
        result['controlled_arrival_change']=dict(baseline=old['arrival_sha256'],candidate=new['arrival_sha256'],world_models_byte_identical=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({label:r['fields']['initial_cohort']['candidate_to_zero'] for label,r in reports.items()}))


if __name__=='__main__':main()
