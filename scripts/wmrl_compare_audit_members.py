#!/usr/bin/env python3
"""Compare two explicit checkpoints evaluated in one complete response audit.

One audit fixes inference code, arrival model, cases and shared random draws.
Paths are explicit: equal basenames never select a different checkpoint.
Paired twelve-seed bootstrap is descriptive and does not grant qualification.
"""
from pathlib import Path
import argparse,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_compare_response_audits import paired_rows


def compare(before,after):
    pairs=paired_rows(before,after)
    seeds=np.array([x['seed'] for x,_ in pairs])
    if not set(seeds)<=set(range(1061,1073)):raise ValueError('Expected fixed development seeds')
    count=np.array([(seeds==s).sum() for s in range(1061,1073)])
    ix=np.random.default_rng(89153).integers(12,size=(4000,12));denom=count[ix].sum(1)
    if not np.all(denom>0):raise ValueError('Empty bootstrap population')
    fields={}
    for field in ('initial_cohort','population','start_population','arrival_population'):
        left=np.array([x[field]['effect_mse'] for x,_ in pairs]);right=np.array([y[field]['effect_mse'] for _,y in pairs])
        zero=np.array([x[field]['zero_effect_mse'] for x,_ in pairs])
        if not np.array_equal(zero,np.array([y[field]['zero_effect_mse'] for _,y in pairs])):
            raise ValueError('Different targets for the paired cases')
        delta=right-left;sums=np.stack([delta[seeds==s].sum(0) for s in range(1061,1073)])
        draws=sums[ix].sum(1)/denom[:,None,None]
        ratio=lambda x:np.divide(x.mean(0),zero.mean(0),out=np.full(zero.shape[1:],np.nan),where=zero.mean(0)>0)
        nullable=lambda x:[[None if not np.isfinite(v) else float(v) for v in row] for row in x]
        fields[field]=dict(baseline_mse=left.mean(0).tolist(),candidate_mse=right.mean(0).tolist(),
            zero_mse=zero.mean(0).tolist(),baseline_to_zero=nullable(ratio(left)),candidate_to_zero=nullable(ratio(right)),
            paired_mean_mse_difference=delta.mean(0).tolist(),
            seed_bootstrap95_mse_difference=np.quantile(draws,[.025,.975],axis=0).tolist())
    return dict(cases=len(pairs),baseline_overflow=sum(x['overflow'] for x,_ in pairs),
        candidate_overflow=sum(y['overflow'] for _,y in pairs),fields=fields)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('audit','baseline','candidate','output'):ap.add_argument('--'+n,type=Path,required=True)
    a=ap.parse_args();load=lambda p:json.loads(p.read_text())
    if a.output.exists():raise FileExistsError(a.output)
    protocol=load(a.audit/'protocol.json');summary=load(a.audit/'response_report.json')['models']
    models=list(protocol['models']);names=[str(p.resolve()) for p in (a.baseline,a.candidate)]
    if names[0]==names[1]:raise ValueError('Distinct explicit checkpoints required')
    files=[Path(__file__),ROOT/'scripts/wmrl_compare_response_audits.py',a.audit/'protocol.json',a.audit/'response_report.json']
    rows=[]
    for name in names:
        if name not in models or name not in summary:raise ValueError('Checkpoint not completely audited')
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=protocol['models'][name]:raise ValueError('Audited weights changed')
        path=a.audit/f'cases_{models.index(name)}.json';r=load(path)
        if len(r)!=summary[name]['cases'] or len(r)!=176:raise ValueError('Incomplete response population')
        files.extend([Path(name),path]);rows.append(r)
    result=compare(*rows)
    result.update(scope=__doc__,baseline=names[0],candidate=names[1],horizons=protocol['horizons'],draws=protocol['draws'],
        bootstrap_seed=89153,bootstrap_replicates=4000,bootstrap_unit='all12 development seeds, paired case-weighted means',
        input_sha256={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        checkpoint_selection_changed=False,formal_acceptance_evaluated=False)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(output=str(a.output),cases=result['cases'])))


if __name__=='__main__':main()
