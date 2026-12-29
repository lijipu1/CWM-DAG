#!/usr/bin/env python3
"""Materialize complete-label windows around predeclared intervention clocks.

Source episodes remain complete. Save one fitting window per intervention,
with the same full observable and recurrent prefixes as ordinary replay.
Outcomes never select windows or enter forward observations.
"""
from pathlib import Path
import argparse,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from src.wmrl import sequence_data as D


def validate_source_manifest(rows,protocol,count):
    if (len(rows)!=count or protocol['episodes']!=count or
        len({r['case_id'] for r in rows})!=count):raise ValueError('Incomplete predeclared intervention pool')
    if any(r.get('unobserved',1)!=0 for r in rows):
        raise ValueError('A measured vehicle is missing from the complete intervention replay')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--replays',type=Path,nargs='+',required=True)
    ap.add_argument('--expected-cases',type=int,nargs='+',help='Predeclared complete case counts, one per replay source; historical default600')
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    expected=a.expected_cases if a.expected_cases is not None else [600]*len(a.replays)
    if len(expected)!=len(a.replays) or min(expected)<1:raise ValueError('One positive declared case count per source required')
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True);manifest=[]
    for root,count in zip(a.replays,expected):
        source=root/'manifest.json';rows=json.loads(source.read_text())
        source_protocol=json.loads((root/'protocol.json').read_text())
        validate_source_manifest(rows,source_protocol,count)
        for record in rows:
            pair=Path(record['path']);e=D.episode(pair,.4)
            spec=json.loads((pair.parents[1]/'run_spec.json').read_text())['counterfactual_intervention']
            if not e['behavior_intervention']:raise ValueError('Missing intervention replay contract')
            with np.load(pair/'controlled/runtime/rl_transitions.npz') as z:
                at=np.flatnonzero(np.isclose(z['time'],spec['time_s'],rtol=0,atol=1e-4))
            if len(at)!=1 or at[0]<36:raise ValueError('Missing intervention clock or preceding context')
            start=int(at[0])-4
            b=D.window(e,start,32,history_length=32,causal_history='signed',arrival_context=True)
            # Same conversion and axes as D.sample, excluding its batch axis.
            b={k:np.asarray(v,dtype=np.int32 if k.removeprefix('history_') in ('vid','lane') else np.float32) for k,v in b.items()}
            output=a.output/f'{len(manifest):04d}.npz';np.savez_compressed(output,**b)
            manifest.append(dict(path=output.name,source=str(pair),source_manifest_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                seed=e['seed'],flow=e['flow'],penetration=e['penetration'],case_id=spec['case_id'],
                hold_s=spec['hold_s'],option=spec['option'],start=start,intervention_frame=int(at[0]),
                sha256=hashlib.sha256(output.read_bytes()).hexdigest()))
            if len(manifest)%100==0:print(json.dumps(dict(windows=len(manifest))),flush=True)
    protocol=dict(sources=[str(p.resolve()) for p in a.replays],expected_cases=expected,windows=len(manifest),length=32,burnin=4,history_length=32,
        causal_history='signed',all_outcomes_retained=True,selection='predeclared intervention clock only',
        usage='additional factual intervention stratum; not a population-unbiased acceptance sample',
        formal_acceptance_evaluated=False,code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__),ROOT/'src/wmrl/sequence_data.py',ROOT/'src/wmrl/causal_features.py']})
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (a.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print(json.dumps(dict(event='complete',windows=len(manifest))),flush=True)


if __name__=='__main__':main()
