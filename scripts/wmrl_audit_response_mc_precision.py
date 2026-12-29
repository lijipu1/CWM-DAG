#!/usr/bin/env python3
"""Attribute conditional rollout Monte Carlo noise from a completed response audit.

No model inference, fitting, target change or qualification occurs. The stored
unbiased variance of the eight-draw mean estimates only rollout sampling noise
conditional on that audit's fixed posterior state. E64 is an estimate, not an
observed64-draw result: MSE8 - (1 -8/64)*Var(mean8). Never use it to pass a gate,
clip negative estimates, or subtract actual SUMO outcome variation. Shared
teacher branches create case dependence; these point estimates are not CIs.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--state',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();a.state=a.state.resolve()
    if a.output.exists():raise FileExistsError(a.output)
    load=lambda p:json.loads(Path(p).read_text())
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    state=load(a.state)
    if state['status']!='complete' or len(state['completed_audits'])!=4:raise ValueError('Complete independent audits required')
    if any(sha(p)!=v for p,v in state['source_sha256'].items()):raise ValueError('Frozen audit inputs changed')
    files=[Path(__file__).resolve(),a.state]
    result=dict(status='complete',scope=__doc__,domains={},model_updated=False,
        draws_observed=8,draws_estimated=64,actual64_evaluated=False,joint_qualified=False,
        gate_thresholds_changed=False,estimates_authorize_no_admission=True)
    for domain in ('short','sustained'):
        folder=a.state.parent/(domain+'_dev8');protocol=load(folder/'protocol.json');report=load(folder/'response_report.json')['models']
        if protocol['draws']!=8 or protocol['horizons']!=[1,5,20]:raise ValueError('Original8-draw horizon contract required')
        files.extend([folder/'protocol.json',folder/'response_report.json']);out={}
        for role,path in state['model_roles'].items():
            if protocol['models'][path]!=sha(path):raise ValueError('Audited model changed')
            rows_path=folder/f"cases_{list(protocol['models']).index(path)}.json";rows=load(rows_path);files.append(rows_path)
            if len(rows)!=176 or report[path]['cases']!=176:raise ValueError('Complete all-option population required')
            fields={}
            for name in ('initial_cohort','population','start_population','arrival_population'):
                values={k:np.mean([r[name][k] for r in rows],axis=0) for k in ('effect_mse','zero_effect_mse','mc_mean_variance')}
                for k,v in values.items():np.testing.assert_array_equal(v,np.asarray(report[path]['results'][name][k]))
                e,z,v=[values[k] for k in ('effect_mse','zero_effect_mse','mc_mean_variance')]
                if np.any(v<0) or any(not np.isfinite(x).all() for x in (e,z,v)):raise ValueError('Invalid finite moments')
                def ratio(x):
                    rr=np.divide(x,z,out=np.full_like(x,np.nan),where=z>0)
                    return [[float(y) if np.isfinite(y) else None for y in row] for row in rr]
                fields[name]=dict(observed8_mse=e.tolist(),zero_effect_mse=z.tolist(),mean8_sampling_variance=v.tolist(),
                    estimated_conditional_mean_mse=(e-v).tolist(),estimated_expected64_mse=(e-.875*v).tolist(),
                    observed8_ratio=ratio(e),mean8_variance_to_zero=ratio(v),estimated_expected64_ratio=ratio(e-.875*v))
            out[role]=fields
        result['domains'][domain]=out
    result['source_sha256']={str(p.resolve()):sha(p) for p in files}
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(output=str(a.output),roles=len(state['model_roles']),actual64_evaluated=False)))


if __name__=='__main__':main()
