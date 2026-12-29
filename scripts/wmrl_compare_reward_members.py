#!/usr/bin/env python3
"""Paired reward-error comparison within one completed, fixed-population audit.

Use every development seed and original context/terminal denominators. This
descriptive comparison cannot alter selection or grant Actor qualification.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np

ROLES=('icv_cooperative','icv_tail','hdv_externality')


def compare(before,after):
    left=np.asarray(before['per_seed_sums'],np.float64)
    right=np.asarray(after['per_seed_sums'],np.float64)
    if left.shape!=(12,6,3) or right.shape!=left.shape:
        raise ValueError('Complete original twelve-seed reward audit required')
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError('Nonfinite reward evidence')
    # Rows are counts, SSE, zero SSE, terminal counts, terminal SSE, terminal zero SSE.
    if not np.array_equal(left[:,[0,2,3,5]],right[:,[0,2,3,5]]):
        raise ValueError('Different context counts or reward targets')
    samples=np.random.default_rng(89153).integers(12,size=(4000,12))
    counts=left[:,0];zero=left[:,2];difference=right[:,1]-left[:,1]
    den=counts[samples].sum(1);z=zero[samples].sum(1)
    if np.any(den<=0) or np.any(z<=0):raise ValueError('Undefined bootstrap denominator')
    mse_draw=difference[samples].sum(1)/den
    ratio_draw=difference[samples].sum(1)/z
    result={}
    for i,role in enumerate(ROLES):
        for report,sums in ((before,left),(after,right)):
            if not np.isclose(report['roles'][role]['ratio'],sums[:,1,i].sum()/zero[:,i].sum(),rtol=1e-12,atol=1e-14):
                raise ValueError('Reported reward ratio does not reconstruct from seed sums')
        result[role]=dict(contexts=int(counts[:,i].sum()),terminal_events=int(left[:,3,i].sum()),
            baseline_ratio=before['roles'][role]['ratio'],candidate_ratio=after['roles'][role]['ratio'],
            paired_mse_difference=float(difference[:,i].sum()/counts[:,i].sum()),
            paired_ratio_difference=float(difference[:,i].sum()/zero[:,i].sum()),
            paired_seed_bootstrap95_mse_difference=np.quantile(mse_draw[:,i],[.025,.975]).tolist(),
            paired_seed_bootstrap95_ratio_difference=np.quantile(ratio_draw[:,i],[.025,.975]).tolist())
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('audit','baseline','candidate','output'):ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    protocol_path=a.audit/'protocol.json';report_path=a.audit/'reward_audit.json'
    protocol=json.loads(protocol_path.read_text());reports=json.loads(report_path.read_text())
    if protocol['validation_seeds']!=list(range(1061,1073)) or protocol['batches']!=1024 or protocol['sampling_seed']!=29021:
        raise ValueError('Original complete development population required')
    models={r['model']:r for r in reports};names=[str(p.resolve()) for p in (a.baseline,a.candidate)]
    if len(models)!=len(reports) or names[0]==names[1]:raise ValueError('Distinct explicit checkpoints required')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    for name in names:
        if name not in models or protocol['model_sha256'].get(name)!=sha(name):
            raise ValueError('Checkpoint not completely audited or weight bytes changed')
    files=[Path(__file__).resolve(),protocol_path.resolve(),report_path.resolve(),*map(Path,names)]
    result=dict(scope=__doc__,baseline=names[0],candidate=names[1],roles=compare(*(models[n] for n in names)),
        input_sha256={str(p):sha(p) for p in files},bootstrap_seed=89153,bootstrap_replicates=4000,
        bootstrap_unit='all12 development seeds, paired original context-weighted means',
        formal_acceptance_evaluated=False,checkpoint_selection_changed=False)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(output=str(a.output),roles=result['roles'])))


if __name__=='__main__':main()
