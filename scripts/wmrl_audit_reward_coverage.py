#!/usr/bin/env python3
"""Describe training reward coverage without fitting, filtering, or changing weights.

Counts refer to cached supervision rows, not independent trips. The inverse
concentration of seed SSE shares is descriptive, not an effective sample size.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('cache','verification','output'):ap.add_argument('--'+n,type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    certificate=json.loads(a.verification.read_text())
    protocol=json.loads((a.cache/'protocol.json').read_text())
    if certificate['status']!='complete' or not certificate['all_original_rows_byte_equal']:
        raise ValueError('Complete cache extension verification required')
    digest=hashlib.sha256()
    with (a.cache/'train_cache.npz').open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):digest.update(block)
    if digest.hexdigest()!=certificate['new_cache_sha256'] or digest.hexdigest()!=protocol['cache_sha256']:
        raise ValueError('Verified cache changed')
    with np.load(a.cache/'train_cache.npz') as z:
        d={k:z[k] for k in ('seed','target','has','icv','exit','weight')}
    if len(d['seed'])!=certificate['new_rows']:raise ValueError('Population differs')
    def describe(take):
        w=d['weight'][take].astype(np.float64);role=d['has'][take]
        hdv=role*(1-d['icv'][take]);icv=role*d['icv'][take];y=d['target'][take].astype(np.float64)
        terminal=d['exit'][take]>0;positive=(y[:,2]>0)&(hdv>0);tail=(y[:,1]>.5)&(icv>0)
        weighted=lambda mask:float((w*mask).sum())
        return dict(rows=int(take.sum()),terminal_rows=int(terminal.sum()),positive_hdv_rows=int(positive.sum()),
            icv_tail_over_half_rows=int(tail.sum()),weighted_rows=float(w.sum()),weighted_terminal_rows=weighted(terminal),
            weighted_positive_hdv=weighted(positive),weighted_icv_tail_over_half=weighted(tail),
            weighted_hdv_zero_sse=float((w*hdv*y[:,2]**2).sum()),weighted_icv_tail_zero_sse=float((w*icv*y[:,1]**2).sum()),
            positive_hdv_target_quantiles=np.quantile(y[positive,2],[0,.25,.5,.75,.9,.99,1]).tolist() if positive.any() else [])
    index=np.arange(len(d['seed']));groups={}
    for name,take in [('original_prefix',index<certificate['old_rows']),('new_histories',index>=certificate['old_rows']),('all',np.ones(len(index),bool))]:
        seeds={str(s):describe(take&(d['seed']==s)) for s in sorted(np.unique(d['seed'][take]))}
        sse=np.array([r['weighted_hdv_zero_sse'] for r in seeds.values()]);share=sse/max(sse.sum(),1e-30)
        groups[name]=dict(overall=describe(take),seeds=seeds,hdv_zero_sse_seed_shares=dict(zip(seeds,share.tolist())),
            largest_seed_hdv_zero_sse_share=float(share.max()),inverse_sse_share_concentration=float(1/max((share**2).sum(),1e-30)))
    result=dict(scope=__doc__,cache_sha256=digest.hexdigest(),verification_sha256=hashlib.sha256(a.verification.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),groups=groups,
        actor_trained=False,formal_acceptance_evaluated=False)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:{'rows':r['overall']['rows'],'seeds':len(r['seeds']),
        'largest_seed_hdv_zero_sse_share':r['largest_seed_hdv_zero_sse_share']} for k,r in groups.items()}))


if __name__=='__main__':main()
