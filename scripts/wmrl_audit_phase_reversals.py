#!/usr/bin/env python3
"""Audit impossible inside-to-approach reversals in unchanged full forecasts.

Use all 4968 original interventions, with fitting/held populations separate.
Observed future phases are reference labels only. No corrected frame is fed
back to the model; no checkpoint, loss, population or acceptance gate changes.
"""
from pathlib import Path
import argparse,gc,json,os,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from src.wmrl import action_response as R
from scripts.wmrl_atomic_json import write
from scripts.wmrl_audit_reward_training_fit import sha


def accumulate(totals,forecast,b,scale):
    raw=np.asarray(forecast['raw'],np.float64)
    log_alive=np.asarray(forecast['log_alive'],np.float64)
    initial=np.broadcast_to(b['prefix_mask'][-1],raw.shape[1:-1])>0
    first=np.broadcast_to(b['prefix_x'][-1],raw.shape[1:])
    previous=np.concatenate([first[None],raw[:-1]])
    increments=np.diff(np.concatenate([np.zeros_like(log_alive[:1]),log_alive]),axis=0)
    # response_predictions uses per-step logit >= 0, not cumulative P(alive).
    present=initial[None]&np.logical_and.accumulate(increments>=np.log(.5),axis=0)
    # The following predicted raw frame carries the EXACT previous-step mask
    # through the unchanged one-hot movement identity, avoiding cancellation in
    # cumulative log probabilities. The final step has no following frame;
    # record its near-threshold cases explicitly rather than claim exactness.
    before_present=raw[...,:12].sum(-1)>0
    if not np.array_equal(before_present[0],initial):raise ValueError('Missing movement identity')
    present[:-1]=before_present[1:]
    final_ambiguous=before_present[-1]&(np.abs(increments[-1]-np.log(.5))<1e-5)
    reversal=(previous[...,18]>.5)&(raw[...,18]<=.5)&present
    ever=np.logical_or.accumulate(reversal,axis=0)
    truth=np.asarray(b['target_x'],np.float64)
    alive=np.asarray(b['target_alive'],bool)
    actual_reverse=(truth[:-1,...,18]>.5)&(truth[1:,...,18]<=.5)&alive[:-1]&alive[1:]&initial[None]
    roles={'all':initial,'icv':initial*(first[...,12]+first[...,13]>.5),
           'hdv':initial*(first[...,14]>.5)}
    error=((raw-truth[1:])/np.asarray(scale))[...,[15,16]]**2
    for role,role_mask in roles.items():
        item=totals.setdefault(role,dict(initial_entities=0,predicted_continuous_contexts=0,
            reversal_events=0,entities_with_reversal=0,observed_reversal_events=0,
            final_survival_threshold_ambiguous=0,
            true_live_contexts=0,true_live_after_reversal=0,
            motion_sse=np.zeros(2),after_reversal_motion_sse=np.zeros(2),
            wrong_departure_contexts=0,wrong_departure_motion_sse=np.zeros(2)))
        live=role_mask[None]&alive[1:]
        after=live&ever
        wrong=live&~present
        item['initial_entities']+=int(role_mask.sum())
        item['predicted_continuous_contexts']+=int((present&role_mask[None]).sum())
        item['reversal_events']+=int((reversal&role_mask[None]).sum())
        item['entities_with_reversal']+=int((ever[-1]&role_mask).sum())
        item['observed_reversal_events']+=int((actual_reverse&role_mask[None]).sum())
        item['final_survival_threshold_ambiguous']+=int((final_ambiguous&role_mask).sum())
        item['true_live_contexts']+=int(live.sum())
        item['true_live_after_reversal']+=int(after.sum())
        item['motion_sse']+=(error*live[...,None]).sum((0,1,2,3))
        item['after_reversal_motion_sse']+=(error*after[...,None]).sum((0,1,2,3))
        item['wrong_departure_contexts']+=int(wrong.sum())
        item['wrong_departure_motion_sse']+=(error*wrong[...,None]).sum((0,1,2,3))
    # These are associations, not a claim that fixing phase explains this SSE.
    return totals


def serial(totals):
    return {k:{n:v.tolist() if isinstance(v,np.ndarray) else v for n,v in d.items()} for k,d in totals.items()}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--protocol',type=Path,required=True)
    ap.add_argument('--models',type=Path,nargs='+',required=True)
    ap.add_argument('--observed-proof',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS')!='cpu':raise ValueError('Read-only CPU diagnostic required')
    proof=json.loads(a.observed_proof.read_text())
    if proof['status']!='complete' or proof['total_continuous']!=873014 or proof['inside_to_outside_while_present']!=0:
        raise ValueError('Complete observed continuity evidence required')
    protocol=json.loads(a.protocol.read_text());held=set(protocol['response_held_training_seeds'])
    files=[Path(__file__),a.protocol,a.observed_proof,ROOT/'scripts/wmrl_atomic_json.py',
           ROOT/'scripts/wmrl_audit_reward_training_fit.py',*sorted((ROOT/'src/wmrl').glob('*.py')),*a.models]
    hashes={str(p.resolve()):sha(p) for p in files}
    report=dict(status='running',scope=__doc__,source_sha256=hashes,domains={},completed_cases=0,
        prediction='Complete deterministic prior/shared stochastic posterior; original per-domain key19511+i',
        units='Original fixed normalized distance/speed SSE; descriptive association, not causal attribution',
        model_updated=False,formal_acceptance_evaluated=False)
    write(a.output,report)
    try:
        import jax
        @jax.jit
        def predict(p,b,mean,scale,key):
            f=R.response_predictions(p,b,mean,scale,key,20,False,exact_projection_gradients=True)
            return {k:f[k] for k in ('raw','log_alive')}
        models={str(p.resolve()):pickle.loads(p.read_bytes()) for p in a.models}
        cases=0
        for path in protocol['sources']['responses']+protocol['sources']['additional_training_responses']:
            rows,manifest=R.load(path,'train')
            if manifest!=protocol['response_manifest'][path]:raise ValueError('Original response population changed')
            cases+=len(rows)
            for label,is_held in [('fitting',False),('intervention_held',True)]:
                subset=[r for r in rows if (r['metadata']['seed'] in held)==is_held];domain=path+'/'+label
                report['domains'][domain]=dict(cases=len(subset),models={})
                for name,model in models.items():
                    totals={}
                    for i in range(0,len(subset),4):
                        b=R.sample(subset,np.arange(i,min(i+4,len(subset))))
                        forecast=predict(model['params'],b,model['mean'],model['scale'],jax.random.key(19511+i))
                        accumulate(totals,forecast,b,model['scale'])
                    report['domains'][domain]['models'][name]=serial(totals)
                    write(a.output,report)
                    print(json.dumps(dict(domain=domain,model=name,cases=len(subset),all=serial(totals)['all'])),flush=True)
            report['completed_cases']=cases;write(a.output,report)
            del rows,subset;gc.collect()
        if cases!=4968:raise ValueError('Incomplete original intervention population')
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen diagnostic input changed')
        report.update(status='complete');write(a.output,report)
    except BaseException as error:
        report.update(status='failed',error=repr(error));write(a.output,report);raise


if __name__=='__main__':main()
