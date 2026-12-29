#!/usr/bin/env python3
"""Verify a complete training-cache extension and exact original array prefix.

Compare one compressed field at a time and bounded row chunks, so verification
does not duplicate the complete feature pool in host memory.
"""
from pathlib import Path
import argparse,ast,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def verify_extraction_sources(before,after,plan,original_sequence_source):
    if after!=plan['source_sha256']:raise ValueError('Predeclared extraction source changed')
    changed={k for k in before.keys()|after.keys() if before.get(k)!=after.get(k)}
    if not changed:return dict(all_files_byte_equal=True)
    name='src/wmrl/sequence_data.py'
    if changed!={name} or original_sequence_source is None:
        raise ValueError('Numerical extraction code changed')
    current=Path(plan['source_root'])/name
    if digest(original_sequence_source)!=before[name] or digest(current)!=after[name]:
        raise ValueError('Sequence source does not match recorded digests')
    def guard(path):
        node=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='verified_training_contract')
        loaded={n.id for n in ast.walk(node) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load)}
        if loaded-{'comparison','k','all','bool'}:raise ValueError('Eligibility guard has unverified external dependencies')
        return ast.dump(node,include_attributes=False)
    old,new=guard(original_sequence_source),guard(current)
    if old!=new:raise ValueError('Eligibility function changed')
    return dict(sequence_module_changed=True,only_used_eligibility_guard_ast_equal=True,
        original_sequence_source=str(original_sequence_source),original_sequence_sha256=before[name],
        current_sequence_sha256=after[name],guard_ast_sha256=hashlib.sha256(old.encode()).hexdigest(),
        feature_target_sampling_source_files_byte_equal=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('original','expanded','plan','output'):ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--original-sequence-source',type=Path,help='Exact historical source for the solely imported eligibility guard, if its containing module changed')
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    before=json.loads((a.original/'protocol.json').read_text());after=json.loads((a.expanded/'protocol.json').read_text())
    plan=json.loads(a.plan.read_text());held={1006,1012,1018,1024,1054,1060}
    if (after['cases']!=plan['fitting_cases'] or after['excluded_response_held_cases']!=plan['excluded_response_held_cases'] or
        not after['all_fitting_cases_retained'] or after['outcome_filtering'] or after['formal_acceptance_evaluated']):
        raise ValueError('Complete training population differs from the plan')
    compatibility=verify_extraction_sources(before['source_sha256'],after['source_sha256'],plan,a.original_sequence_source)
    if any(after['manifests'].get(k)!=v for k,v in before['manifests'].items()):raise ValueError('Original source manifest changed')
    if list(after['manifests'])!=plan['sources']:raise ValueError('Predeclared source order changed')
    for p,sha in after['input_sha256'].items():
        if digest(Path(p))!=sha:raise ValueError('Input replay changed: '+p)
    if any(after['input_sha256'].get(k)!=v for k,v in before['input_sha256'].items()):raise ValueError('Original replay changed')
    for folder,protocol in ((a.original,before),(a.expanded,after)):
        if digest(folder/'train_cache.npz')!=protocol['cache_sha256']:raise ValueError('Cache digest mismatch')
    report=dict(status='running',old_cases=before['cases'],new_cases=after['cases'],old_rows=before['rows'],new_rows=after['rows'],
        old_cache_sha256=before['cache_sha256'],new_cache_sha256=after['cache_sha256'],fields=[],
        plan_sha256=digest(a.plan),script_sha256=digest(Path(__file__)),source_compatibility=compatibility,
        actor_trained=False,formal_acceptance_evaluated=False)
    write(a.output,report)
    with np.load(a.original/'train_cache.npz') as old,np.load(a.expanded/'train_cache.npz') as new:
        if set(old.files)!=set(new.files):raise ValueError('Cache field schema changed')
        for name in old.files:
            x=new[name];y=old[name]
            if x.dtype!=y.dtype or x.shape[1:]!=y.shape[1:] or len(y)!=before['rows'] or len(x)!=after['rows']:
                raise ValueError('Cache shape or dtype mismatch: '+name)
            for start in range(0,len(y),65536):
                stop=min(start+65536,len(y))
                if not np.array_equal(x[start:stop].view(np.uint8),y[start:stop].view(np.uint8)):
                    raise ValueError('Original extracted rows changed: '+name)
            for start in range(0,len(x),65536):
                z=x[start:start+65536]
                if not np.isfinite(z).all():raise ValueError('Nonfinite cache field: '+name)
                if name in ('selection_weight','audit_weight') and np.any(z):raise ValueError('Evaluation rows in fitting cache')
                if name=='weight' and np.any(z<=0):raise ValueError('Nonpositive inclusion weight')
                if name=='seed' and not set(z.tolist())<=set(after['seeds'])-held:raise ValueError('Held seed in fitting cache')
            report['fields'].append(name);write(a.output,report);del x,y
    report.update(status='complete',all_original_rows_byte_equal=True,all_input_hashes_verified=True,
        response_held_rows_excluded=True,all_fitting_outcomes_retained=True)
    write(a.output,report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
