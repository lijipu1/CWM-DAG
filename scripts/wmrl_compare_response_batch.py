#!/usr/bin/env python3
"""Compare larger response batches at equal optimizer steps, with more examples.

Factual windows, full architecture/losses and the original selection/admission
rules stay fixed. This is explicitly NOT an equal response-example budget.
"""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.wmrl_atomic_json import write as atomic_json
from scripts.wmrl_verify_optimizer_control import compare_numeric


def verify_protocols(old,new,batch):
    changed={k for k in old.keys()|new.keys() if old.get(k)!=new.get(k)}
    if changed!={'response_batch','response_rng_reference_batch','code_sha256'}:
        raise ValueError('Uncontrolled batch comparison differences: '+str(sorted(changed)))
    if new['response_batch']!=batch or new['response_rng_reference_batch']!=old['response_batch']:
        raise ValueError('Incorrect response batch or factual RNG reference')
    return sorted(changed)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--control-state',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--response-batch',type=int,default=8);a=ap.parse_args()
    control=json.loads(a.control_state.read_text())
    if control['status']!='complete':raise ValueError('Complete and review the original batch experiment first')
    state_path=a.output.with_name(a.output.name+'_comparison_state.json');log_path=a.output.with_suffix('.log')
    if any(p.exists() for p in (a.output,state_path,log_path)):raise FileExistsError(a.output)
    command=list(control['command']);baseline=Path(command[command.index('--output')+1])
    before=json.loads((baseline/'protocol.json').read_text());original=before['response_batch']
    if a.response_batch<=original or a.response_batch%2 or not before['response_sampling']:
        raise ValueError('A larger even response batch with the original stratified sampler is required')
    if '--response-rng-reference-batch' in command:raise ValueError('Control already changed factual RNG contract')
    command[1]=str(ROOT/'scripts/wmrl_adapt_action_dynamics.py')
    command[command.index('--pair-batch')+1]=str(a.response_batch)
    command[command.index('--output')+1]=str(a.output.resolve())
    command+=['--response-rng-reference-batch',str(original)]
    parent=Path(command[command.index('--parent')+1])
    if hashlib.sha256(parent.read_bytes()).hexdigest()!=before['parent_sha256']:raise ValueError('Original parent changed')
    paths=[Path(__file__),ROOT/'scripts/wmrl_atomic_json.py',ROOT/'scripts/wmrl_adapt_action_dynamics.py',ROOT/'scripts/wmrl_verify_optimizer_control.py',
           ROOT/'scripts/wmrl_compare_response_optimizer.py',ROOT/'src/control/conflict_gap_controller.py',*sorted((ROOT/'src/wmrl').glob('*.py'))]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    state=dict(status='running',started_at=time.time(),baseline=str(baseline),command=command,source_sha256=hashes,
        budget=dict(optimizer_steps=before['steps'],factual_windows=(before['steps']+1)//2*before['factual_batch'],
            baseline_response_examples=before['steps']//2*original,candidate_response_examples=before['steps']//2*a.response_batch,
            equal_response_example_budget=False),actor_trained=False,joint_qualified=False,formal_acceptance_evaluated=False)
    save=lambda:atomic_json(state_path,state);save()
    try:
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='2',XLA_PYTHON_CLIENT_PREALLOCATE='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        with log_path.open('x') as log:subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        after=json.loads((a.output/'protocol.json').read_text());changes=verify_protocols(before,after,a.response_batch)
        initial={name:compare_numeric(json.loads((baseline/name).read_text()),json.loads((a.output/name).read_text()))
            for name in ('initial_held.json','initial_held_domains.json')}
        if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in hashes.items()):raise ValueError('Source changed')
        state.update(status='complete',finished_at=time.time(),controlled_differences=changes,initial_numeric_verification=initial,
            candidate_report=json.loads((a.output/'response_report.json').read_text()))
        save()
    except BaseException as error:
        state.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
