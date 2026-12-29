#!/usr/bin/env python3
"""One predeclared full conditional-cost dropout control, preserving all audits."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.wmrl_atomic_json import write


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('source-root','control','readout','preflight','environment','output'):
        ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args();before=json.loads((a.control/'protocol.json').read_text())
    state_path=a.output.with_name(a.output.name+'_control_state.json')
    if state_path.exists() or a.output.exists():raise FileExistsError(a.output)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    parity=json.loads(a.preflight.read_text())
    if not parity['complete_legacy_forward_and_gradient_byte_equal'] or not parity['deterministic_inference_at_dropout01_byte_equal']:
        raise ValueError('Exact readout compatibility required')
    source=a.source_root/'scripts/wmrl_adapt_policy_readout.py'
    if parity['source_sha256'].get(str(source))!=sha(source) or sha(a.readout)!=before['parent_readout_sha256']:
        raise ValueError('Verified source or common parent changed')
    hashes={n:sha(a.source_root/n) for n in before['source_sha256']}
    if {n for n in hashes if hashes[n]!=before['source_sha256'][n]}!={'scripts/wmrl_adapt_policy_readout.py'}:
        raise ValueError('Only conditional-cost training regularization may change')
    original_root=a.control.resolve().parents[2]
    absolute=lambda s:str((Path(s) if Path(s).is_absolute() else original_root/s).resolve())
    if (before['steps'],before['seed'],before['lr'],before['prediction_loss_weight'],before['unbiased_event_sampling'])!=(5000,7937,.0001,.25,True):
        raise ValueError('Original unbiased5000-step control required')
    command=[sys.executable,str(source),'--old-cache',absolute(before['old_cache']),'--readout',str(a.readout),
        '--train-data',before['train_data'],'--validation-data',before['validation_data'],
        '--cache-from',absolute(before['cache_from']),'--output',str(a.output),'--steps','5000','--seed','7937',
        '--lr','0.0001','--prediction-loss-weight','0.25','--unbiased-event-sampling','--cost-dropout','0.1']
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='2',XLA_PYTHON_CLIENT_PREALLOCATE='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    package_code='import json,importlib.metadata as m;print(json.dumps(sorted([[d.metadata["Name"],d.version] for d in m.distributions()])))'
    packages=json.loads(subprocess.check_output([sys.executable,'-c',package_code],env=env,text=True))
    if packages!=json.loads(a.environment.read_text())['packages']:raise ValueError('GPU dependency environment changed')
    gpu=subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=uuid,name','--format=csv,noheader'],text=True).strip()
    if 'GPU-33a272d8-8284-b6c9-5284-40b328b5674e' not in gpu:raise ValueError('GPU2 identity changed')
    state=dict(status='running',command=command,source_sha256=hashes,driver_sha256=sha(Path(__file__)),
        preflight_sha256=sha(a.preflight),control=str(a.control),cost_dropout=.1,scope='one fixed strength; both complete128/64 cost layers; full deterministic inference; original departure head and all losses/sampling/audits retained',
        packages_exactly_equal=True,gpu=gpu,actor_trained=False,joint_qualified=False,formal_acceptance_evaluated=False)
    write(state_path,state)
    try:
        with a.output.with_suffix('.log').open('x') as log:
            subprocess.run(command,cwd=a.source_root,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        after=json.loads((a.output/'protocol.json').read_text());expected=dict(before)
        for name in ('old_cache','cache_from'):expected[name]=absolute(expected[name])
        changed={k for k in after.keys()|expected.keys() if after.get(k)!=expected.get(k)}
        if changed!={'source_sha256','cost_dropout','cost_dropout_scope'}:raise ValueError('Uncontrolled protocol change: '+str(changed))
        first=lambda p:json.loads((p/'fit.jsonl').open().readline())
        if first(a.control)!=first(a.output):raise ValueError('Step0 initial functions changed')
        if any(sha(a.source_root/n)!=h for n,h in hashes.items()):raise ValueError('Frozen training source changed')
        state.update(status='complete',controlled_differences=sorted(changed),initial_metrics_exactly_equal=True,
            report=json.loads((a.output/'reward_audit.json').read_text()),readout_sha256=sha(a.output/'readout.npz'))
        write(state_path,state)
    except BaseException as error:
        state.update(status='failed',error=repr(error));write(state_path,state);raise


if __name__=='__main__':main()
