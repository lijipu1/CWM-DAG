#!/usr/bin/env python3
"""Predeclared diagnostic audit of the fixed final and originally selected model."""
from pathlib import Path
import argparse,hashlib,json,os,pickle,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.wmrl_atomic_json import write as atomic_json
from src.wmrl.rssm_training import outcome_readout


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--training-state',type=Path,required=True);ap.add_argument('--parent',type=Path,required=True)
    ap.add_argument('--responses',type=Path,nargs=2,required=True);ap.add_argument('--arrival',type=Path,required=True)
    ap.add_argument('--output-prefix',type=Path,required=True);a=ap.parse_args()
    state_path=a.output_prefix.with_name(a.output_prefix.name+'_independent_audit_state.json')
    if state_path.exists():raise FileExistsError(state_path)
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
        [Path(__file__),ROOT/'scripts/wmrl_atomic_json.py',ROOT/'scripts/wmrl_audit_action_responses.py',*sorted((ROOT/'src/wmrl').glob('*.py'))]}
    state=dict(status='waiting_for_training',training_state=str(a.training_state),sources=hashes,
        predeclared_models=['final_model.pkl','selected_model.pkl'],draws=8,
        scope='Diagnostic only: complete short/sustained development pools; no Actor or blind evaluation',
        actor_trained=False,joint_qualified=False,formal_acceptance_evaluated=False,completed=[])
    save=lambda:atomic_json(state_path,state);save()
    def frozen():
        for n,h in hashes.items():
            if hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h:raise ValueError('Source changed: '+n)
    try:
        deadline=time.monotonic()+10800
        while True:
            if a.training_state.exists():
                training=json.loads(a.training_state.read_text())
                if training['status']=='failed':raise RuntimeError('Training comparison failed')
                if training['status']=='complete':break
            if time.monotonic()>deadline:raise TimeoutError('Training did not finish')
            time.sleep(5)
        frozen();command=training['command'];directory=Path(command[command.index('--output')+1])
        parent=pickle.loads(a.parent.read_bytes())['params'];models=[directory/n for n in state['predeclared_models']]
        final=pickle.loads(models[0].read_bytes())['params'];keys=[k for k in parent if outcome_readout(k)]
        for k in keys:
            if parent[k].dtype!=final[k].dtype or parent[k].shape!=final[k].shape or parent[k].tobytes()!=final[k].tobytes():
                raise ValueError('Frozen outcome parameter changed: '+k)
        state.update(status='running',frozen_parameters_byte_equal=keys,
            models={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in models});save()
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='2',XLA_PYTHON_CLIENT_PREALLOCATE='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        for label,root in zip(('short','sustained'),a.responses):
            output=a.output_prefix.with_name(a.output_prefix.name+'_'+label+'_dev8')
            cmd=[sys.executable,str(ROOT/'scripts/wmrl_audit_action_responses.py'),'--responses',str(root),'--models',*[str(p) for p in models],
                '--arrival',str(a.arrival),'--output',str(output),'--draws','8','--decompose-population']
            state['current_command']=cmd;save()
            with output.with_suffix('.log').open('x') as f:subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
            state['completed'].append(str(output));save()
        frozen();state.update(status='complete');save()
    except Exception as error:
        state.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
