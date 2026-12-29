#!/usr/bin/env python3
"""Wait for complete new-data verification, then train and audit one fixed control."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, sys, time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.wmrl_atomic_json import write


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('coverage-state','control-state','completed-audit','baseline-environment','arrival','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    control=json.loads(args.control_state.read_text())
    if control['status']!='complete':raise ValueError('Completed original batch8 control required')
    command=control['command'];training_root=Path(command[1]).resolve().parents[1]
    state_path=args.output.with_name(args.output.name+'_queue_state.json')
    if state_path.exists():raise FileExistsError(state_path)
    sources=[Path(__file__),ROOT/'scripts/wmrl_compare_response_coverage.py',ROOT/'scripts/wmrl_atomic_json.py',
             ROOT/'scripts/wmrl_verify_optimizer_control.py']
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    state=dict(status='waiting_for_verified_data',source_sha256=hashes,coverage_state=str(args.coverage_state),
        original_control_state=str(args.control_state),training_root=str(training_root),
        predeclared_models=['final_model.pkl','selected_model.pkl'],draws=8,
        scope='Only complete training-pool coverage changes; original immutable full model and trainer; fixed final/selected diagnostics after4000steps',
        actor_trained=False,joint_qualified=False,formal_acceptance_evaluated=False,stages=[])
    write(state_path,state)
    def check_sources():
        if any(hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h for p,h in hashes.items()):
            raise ValueError('Queue/control source changed')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='2',XLA_PYTHON_CLIENT_PREALLOCATE='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    def run(name,cmd,cwd):
        check_sources();stage=dict(name=name,command=cmd,status='running')
        state['stages'].append(stage);state.update(status='running',active_stage=name);write(state_path,state)
        with args.output.with_name(args.output.name+'_'+name+'_queue.log').open('x') as log:
            result=subprocess.run(cmd,cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT)
        stage.update(status='complete' if result.returncode==0 else 'failed',returncode=result.returncode)
        write(state_path,state)
        if result.returncode:raise RuntimeError(name+' failed; preserve all evidence')
    try:
        deadline=time.monotonic()+14400
        while True:
            coverage=json.loads(args.coverage_state.read_text())
            if coverage['status']=='failed':raise RuntimeError('New data verification failed')
            if coverage['status']=='complete':break
            if time.monotonic()>deadline:raise TimeoutError('Complete coverage verification did not finish')
            time.sleep(5)
        if json.loads(args.completed_audit.read_text())['status']!='complete':
            raise ValueError('Previous independent world audit is incomplete')
        package_code='import json,importlib.metadata as m;print(json.dumps(sorted([[d.metadata["Name"],d.version] for d in m.distributions()])))'
        packages=json.loads(subprocess.check_output([command[0],'-c',package_code],env=env,text=True))
        baseline_env=json.loads(args.baseline_environment.read_text())
        if packages!=baseline_env['packages']:raise ValueError('GPU environment changed')
        gpu=subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=index,name,uuid,driver_version,memory.total',
                                     '--format=csv,noheader'],text=True).strip()
        if 'GPU-33a272d8-8284-b6c9-5284-40b328b5674e' not in gpu:
            raise ValueError('GPU2 identity changed')
        state.update(verified_data_cases=coverage['cases'],verified_data_origins=coverage['independent_origins'],
            gpu=gpu,packages_exactly_equal=True,packages_sha256=hashlib.sha256(json.dumps(packages,sort_keys=True).encode()).hexdigest())
        write(state_path,state)
        run('training',[sys.executable,str(ROOT/'scripts/wmrl_compare_response_coverage.py'),
            '--control-state',str(args.control_state),'--coverage-state',str(args.coverage_state),
            '--completed-audit',str(args.completed_audit),'--output',str(args.output)],ROOT)
        parent=command[command.index('--parent')+1]
        at=command.index('--responses')+1
        responses=command[at:next(i for i in range(at,len(command)) if command[i].startswith('--'))]
        if len(responses)!=2:raise ValueError('Require original short/sustained development audit sources')
        run('independent_audit',[command[0],str(training_root/'scripts/wmrl_audit_fixed_dynamics.py'),
            '--training-state',str(args.output.with_name(args.output.name+'_comparison_state.json')),
            '--parent',parent,'--responses',*responses,'--arrival',str(args.arrival),
            '--output-prefix',str(args.output)],training_root)
        check_sources();state.update(status='complete');write(state_path,state)
    except BaseException as error:
        state.update(status='failed',error=repr(error));write(state_path,state);raise


if __name__=='__main__':main()
