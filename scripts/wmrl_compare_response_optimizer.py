#!/usr/bin/env python3
"""Run a single-variable, equal-budget response-optimizer control experiment.

Wait for the existing complete-model experiment to release memory. Reuse its
exact command, changing only the response gradient balancing flag and output.
No model is promoted and no acceptance criterion is changed.
"""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, time

ROOT=Path(__file__).resolve().parents[1]


def control_command(command,output):
    command=list(command)
    if command.count('--balance-response-gradients')!=1 or command.count('--output')!=1:
        raise ValueError('Expected one balanced baseline and one output argument')
    command.remove('--balance-response-gradients')
    command[command.index('--output')+1]=str(output)
    return command


def compare_protocols(baseline,control):
    if not baseline['balance_response_gradients'] or control['balance_response_gradients']:
        raise ValueError('Expected balanced versus original summed gradients')
    differences={key for key in baseline.keys()|control.keys() if baseline.get(key)!=control.get(key)}
    if differences!={'balance_response_gradients','response_optimizer'}:
        raise ValueError(f'Uncontrolled protocol differences: {sorted(differences)}')
    return sorted(differences)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pipeline-state',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    state_path=args.output.with_name(args.output.name+'_comparison_state.json')
    log_path=args.output.with_suffix('.log')
    if args.output.exists() or state_path.exists() or log_path.exists():
        raise FileExistsError('Experiment or evidence already exists')
    pipeline=json.loads(args.pipeline_state.read_text())
    stage=next(s for s in pipeline['stages'] if s['name']=='multiclock_motion_h20')
    baseline=Path(stage['command'][stage['command'].index('--output')+1])
    protocol=json.loads((baseline/'protocol.json').read_text())
    command=control_command(stage['command'],args.output)
    state=dict(status='waiting_for_baseline',baseline=str(baseline),command=command,
               actor_trained=False,joint_qualified=False,formal_acceptance_evaluated=False)
    save=lambda:state_path.write_text(json.dumps(state,indent=2,allow_nan=False)+'\n')
    save()
    try:
        deadline=time.monotonic()+7200
        while True:
            pipeline=json.loads(args.pipeline_state.read_text())
            if pipeline['status']=='failed':raise RuntimeError('Baseline pipeline failed')
            if pipeline['status']=='complete':break
            if time.monotonic()>deadline:raise TimeoutError('Baseline did not complete within two hours')
            time.sleep(5)
        if not (baseline/'response_report.json').exists():raise ValueError('Missing completed baseline audit')
        for name,digest in protocol['code_sha256'].items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
                raise ValueError(f'Baseline source changed: {name}')
        state.update(status='running',started_at=time.time());save()
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='2',XLA_PYTHON_CLIENT_PREALLOCATE='false',
                 OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        with log_path.open('x') as log:
            result=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError(f'Control experiment failed: {result.returncode}')
        other=json.loads((args.output/'protocol.json').read_text())
        differences=compare_protocols(protocol,other)
        for name in ('initial_held.json','initial_held_domains.json'):
            if json.loads((baseline/name).read_text())!=json.loads((args.output/name).read_text()):
                raise ValueError(f'Initial model/data evaluations changed: {name}')
        state.update(status='complete',finished_at=time.time(),controlled_differences=differences,
                     identical_initial_evaluations=True,
                     baseline_report=json.loads((baseline/'response_report.json').read_text()),
                     control_report=json.loads((args.output/'response_report.json').read_text()))
        save()
    except Exception as error:
        state.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
