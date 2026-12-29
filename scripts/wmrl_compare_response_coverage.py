#!/usr/bin/env python3
"""Test verified training coverage at the original batch8 model and step budget.

Only the additional training pool changes. Its fitting statistics and held
domain are recomputed by the original trainer; no held cases enter gradients.
"""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, sys, time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.wmrl_atomic_json import write
from scripts.wmrl_verify_optimizer_control import compare_numeric


def append_value(command, flag, value):
    command = list(command)
    start = command.index(flag)+1
    end = next((i for i in range(start,len(command)) if command[i].startswith('--')),len(command))
    if value in command[start:end]:
        raise ValueError('Duplicate training source')
    command.insert(end,value)
    return command


def verify_protocols(before, after, responses, windows):
    allowed = {'sources','additional_intervention_window_manifests','response_manifest',
               'response_sampling','motion_effect_normalization'}
    changed = {k for k in before.keys()|after.keys() if before.get(k)!=after.get(k)}
    if changed-allowed or not {'sources','response_manifest','additional_intervention_window_manifests'}<=changed:
        raise ValueError('Uncontrolled coverage differences: '+str(sorted(changed)))
    expected = dict(before['sources'])
    expected['additional_training_responses'] = expected['additional_training_responses']+[responses]
    expected['additional_intervention_windows'] = expected['additional_intervention_windows']+[windows]
    if after['sources'] != expected:
        raise ValueError('Original training or development sources changed')
    for field,extra in [('response_manifest',responses),('additional_intervention_window_manifests',windows)]:
        if set(after[field]) != set(before[field])|{extra} or any(after[field][k]!=v for k,v in before[field].items()):
            raise ValueError('Original source manifest changed')
    return sorted(changed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control-state', type=Path, required=True)
    parser.add_argument('--coverage-state', type=Path, required=True)
    parser.add_argument('--completed-audit', type=Path, required=True,
        help='Complete the preceding world comparison and independent audits before starting another full trainer')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    control = json.loads(args.control_state.read_text())
    coverage = json.loads(args.coverage_state.read_text())
    audit = json.loads(args.completed_audit.read_text())
    if any(s['status']!='complete' for s in (control,coverage,audit)):
        raise ValueError('Finish all required data and model audits first')
    if not coverage.get('all_original_cases_retained') or coverage.get('development_used') or coverage.get('blind_data_used'):
        raise ValueError('Require complete training-only coverage verification')
    command = list(control['command'])
    training_root = Path(command[1]).resolve().parents[1]
    baseline = Path(command[command.index('--output')+1])
    before = json.loads((baseline/'protocol.json').read_text())
    if before.get('response_absolute_weight',1.)!=1. or before['response_batch']!=8:
        raise ValueError('Use the original full batch8 baseline without the weight4 intervention')
    if any(hashlib.sha256((training_root/name).read_bytes()).hexdigest()!=digest for name,digest in before['code_sha256'].items()):
        raise ValueError('Model or trainer differs from the original frozen batch8 worktree')
    responses = str(Path(coverage['verified_responses']).resolve())
    windows = str(Path(coverage['intervention_windows']).resolve())
    command = append_value(command,'--additional-training-responses',responses)
    command = append_value(command,'--additional-intervention-windows',windows)
    command[command.index('--output')+1] = str(args.output.resolve())
    parent = Path(command[command.index('--parent')+1])
    if hashlib.sha256(parent.read_bytes()).hexdigest()!=before['parent_sha256']:
        raise ValueError('Untrained parent changed')
    available_kib = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                             if line.startswith('MemAvailable:')))
    if available_kib < 85*1024**2:
        raise RuntimeError('Wait for at least85GiB available host memory before another complete expanded-pool trainer')
    state_path = args.output.with_name(args.output.name+'_comparison_state.json')
    log_path = args.output.with_suffix('.log')
    if any(p.exists() for p in (args.output,state_path,log_path)):
        raise FileExistsError(args.output)
    state = dict(status='running',started_at=time.time(),baseline=str(baseline),command=command,
        training_root=str(training_root),training_source_sha256=before['code_sha256'],
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        coverage_state_sha256=hashlib.sha256(args.coverage_state.read_bytes()).hexdigest(),
        coverage_cases=coverage['cases'],coverage_origins=coverage['independent_origins'],
        available_host_memory_kib_at_start=available_kib,
        equal_steps_and_examples=True,steps=before['steps'],
        factual_windows=(before['steps']+1)//2*before['factual_batch'],
        response_examples=before['steps']//2*before['response_batch'],
        note='Added pool changes training-derived motion scales, stratum statistics and held domains; original formulas and admission gates unchanged',
        actor_trained=False,joint_qualified=False,formal_acceptance_evaluated=False)
    write(state_path,state)
    try:
        with log_path.open('x') as log:
            subprocess.run(command,cwd=training_root,env=dict(os.environ,CUDA_VISIBLE_DEVICES='2',
                XLA_PYTHON_CLIENT_PREALLOCATE='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),
                stdout=log,stderr=subprocess.STDOUT,check=True)
        after = json.loads((args.output/'protocol.json').read_text())
        changes = verify_protocols(before,after,responses,windows)
        original = json.loads((baseline/'initial_held_domains.json').read_text())
        expanded = json.loads((args.output/'initial_held_domains.json').read_text())
        keep = lambda d:{k:v for k,v in d.items() if k not in ('motion_effect','zero_motion')}
        initial = {name:compare_numeric(keep(row),keep(expanded[name])) for name,row in original.items()}
        if any(hashlib.sha256((training_root/n).read_bytes()).hexdigest()!=h for n,h in before['code_sha256'].items()):
            raise ValueError('Frozen trainer source changed during run')
        state.update(status='complete',finished_at=time.time(),controlled_differences=changes,
            original_domain_initial_metrics=initial,candidate_report=json.loads((args.output/'response_report.json').read_text()))
        write(state_path,state)
    except BaseException as error:
        state.update(status='failed',error=repr(error));write(state_path,state);raise


if __name__ == '__main__':
    main()
