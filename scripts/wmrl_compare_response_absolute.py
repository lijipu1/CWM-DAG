#!/usr/bin/env python3
"""Single-factor control for repeated-origin absolute response supervision.

The full model, factual objectives, response effect objectives, optimizer,
sampling, budgets, data and checkpoint selection remain those of the baseline.
"""
from pathlib import Path
import argparse, hashlib, json, math, os, subprocess, sys, time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.wmrl_atomic_json import write
from scripts.wmrl_verify_optimizer_control import compare_numeric


def verify_protocols(old, new, weight):
    changed = {k for k in old.keys() | new.keys() if old.get(k) != new.get(k)}
    if changed != {'response_absolute_weight', 'response', 'code_sha256'}:
        raise ValueError('Uncontrolled absolute-loss differences: '+str(sorted(changed)))
    if old.get('response_absolute_weight', 1.) != 1. or new['response_absolute_weight'] != weight:
        raise ValueError('Incorrect absolute supervision control')
    hashes0, hashes1 = old['code_sha256'], new['code_sha256']
    if set(hashes0) != set(hashes1) or {k for k in hashes0 if hashes0[k] != hashes1[k]} != {'scripts/wmrl_adapt_action_dynamics.py'}:
        raise ValueError('Only the training objective script may change')
    return sorted(changed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control-state', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--absolute-weight', type=float, default=4.)
    args = parser.parse_args()
    if not math.isfinite(args.absolute_weight) or args.absolute_weight<0 or args.absolute_weight==1:
        raise ValueError('Use an explicit finite nonnegative weight different from the baseline')
    control = json.loads(args.control_state.read_text())
    if control['status'] != 'complete':
        raise ValueError('Review the completed baseline first')
    state_path = args.output.with_name(args.output.name+'_comparison_state.json')
    log_path = args.output.with_suffix('.log')
    if any(p.exists() for p in (args.output, state_path, log_path)):
        raise FileExistsError(args.output)
    command = list(control['command']); baseline = Path(command[command.index('--output')+1])
    before = json.loads((baseline/'protocol.json').read_text())
    if before.get('response_absolute_weight', 1.) != 1. or '--response-absolute-weight' in command:
        raise ValueError('Baseline must retain original full absolute supervision')
    command[1] = str(ROOT/'scripts/wmrl_adapt_action_dynamics.py')
    command[command.index('--output')+1] = str(args.output.resolve())
    command += ['--response-absolute-weight', str(args.absolute_weight)]
    parent = Path(command[command.index('--parent')+1])
    if hashlib.sha256(parent.read_bytes()).hexdigest() != before['parent_sha256']:
        raise ValueError('Baseline parent changed')
    files = [Path(__file__), ROOT/'scripts/wmrl_adapt_action_dynamics.py', ROOT/'scripts/wmrl_atomic_json.py',
             ROOT/'scripts/wmrl_verify_optimizer_control.py', *sorted((ROOT/'src/wmrl').glob('*.py'))]
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    state = dict(status='running', started_at=time.time(), baseline=str(baseline), command=command,
        source_sha256=hashes, steps=before['steps'], equal_steps_and_examples=True,
        actor_trained=False, joint_qualified=False, formal_acceptance_evaluated=False)
    save = lambda: write(state_path, state)
    save()
    try:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='2', XLA_PYTHON_CLIENT_PREALLOCATE='false',
                   OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        with log_path.open('x') as log:
            subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        after = json.loads((args.output/'protocol.json').read_text())
        changes = verify_protocols(before, after, args.absolute_weight)
        initial = {name: compare_numeric(json.loads((baseline/name).read_text()), json.loads((args.output/name).read_text()))
                   for name in ('initial_held.json', 'initial_held_domains.json')}
        if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest() != h for n, h in hashes.items()):
            raise ValueError('Source changed')
        state.update(status='complete', finished_at=time.time(), controlled_differences=changes,
            initial_numeric_verification=initial, candidate_report=json.loads((args.output/'response_report.json').read_text()))
        save()
    except BaseException as error:
        state.update(status='failed', error=repr(error)); save(); raise


if __name__ == '__main__':
    main()
