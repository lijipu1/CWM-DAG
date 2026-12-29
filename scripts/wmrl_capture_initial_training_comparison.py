#!/usr/bin/env python3
"""Capture the actual step-zero checkpoint and compare unmodified initial audits.

Keep byte equality and the original local numeric tolerance as separate claims.
No failed numeric comparison changes a tolerance, weight, selector or gate.
"""
from pathlib import Path
import argparse, hashlib, json, pickle, time
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('state', 'reference', 'parent', 'snapshot', 'output'):
        ap.add_argument('--' + name, type=Path, required=True)
    ap.add_argument('--expected-changes', nargs='+', required=True)
    a = ap.parse_args()
    for key in ('state', 'reference', 'parent', 'snapshot', 'output'):
        setattr(a, key, getattr(a, key).resolve())
    if a.output.exists() or a.snapshot.exists():
        raise FileExistsError('Preserve existing snapshots and comparisons')
    load = lambda p: json.loads(Path(p).read_text())
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    result = dict(status='waiting_for_step_zero', scope=__doc__,
                  original_local_probe_tolerance=dict(rtol=2e-6, atol=1e-7),
                  expected_protocol_changes=sorted(a.expected_changes),
                  model_updated=False, joint_qualified=False)
    def save():
        tmp = a.output.with_suffix('.tmp')
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        tmp.replace(a.output)
    save()
    try:
        folder = a.state.parent / 'training'
        checkpoint = folder / 'selected_model.pkl'
        required = [folder / name for name in
                    ('protocol.json', 'initial_held.json', 'initial_held_domains.json')]
        deadline = time.monotonic() + 5 * 3600
        while True:
            state = load(a.state)
            if state['status'] in ('failed', 'aborted', 'not_started_reference_passed_screen'):
                raise RuntimeError('Candidate will not start: ' + state['status'])
            if checkpoint.exists() and all(p.exists() for p in required):
                try:
                    content = checkpoint.read_bytes()
                    model = pickle.loads(content)
                    if model['dynamics_adaptation']['step'] != 0:
                        raise ValueError('Actual step-zero checkpoint was missed; never reconstruct it')
                    break
                except (EOFError, pickle.UnpicklingError):
                    pass
            if time.monotonic() > deadline:
                raise TimeoutError('Actual initial checkpoint not available')
            time.sleep(5)
        parent = pickle.loads(a.parent.read_bytes())
        if len(parent['params']) != 102 or set(model['params']) != set(parent['params']):
            raise ValueError('Complete102-array initialization required')
        for name, value in parent['params'].items():
            np.testing.assert_array_equal(model['params'][name], value)
        for name in ('mean', 'scale'):
            np.testing.assert_array_equal(model[name], parent[name])
        a.snapshot.write_bytes(content)
        current = load(required[0]); previous = load(a.reference / 'protocol.json')
        changes = sorted(k for k in current.keys() | previous.keys()
                         if current.get(k) != previous.get(k))
        if changes != sorted(a.expected_changes):
            raise ValueError('Unplanned initialization protocol change: ' + repr(changes))
        reference = dict(aggregate=load(a.reference / 'initial_held.json'),
                         **load(a.reference / 'initial_held_domains.json'))
        candidate = dict(aggregate=load(required[1]), **load(required[2]))
        if reference.keys() != candidate.keys():
            raise ValueError('Initial audit domains differ')
        metrics = {}
        for domain, old in reference.items():
            new = candidate[domain]
            if old.keys() != new.keys():
                raise ValueError('Initial metrics differ')
            metrics[domain] = {name: dict(reference=value, candidate=new[name],
                difference=new[name] - value, exact=value == new[name],
                within_original_local_tolerance=bool(np.isclose(new[name], value, rtol=2e-6, atol=1e-7)))
                for name, value in old.items()}
        values = [v for row in metrics.values() for v in row.values()]
        files = [Path(__file__).resolve(), a.parent, a.snapshot, *required,
                 *[a.reference / name for name in
                   ('protocol.json', 'initial_held.json', 'initial_held_domains.json')]]
        result.update(status='complete', initial_parameter_arrays_byte_equal=102,
                      mean_scale_byte_equal=True, initial_checkpoint_snapshot=str(a.snapshot),
                      protocol_changes=changes, metrics=metrics,
                      all_common_initial_metrics_exact=all(v['exact'] for v in values),
                      all_within_original_local_probe_tolerance=all(v['within_original_local_tolerance'] for v in values),
                      source_sha256={str(p): sha(p) for p in files})
        save()
        print(json.dumps({k: v for k, v in result.items() if k not in ('metrics', 'source_sha256')}))
    except BaseException as error:
        result.update(status='failed', error=repr(error))
        save()
        raise


if __name__ == '__main__':
    main()
