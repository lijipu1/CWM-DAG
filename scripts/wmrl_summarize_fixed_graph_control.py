#!/usr/bin/env python3
"""Summarize all four completed fixed-weight graph audits without qualification.

Use every original case and reward context, paired by development seed. An
optional previous audit checks numerical reproduction of the unchanged parent
under the new implementation; any drift is reported, never silently ignored.
"""
from pathlib import Path
import argparse, hashlib, json, sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scripts.wmrl_compare_audit_members import compare as compare_response
from scripts.wmrl_compare_reward_members import compare as compare_reward
from scripts.wmrl_compare_response_audits import paired_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--state', type=Path, required=True)
    ap.add_argument('--reference-state', type=Path)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    files = [Path(__file__), ROOT/'scripts/wmrl_compare_audit_members.py',
             ROOT/'scripts/wmrl_compare_reward_members.py', ROOT/'scripts/wmrl_compare_response_audits.py']
    def load(p):
        p = Path(p).resolve(); files.append(p)
        return json.loads(p.read_text())
    state = load(a.state); folder = a.state.resolve().parent
    if state['status'] != 'complete' or len(state['completed_audits']) != 4 or state['train_steps'] != 0:
        raise ValueError('All four fixed-weight audits must be complete')
    if not state['original_parameters_byte_equal']:
        raise ValueError('Original learned parameters were not preserved')
    if any(sha(p) != h for p, h in state['source_sha256'].items()):
        raise ValueError('Frozen experiment inputs changed')
    parent = state['baseline']
    candidates = set(state['models_sha256']) - {parent}
    if len(candidates) != 1:
        raise ValueError('Exactly one parent and one candidate required')
    paths = dict(parent=parent, candidate=candidates.pop())
    for p in paths.values():
        if state['models_sha256'][p] != sha(p):
            raise ValueError('Audited model changed')
        files.append(Path(p))
    reference = load(a.reference_state) if a.reference_state else None
    if reference is not None:
        if reference['status'] != 'complete' or len(reference['completed_audits']) != 4:
            raise ValueError('Reference experiment incomplete')
        if reference['models_sha256'].get(parent) != sha(parent):
            raise ValueError('Reference must contain exactly the same parent checkpoint')
    result = dict(status='complete', scope=__doc__, models={name: dict(path=p, sha256=sha(p),
        responses={}, rewards={}) for name, p in paths.items()}, paired_comparisons={},
        parent_reproduction={}, draws=8, train_steps=0, joint_qualified=False,
        actor_trained=False, checkpoint_selection_changed=False, formal_acceptance_evaluated=False,
        bootstrap_seed=89153, bootstrap_replicates=4000, validation_is_blind=False)
    for label in ('short', 'sustained'):
        rel = label+'_dev8'; audit = folder/rel
        protocol = load(audit/'protocol.json'); reports = load(audit/'response_report.json')['models']
        if (set(protocol['models']) != set(paths.values()) or protocol['draws'] != 8
                or protocol['seed'] != 29151 or protocol['horizons'] != [1, 5, 20]
                or protocol['arrival_sha256'] != sha(state['arrival'])
                or protocol['intervention_hold_s'] != dict(short=.4, sustained=2.4)[label]
                or not protocol['population_error_decomposition']):
            raise ValueError('Original complete response audit contract required')
        rows = {}
        for name, p in paths.items():
            rows[name] = load(audit/f"cases_{list(protocol['models']).index(p)}.json")
            if len(rows[name]) != 176 or reports[p]['cases'] != 176 or protocol['models'][p] != sha(p):
                raise ValueError('Incomplete response population or changed checkpoint')
            ratios = {}
            for field in ('initial_cohort', 'population'):
                report = reports[p]['results'][field]
                mse, zero = (np.asarray(report[k]) for k in ('effect_mse', 'zero_effect_mse'))
                ratio = np.divide(mse, zero, out=np.full_like(mse, np.nan), where=zero > 0)
                ratios[field] = [[float(v) if np.isfinite(v) else None for v in row] for row in ratio]
            cohort = reports[p]['results']['initial_cohort']; pop = reports[p]['results']['population']
            passed = (reports[p]['overflow'] == 0
                and np.all(np.asarray(cohort['effect_mse'])[1:] <= np.asarray(cohort['zero_effect_mse'])[1:])
                and np.all(np.asarray(pop['effect_mse'])[-1] <= np.asarray(pop['zero_effect_mse'])[-1]))
            result['models'][name]['responses'][label] = dict(ratios=ratios, overflow=reports[p]['overflow'],
                diagnostic_point_gates_pass=bool(passed), formal64_draw_qualification=False)
        result['paired_comparisons'][label] = compare_response(rows['parent'], rows['candidate'])
        if reference is not None:
            old = a.reference_state.resolve().parent/rel
            previous = load(old/'protocol.json')
            for key in protocol.keys() | previous.keys():
                if key not in ('models', 'code_sha256') and protocol.get(key) != previous.get(key):
                    raise ValueError('Parent reproduction changed response protocol: '+key)
            old_rows = load(old/f"cases_{list(previous['models']).index(parent)}.json")
            pairs = paired_rows(old_rows, rows['parent'])
            result['parent_reproduction'][label] = dict(all_case_values_equal=all(l == r for l, r in pairs),
                comparison=compare_response(old_rows, rows['parent']),
                code_changes=sorted(k for k in protocol['code_sha256'].keys() | previous['code_sha256'].keys()
                    if protocol['code_sha256'].get(k) != previous['code_sha256'].get(k)))
    for label in ('old', 'new'):
        rel = label+'_reward1024'; audit = folder/rel
        protocol = load(audit/'protocol.json'); reports = load(audit/'reward_audit.json')
        if (protocol['batches'] != 1024 or protocol['sampling_seed'] != 29021
                or protocol['validation_seeds'] != list(range(1061, 1073))):
            raise ValueError('Original complete reward population required')
        rows = {r['model']: r for r in reports}
        if len(rows) != len(reports) or set(rows) != set(paths.values()):
            raise ValueError('Missing or duplicated reward checkpoint')
        for name, p in paths.items():
            if protocol['model_sha256'].get(p) != sha(p):
                raise ValueError('Reward checkpoint changed')
            roles = rows[p]['roles']
            passed = all(r['ratio'] <= .9 and r['bootstrap95_ratio'][1] < 1 for r in roles.values())
            result['models'][name]['rewards'][label] = dict(roles=roles, original_reward_gate_pass=passed)
        result['paired_comparisons'][label+'_reward'] = compare_reward(rows[parent], rows[paths['candidate']])
        if reference is not None:
            old = a.reference_state.resolve().parent/rel; previous = load(old/'protocol.json')
            for key in protocol.keys() | previous.keys():
                if key not in ('model_sha256', 'code_sha256') and protocol.get(key) != previous.get(key):
                    raise ValueError('Parent reproduction changed reward protocol: '+key)
            old_rows = {r['model']: r for r in load(old/'reward_audit.json')}
            result['parent_reproduction'][label+'_reward'] = dict(all_report_values_equal=old_rows[parent] == rows[parent],
                comparison=compare_reward(old_rows[parent], rows[parent]))
    for model in result['models'].values():
        model['diagnostic_screen_pass'] = (all(v['diagnostic_point_gates_pass'] for v in model['responses'].values())
            and all(v['original_reward_gate_pass'] for v in model['rewards'].values()))
    result['input_sha256'] = {str(p.resolve()): sha(p) for p in files}
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(output=str(a.output), diagnostic_screen_pass={k: v['diagnostic_screen_pass']
        for k, v in result['models'].items()}, parent_reproduction={k: {s: x for s, x in v.items()
        if s.startswith('all_')} for k, v in result['parent_reproduction'].items()})))


if __name__ == '__main__':
    main()
