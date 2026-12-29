"""Offline no-stop/creeping audit and conservative candidate rejection gate.

Never imported by the online controller. Native trajectories are evaluation
evidence only. Flow diagnostics supplement, and never replace, original gates.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path


def flow_metrics(scene):
    with (scene / 'paired_vehicle_deltas.csv').open(encoding='utf-8-sig', newline='') as f:
        cohort = {r['vehicle_id']: r['vehicle_type'] for r in csv.DictReader(f)}
    result = {}
    for arm in ('controlled', 'native_baseline'):
        vehicles = {vid: {'type': kind, 'approach_stopped_seconds': 0.0,
                          'approach_creeping_seconds': 0.0, 'stop_episodes': 0,
                          'coordination_stopped_seconds': 0.0, 'coordination_creeping_seconds': 0.0,
                          'coordination_stop_episodes': 0,
                          'observed_approach_samples': 0, 'minimum_approach_speed': None}
                    for vid, kind in cohort.items()}
        previous = {}
        path = scene / arm / 'vehicle_trajectory.csv'
        with path.open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                vid = row['vehicle_id']
                if vid not in cohort:
                    continue
                t, v = float(row['simulation_time']), float(row['speed'])
                distance = row['distance_to_stop_line']
                inside = row['inside_target_junction'].lower() == 'true'
                approach = bool(distance and 0 <= float(distance) <= 150.0 and not inside)
                prior = previous.get(vid)
                previous[vid] = (t, v, approach, inside)
                vehicle = vehicles[vid]
                if approach or inside:
                    continuous_zone = (prior is not None and (prior[2] or prior[3])
                                       and abs(t-prior[0]-0.2) < 1e-7)
                    if v <= 0.1 and (not continuous_zone or prior[1] > 0.1):
                        vehicle['coordination_stop_episodes'] += 1
                    if continuous_zone:
                        vehicle['coordination_stopped_seconds'] += 0.2 * (v <= 0.1)
                        vehicle['coordination_creeping_seconds'] += 0.2 * (0.1 < v < 2.0)
                if not approach:
                    continue
                vehicle['observed_approach_samples'] += 1
                minimum = vehicle['minimum_approach_speed']
                vehicle['minimum_approach_speed'] = v if minimum is None else min(v, minimum)
                contiguous = prior is not None and prior[2] and abs(t-prior[0]-0.2) < 1e-7
                if v <= 0.1 and (not contiguous or prior[1] > 0.1):
                    vehicle['stop_episodes'] += 1
                if contiguous:
                    vehicle['approach_stopped_seconds'] += 0.2 * (v <= 0.1)
                    vehicle['approach_creeping_seconds'] += 0.2 * (0.1 < v < 2.0)
        summary = {}
        for kind in ('ICV', 'HDV'):
            selected = [v for v in vehicles.values() if v['type'] == kind]
            summary[kind] = {
                'count': len(selected),
                'missing_approach_vehicles': sum(v['observed_approach_samples'] == 0 for v in selected),
                'stopped_vehicle_count': sum(v['stop_episodes'] > 0 for v in selected),
                'stop_episodes': sum(v['stop_episodes'] for v in selected),
                'approach_stopped_seconds': sum(v['approach_stopped_seconds'] for v in selected),
                'approach_creeping_seconds': sum(v['approach_creeping_seconds'] for v in selected),
                'coordination_stopped_vehicle_count': sum(v['coordination_stop_episodes'] > 0 for v in selected),
                'coordination_stop_episodes': sum(v['coordination_stop_episodes'] for v in selected),
                'coordination_stopped_seconds': sum(v['coordination_stopped_seconds'] for v in selected),
                'coordination_creeping_seconds': sum(v['coordination_creeping_seconds'] for v in selected),
            }
        result[arm] = {'summary': summary, 'vehicles': vehicles}
    return result


def reject_reasons(comparison):
    reasons = []
    expected = {f'penetration_{p:03d}/seed_{seed}' for p in (10, 20, 40, 60, 80, 100) for seed in (42, 73)}
    observed = [s['scene'] for s in comparison['scenes']]
    if (set(observed) != expected or len(observed) != 12
            or not comparison['candidate_requested_matrix_complete']
            or comparison['candidate_pair_count'] != 12
            or comparison['candidate_expected_pair_count'] != 12):
        reasons.append({'scene': 'matrix', 'reason': 'incomplete_or_wrong_scene_set'})
    if not comparison['all_native_arms_identical']:
        reasons.append({'scene': 'matrix', 'reason': 'native_control_changed'})
    if not comparison['reported_formal_acceptance']:
        reasons.append({'scene': 'matrix', 'reason': 'original_formal_acceptance_failed'})
    for scene in comparison['scenes']:
        def reject(reason):
            reasons.append({'scene': scene['scene'], 'reason': reason})
        if scene['new_tail_ids']:
            reject('introduced_new_raw_tail_vehicles')
        for kind in ('icv', 'hdv'):
            old, new = scene[f'baseline_{kind}'], scene[f'candidate_{kind}']
            if any(not math.isfinite(value) for metrics in (old, new) for value in metrics.values()):
                reject(f'{kind}_nonfinite_metrics')
                continue
            if old['count'] != new['count']:
                reject(f'{kind}_cohort_changed')
            if not old['count'] or not new['count']:
                continue
            for field in ('max_wait_regression', 'max_loss_regression'):
                if new[field] > old[field] + 1e-8:
                    reject(f'{kind}_{field}_worse')
            for field in ('mean_wait_improvement', 'mean_loss_improvement'):
                if new[field] < old[field] - 1e-8:
                    reject(f'{kind}_{field}_worse')
        old_gates, new_gates = scene['baseline_supervision_gates'], scene['candidate_supervision_gates']
        for gate, passed in old_gates.items():
            if passed and not new_gates.get(gate, False):
                reject(f'supervision_gate_lost:{gate}')
        for field, value in scene['baseline_safety_delta'].items():
            new_value = scene['candidate_safety_delta'].get(field)
            if (new_value is None or not math.isfinite(value) or not math.isfinite(new_value)
                    or new_value > value + 1e-8):
                reject(f'safety_count_worse_or_missing:{field}')
    return reasons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    spec = importlib.util.spec_from_file_location('comparison', Path(__file__).with_name('compare_control_candidates.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    comparison = module.compare(args.baseline, args.candidate)
    reasons = reject_reasons(comparison)
    flows, hashes = {}, {}
    for scene in comparison['scenes']:
        key = scene['scene']
        flows[key] = {}
        for name, root in (('baseline', args.baseline), ('candidate', args.candidate)):
            flows[key][name] = flow_metrics(root / key)
            for path in (root/key/'paired_vehicle_deltas.csv', root/key/'controlled/vehicle_trajectory.csv',
                         root/key/'native_baseline/vehicle_trajectory.csv', root/key/'paired_comparison.json'):
                with path.open('rb') as stream:
                    hashes[str(path.resolve())] = hashlib.file_digest(stream, 'sha256').hexdigest()
        old_native = str((args.baseline/key/'native_baseline/vehicle_trajectory.csv').resolve())
        new_native = str((args.candidate/key/'native_baseline/vehicle_trajectory.csv').resolve())
        if hashes[old_native] != hashes[new_native]:
            reasons.append({'scene': key, 'reason': 'native_trajectory_bytes_changed'})
        for kind in ('ICV', 'HDV'):
            old = flows[key]['baseline']['controlled']['summary'][kind]
            new = flows[key]['candidate']['controlled']['summary'][kind]
            for field in ('stopped_vehicle_count', 'approach_stopped_seconds', 'approach_creeping_seconds',
                          'coordination_stopped_vehicle_count', 'coordination_stopped_seconds',
                          'coordination_creeping_seconds'):
                if new[field] > old[field] + 1e-8:
                    reasons.append({'scene': key, 'reason': f'{kind}_{field}_worse'})
            if new['missing_approach_vehicles'] or old['missing_approach_vehicles']:
                reasons.append({'scene': key, 'reason': f'{kind}_approach_evidence_missing'})
    result = {'baseline': str(args.baseline.resolve()), 'candidate': str(args.candidate.resolve()),
              'eligible_for_fresh_seed_validation': not reasons, 'promotion': False,
              'rejection_reasons': reasons, 'comparison': comparison,
              'flow_definition': 'Paired cohort; approach=0-150m before target junction; coordination=approach plus inside target junction; stop <=0.1m/s; creep 0.1<v<2m/s; observed contiguous 0.2s intervals.',
              'flows': flows, 'source_sha256': hashes}
    (args.output/'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'eligible_for_fresh_seed_validation': not reasons,
                      'rejection_count': len(reasons), 'promotion': False}))


if __name__ == '__main__':
    main()
