"""Read-only causal evidence for reservation/actuator inconsistencies."""
import argparse
from collections import Counter
import csv
from dataclasses import fields
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
from types import SimpleNamespace
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.control.jerk_limited_s_curve import JerkLimitedArrivalProfile, JerkSettledArrivalProfile, StopHoldRestartArrivalProfile
from src.control.v39_model_driven_controller import _composite_internal_lane_shape, _polyline_curvature_speed_profile
from src.control.spatiotemporal_reservation import _accelerating_travel_time


def restore_profile(value):
    classes = {'jerk_limited_arrival_s_curve_v2': JerkLimitedArrivalProfile,
               'jerk_settled_arrival_s_curve_v1': JerkSettledArrivalProfile,
               'jerk_limited_stop_hold_restart_v1': StopHoldRestartArrivalProfile}
    cls = classes[value['schema_version']]
    kwargs = {f.name: value[f.name] for f in fields(cls) if f.name in value}
    for key, item in list(kwargs.items()):
        if isinstance(item, dict) and 'schema_version' in item:
            kwargs[key] = restore_profile(item)
    return cls(**kwargs)


def analyze(scene, probe):
    previous, euler_errors, trapezoid_errors = {}, [], []
    trajectory = scene / 'controlled/vehicle_trajectory.csv'
    for row in csv.DictReader(trajectory.open(encoding='utf-8-sig')):
        old = previous.get(row['vehicle_id'])
        previous[row['vehicle_id']] = row
        if (old and row['lane_id'] == old['lane_id']
                and abs(float(row['simulation_time'])-float(old['simulation_time'])-0.2) < 1e-8
                and abs(float(row['speed'])-float(old['speed'])) > 0.1):
            displacement = float(row['lane_position'])-float(old['lane_position'])
            v, v0 = float(row['speed']), float(old['speed'])
            euler_errors.append(abs(displacement-v*0.2))
            trapezoid_errors.append(abs(displacement-(v+v0)*0.1))
    drops, matched, profile_samples = [], [], 0
    causes = Counter()
    for line in probe.open(encoding='utf-8'):
        row = json.loads(line)
        if row['event'] == 'drop_passage' and row['passage']:
            drops.append(row)
            causes.update(w['source'] for w in row['conflicting_windows'])
        if row['event'] != 'profile_execution_error':
            continue
        profile_samples += 1
        if (row['command']['reason'] != 'actor_slot_jerk_limited_s_curve_tracking'
                or abs(row['state']['speed']-row['planned_speed_mps']) > 1e-6):
            continue
        profile = restore_profile(row['profile'])
        elapsed = row['simulation_time']-profile.start_time_seconds
        ticks = round(elapsed/0.2)
        if elapsed < 0 or abs(ticks*0.2-elapsed) > 1e-7 or row['simulation_time'] > profile.arrival_time_seconds:
            continue
        integrated = sum(profile.speed_at(profile.start_time_seconds+0.2*i)*0.2 for i in range(1,ticks+1))
        predicted_error = profile.distance_at(row['simulation_time'])-integrated
        if abs(predicted_error-row['remaining_error_m']) <= 0.01 and abs(predicted_error) > 0.2:
            matched.append({'time': row['simulation_time'], 'vehicle_id': row['vehicle_id'],
                            'actual_remaining_error_m': row['remaining_error_m'],
                            'predicted_euler_sampling_error_m': predicted_error,
                            'speed_error_mps': row['state']['speed']-row['planned_speed_mps']})
    lanes = {e.attrib['id']: e.attrib for e in ET.parse(ROOT/'data/sumo/chongqing_full.net.xml').iter('lane')}
    lane_api = SimpleNamespace(
        getShape=lambda lane: tuple(tuple(map(float, p.split(','))) for p in lanes[lane]['shape'].split()),
        getMaxSpeed=lambda lane: float(lanes[lane]['speed']))
    curves = []
    metadata = json.loads((ROOT/'data/metadata/movement_map.json').read_text(encoding='utf-8'))
    for movement in metadata['movements']:
        if movement['turn'] != 'L':
            continue
        for connection in movement['connection_lanes']:
            composite = _composite_internal_lane_shape(SimpleNamespace(lane=lane_api), connection['internal_lanes'])
            shape, _, limit = composite
            profile = _polyline_curvature_speed_profile(shape, maximum_speed_mps=limit)
            # Integral under the actual spatial envelope. This is a nominal
            # consistency comparison, not an observed collision counterfactual.
            elapsed = 0.0
            for (x0,v0),(x1,v1) in zip(profile,profile[1:]):
                length = x1-x0
                elapsed += length/v0 if abs(v1-v0)<1e-9 else length*math.log(v1/v0)/(v1-v0)
            old = _accelerating_travel_time(profile[-1][0], speed=profile[0][1], acceleration=2.6, speed_limit=13.89)
            curves.append({'movement': movement['movement'], 'incoming_lane': connection['from_lane'],
                           'path_length_m': profile[-1][0], 'entry_speed_cap_mps': profile[0][1],
                           'minimum_internal_speed_cap_mps': min(v for _,v in profile),
                           'legacy_accelerating_path_time_s': old,
                           'spatial_envelope_path_time_s': elapsed,
                           'nominal_timing_difference_s': elapsed-old})
    return {'scene': str(scene.resolve()), 'probe': str(probe.resolve()),
            'integration_evidence': {'accelerating_same_lane_samples': len(euler_errors),
                'mean_euler_position_error_m': statistics.mean(euler_errors),
                'mean_trapezoid_position_error_m': statistics.mean(trapezoid_errors)},
            'profile_error_sample_count': profile_samples,
            'speed_matched_position_errors_explained_by_euler': len(matched),
            'explained_error_examples': sorted(matched,key=lambda x:abs(x['actual_remaining_error_m']),reverse=True)[:20],
            'nonempty_reservation_drops': len(drops),
            'cascading_drops': sum(len(r['removed_passages'])>1 for r in drops),
            'removed_passage_count': sum(len(r['removed_passages']) for r in drops),
            'conflicting_window_source_occurrences': dict(causes),
            'curved_path_model_mismatch': curves,
            'interpretation': 'Observed consistency failures and nominal model mismatch. Not a saved-state alternative-order counterfactual.',
            'input_sha256': {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in (trajectory,probe)}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene',type=Path)
    parser.add_argument('probe',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    result=analyze(args.scene,args.probe)
    with args.output.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k not in ('explained_error_examples','input_sha256')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
