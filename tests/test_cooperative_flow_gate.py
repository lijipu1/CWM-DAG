import importlib.util
import csv
from pathlib import Path

SPEC = importlib.util.spec_from_file_location('flow', Path(__file__).parents[1]/'scripts/audit_cooperative_flow.py')
FLOW = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FLOW)


def report():
    metric = {'count': 1, 'max_wait_regression': 1, 'max_loss_regression': 2,
              'mean_wait_improvement': 1, 'mean_loss_improvement': 1}
    scenes = []
    for penetration in (10, 20, 40, 60, 80, 100):
        for seed in (42, 73):
            scenes.append({'scene': f'penetration_{penetration:03d}/seed_{seed}',
                           'new_tail_ids': [], 'baseline_icv': dict(metric), 'candidate_icv': dict(metric),
                           'baseline_hdv': dict(metric), 'candidate_hdv': dict(metric),
                           'baseline_supervision_gates': {'safe': True},
                           'candidate_supervision_gates': {'safe': True},
                           'baseline_safety_delta': {'critical_encounter_count': -5},
                           'candidate_safety_delta': {'critical_encounter_count': -5}})
    return {'scenes': scenes, 'candidate_requested_matrix_complete': True,
            'candidate_pair_count': 12, 'candidate_expected_pair_count': 12,
            'all_native_arms_identical': True, 'reported_formal_acceptance': True}


def test_complete_two_scene_run_cannot_masquerade_as_full_matrix():
    value = report()
    value.update(scenes=value['scenes'][:2], candidate_pair_count=2, candidate_expected_pair_count=2)
    assert any(r['reason'] == 'incomplete_or_wrong_scene_set' for r in FLOW.reject_reasons(value))


def test_better_average_does_not_hide_new_individual_tail_or_hdv_externality():
    value = report()
    value['scenes'][0]['candidate_icv']['mean_wait_improvement'] = 10
    value['scenes'][0]['new_tail_ids'] = ['offline-diagnostic-id']
    value['scenes'][0]['candidate_hdv']['max_loss_regression'] = 4
    reasons = {r['reason'] for r in FLOW.reject_reasons(value)}
    assert 'introduced_new_raw_tail_vehicles' in reasons
    assert 'hdv_max_loss_regression_worse' in reasons


def test_native_change_or_safety_loss_blocks_candidate():
    value = report()
    value['all_native_arms_identical'] = False
    value['scenes'][0]['candidate_safety_delta']['critical_encounter_count'] = -4
    reasons = {r['reason'] for r in FLOW.reject_reasons(value)}
    assert 'native_control_changed' in reasons
    assert 'safety_count_worse_or_missing:critical_encounter_count' in reasons


def test_original_acceptance_is_required_even_if_baseline_has_same_failures():
    value = report()
    assert FLOW.reject_reasons(value) == []
    value['reported_formal_acceptance'] = False
    assert any(r['reason'] == 'original_formal_acceptance_failed' for r in FLOW.reject_reasons(value))


def test_nonfinite_metrics_cannot_bypass_rejection_checks():
    value=report()
    value['scenes'][0]['candidate_icv']['mean_wait_improvement']=float('nan')
    assert any(r['reason']=='icv_nonfinite_metrics' for r in FLOW.reject_reasons(value))


def test_internal_stop_is_not_mistaken_for_no_stop_passage(tmp_path):
    (tmp_path/'paired_vehicle_deltas.csv').write_text('vehicle_id,vehicle_type\nmeasured,ICV\n')
    for arm in ('controlled','native_baseline'):
        (tmp_path/arm).mkdir()
        with (tmp_path/arm/'vehicle_trajectory.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=['simulation_time','vehicle_id','speed',
                'distance_to_stop_line','inside_target_junction'])
            writer.writeheader()
            writer.writerows([
                dict(simulation_time=0,vehicle_id='measured',speed=5,distance_to_stop_line=1,inside_target_junction=False),
                dict(simulation_time=0.2,vehicle_id='measured',speed=0,distance_to_stop_line=0,inside_target_junction=True),
                dict(simulation_time=0.4,vehicle_id='measured',speed=0,distance_to_stop_line=0,inside_target_junction=True),
                dict(simulation_time=0.6,vehicle_id='measured',speed=5,distance_to_stop_line='',inside_target_junction=False),
            ])
    summary=FLOW.flow_metrics(tmp_path)['controlled']['summary']['ICV']
    assert summary['stopped_vehicle_count']==0
    assert summary['coordination_stopped_vehicle_count']==1
    assert summary['coordination_stop_episodes']==1
    assert summary['coordination_stopped_seconds']==0.4
