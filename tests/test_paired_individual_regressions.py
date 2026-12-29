import csv
import json

import pytest

from src.evaluation.individual_regression import paired_icv_regressions
from src.wmrl.mastery_curriculum import read_case


def vehicle(identifier, loss, wait=0., kind='ICV', justified=False):
    return dict(vehicle_id=identifier, vehicle_type=kind, movement_id='W_L',
                time_loss_delta=loss, waiting_time_delta=wait,
                native_waiting_time=0., native_time_loss=1.,
                safety_justified_regression=justified)


def test_both_paired_limits_include_only_unjustified_scored_icvs():
    rows = [vehicle('a', 2.), vehicle('b', 2.69), vehicle('c', 0., 2.01),
            vehicle('d', 8., kind='HDV'), vehicle('e', 8., justified=True)]
    cmp = dict(supervision_gates=dict(icv_individual_regression_limit=False,
                                      icv_individual_time_loss_regression_limit=False))
    for saved in (cmp, {**cmp, 'safety_justified_regressions':{'vehicle_ids':['e']}}):
        failures = paired_icv_regressions(rows, saved)
        assert set(failures) == {'b', 'c'}
        assert failures['b']['time_loss_extra_s'] == 2.69
    cmp['supervision_gates']['icv_individual_regression_limit'] = True
    with pytest.raises(ValueError, match='icv_individual_regression_limit'):
        paired_icv_regressions(rows, cmp)


def test_original_pair_and_raw_matrix_counts_can_differ(tmp_path):
    rows = [vehicle('a', 2.69), vehicle('b', 8., justified=True)]
    episode = dict(all_arrived=True, arrived_count=2, departed_count=2, pending_depart_count=0,
                   training_terminated_early=False, hdv_control_command_count=0)
    pair = tmp_path / 'pair'
    (pair / 'controlled').mkdir(parents=True)
    (pair / 'controlled/episode_summary.json').write_text(json.dumps(episode))
    with (pair / 'paired_vehicle_deltas.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    cmp = dict(route_identity={'route_sha256':'same'}, eligible_for_aggregate=True,
               controlled=dict(collision_count=0, teleport_count=0), no_regression_passed=False,
               safety_justified_regressions={'vehicle_ids':['b']},
               supervision_gates=dict(icv_individual_time_loss_regression_limit=False,
                                      icv_individual_regression_limit=True))
    (tmp_path / 'comparison.json').write_text(json.dumps(cmp))
    case = read_case(tmp_path)
    assert set(case['paired_icv_regressions']) == {'a'}
    assert case['icv']['paired_tail_count'] == 1
    assert case['icv']['matrix_tail_count'] == case['icv']['tail_count'] == 1
    # After removing the exempt severe event the matrix passes its count and the pair still fails.
    with (pair / 'paired_vehicle_deltas.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerow(rows[0])
    case = read_case(tmp_path)
    assert case['icv']['paired_tail_count'] == 1
    assert case['icv']['matrix_tail_count'] == 0
