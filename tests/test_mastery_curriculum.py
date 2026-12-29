import copy
import csv
import json
import numpy as np
import pytest
from src.wmrl.mastery_curriculum import domain,replay_weights,advance,assess_case,validate_teacher
from src.wmrl.dreamer_traffic import sample_batch
from src.wmrl.mastery_curriculum import read_case


def test_hdv_trip_equality_and_strict_increase_in_development(tmp_path):
    # Both pairs sum to 0.40 s in the original trip records. Subtracting
    # binary floats per vehicle first makes the second pair look worse.
    def case(name, hdv_losses):
        path = tmp_path / name
        controlled = path / 'pair' / 'controlled'
        controlled.mkdir(parents=True)
        summary = dict(all_arrived=True, arrived_count=3, departed_count=3,
                       pending_depart_count=0, training_terminated_early=False,
                       hdv_control_command_count=0)
        (controlled / 'episode_summary.json').write_text(json.dumps(summary))
        comparison = dict(route_identity={'route_sha256': 'same'}, eligible_for_aggregate=True,
                          controlled={'collision_count': 0, 'teleport_count': 0},
                          supervision_gates={'safety': True}, no_regression_passed=True)
        (path / 'comparison.json').write_text(json.dumps(comparison))
        trips = [('ICV', '0.00', '0.00'), ('HDV', '0.10', hdv_losses[0]),
                 ('HDV', '0.20', hdv_losses[1])]
        rows = [dict(vehicle_id=str(i), vehicle_type=kind, native_waiting_time='0.00',
                     controlled_waiting_time='0.00', waiting_time_delta='0.0',
                     native_time_loss=native, controlled_time_loss=actual,
                     time_loss_delta=str(float(actual) - float(native)))
                for i, (kind, native, actual) in enumerate(trips)]
        with (path / 'pair' / 'paired_vehicle_deltas.csv').open('w', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        return read_case(path)

    baseline = case('baseline', ('0.30', '0.10'))
    equal = assess_case(baseline, case('equal', ('0.20', '0.20')), 3)
    assert equal['hdv_time_loss_vs_zero'] == 0.0 and equal['protected']
    increase = assess_case(baseline, case('increase', ('0.20', '0.21')), 3)
    assert increase['hdv_time_loss_vs_zero'] == 0.005 and not increase['protected']


def test_scenario_progression_preserves_full_network_and_adds_conflicts():
    for stage,count in ((0,1),(1,3),(2,6),(3,12)):
        for variant in range(4):
            d=domain(stage,variant);p=d['movement_probabilities']
            assert len(p)==12 and sum(v>0 for v in p.values())==count
            assert sum(p.values())==pytest.approx(1)
            assert not d['gate_enabled']
    assert domain(5,0)['gate_enabled']
    assert len({next(k for k,v in domain(0,i)['movement_probabilities'].items() if v) for i in range(4)})==4


def test_no_budget_only_promotion_and_requires_sustained_benefit():
    ok=dict(stage=0,passed=True,mean_icv_gain_vs_zero=0,mean_all_gain_vs_zero=0)
    assert advance(0,24,[])==0
    assert advance(0,12,[ok,ok])==0
    assert advance(0,24,[ok,ok])==1
    assert advance(0,100,[ok,dict(ok,passed=False)])==0
    conflict=dict(ok,stage=2)
    assert advance(2,48,[conflict,conflict])==2
    gain=dict(conflict,mean_icv_gain_vs_zero=.2)
    assert advance(2,24,[gain,gain])==3


def test_real_failed_rollout_cannot_advance_or_abort_optimization():
    group=dict(count=2,time_loss_delta=0.,wait_delta=0.,tail_count=0)
    zero=dict(native={'a':['ICV','0','1'],'b':['ICV','0','1']},route_sha256='same',
        icv=group,all=group,hdv=dict(count=0,time_loss_delta=None,wait_delta=None,tail_count=0),
        eligible=True,all_arrived=True,pending=0,early_stop=False,collisions=0,teleports=0,
        hdv_commands=0,original_gates={'safety':True})
    assert assess_case(zero,copy.deepcopy(zero),0)['passed']
    for changes in ({'early_stop':True},{'hdv_commands':1},{'collisions':1},{'all_arrived':False},
                    {'native':{'a':['ICV','0','1']}},{'original_gates':{'safety':False}}):
        actor=dict(zero,**changes)
        assert not assess_case(zero,actor,0)['passed']
    with pytest.raises(ValueError,match='identical'):
        assess_case(zero,dict(zero,route_sha256='different'),0)


def test_rehearsal_mass_and_default_sampler_compatibility():
    weights=replay_weights([0,0,1,1,1],1)
    assert sum(weights[:2])==pytest.approx(.2)
    assert sum(weights[2:])==pytest.approx(.8)
    episodes=[dict(reward=np.full(10,i),is_first=np.arange(10)==0) for i in range(5)]
    a=sample_batch(episodes,100,4,np.random.default_rng(17))
    b=sample_batch(episodes,100,4,np.random.default_rng(17),None)
    for k in a:np.testing.assert_array_equal(a[k],b[k])
    batch=sample_batch(episodes,4000,4,np.random.default_rng(17),weights)
    assert .77 < (batch['reward'][:,0]>=2).mean() < .83
    with pytest.raises(ValueError):replay_weights([0,2],1)
    with pytest.raises(ValueError):sample_batch(episodes,1,4,np.random.default_rng(1),[1,-1,1,1,1])


def test_current_physics_sampling_preserves_every_stage_and_failure():
    from src.wmrl.dreamer_traffic import replay_execution_signature
    current = {'rl_priority_order': 'neutral_regret_v2', 'approach_profile': 'capped_speed_v2'}
    failed = {**current, 'pair_supervision_passed': False, 'seed': 1031}
    old_order = {**current, 'rl_priority_order': 'arrival_bounded_v1'}
    old_profile = {'rl_priority_order': 'neutral_regret_v2'}
    signatures = [replay_execution_signature(x) for x in (current, old_order, old_profile, failed, current)]
    assert signatures[-2] == signatures[-1] and signatures[2] != signatures[-1]
    weights = replay_weights([1,2,2,2,2],2,execution_signatures=signatures)
    np.testing.assert_allclose(weights,[.2,.1,.1,.3,.3])
    # The real sampler can select every episode, including the older dynamics and failed scene.
    episodes = [dict(reward=np.full(48,i)) for i in range(5)]
    from src.wmrl.dreamer_traffic import sample_batch
    drawn = sample_batch(episodes,10000,32,np.random.default_rng(17),weights)['reward'][:,0]
    np.testing.assert_allclose(np.bincount(drawn,minlength=5)/len(drawn),weights,atol=.015)


def test_current_physics_sampling_handles_empty_strata_and_unaligned_inputs():
    assert replay_weights([0,0],0,execution_signatures=[('old',),('new',)]) == [.25,.75]
    np.testing.assert_allclose(replay_weights([0,1,1],1,execution_signatures=[(),('same',),('same',)]),
                               replay_weights([0,1,1],1))
    with pytest.raises(ValueError):
        replay_weights([0,1],1,execution_signatures=[()])
    with pytest.raises(ValueError):
        replay_weights([1,0],1,execution_signatures=[(),()])


def test_language_teacher_cannot_mutate_execution_or_progression():
    answer=dict(focus_variant=2,reason='practise turning',observable_skill='fewer added stops')
    assert validate_teacher(answer)==answer
    for changed in (dict(answer,gate_enabled=True),dict(answer,stage=5),dict(answer,focus_variant=True),
                    dict(answer,focus_variant=4),dict(answer,reason='')):
        with pytest.raises(ValueError):validate_teacher(changed)
