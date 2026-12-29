import copy
from pathlib import Path

import pytest

from src.wmrl.mastery_curriculum import advance, native_cgc_round


def grade(episode=72):
    def metrics(extra):
        group=dict(count=1,time_loss_delta=-1.+extra,wait_delta=0.,tail_count=0)
        return dict(native={'v':['ICV','0','2']},route_sha256='same',icv=group,all=group.copy(),
            hdv=dict(count=0,time_loss_delta=None,wait_delta=None,tail_count=0),
            arrived=1,departed=1,all_arrived=True,pending=0,early_stop=False,eligible=True,
            hdv_commands=0,collisions=0,teleports=0,original_gates={'tail':True,'safety':True})
    cases=[dict(seed=1069+i,variant=i,actor=metrics(.12 if i==2 else 0.),zero=metrics(0.)) for i in range(4)]
    return dict(stage=2,training_episodes=episode,checkpoint_sha256=str(episode),cases=cases,
        mean_stress_cases=[{k:copy.deepcopy(c[k]) for k in ('seed','variant','actor')} for c in cases],
        retention=[dict(stage=i,passed=True) for i in range(2)],passed=False)


def test_course_measures_native_gain_and_cgc_parity_on_both_policies():
    row=grade()
    assert native_cgc_round(row,'native_cgc_mean_v1')['passed']
    assert not native_cgc_round(row,'native_cgc_each_v1')['passed']
    assert not native_cgc_round(row,'native_cgc_zero_margin_v1')['passed']
    for case in row['mean_stress_cases']:
        case['actor']['icv']['time_loss_delta']=0.
    assert not native_cgc_round(row,'native_cgc_mean_v1')['passed']


def test_safety_in_one_direction_and_retention_cannot_be_averaged_away():
    rule='native_cgc_mean_v1'
    for changes in ({'hdv_commands':1},{'pending':1},{'collisions':1},{'original_gates':{'tail':False}}):
        row=grade()
        row['mean_stress_cases'][2]['actor'].update(changes)
        assert not native_cgc_round(row,rule)['passed']
    row=grade()
    row['cases'][1]['actor']['icv']['tail_count']=1
    assert not native_cgc_round(row,rule)['passed']
    row=grade()
    row['retention'][0]['passed']=False
    assert not native_cgc_round(row,rule)['passed']
    row=grade()
    row['cases'][0]['actor']['route_sha256']='other'
    with pytest.raises(ValueError,match='identical'):
        native_cgc_round(row,rule)
    row=grade()
    row['mean_stress_cases'].pop()
    assert not native_cgc_round(row,rule)['passed']


def test_regrading_uses_two_distinct_rounds_and_preserves_parent_state(monkeypatch):
    rule='native_cgc_mean_v1'
    rounds=[grade(72),grade(84)]
    assert advance(2,24,rounds,comparison=rule)==3
    assert advance(2,24,[rounds[-1]]*2,comparison=rule)==2
    assert advance(2,23,rounds,comparison=rule)==2
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    from wmrl_train_mastery import apply_course_comparison, APPROACH_PROFILE_VERSION
    for row in rounds:row['approach_profile']=APPROACH_PROFILE_VERSION
    history=copy.deepcopy(rounds)
    spec=dict(initial_stage=2,initial_stage_episodes=85,initial_teacher_record={'stage':2},
              initial_history=history,minimum_stage_episodes=24,consecutive_passes=2)
    apply_course_comparison(spec,{},rule,True)
    assert spec['initial_stage']==3 and spec['initial_stage_episodes']==0 and spec['initial_teacher_record'] is None
    assert spec['initial_history']==rounds and spec['initial_course_reassessment']['next_stage']==3
    # A changed physical execution contract must earn its own two assessments.
    spec.update(initial_stage=2,initial_stage_episodes=0,qualification_since_episode=84)
    apply_course_comparison(spec,{},rule,True)
    assert spec['initial_stage']==2 and not spec['initial_course_reassessment']['rounds']
