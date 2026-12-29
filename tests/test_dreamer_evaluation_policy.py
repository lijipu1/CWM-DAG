"""The evaluated default must be the stochastic policy the objective trains."""
import pytest


def test_official_policy_sampling_and_explicit_mean_stress(monkeypatch):
    from src.wmrl import dreamer_joint as model
    monkeypatch.setattr(model.nj,'seed',lambda:17)
    class Distribution:
        def sample(self,seed):assert seed==17;return 'sampled'
        def pred(self):return 'mean'
    dist={'residual':Distribution(),'gate':Distribution()}
    for mode in ('train','eval'):
        assert set(model.draw_policy(dist,mode,'sample').values())=={'sampled'}
    assert set(model.draw_policy(dist,'eval','mean_stress').values())=={'mean'}
    assert set(model.draw_policy(dist,'train','mean_stress').values())=={'sampled'}


def test_repaired_transition_model_rejects_old_execution_replay():
    from src.wmrl.dreamer_traffic import validate_training_replay
    meta=dict(seed=1001,mode='train',interaction_valid=True,hdv_action_slots=0)
    validate_training_replay(meta,{1001},'receding_v2')
    with pytest.raises(ValueError,match='different delay'):
        validate_training_replay(meta,{1001},'admission_v3')
    validate_training_replay(dict(meta,rl_delay_reference='admission_v3'),{1001},'admission_v3')


def test_stochastic_gain_cannot_hide_mean_policy_regression():
    from src.wmrl.mastery_curriculum import advance
    row=dict(stage=2,passed=True,mean_icv_gain_vs_zero=.2,mean_all_gain_vs_zero=.2,
        mean_stress_mean_icv_gain_vs_zero=0.,mean_stress_mean_all_gain_vs_zero=0.)
    assert advance(2,24,[row,row])==2
