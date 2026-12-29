import numpy as np
import pytest
from src.wmrl import curriculum as U
from scripts.wmrl_adapt_policy_readout import rebase_normalization
from scripts.wmrl_audit_policy_dynamics import weighted_median


def test_normalization_rebase_preserves_cost_and_hazard_preactivation():
    rng=np.random.default_rng(910)
    old=dict(mean=rng.normal(size=9),scale=rng.uniform(.5,2,9))
    for head in ('cost','exit'):
        old[head+'_w0']=rng.normal(size=(9,7));old[head+'_b0']=rng.normal(size=7)
    before={k:v.copy() for k,v in old.items()}
    mean=rng.normal(size=9);scale=rng.uniform(.5,2,9);raw=rng.normal(size=(50,9))
    new=rebase_normalization(old,mean,scale)
    for head in ('cost','exit'):
        a=(raw-old['mean'])/old['scale']@old[head+'_w0']+old[head+'_b0']
        b=(raw-mean)/scale@new[head+'_w0']+new[head+'_b0']
        np.testing.assert_allclose(a,b,atol=1e-12)
    for k,v in old.items():np.testing.assert_array_equal(v,before[k])


def test_cost_dropout_is_training_only_reproducible_and_preserves_activation_mean():
    import jax
    import jax.numpy as jnp
    from scripts.wmrl_adapt_policy_readout import dropout_hidden
    x=jnp.ones((512,128));key=jax.random.key(88119)
    assert dropout_hidden(x,0,key) is x
    assert dropout_hidden(x,.1,None) is x
    first=dropout_hidden(x,.1,key)
    np.testing.assert_array_equal(first,dropout_hidden(x,.1,key))
    assert not np.array_equal(first,dropout_hidden(x,.1,jax.random.fold_in(key,1)))
    assert abs(float(first.mean())-1)<.005
    derivative=jax.grad(lambda hidden:dropout_hidden(hidden,.1,key).sum())(x)
    np.testing.assert_array_equal(derivative==0,first==0)
    assert np.isfinite(derivative).all() and np.max(derivative)>0


def test_deterministic_actor_replay_is_not_zero_residual_easy_curriculum():
    teacher=dict(flow=800,penetration=.8,exploration_std=0.,exploration_gate=0.)
    actor=dict(teacher,behavior_policy_path='candidate/policy.npz')
    assert U.stage1_pool([teacher,actor])==[teacher]
    with pytest.raises(ValueError,match='no full-pool fallback'):U.stage1_pool([actor])
    intervention=dict(teacher,behavior_intervention=dict(option='rush',time=250.))
    assert U.stage1_pool([teacher,intervention])==[teacher]


def test_intervention_training_contract_does_not_claim_formal_aggregate_eligibility():
    from src.wmrl.sequence_data import verified_training_contract
    contract=dict(artifact_kind='counterfactual_supervised_replay_v1',eligible_for_aggregate=False,
        formal_acceptance_evaluated=False,eligible_for_sequence_training=True,all_vehicles_accounted=True,
        teacher_continuation_verified=True,replay_join_verified=True)
    assert verified_training_contract(contract)
    assert not verified_training_contract(dict(contract,replay_join_verified=False))
    assert not verified_training_contract(dict(contract,eligible_for_aggregate=True))
    assert not verified_training_contract(dict(eligible_for_sequence_training=True))


def test_domain_constant_matches_expanded_frame_population():
    for rows in ([(3.,2),(-1.,3),(8.,1)],[(8.,2),(-1.,3),(3.,2)]):
        expanded=np.concatenate([np.repeat(v,n) for v,n in rows])
        assert weighted_median(rows)==np.median(expanded)
