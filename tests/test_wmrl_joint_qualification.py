import copy
import pytest
from scripts.wmrl_train_verified_actor import verify_reward_domain,verify_response_evidence


def test_existing_reward_thresholds_recomputed_on_full_separate_domains():
    protocol=dict(batches=1024,sampling_seed=29021,episodes=288,validation_seeds=list(range(1061,1073)))
    counts=(659090,659090,694974)
    report=dict(reward_gate=True,roles={name:dict(contexts=n,ratio=.8,bootstrap95_ratio=[.7,.95])
        for name,n in zip(('icv_cooperative','icv_tail','hdv_externality'),counts)})
    verify_reward_domain(protocol,[report],288,counts)
    bad=copy.deepcopy(report);bad['roles']['hdv_externality']['bootstrap95_ratio'][1]=1.01
    with pytest.raises(ValueError,match='hdv_externality'):verify_reward_domain(protocol,[bad],288,counts)
    with pytest.raises(ValueError,match='domain'):verify_reward_domain(protocol,[report],576,counts)
    bad=copy.deepcopy(report);bad['roles']['icv_tail']['contexts']-=1
    with pytest.raises(ValueError,match='icv_tail'):verify_reward_domain(protocol,[bad],288,counts)


def response_fixture():
    protocol=dict(models={'model.pkl':'abc'},arrival_sha256='arrival',draws=64,horizons=[1,5,20],
                  cases=dict(split='development',cases=176),intervention_hold_s=.4)
    report=dict(models={'model.pkl':dict(cases=176,overflow=0,results={
        'initial_cohort':dict(effect_mse=[[.1]*3]*3,zero_effect_mse=[[.2]*3]*3),
        'population':dict(effect_mse=[[.1]*2]*3,zero_effect_mse=[[.2]*2]*3)})})
    return protocol,report


def test_action_effect_gate_rejects_diagnostic_or_hallucinated_effects():
    protocol,report=response_fixture()
    assert verify_response_evidence(protocol,report,'abc','arrival')==.4
    with pytest.raises(ValueError,match='full64'):verify_response_evidence(dict(protocol,draws=8),report,'abc','arrival')
    bad=copy.deepcopy(report);bad['models']['model.pkl']['results']['initial_cohort']['effect_mse'][2]=[.21,.1,.1]
    with pytest.raises(ValueError,match='zero effect'):verify_response_evidence(protocol,bad,'abc','arrival')
    with pytest.raises(ValueError,match='differs'):verify_response_evidence(protocol,report,'changed','arrival')
    bad=copy.deepcopy(report);bad['models']['model.pkl']['overflow']=1
    with pytest.raises(ValueError,match='overflow'):verify_response_evidence(protocol,bad,'abc','arrival')
