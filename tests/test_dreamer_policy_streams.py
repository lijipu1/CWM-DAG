from types import SimpleNamespace
from threading import Lock
import numpy as np
import pytest
from src.wmrl.policy_streams import LEGACY, FRESH, STRIDE, prepare, finish, resolve_contract, valid_training_record


class Counter:
    def __init__(self, value):
        self.value=value; self.lock=Lock()
    def __int__(self):
        return self.value


def agent():
    return SimpleNamespace(n_actions=Counter(0),n_updates=Counter(88064),n_batches=Counter(88064))


def test_retries_repeat_but_new_episodes_use_disjoint_actual_official_seed_inputs():
    # This is the official wrapper's numpy SeedSequence input, not a custom RNG.
    streams=[]
    for episode in (160,161,160):
        a=agent();r=prepare(a,dict(model_seed=17,policy_rng_contract=FRESH,global_training_episode=episode),'train')
        streams.append([np.random.default_rng([17,int(a.n_actions)+t]).integers(0,2**32-1,(2,),np.uint32) for t in range(5)])
        a.n_actions.value+=5;r=finish(a,r,5)
        assert valid_training_record(dict(policy_rng=r,frames=5),FRESH,episode)
        assert int(a.n_updates)==int(a.n_batches)==88064
    np.testing.assert_array_equal(streams[0],streams[2])
    assert not np.array_equal(streams[0],streams[1])


@pytest.mark.parametrize('contract,mode',[(LEGACY,'train'),(LEGACY,'eval'),(FRESH,'eval')])
def test_evaluation_and_legacy_keep_checkpoint_stream(contract,mode):
    a=agent();a.n_actions.value=81
    r=prepare(a,dict(model_seed=17,policy_rng_contract=contract),mode)
    assert int(a.n_actions)==81 and r['start']==81 and r['global_training_episode'] is None


@pytest.mark.parametrize('episode',[None,0,-1,True,2**31,1.5])
def test_invalid_episode_cannot_silently_reuse_stream(episode):
    with pytest.raises(ValueError,match='positive global'):
        prepare(agent(),dict(model_seed=17,policy_rng_contract=FRESH,global_training_episode=episode),'train')


def test_missing_records_wrong_ranges_and_overflow_fail_closed():
    assert not valid_training_record(dict(frames=12),FRESH,160)
    a=agent();r=prepare(a,dict(model_seed=17,policy_rng_contract=FRESH,global_training_episode=160),'train')
    a.n_actions.value+=10
    with pytest.raises(ValueError,match='frames'):finish(a,r,11)
    a.n_actions.value=r['start']+STRIDE
    with pytest.raises(ValueError,match='exhausted'):finish(a,r,STRIDE)


def test_contract_inherits_without_silent_downgrade_and_requires_migration_note():
    assert resolve_contract(None,False,None)==LEGACY
    assert resolve_contract(FRESH,False,None)==FRESH
    with pytest.raises(ValueError,match='revision'):resolve_contract(LEGACY,True,None)
    assert resolve_contract(LEGACY,True,'Confirmed reused innovations')==FRESH
