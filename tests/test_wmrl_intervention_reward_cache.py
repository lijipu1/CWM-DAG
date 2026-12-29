import numpy as np
import pytest
from scripts.wmrl_intervention_reward_cache import validate_population


def data():
    return dict(seed=np.array([1001,1002]),weight=np.ones(2),
                selection_weight=np.zeros(2),audit_weight=np.zeros(2),inputs=np.ones((2,349)))


def test_only_fitting_training_seeds_and_zero_evaluation_weights_are_accepted():
    protocol=dict(seeds=[1001,1002],rows=2)
    validate_population(data(),protocol)
    for seed in (1006,1061,2001):
        bad=data();bad['seed'][0]=seed
        with pytest.raises(ValueError):validate_population(bad,dict(seeds=[seed,1002],rows=2))
    for key in ('selection_weight','audit_weight'):
        bad=data();bad[key][0]=1
        with pytest.raises(ValueError):validate_population(bad,protocol)


def test_corrupted_population_cannot_enter_training():
    protocol=dict(seeds=[1001,1002],rows=2)
    bad=data();bad['inputs'][0,0]=np.nan
    with pytest.raises(ValueError):validate_population(bad,protocol)
    bad=data();bad['weight'][0]=0
    with pytest.raises(ValueError):validate_population(bad,protocol)
