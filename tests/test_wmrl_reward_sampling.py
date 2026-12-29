import numpy as np
from scripts.wmrl_reward_sampling import denominators, event_sample, fixed_average


def test_importance_corrected_objective_and_gradient_match_population():
    # Rare event with large value and strongly unequal original inclusion weights.
    n = 100
    w = np.linspace(.1, 15, n)
    terminal = np.zeros(n); terminal[-4:] = 1
    positive = np.zeros(n); positive[-1] = 1
    q = .5 / n + .25 * terminal / terminal.sum() + .25 * positive / positive.sum()
    x = np.linspace(-2, 1, n); y = positive * 12
    correction = 1 / (n * q)
    for value in ((.4 * x - y)**2, 2 * (.4 * x - y) * x):
        expected = np.sum(q * value * w * correction) * n / w.sum()
        np.testing.assert_allclose(expected, np.sum(value * w) / w.sum(), rtol=1e-13)
    full = fixed_average((.4 * x - y)**2, w, w.sum(), n, np)
    np.testing.assert_allclose(full, np.average((.4 * x - y)**2, weights=w))


def test_sampler_retains_zero_frames_and_corrects_overlapping_strata():
    rng = np.random.default_rng(13)
    terminal = np.array([7, 8, 9]); positive = np.array([9])
    ids, importance = event_sample(rng, terminal, positive, 10, 40000)
    q = .5 / 10 + .25 * np.isin(ids, terminal) / 3 + .25 * (ids == 9)
    np.testing.assert_allclose(importance, 1 / (10 * q), rtol=1e-7)
    assert np.any(ids < 7)
    np.testing.assert_allclose(np.mean((ids == 9) * importance), .1, atol=.002)
    np.testing.assert_allclose(importance.mean(), 1, atol=.02)


def test_fixed_denominators_use_training_roles_and_positive_amount_only():
    w = np.array([2., 3., 4., 5.])
    roles = np.array([[1, 1, 0], [0, 0, 1]] * 2)
    target = np.zeros((4, 3)); target[3, 2] = 2
    d = denominators(w, roles, np.ones(4), target, np.array([0, 0, 1, 1]))
    np.testing.assert_array_equal(d['cost'], [6, 6, 8, 5])
    np.testing.assert_array_equal(d['population'], [[2, 2, 3], [4, 4, 5]])
    assert d['hazard'] == 14 and d['rows'] == 4


def test_seed_auxiliary_matches_explicit_group_risks_and_relabeling():
    from scripts.wmrl_reward_sampling import seed_risk_weights
    w=np.arange(1,9,dtype=float);roles=np.ones((8,3));y=np.arange(24).reshape(8,3)/20+.1
    domain=np.array([0]*4+[1]*4);seeds=np.tile([1001,1001,1002,1002],2)
    coeff,stats=seed_risk_weights(w,roles,y,domain,seeds)
    error=(y*.8-y)**2
    actual=np.mean(np.sum(error*roles*w[:,None]*coeff,-1))
    expected=0.
    for d in (0,1):
        for seed in (1001,1002):
            take=(domain==d)&(seeds==seed);row=stats[f'{d}:{seed}']
            expected+=np.sum(np.sum(error[take]*w[take,None],0)/row['contexts']/row['scale'])/12
    np.testing.assert_allclose(actual,expected,rtol=1e-6)
    renamed,_=seed_risk_weights(w,roles,y,domain,seeds+5000)
    np.testing.assert_array_equal(coeff,renamed)


def test_three_domain_population_loss_is_unbiased_for_each_role():
    w=np.arange(1,13,dtype=float);domain=np.repeat(np.arange(3),4)
    roles=np.array([[1,1,0],[0,0,1]]*6,dtype=float)
    terminal=np.ones(12);target=np.tile([.3,.7,1.2],(12,1))
    stats=denominators(w,roles,terminal,target,domain)
    assert stats['population'].shape==(3,3)
    # Exact expectation over the implemented overlapping three-stratum mixture.
    positive=roles[:,2]>0
    q=.5/12+.25/12+.25*positive/positive.sum()
    correction=1/(12*q)
    error=np.arange(36).reshape(12,3)/10
    for d in range(3):
        for k in range(3):
            weights=w*roles[:,k]*(domain==d)
            actual=np.sum(q*error[:,k]*weights*correction)*12/stats['population'][d,k]
            np.testing.assert_allclose(actual,np.average(error[:,k],weights=weights),rtol=1e-13)
