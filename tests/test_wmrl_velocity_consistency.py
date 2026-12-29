import numpy as np
from scripts.wmrl_audit_velocity_consistency import midpoint_gap


def test_quantized_valid_two_substeps_including_stops_and_speed_caps():
    rng=np.random.default_rng(76147)
    old=rng.uniform(0,16.8,50000)
    mid=np.clip(old+.2*rng.uniform(-9,3,len(old)),0,16.8)
    new=np.clip(mid+.2*rng.uniform(-9,3,len(old)),0,16.8)
    measured=np.maximum((new-mid)/.2,-4.5)
    quantized=lambda x,scale:(x/scale).astype(np.float16).astype(np.float32)*scale
    gap=midpoint_gap(quantized(old,14),quantized(new,14),quantized(measured,3))
    assert not np.any(gap)


def test_independent_endpoint_bounds_can_hide_an_impossible_midpoint():
    # Speed gain1.2 over0.4s satisfies the existing3m/s² acceleration bound,
    # and terminal-3m/s² is legal alone; together they require an impossible
    # first-substep acceleration of9m/s².
    assert midpoint_gap(np.array(5.),np.array(6.2),np.array(-3.))>1.


def test_censored_emergency_braking_is_not_a_false_violation():
    assert midpoint_gap(np.array(3.6),np.array(0.),np.array(-4.5))==0
