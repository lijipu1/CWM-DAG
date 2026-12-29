from itertools import product
from src.control.reciprocal_passby import wm_relaxed_net_admissible


def test_zero_allowance_rejects_the_previous_fixed_tail_relaxation():
    assert not wm_relaxed_net_admissible(.1,.3,.25,0.)
    assert not wm_relaxed_net_admissible(.249,.399,.25,0.)
    assert wm_relaxed_net_admissible(.25,0.,.25,0.)
    assert wm_relaxed_net_admissible(-1.,.4,.25,0.)


def test_historical_default_candidate_set_is_unchanged():
    for net,tail,threshold in product((-1.,0.,.1,.2,.25,.4,1.),(-1.,0.,.1,.199,.2,.3,.4,1.),(.1,.25,.5,1.5)):
        original=net>=max(0.,threshold-.25) or tail>=.2
        assert wm_relaxed_net_admissible(net,tail,threshold,.25)==original


def test_zero_allowance_never_admits_an_analytically_rejected_candidate():
    for net,tail,threshold in product((-.5,0.,.05,.1,.2,.25,.4,1.),(0.,.1,.2,.3,.399,.4,.5),(.1,.25,.5,1.5)):
        if not (net>=threshold or tail>=.4):
            assert not wm_relaxed_net_admissible(net,tail,threshold,0.)
