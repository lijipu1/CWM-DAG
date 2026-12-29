from itertools import product
from src.control.reciprocal_passby import wm_candidate_admissible


def test_disabled_corridor_cannot_promote_a_zero_gain_commitment():
    assert not wm_candidate_admissible(4.,4.,0.)
    assert not wm_candidate_admissible(4.+1e-10,4.,0.)
    assert not wm_candidate_admissible(4.-1e-10,4.,0.)
    assert wm_candidate_admissible(3.99,4.,0.)


def test_historical_positive_margin_pool_is_unchanged():
    for candidate,incumbent,margin in product((-2.,0.,.1,.35,1.,5.),(-1.,0.,1.,5.),(.1,.35,1.)):
        assert wm_candidate_admissible(candidate,incumbent,margin)==(candidate<=incumbent+margin)
