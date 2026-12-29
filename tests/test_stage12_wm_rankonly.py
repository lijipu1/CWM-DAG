from itertools import product
import pytest
from src.control.reciprocal_passby import wm_choice_index


def test_ranking_only_cannot_veto_an_analytically_confirmed_improvement():
    assert wm_choice_index([0.,-.01],improving_only=True)==1
    assert wm_choice_index([0.,-.01],improving_only=False)==0
    assert wm_choice_index([9.,1.,2.],improving_only=True)==2
    assert wm_choice_index([9.,2.,2.],improving_only=True)==1
    with pytest.raises(ValueError):wm_choice_index([0.],improving_only=True)


def test_historical_selection_and_veto_are_exactly_preserved():
    for n in range(1,6):
        for scores in product((-1.,0.,1e-7,1e-6,1.),repeat=n):
            original=max(range(n),key=lambda i:float(scores[i]))
            original=original if float(scores[original])-float(scores[0])>1e-6 else 0
            assert wm_choice_index(scores)==original
