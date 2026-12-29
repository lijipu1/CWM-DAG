import pytest
from scripts.stage12_recalibrate import finite_sample_offset


def test_finite_sample_upper_rank_not_interpolated_quantile():
    shift,rank=finite_sample_offset(list(range(199)),.005)
    assert rank==199 and shift==-198
    shift,rank=finite_sample_offset(list(range(39)),.05)
    assert rank==38 and shift==-37


def test_twelve_episode_units_cannot_give_finite_995_bound():
    with pytest.raises(ValueError):finite_sample_offset([0.]*12,.005)


def test_invalid_scores_fail_closed():
    for scores in ([],[float('nan')],[float('inf')]):
        with pytest.raises(ValueError):finite_sample_offset(scores,.05)
