import numpy as np
from src.wmrl.response_sampling import training_statistics,sample,population_mean,sample_preserving_factual_rng


def test_stratification_preserves_full_population_effect_and_zero_cases():
    rng=np.random.default_rng(7);active=np.array([8,9])
    ids,weight=sample(rng,10,active,40000)
    assert np.any(ids<8)
    # Unequal entity counts expose the bias from a random within-batch ratio.
    mask=np.ones((10,3));mask[:8,1:]=0
    error=np.arange(30).reshape(10,3)/10
    estimate=population_mean(error[ids],mask[ids],weight,mask.sum()/10,np)
    np.testing.assert_allclose(estimate,np.sum(error*mask)/mask.sum(),rtol=.02)
    q=.5/10+.5*np.isin(np.arange(10),active)/len(active)
    exact=np.sum((error*mask).sum(-1)*q/(10*q))/(mask.sum()/10)
    np.testing.assert_allclose(exact,np.sum(error*mask)/mask.sum(),rtol=1e-13)


def test_paired_branch_and_single_population_means_agree():
    error=np.array([[1.,3.],[2.,4.]])
    mask=np.array([[1.,0.],[1.,1.]])
    weights=np.array([.5,1.5])
    single=population_mean(error,mask,weights,mask.sum()/2,np)
    paired=population_mean(np.stack([error,error]),np.stack([mask,mask]),weights,mask.sum(),np)
    assert single==paired


def test_denominators_and_motion_events_use_only_supplied_training_rows():
    raw=np.zeros((1,2,30));raw[0,0,12]=1;raw[0,1,14]=1
    row=dict(prefix_mask=np.ones((1,2)),prefix_x=raw,
             target_alive=np.ones((3,2,2)),target_x=np.zeros((3,2,2,30)))
    unchanged={k:v.copy() for k,v in row.items()}
    row['target_x'][1,1,0,15]=.002
    stats=training_statistics([unchanged,row],2)
    np.testing.assert_array_equal(stats['active_indices'],[1])
    np.testing.assert_array_equal(stats['mean_denominators'],[[4,4],[2,2],[4,4],[2,2],[1,1]])


def test_stratification_does_not_change_the_interleaved_factual_rng():
    legacy=np.random.default_rng(9511);shared=np.random.default_rng(9511)
    separate=np.random.default_rng(9512)
    for _ in range(100):
        np.testing.assert_array_equal(legacy.integers(1728,size=4),shared.integers(1728,size=4))
        legacy.integers(1056,size=2)
        sample_preserving_factual_rng(shared,separate,1056,np.arange(223),2)
    assert legacy.bit_generator.state==shared.bit_generator.state


def test_larger_response_batch_keeps_reference_factual_windows():
    original=np.random.default_rng(9511);larger=np.random.default_rng(9511)
    old_event=np.random.default_rng(9512);new_event=np.random.default_rng(9512)
    for _ in range(100):
        np.testing.assert_array_equal(original.integers(2592,size=20),larger.integers(2592,size=20))
        sample_preserving_factual_rng(original,old_event,2128,np.arange(480),2)
        ix,w=sample_preserving_factual_rng(larger,new_event,2128,np.arange(480),8,reference_batch=2)
        assert ix.shape==w.shape==(8,) and np.all(w>0)
    assert original.bit_generator.state==larger.bit_generator.state
