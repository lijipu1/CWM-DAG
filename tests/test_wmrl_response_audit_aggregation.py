import numpy as np
from scripts.wmrl_audit_response_fit_gap import population_scoring_batch
from src.wmrl.response_sampling import population_mean


def test_population_audit_is_partition_invariant_without_changing_inputs():
    mask=np.array([[1,0,0],[1,1,1],[1,1,0],[1,0,0],[1,1,1]],np.float32)
    error=np.arange(15,dtype=np.float32).reshape(5,3)**2
    denominator=mask.sum()/len(mask)
    expected=(error*mask).sum()/mask.sum()
    for groups in ([np.arange(5)],[np.arange(4),np.array([4])],
                   [np.array([4,0]),np.array([2,1,3])]):
        result=0.
        for ix in groups:
            batch={'prefix_mask':mask[ix][None]}
            scored=population_scoring_batch(batch,np.full((5,20),denominator,np.float32))
            assert scored['prefix_mask'] is batch['prefix_mask']
            assert set(batch)=={'prefix_mask'}
            result+=len(ix)*population_mean(error[ix],mask[ix],scored['sampling_importance'],denominator,np)
        np.testing.assert_allclose(result/5,expected,rtol=1e-6)
