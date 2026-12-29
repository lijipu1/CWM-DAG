import numpy as np
from scripts.wmrl_audit_population_presence import partition


def test_presence_partition_preserves_all_entities_and_case_normalization():
    reference=np.ones((2,3,1,5,4),np.float32)
    intervention=reference.copy()
    # Four exclusive groups plus a padded slot which must never contribute.
    reference[:,:,0,1,3]=0
    truth=np.zeros((3,2,1,5,3),np.float32)
    truth[:,1,0,:,0]=[1,2,3,4,100]
    alive=np.ones((3,2,5),np.float32)
    alive[:,1,2]=0;alive[:,:,3]=0
    initial=np.array([[1,1,1,1,0]],np.float32)
    result=partition(reference,intervention,truth,alive,initial)
    np.testing.assert_allclose(np.asarray(result['effect_mse'])[:,0],7.5)
    for group,expected in zip(result['groups'].values(),[.25,1,2.25,4]):
        np.testing.assert_array_equal(group['contexts'],[1,1,1])
        np.testing.assert_allclose(np.asarray(group['effect_mse_contribution'])[:,0],expected)
    np.testing.assert_allclose(result['false_departure_fraction'],.125)
    np.testing.assert_allclose(result['false_presence_fraction'],.375)
