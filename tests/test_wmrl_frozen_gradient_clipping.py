import numpy as np
from scripts.wmrl_adapt_action_dynamics import mask_frozen_gradients


def test_large_frozen_gradient_cannot_shrink_active_gradient():
    g={'physical':np.array([3.,4.]),'reward':np.array([1e9])}
    masked=mask_frozen_gradients(g,lambda name:name=='reward',np)
    norm=np.sqrt(sum(np.sum(v*v) for v in masked.values()))
    clipped={k:v*min(1,10/norm) for k,v in masked.items()}
    np.testing.assert_array_equal(clipped['physical'],g['physical'])
    np.testing.assert_array_equal(clipped['reward'],[0])
    np.testing.assert_array_equal(g['reward'],[1e9])  # No input mutation.


def test_active_gradient_still_obeys_original_clip_bound():
    masked=mask_frozen_gradients({'physical':np.array([30.,40.]),'reward':np.array(7.)},
                                 lambda name:name=='reward',np)
    norm=np.sqrt(sum(np.sum(v*v) for v in masked.values()))
    np.testing.assert_allclose(masked['physical']*min(1,10/norm),[6,8])
