import numpy as np
from scripts.wmrl_audit_cumulative_motion import error_decomposition


def test_cumulative_residual_cross_term_is_not_misattributed_to_velocity():
    # A residual can amplify or cancel velocity-induced distance error.
    original=np.array([3.,0.]);integral=np.array([2.,2.]);truth=np.array([1.,1.])
    result=error_decomposition(original,integral,truth,np.ones(2))
    np.testing.assert_allclose(result,[2,5,2,5,-2,2])
