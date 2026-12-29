import numpy as np
from scripts.wmrl_audit_motion_consistency import residuals


def test_distance_audit_matches_two_observed_substeps_and_stop_line():
    before=np.zeros((2,30),np.float64);after=before.copy()
    before[:,15]=[.5,.02];before[:,16]=10/14
    # Explicit 0.2 s substeps: 10.4 then 10.8 m/s, 4.24 m travelled.
    after[:,15]=[.4576,0];after[:,16]=10.8/14;after[:,17]=2/3
    errors=residuals(before,after)
    np.testing.assert_allclose(errors['endpoint_acceleration'],0,atol=1e-12)
    np.testing.assert_allclose(errors['two_substep_constant_acceleration'],0,atol=1e-12)
    np.testing.assert_allclose(errors['trapezoid'],[.08,0],atol=1e-12)
