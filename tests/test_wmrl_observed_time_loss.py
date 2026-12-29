import numpy as np
from scripts.wmrl_audit_observed_time_loss import same_quantized_speed


def test_independent_speed_rounding_cells_not_physical_tolerance():
    for actual in (0.,.0003,10.9405,13.8394,16.8):
        token=np.float16(actual/14)
        assert same_quantized_speed(token,round(actual,3))
        assert not same_quantized_speed(token,round(actual,3)+.02)
    assert same_quantized_speed(np.float16(.78125),10.941)
