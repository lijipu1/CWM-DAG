import numpy as np
from scripts.wmrl_probe_observed_cost_features import initial_parameters,append_zero_inputs


def test_extra_observable_inputs_preserve_complete_initial_network_function():
    before=initial_parameters(6);after=append_zero_inputs(before)
    x=np.random.default_rng(7).normal(size=(13,351)).astype(np.float32)
    def predict(p,x):
        for i in range(3):
            x=x@p['w'+str(i)]+p['b'+str(i)]
            if i<2:x=np.maximum(x,0)+.01*np.minimum(x,0)
        return x
    np.testing.assert_allclose(predict(before,x[:,:349]),predict(after,x),atol=1e-7)
    for k in before:
        if k!='w0':np.testing.assert_array_equal(before[k],after[k])
    np.testing.assert_array_equal(before['w0'],after['w0'][:349])
    assert not np.any(after['w0'][349:])
