import numpy as np
from scripts.wmrl_probe_hdv_context_mixture import mix_predictions


def test_mixture_preserves_joint_event_cost_moments():
    # Mixing conditional costs and hazards separately invents cross-expert terms.
    event = np.array([.1,.9]); cost = np.array([10.,1.])
    result = mix_predictions(event[0]*cost[0],event[1]*cost[1],.5)
    assert result == .95
    assert result != event.mean()*cost.mean()
    assert mix_predictions(1.,3.,0.) == 3.
    assert mix_predictions(1.,3.,1.) == 1.
