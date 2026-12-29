import numpy as np
from scripts.wmrl_audit_gradient_sampling import summarize


def test_accumulation_keeps_mean_and_exposes_clipping_direction_bias():
    gradients=np.tile([[100,0],[-20,1],[-20,1],[-20,1]],(8,1))
    result=summarize(gradients)
    assert result['1']['fraction_clipped']==1
    assert result['1']['cosine_mean_clipped_to_mean_raw']<0
    assert result['4']['cosine_mean_clipped_to_mean_raw']>.999
    assert result['4']['rms_dispersion']==0
    assert result['1']['mean_gradient_norm']==result['4']['mean_gradient_norm']
