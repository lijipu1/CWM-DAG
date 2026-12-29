import numpy as np
import pytest
from scripts.wmrl_assemble_causal_model import assemble_params
from src.wmrl import rssm as M,causal_rewards as C


def readout(seed):
    rng=np.random.default_rng(seed)
    shapes={'cost_w0':(349,128),'cost_b0':(128,),'cost_w1':(128,64),'cost_b1':(64,),
            'cost_w2':(64,4),'cost_b2':(4,),'exit_w0':(349,64),'exit_b0':(64,),
            'exit_w1':(64,1),'exit_b1':(1,),'mean':(349,),'scale':(349,)}
    result={k:rng.normal(0,.01,s).astype(np.float32) for k,s in shapes.items()}
    result['scale']=np.ones(349,np.float32)
    return result


def test_trained_backbone_survives_readout_replacement():
    base=M.init(7);base['delta1_w']+=.123  # Distinct trained physical backbone.
    original=C.upgrade(base,[readout(1)])
    params,frozen=assemble_params(dict(params=original,policy_kind=C.kind(original)),readout(2))
    assert set(frozen)==set(base) and set(params)==set(original)
    for key in base:np.testing.assert_array_equal(params[key],original[key])
    assert not np.array_equal(params['causal_cost_w0'],original['causal_cost_w0'])
    C.validate(params)


@pytest.mark.parametrize('version',[8,9,10,11])
def test_readout_replacement_cannot_downgrade_physical_architecture(version):
    base=M.with_lane_geometry(M.init(7))
    if version>=9:base=M.with_kinematic_coupling(base)
    if version>=10:base=M.with_cumulative_motion(base)
    if version>=11:base=M.with_recorded_clock(base)
    original=C.upgrade(base,[readout(1)])
    result,frozen=assemble_params(dict(params=original,policy_kind=C.kind(original)),[readout(2),readout(3)])
    assert C.kind(result)==C.kind(original)
    assert set(frozen)==set(base)
    for key,value in base.items():
        assert result[key].dtype==value.dtype and result[key].shape==value.shape
        assert result[key].tobytes()==value.tobytes()
    assert result['causal_mean'].shape[0]==2
    C.validate(result)


def test_trained_graph_residual_is_not_silently_discarded():
    original=C.upgrade(M.init(2),[readout(1)])
    original['causal_graph_w'][0,2]=.1
    with pytest.raises(ValueError,match='refusing to erase'):
        assemble_params(dict(params=original,policy_kind=C.kind(original)),readout(2))


def test_declared_architecture_must_match_actual_parameter_contract():
    base=M.init(7)
    for upgrade in (M.with_lane_geometry,M.with_kinematic_coupling,M.with_cumulative_motion,M.with_recorded_clock):
        base=upgrade(base)
    original=C.upgrade(base,[readout(1)])
    with pytest.raises(ValueError,match='disagrees'):
        assemble_params(dict(params=original,policy_kind=C.LANE_POLICY_KIND),readout(2))


def test_equal_readout_mixture_preserves_predictive_reward_moments():
    base=M.init(5);members=[readout(1),readout(2)]
    original=C.upgrade(base,[members[0]])
    mixed,_=assemble_params(dict(params=original,policy_kind=C.kind(original)),members)
    x=np.zeros((2,349),np.float32);x[0,12]=1;x[1,14]=1
    graph=np.zeros((2,mixed['causal_graph_w'].shape[0]),np.float32)
    outputs=[C.from_features(C.upgrade(base,[member]),x,np.ones(2),graph,np) for member in members]
    combined=C.from_features(mixed,x,np.ones(2),graph,np)
    np.testing.assert_allclose(combined[0],(outputs[0][0]+outputs[1][0])/2,rtol=1e-6)
    for key in base:np.testing.assert_array_equal(mixed[key],base[key])
