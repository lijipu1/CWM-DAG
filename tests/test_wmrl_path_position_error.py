import copy
import numpy as np
from scripts.wmrl_audit_path_position_error import observed_targets,accumulate,finalize


def advance(memory,raw,alive,interval,xp):
    # Constant-speed interior fixture. The production physical ledger is
    # independently tested in the frozen v13 worktree; this checks orchestration.
    assert np.all(raw[...,18]==1) and not np.any(raw[...,17])
    result=memory.copy();result[...,0]+=interval*raw[...,16]*14/100
    return result*alive[...,None]


def example():
    x=np.zeros((21,2,1,2,30),np.float32);x[...,18]=1;x[...,14]=1;x[...,16]=10/14
    return dict(target_x=x,target_alive=np.ones(x.shape[:-1],np.float32),
        prefix_progress=np.array([[[[.1,1],[0,0]]]],np.float32),
        prefix_mask=np.ones((1,1,2),np.float32),prefix_x=x[:1,0].copy())


def test_observed_internal_coordinate_and_partition_keep_false_departures():
    b=example();target=observed_targets(b,advance)
    np.testing.assert_allclose(target[-1,0,0,0,0],.9,atol=1e-6)
    prediction=dict(raw=b['target_x'][1:].copy(),progress=target.copy())
    prediction['progress'][:,1,0,0]=0  # A false departure must incur full error.
    total={};accumulate(total,prediction,target,b);finalize(total)
    h=total['H20/all'];assert h['contexts']==4 and h['unknown_contexts']==2
    inside=h['groups']['inside'];assert inside['contexts']==2 and inside['position_sse_m2']>8000
    assert inside['censored_distance_sse_m2']==0
    assert h['groups']['effect_both_inside']['position_effect_sse_m2']>8000
    assert h['groups']['effect_both_inside']['effect_to_zero'] is None


def test_later_label_changes_cannot_change_earlier_coordinate_targets():
    b=example();before=observed_targets(b,advance);changed=copy.deepcopy(b)
    changed['target_x'][11:,...,16]=0;after=observed_targets(changed,advance)
    np.testing.assert_array_equal(before[:10],after[:10]);assert not np.array_equal(before[10:],after[10:])
