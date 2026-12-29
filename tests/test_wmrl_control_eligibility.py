"""Imagination must respect the real controller's vehicle-type eligibility."""
import numpy as np
import pytest


def test_native_icv_hdv_and_padding_never_receive_residual_control():
    import jax,jax.numpy as jnp
    from src.wmrl.rssm_training import predicted_control
    raw=jnp.zeros((1,6,30))
    raw=raw.at[0,0,12].set(1).at[0,1,13].set(1).at[0,2,14].set(1)
    raw=raw.at[0,3,12].set(1).at[0,4,12].set(1).at[0,5,12].set(.4).at[0,5,13].set(.6)
    mask=jnp.array([[1.,1.,1.,0.,1.,1.]])
    logits=jnp.array([[20.,20.,20.,20.,-20.,20.]])
    np.testing.assert_array_equal(predicted_control(raw,mask,logits),[[1,0,0,0,0,0]])
    # Actor cannot obtain a gradient by fabricating control eligibility.
    grad=jax.grad(lambda x:predicted_control(x,mask,logits).sum())(raw)
    np.testing.assert_array_equal(grad,np.zeros_like(raw))


def test_readmission_requires_a_managed_type_transition():
    import jax.numpy as jnp
    from src.wmrl.rssm_training import predicted_control
    native=jnp.zeros((1,1,30)).at[...,13].set(1)
    readmitted=native.at[...,13].set(0).at[...,12].set(1)
    mask=jnp.ones((1,1));logit=jnp.ones((1,1))
    assert float(predicted_control(native,mask,logit)[0,0])==0
    assert float(predicted_control(readmitted,mask,logit)[0,0])==1


def test_control_zone_matches_cgc_and_keeps_learned_head():
    import jax,jax.numpy as jnp
    from src.wmrl.rssm_training import predicted_control
    raw=jnp.zeros((1,5,30)).at[...,12].set(1)
    raw=raw.at[0,:,15].set(jnp.array([1.499,1.5,1.501,2.,.8]))
    raw=raw.at[0,3,18].set(1)
    mask=jnp.ones((1,5));logits=jnp.array([[10.,10.,10.,10.,-10.]])
    np.testing.assert_array_equal(predicted_control(raw,mask,logits),[[1,1,0,1,0]])
    np.testing.assert_array_equal(jax.grad(lambda x:predicted_control(x,mask,logits).sum())(raw),np.zeros_like(raw))


def test_zone_contract_and_export_are_explicit(tmp_path):
    import json,pytest
    from src.wmrl import rssm as M
    from src.wmrl.obs import validate_model_zones
    validate_model_zones({})  # Historical artifacts retain their compatibility path.
    validate_model_zones(dict(control_zone_m=150,prediction_zone_m=260))
    for bad in (dict(control_zone_m=200),dict(prediction_zone_m=300)):
        with pytest.raises(ValueError,match='contract'):validate_model_zones(bad)
    wm=dict(params=M.init(5),mean=np.zeros(M.F,np.float32),scale=np.ones(M.F,np.float32),modulator=M.DEFAULT_LLM_MODULATOR)
    target=tmp_path/'policy.npz'
    M.export(target,wm,M.init_actor(6),dict(protocol=dict(action_interval_s=.4)))
    meta=json.loads(target.with_suffix('.json').read_text())
    assert meta['control_zone_m']==150 and meta['prediction_zone_m']==260
    with np.load(target) as z:M.RecurrentPolicy({k:z[k] for k in z.files},meta)


@pytest.mark.parametrize('changed',[
    'rssm_training.py','exit_support.py','path_progress.py',
    'path_progress_data.py','history_policy.py'])
def test_changed_control_projection_invalidates_old_actor_qualification(tmp_path,changed):
    import hashlib
    import pytest
    from scripts.wmrl_train_verified_actor import FORECAST_SOURCE_FILES,verify_forecast_code
    hashes={}
    for name in FORECAST_SOURCE_FILES:
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('original')
        hashes[name]=hashlib.sha256(p.read_bytes()).hexdigest()
    verify_forecast_code(dict(code_sha256=hashes),tmp_path)
    (tmp_path/'src/wmrl'/changed).write_text('changed forecast/prefix/value semantics')
    with pytest.raises(ValueError,match=changed):
        verify_forecast_code(dict(code_sha256=hashes),tmp_path)
