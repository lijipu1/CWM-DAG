from pathlib import Path
import os
import pytest
from scripts import stage1_reciprocal_benchmark as common
from scripts import stage2_ablation_benchmark as stage2


def test_volume_floor_is_scoped_to_actual_writable_volumes(monkeypatch):
    free={'/':6*2**30,'/data':0,str(common.ROOT):51*2**30}
    monkeypatch.setattr(common,'capacity',lambda:free)
    assert common.require_capacity()==free
    for path,floor in (('/',5*2**30),(str(common.ROOT),50*2**30)):
        original=free[path];free[path]=floor-1
        with pytest.raises(RuntimeError):common.require_capacity()
        free[path]=original


def test_temp_cache_and_accelerator_environment_is_set_before_runtime_imports():
    for key in ('TMPDIR','TMP','TEMP','XDG_CACHE_HOME'):
        assert Path(os.environ[key]).is_relative_to(common.ROOT/'.runtime_tmp')
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'


def test_registered_train_development_split_and_five_arms():
    assert stage2.TRAIN==((1200,.6,1001),(1400,.8,1002))
    assert stage2.DEV==((800,.6,1069),(1200,.6,1070),(1400,.6,1071),(1200,.8,1072),(1200,1.,7),(1400,1.,13))
    assert len(stage2.ARMS)==5
    assert not {x[2] for x in stage2.TRAIN}&{x[2] for x in stage2.DEV}
    forbidden={8001,8102,8203,8304,42,73,*range(2001,2013)}
    assert not forbidden & common.DEVELOPMENT


@pytest.mark.parametrize('seed',[8001,2001,42,73])
def test_forbidden_demand_rejected_before_any_simulator_import(tmp_path,seed):
    with pytest.raises(ValueError,match='Unregistered seed'):
        common.run_pair(tmp_path,1200,seed,'G0_Statutory')
    assert not list(tmp_path.iterdir())
