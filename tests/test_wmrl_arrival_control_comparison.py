import copy
import pytest
from scripts.wmrl_compare_response_audits import verify_protocols


def protocols():
    old=dict(models={'final':'same'},arrival_sha256='old',code_sha256={'src/wmrl/rssm.py':'same'},draws=8,seed=29151,cases=['all'])
    new=copy.deepcopy(old);new['arrival_sha256']='new'
    return old,new


def test_only_arrival_weights_may_change():
    old,new=protocols()
    assert verify_protocols(old,new,allow_arrival_change=True)==set()
    for key,value in [('models',{'final':'changed'}),('code_sha256',{}),('seed',0),('cases',[]),('draws',64)]:
        other=copy.deepcopy(new);other[key]=value
        with pytest.raises(ValueError):verify_protocols(old,other,allow_arrival_change=True)


def test_default_still_rejects_arrival_change():
    old,new=protocols()
    with pytest.raises(ValueError):verify_protocols(old,new)
    assert verify_protocols(old,copy.deepcopy(old))==set()
    with pytest.raises(ValueError):verify_protocols(old,new,True,True)
