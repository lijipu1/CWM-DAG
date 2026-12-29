from copy import deepcopy
import pytest
from scripts.wmrl_compare_absolute_motion import (CHANGED,SCOPE,verify_protocols,
    verify_training_change,verify_inference_change)


def test_control_rejects_other_budget_data_and_objective_changes():
    old={'steps':4000,'data':'complete','code_sha256':{n:'old' for n in CHANGED|{'src/wmrl/rssm.py'}}}
    new=deepcopy(old);new.update(absolute_motion_weight=1.,absolute_motion_scope=SCOPE)
    for n in CHANGED:new['code_sha256'][n]='new'
    verify_protocols(old,new)
    for key,value in [('steps',1000),('data','subset'),('absolute_motion_weight',4.)]:
        bad=deepcopy(new);bad[key]=value
        with pytest.raises(ValueError):verify_protocols(old,bad)
    bad=deepcopy(new);bad['code_sha256']['src/wmrl/rssm.py']='changed'
    with pytest.raises(ValueError):verify_protocols(old,bad)


def test_original_training_loop_cannot_be_changed_by_auxiliary_plumbing():
    before='''def main():
    a=ap.parse_args()
    for i in range(4000):
        loss=R.response_loss(p,b,key)
        update(loss)
'''
    after='''def main():
    ap.add_argument('--absolute-motion-weight',default=0.)
    a=ap.parse_args()
    if a.absolute_motion_weight<0:raise ValueError()
    for i in range(4000):
        loss=R.response_loss(p,b,key,absolute_motion_weight=a.absolute_motion_weight)
        update(loss)
'''
    verify_training_change(before,after)
    for bad in (after.replace('4000','1000'),after.replace('update(loss)','update(loss*.1)')):
        with pytest.raises(ValueError):verify_training_change(before,bad)


def test_inference_requires_every_original_nonloss_node():
    old='import numpy\nLIMIT=20\ndef response_predictions():return LIMIT\ndef response_loss():return 1\n'
    new=old.replace('def response_loss():return 1','def absolute_motion_error():return 2\ndef response_loss():return 3')
    verify_inference_change(old,new)
    with pytest.raises(ValueError):verify_inference_change(old,new.replace('LIMIT=20','LIMIT=5'))
    with pytest.raises(ValueError):verify_inference_change(old,new.replace('return LIMIT','return 0'))
