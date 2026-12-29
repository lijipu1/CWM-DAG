import numpy as np
from scripts.wmrl_audit_planner_schema import accumulate


def test_planner_schema_counts_real_type_violations_and_excludes_padding():
    x=np.zeros((2,3,30));mask=np.array([[1,1,0],[1,1,0]])
    x[:,0,14]=1;x[:,1,12]=1;x[:,2,14]=1;x[:,2,20:28]=1
    x[0,0,23]=1;x[1,1,20]=.2;x[0,1,25]=-.1;x[1,1,26]=1
    out=dict(live=0,hdv=0,hdv_fields={},violations={});accumulate(out,x,mask)
    assert out['live']==4 and out['hdv']==2
    assert out['hdv_fields']['23']==dict(nonzero=1,max_abs=1.)
    assert out['hdv_fields']['20']==dict(nonzero=0,max_abs=0.)
    assert out['violations']==dict(plan_delay_without_plan=1,overdue_without_known=1,known_without_plan=1,committed_without_managed=1)
