import copy
import numpy as np
from scripts.wmrl_extract_arrival_responses import branch_examples


def branch():
    frames=[]
    for t in range(21):
        names=['old'] if t==0 else ['old','new']
        x=np.zeros((3,30));x[:len(names),0]=1;x[:len(names),12]=1;x[:len(names),15]=2.5
        mask=np.zeros(3);mask[:len(names)]=1
        frames.append(dict(ids=names,x=x.tolist(),mask=mask.tolist(),ctrl=np.zeros(3).tolist()))
    return dict(policy_forecast_trace=frames)


def test_future_arrivals_do_not_enter_current_features_or_prefix_ledger():
    b=branch();x,y=branch_examples(b,np.zeros(24),{'old'})
    assert y[0,0]==1 and y[1:].sum()==0 and x[0,-24:].sum()==0
    assert x[1,-24]>0
    changed=copy.deepcopy(b)
    for f in changed['policy_forecast_trace'][2:]:
        f['ids'].append('later');f['mask'][2]=1;f['x'][2][1]=1;f['x'][2][14]=1
    xx,yy=branch_examples(changed,np.zeros(24),{'old'})
    np.testing.assert_array_equal(xx[:2],x[:2]);np.testing.assert_array_equal(yy[0],y[0]);assert yy[1].sum()==1
    renamed=copy.deepcopy(b)
    for f in renamed['policy_forecast_trace']:f['ids']=['unrelated_'+n for n in f['ids']]
    rx,ry=branch_examples(renamed,np.zeros(24),{'unrelated_old'})
    np.testing.assert_array_equal(rx,x);np.testing.assert_array_equal(ry,y)
