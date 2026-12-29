import pytest
from scripts.stage12_regime import summarize,FLOWS,PENS,SEEDS,BASELINES


def rows():
    return [dict(case=(q,p,s),method=m,generated_population=10,completed=10,
                 route_sha256=f'{q}-{p}-{s}',icv_collisions=0,
                 All=dict(waiting_time=1 if m=='CWM-DAG' else 2,time_loss=1 if m=='CWM-DAG' else 2))
            for q in FLOWS for p in PENS for s in SEEDS for m in (*BASELINES,'CWM-DAG')]


def test_missing_data_cannot_define_viable_domain():
    assert summarize([])['Q_crit'] is None
    assert not summarize(rows()[:-1])['complete']


def test_nonmonotone_penetration_requires_suffix_dominance():
    data=rows()
    for r in data:
        if r['case'][:2]==(2000,.8) and r['method']=='CWM-DAG':r['All']['waiting_time']=3
    result=summarize(data)
    assert result['Q_crit']==1800
    assert result['p_W_star']['2000']==1.


def test_unfinished_and_collisions_invalidate_claims():
    data=rows();next(r for r in data if r['method']=='CWM-DAG')['completed']=9
    assert summarize(data)['Q_crit'] is None
    data=rows();next(r for r in data if r['method']=='CWM-DAG')['icv_collisions']=1
    assert summarize(data)['Q_crit'] is None


def test_loss_failure_distinguished_from_waiting():
    data=rows()
    for r in data:
        if r['case'][0]==3000 and r['method']=='CWM-DAG':r['All']['time_loss']=3
    out=summarize(data)
    assert out['Q_crit']==2800 and out['p_W_star']['3000']==.1
    assert out['p_joint_star']['3000'] is None


def test_denominator_mismatch_rejected():
    data=rows();data[0]['generated_population']=11
    with pytest.raises(ValueError):summarize(data)
