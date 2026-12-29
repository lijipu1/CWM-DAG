from src.evaluation.reciprocal_passby_metrics import paired_rolling_rate, PassbyLedger
from test_reciprocal_passby import scene


def test_fixed_opportunity_denominator_keeps_incomplete_passages():
    ref={'opportunities':[['u','v','a','b',0],['w','x','a','b',0]]}
    candidate={'passages':[dict(key=[v,a,b,0],entered=True,cleared=True,minimum_speed_mps=4.)
                           for v,a,b in [('u','a','b'),('v','b','a')]]}
    result=paired_rolling_rate(ref,candidate)
    assert result['rate']==.5 and result['denominator']==2 and result['incomplete_or_unobserved_count']==1
    candidate['passages'][0]['minimum_speed_mps']=3.
    assert paired_rolling_rate(ref,candidate)['rolling_count']==0


def test_geometry_ledger_records_opportunities_and_full_swept_exit():
    controller,cars,vehicles=scene(gap=1.)
    controller.gap_vehicles=vehicles
    ledger=PassbyLedger();ledger.observe(controller,0.)
    assert len(ledger.opportunities)==1
    for s in (3.,5.,10.,12.):
        for car in cars: car.s=s;car.speed=4.;car.inside=True
        ledger.observe(controller,s)
    data=ledger.dump()
    assert paired_rolling_rate(data,data)['rate']==1.
