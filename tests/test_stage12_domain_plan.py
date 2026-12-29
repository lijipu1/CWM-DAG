import pytest
from scripts.stage12_m2_plan import domains
from scripts.stage12_regime import FLOWS


def test_exact_critical_tier_and_all_high_tiers_are_retained():
    result=domains(dict(complete=True,Q_crit=1800,p_W_star={str(q):.8 for q in FLOWS}))
    assert result['canonical_all_p_tiers']==[800,1200,1600,1800]
    assert len(result['evaluation_all_p'])==4*6*2
    assert {q for q,p,s in result['evaluation_high_demand']}=={2000,2200,2400,2600,2800,3000}
    assert all(p in (.8,1.) for q,p,s in result['evaluation_high_demand'])


def test_no_universal_domain_is_not_fabricated():
    result=domains(dict(complete=True,Q_crit=None,p_W_star={str(q):1. if q==3000 else None for q in FLOWS}))
    assert result['evaluation_all_p']==[]
    assert result['evaluation']==[(3000,1.,42),(3000,1.,73)]
    with pytest.raises(ValueError):domains(dict(complete=False))
