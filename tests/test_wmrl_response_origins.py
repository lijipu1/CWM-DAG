import pytest
from scripts.wmrl_audit_response_origins import group_origins


def test_different_durations_share_one_start_and_must_match_observation():
    row=dict(teacher='teacher',time_s=250.,cases=8,durations=[.4],source='short',observation_sha256='same')
    long=dict(row,durations=[2.4],source='sustained')
    result=group_origins([row,long])
    assert len(result)==1 and result[0]['records']==2 and result[0]['cases']==16
    assert result[0]['durations']==[.4,2.4]
    with pytest.raises(ValueError,match='different initial'):
        group_origins([row,dict(long,observation_sha256='different')])
