import pytest
from scripts.wmrl_compare_response_audits import paired_rows


def test_pairing_preserves_harmful_and_neutral_rows_and_rejects_missing_duplicate_cases():
    rows=[dict(seed=1061,flow=1000,time=250,option=o,source='same',name=o,effect=e)
          for o,e in [('negative',9),('neutral',0),('positive',-2)]]
    paired=paired_rows(rows,list(reversed(rows)))
    assert len(paired)==3 and all(x==y for x,y in paired)
    for other in (rows[1:],rows+[rows[0]],rows[:-1]+[dict(rows[-1],time=350)]):
        with pytest.raises(ValueError):paired_rows(rows,other)
