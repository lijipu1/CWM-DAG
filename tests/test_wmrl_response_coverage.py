import hashlib
import json
import pytest
from scripts.wmrl_expand_response_coverage import complete_case_ids


def test_no_branch_can_silently_disappear(tmp_path):
    record = dict(fork_time=110., branches=[dict(option='teacher', name='teacher'),
                  dict(option='delay', name='delay:vehicle'), dict(option='rush', name='rush:vehicle')])
    source = tmp_path/'forks.jsonl'
    source.write_text(json.dumps(record)+'\n')
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    cases = [dict(card=dict(case_id=hashlib.sha256(f'{digest}/110.0/{name}'.encode()).hexdigest()[:20]))
             for name in ('delay:vehicle', 'rush:vehicle')]
    assert len(complete_case_ids([(source, record)], cases)) == 2
    with pytest.raises(ValueError, match='Every original branch'):
        complete_case_ids([(source, record)], cases[:1])
    with pytest.raises(ValueError, match='Every original branch'):
        complete_case_ids([(source, record)], cases+cases[:1])
