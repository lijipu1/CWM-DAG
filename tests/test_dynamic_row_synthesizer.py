import json
import pytest
from src.control.llm_dynamic_row_synthesizer import DynamicRowOperator, DEFAULT, FUNCTIONS, conflict_cards, random_operators

@pytest.mark.parametrize('expr', ['__import__("os")','features.__class__','globals()','features["vehicle_id"]',
    'features["seed"]', '[x for x in features]', '(lambda: 1)()', '2 ** 999999', 'min(*features)',
    'features.get("speed",0)', 'open("/tmp/x")', '1e999', '"vehicle"', 'sqrt(-1)'])
def test_sandbox(expr):
    with pytest.raises(ValueError):
        operator=DynamicRowOperator({**DEFAULT,FUNCTIONS[0]:expr})
        operator.vehicle_interference_weight({})

def test_deterministic_clamping_and_hdv_weight():
    operator=DynamicRowOperator()
    assert operator.vehicle_interference_weight({'hdv_followers':1})>operator.vehicle_interference_weight({'icv_followers':1})
    assert operator.vehicle_interference_weight({'hdv_followers':1e9})==20
    a,b=random_operators(4,27),random_operators(4,27)
    assert [x.expressions for x in a]==[x.expressions for x in b]
    assert operator.pair_split_preference({}, {}, 1)==.5

def test_anonymized_attribution_requires_complete_runs(tmp_path):
    (tmp_path/'episode_summary.json').write_text(json.dumps({'all_arrived':True,'pending_depart_count':0}))
    (tmp_path/'conflict_gap_audit.json').write_text(json.dumps({'config':{'courtesy_max_delay_s':1}}))
    row=dict(vehicle_id='secret_id',seed=1001,movement_id='N_S',speed=7.,distance_to_stop_line=3.,planned_entry_time=8.,
             free_flow_entry_time=7.,order_regret_s=.2,inside_conflict_zone=True,certificate=True,native_time=12345)
    (tmp_path/'plan_log.jsonl').write_text(json.dumps(row)+'\n')
    result=conflict_cards(tmp_path)
    text=json.dumps(result)
    assert 'secret' not in text and '1001' not in text and 'native' not in text
    assert result[0]['members'][0]['observed_outcome']=='rolling'
    (tmp_path/'episode_summary.json').write_text('{"all_arrived":false}')
    with pytest.raises(ValueError): conflict_cards(tmp_path)


def test_synthesis_boundary_rejects_identifiers_before_network():
    from src.control.llm_dynamic_row_synthesizer import synthesize
    with pytest.raises(ValueError,match='Identity'):
        synthesize([{'vehicle_id':'secret'}],endpoint='http://localhost:1',model='unused')


def test_cli_validates_before_invocation_and_passes_physical_audit(monkeypatch):
    import src.control.llm_dynamic_row_synthesizer as module
    prompts=[]
    monkeypatch.setattr(module,'_codex_synthesize',lambda prompt,model:(prompts.append(prompt) or
        ({'expressions':DEFAULT},{'model':model})))
    with pytest.raises(ValueError): module.synthesize([{'seed':1001}],backend='codex_cli')
    with pytest.raises(ValueError): module.synthesize([],backend='codex_cli',audit_summary={'vehicle_id':3})
    assert not prompts
    op,usage=module.synthesize([],backend='codex_cli',audit_summary={'rejected_regret':12,'accepted':2})
    assert op.expressions==DEFAULT and usage['model']=='gpt-6-astra'
    assert 'rejected_regret' in prompts[0] and 'whole-vehicle' in prompts[0]


def test_cli_mount_boundary_schema_and_ast_validation(monkeypatch):
    import os
    from pathlib import Path
    from types import SimpleNamespace
    import subprocess
    from src.control.llm_dynamic_row_synthesizer import _codex_synthesize
    def run(command,**kw):
        assert command[0]=='bwrap' and '--clearenv' in command
        assert '--ignore-user-config' in command and command[command.index('-C')+1]=='/tmp'
        assert command[command.index('-s')+1]=='read-only'
        assert '/data' not in command and '/home' not in command and '/media' not in command
        assert kw['input']=='anonymous physical prompt'
        work=Path(command[command.index('--bind')+1])
        schema=json.loads((work/'schema.json').read_text())
        assert schema['additionalProperties'] is False
        (work/'operator.json').write_text(json.dumps({'expressions':DEFAULT}))
        return SimpleNamespace(returncode=0,stdout='',stderr='')
    import shutil
    monkeypatch.setattr(shutil,'copyfile',lambda src,dst:Path(dst).write_text('{}'))
    monkeypatch.setattr(subprocess,'run',run)
    answer,usage=_codex_synthesize('anonymous physical prompt','gpt-6-astra')
    assert DynamicRowOperator(answer['expressions']).expressions==DEFAULT
    assert usage['backend']=='codex_cli'
