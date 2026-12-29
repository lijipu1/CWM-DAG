from dataclasses import replace
from types import SimpleNamespace
import pytest
from test_reciprocal_passby import scene, packed
from src.control import reciprocal_passby as rp
from src.control.llm_dynamic_row_synthesizer import DynamicRowOperator, DEFAULT, FUNCTIONS
from src.control.conflict_gap_controller import SPEED_MODE_NATIVE


def test_uncertified_upstream_staging_and_near_line_statutory_reversal(monkeypatch):
    c, order, vehicles = scene(gap=0)
    base = c._plan_pass(order, vehicles, 0.)
    base = {k: (replace(r[0], feasible=True), r[1], False, False) for k,r in base.items()}
    monkeypatch.setattr(rp, 'swept_separated', lambda *a: True)
    monkeypatch.setattr(rp, 'hdv_guard', lambda *a: True)
    for v in order: v.distance = 120.
    assert rp.rejection(c,base,base,base,vehicles,0.,[('beta','alpha')]) is None
    vehicles['beta'].distance = 30.
    assert rp.rejection(c,base,base,base,vehicles,0.,[('beta','alpha')]) == 'certificate'
    assert rp.rejection(c,base,base,base,vehicles,0.,[('alpha','beta')]) is None
    delayed = {k:(replace(r[0],entry_time=r[0].entry_time+20),*r[1:]) for k,r in base.items()}
    assert rp.rejection(c,delayed,delayed,delayed,vehicles,0.,[('beta','alpha')]) is None
    vehicles['beta'].inside = True
    assert rp.rejection(c,delayed,delayed,delayed,vehicles,0.,[('beta','alpha')]) == 'certificate'
    bad = dict(base);r=bad['alpha'];bad['alpha']=(replace(r[0],feasible=False),*r[1:])
    assert rp.rejection(c,bad,base,base,vehicles,0.,[('alpha','beta')]) == 'certificate'


def test_uncertified_internal_wait_exclusion_respects_config(monkeypatch):
    c,order,vehicles=scene(gap=0)
    base=c._plan_pass(order,vehicles,0.)
    base={k:(r[0],r[1],False,False) for k,r in base.items()}
    for v in order: v.distance=120.
    vehicles['alpha'].connection=replace(vehicles['alpha'].connection,hold_point=10.)
    monkeypatch.setattr(rp,'swept_separated',lambda *a:True)
    monkeypatch.setattr(rp,'hdv_guard',lambda *a:True)
    c.gap_config=replace(c.gap_config,promotion_excludes_internal_wait=True)
    assert rp.rejection(c,base,base,base,vehicles,0.,[('alpha','beta')])=='internal_wait'


def test_cycle_orientation_does_not_abort_remaining_candidates(monkeypatch):
    c,order,vehicles=scene(gap=1.9)
    base=c._plan_pass(order,vehicles,0.)
    # First orientation opposes a retained pair; the next agrees with it.
    c.reciprocal_pairs={('alpha','beta')};c.reciprocal_rush_targets={}
    monkeypatch.setattr(rp,'orientations',lambda *a:[
        (tuple(reversed(order)),(('beta','alpha'),)),(tuple(order),(('alpha','beta'),))])
    rp.choose(c,order,base,base,vehicles,0.)
    assert c.reciprocal_stats['rejected_cycle']==1
    assert c.reciprocal_stats['candidates']==1
    assert c.reciprocal_stats['operator_or_scorer_error']==0


def test_upstream_command_uses_plan_and_keeps_native_mode():
    c,order,vehicles=scene(gap=1.9);base=c._plan_pass(order,vehicles,0.)
    c.plans={k:r[0] for k,r in base.items()};c.gap_vehicles=vehicles
    c.reciprocal_active=set(base);c.certified=set();c.commanded=set();c.speed_modes={}
    c.standstill_release=set();c.hard_floor_ok={}
    c._current_control_rows=[dict(vehicle_id=k,certificate=False,distance_to_stop_line=vehicles[k].distance,
        planned_next_speed=r[0].next_speed) for k,r in base.items()]
    c._internal_junction_cap=lambda _:None
    speeds={};modes={}
    api=SimpleNamespace(vehicle=SimpleNamespace(setSpeed=lambda k,v:speeds.update({k:v}),
        setSpeedMode=lambda k,v:modes.update({k:v})))
    c.execute(api,0.)
    assert speeds=={k:r[0].next_speed for k,r in base.items()}
    assert set(modes.values())=={SPEED_MODE_NATIVE & ~(1<<5)}


def test_starvation_feature_is_shadow_delay_and_backward_compatible():
    c,order,vehicles=scene();base=c._plan_pass(order,vehicles,0.)
    plan=base['alpha'][0];shadow=replace(plan,entry_time=plan.free_flow_entry_time+5)
    feat=rp.features(c,order[0],plan,shadow,vehicles)
    assert feat['starvation_s']==5
    op=DynamicRowOperator({**DEFAULT,FUNCTIONS[0]:'1 + features["starvation_s"]'})
    assert op.vehicle_interference_weight(feat)==6
    assert op.vehicle_interference_weight({})==1


def test_synthesis_prompt_and_single_call_complexity_limit(monkeypatch,tmp_path):
    import ast
    import json
    from src.control import llm_dynamic_row_synthesizer as module
    calls=[]
    expression='+'.join('(' + '+'.join(['1']*7) + ')' for _ in range(5))
    assert 100 < len(list(ast.walk(ast.parse(expression,mode='eval')))) <= 128
    def response(prompt,model):
        calls.append(prompt)
        assert '<= 100 AST nodes' in prompt and 'starvation_s' in prompt
        return {'expressions':{**DEFAULT,FUNCTIONS[0]:expression}},{'model':model}
    monkeypatch.setattr(module,'_codex_synthesize',response)
    with pytest.raises(ValueError,match='100 AST nodes'):
        module.synthesize([],backend='codex_cli',artifact_dir=tmp_path)
    assert len(calls)==1
    assert json.loads((tmp_path/'raw_answer.json').read_text())['expressions'][FUNCTIONS[0]]==expression


def test_synthesis_resume_cannot_make_a_second_call(monkeypatch,tmp_path):
    from scripts import stage3_ablation_benchmark as benchmark
    import sys
    out=tmp_path/'run';(out/'train').mkdir(parents=True)
    (out/'train/results.json').write_text('[]')
    (out/'synthesis_started.json').write_text('{"cli_attempts":1}')
    monkeypatch.setattr(benchmark,'ROOT',tmp_path)
    monkeypatch.setattr(sys,'argv',['benchmark','--output',str(out),'--resume-at-synthesis'])
    with pytest.raises(ValueError,match='Resume requires'):
        benchmark.main()
