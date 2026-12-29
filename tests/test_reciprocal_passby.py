from collections import Counter
from dataclasses import asdict, replace
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from src.control.conflict_gap_controller import ConflictGapConfig, ConflictGapController, _Connection, _Vehicle, _Audit
from src.control.reciprocal_passby import choose, conflict_clusters, hdv_guard, orientations, swept_separated
from src.control.llm_dynamic_row_synthesizer import DynamicRowOperator


def scene(enabled=True, *, gap=1.8, human=False, parallel=False):
    c=object.__new__(ConflictGapController)
    c.gap_config=ConflictGapConfig(reciprocal_passby_enabled=enabled,observed_occupancy_guard=True,
        swept_footprint_guard=True,preconflict_hold_guard=True)
    a=_Connection('N_S','north',('ni',),(0.,),30.,13.89,0,'south',0.)
    b=_Connection('E_S','east',('ei',),(0.,),30.,13.89,1,'west',0.)
    u=_Vehicle('alpha','ICV',a,-30.,8.,0.,False,30.,'north')
    # Same cruising speed, controlled free-flow arrival gap around 1.8 s.
    v=_Vehicle('beta','HDV' if human else 'ICV',b,-30.-gap*13.89,8.,0.,False,30.+gap*13.89,'east')
    points=[(5.,5.,False,1.,1.)]
    c.geometry=SimpleNamespace(conflicts={} if parallel else {('north','east'):points,('east','north'):points},
        yields=lambda a,b:a.from_lane=='east' and b.from_lane=='north')
    c.timing=SimpleNamespace(vehicle_decision_interval=.2)
    c.managed_ids={u.vehicle_id,v.vehicle_id} if not human else {u.vehicle_id}
    for k in ('plans','rl_delay','rl_entry_reference','native_proxy_entry','promotions','promotion_budgets',
              'occupancy_cache','plan_binding','_proxy_by_pass','passed_hold_time','last_plans','ncf_deadline'):
        setattr(c,k,{})
    c.state_by_vehicle={}; c.certified=set()
    c._pass_proxy=None; c.committed_certified=set(); c.predicted_intrusions=set(); c.deferred=set()
    c.yield_model=None; c.occupancy_model=None; c.policy_rules=None; c.operators_custom=False
    c._log_intervals_now=False; c.gap_audit=_Audit(); c.reciprocal_stats=Counter()
    c.dynamic_row_operator=DynamicRowOperator(); c.counterfactual_ranker=None
    c._inside_limit=lambda _:13.89
    return c,[u,v],{u.vehicle_id:u,v.vehicle_id:v}


def packed(result):
    return json.dumps({k:(asdict(v[0]),sorted(v[1]),v[2],v[3]) for k,v in result.items()},sort_keys=True).encode()


def test_disabled_byte_parity_with_frozen_git_source(tmp_path):
    source=subprocess.check_output(['git','show','5f5dd7c0ee11ab531e2426661f89488308c0a000:src/control/conflict_gap_controller.py'])
    path=tmp_path/'frozen.py'; path.write_bytes(source)
    spec=importlib.util.spec_from_file_location('stage1_frozen_cgc',path)
    old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
    for gap in (0.,.3,1.8,3.,5.):
        for human in (False,True):
            c,order,vehicles=scene(False,gap=gap,human=human)
            baseline=object.__new__(old.ConflictGapController);baseline.__dict__.update(c.__dict__)
            baseline.gap_config=old.ConflictGapConfig(**c._config_audit())
            managed=order[:1] if human else order
            assert packed(c._plan_pass(managed,vehicles,0.))==packed(baseline._plan_pass(managed,vehicles,0.))
            assert json.dumps(c._config_audit(),sort_keys=True)==json.dumps(asdict(baseline.gap_config),sort_keys=True)


def test_nonconflicting_movements_have_no_edges_or_added_wait():
    c,order,vehicles=scene(parallel=True)
    base=c._plan_pass(order,vehicles,0.)
    assert conflict_clusters(c,order,0.)==[]
    applied,result=choose(c,order,base,base,vehicles,0.)
    assert packed(result)==packed(base) and applied==order and not c.reciprocal_stats


def test_acyclic_bounded_orientations_keep_compatible_pairs_decoupled():
    _,nodes,_=scene(); extra=replace(nodes[0],vehicle_id='gamma')
    proposals=orientations(nodes+[extra],[('alpha','beta'),('gamma','beta')])
    assert len(proposals)<=4
    for order,edges in proposals:
        rank={v.vehicle_id:i for i,v in enumerate(order)}
        assert all(rank[u]<rank[v] for u,v in edges)
        assert ('alpha','gamma') not in edges and ('gamma','alpha') not in edges


def test_real_kinematic_planner_accepts_bilateral_rolling_candidate():
    accepted=[]
    for gap in np.arange(.6,3.21,.1):
        c,order,vehicles=scene(gap=float(gap))
        base=c._plan_pass(order,vehicles,0.)
        applied,result=choose(c,order,base,base,vehicles,0.)
        if c.reciprocal_stats['accepted']:
            accepted.append(gap)
            assert all(r[0].feasible and r[2] and r[3] for r in result.values())
            assert all(r[0].entry_speed>=4.5 for r in result.values())
            assert swept_separated(c,result,vehicles,0.,[(applied[0].vehicle_id,applied[1].vehicle_id)])
            assert c._regret_bounded(result,base,vehicles,0.,protect_all=True)
            assert all(r[0].acceleration<=2.6 for r in result.values())
            assert result['alpha'][0].entry_time<=base['alpha'][0].entry_time
    assert accepted, 'At least one physical reciprocal proposal must execute'


def test_hdv_statutory_occupancy_and_gap_intrusion_blocking():
    c,order,vehicles=scene(human=True)
    base=c._plan_pass(order[:1],vehicles,0.)
    assert conflict_clusters(c,order[:1],0.)==[]
    assert packed(choose(c,order[:1],base,base,vehicles,0.)[1])==packed(base)
    result={k:(replace(r[0],entry_time=r[0].entry_time+.7),*r[1:]) for k,r in base.items()}
    c._hdv_interval=lambda *a,**kw:(0.,100.)
    assert not hdv_guard(c,result,base,vehicles,0.)


def test_swept_zone_pet_rejects_overlap_and_checks_whole_clearance():
    c,order,vehicles=scene(gap=3.)
    base=c._plan_pass(order,vehicles,0.)
    assert swept_separated(c,base,vehicles,0.,[('alpha','beta')])
    bad=dict(base);bad['beta']=(replace(base['beta'][0],entry_time=base['alpha'][0].entry_time),*base['beta'][1:])
    assert not swept_separated(c,bad,vehicles,0.,[('alpha','beta')])


def test_guard_and_bounds_are_required():
    with pytest.raises(ValueError,match='guards'):
        ConflictGapConfig.from_mapping({'reciprocal_passby_enabled':True})
    config=dict(reciprocal_passby_enabled=True,observed_occupancy_guard=True,swept_footprint_guard=True,preconflict_hold_guard=True)
    for options in ({'reciprocal_max_rush_s':float('nan')},{'reciprocal_hdv_intrusion_guard':False}):
        with pytest.raises(ValueError): ConflictGapConfig.from_mapping({**config,**options})


def test_quadratic_split_is_exact_under_reachable_bounds():
    from src.control.reciprocal_passby import minimum_interference_split
    assert minimum_interference_split(1.,1.,3.,.7,1.)==(-.7,pytest.approx(.3))
    assert minimum_interference_split(1.,1.,1.,.7,1.)==(-.5,.5)
    assert minimum_interference_split(2.,1.,1.,.7,1.) is None
    r,y=minimum_interference_split(1.2,2.,3.,.7,1.)
    grid=np.linspace(.2,.7,5001)
    assert 2*r*r+3*y*y<=np.min(2*grid**2+3*(1.2-grid)**2)+1e-8


def test_same_lane_hdv_follower_veto_and_learned_intrusion_veto():
    c,order,vehicles=scene()
    base=c._plan_pass(order,vehicles,0.)
    h=replace(order[0],vehicle_id='human_follower',vehicle_type='HDV',s=order[0].s-10.)
    vehicles[h.vehicle_id]=h
    delayed=dict(base);delayed['alpha']=(replace(base['alpha'][0],entry_time=base['alpha'][0].entry_time+.3),*base['alpha'][1:])
    assert not hdv_guard(c,delayed,base,vehicles,0.)
    # An otherwise separated yielding HDV with high learned intrusion probability.
    c,order,vehicles=scene(human=True,gap=0.)
    base=c._plan_pass(order[:1],vehicles,0.)
    delayed={k:(replace(r[0],entry_time=20.),*r[1:]) for k,r in base.items()}
    c._hdv_interval=lambda *a,**kw:(0.,1.)
    c.yield_model=SimpleNamespace(probability=lambda f:np.array([.99]))
    assert not hdv_guard(c,delayed,base,vehicles,0.)


def test_missing_world_model_uses_certified_physical_fallback():
    c,order,vehicles=scene(gap=1.9)
    c.gap_config=replace(c.gap_config,wm_counterfactual_scorer_enabled=True)
    base=c._plan_pass(order,vehicles,0.)
    _,result=choose(c,order,base,base,vehicles,0.)
    assert c.reciprocal_stats['accepted']>0
    assert c._regret_bounded(result,base,vehicles,0.,protect_all=True)
    assert c.reciprocal_stats['wm_ranked_clusters']==0
    assert c.reciprocal_stats['wm_unavailable']>0


def test_unrelated_vehicle_certificate_cannot_be_lost(monkeypatch):
    c,order,vehicles=scene(gap=1.9)
    extra=replace(order[0],vehicle_id='other',connection=replace(order[0].connection,from_lane='separate'),lane_id='separate')
    order.append(extra);vehicles[extra.vehicle_id]=extra;c.managed_ids.add(extra.vehicle_id)
    base=c._plan_pass(order,vehicles,0.)
    original=c._priority_planner_copy
    def copy_with_lost_certificate():
        probe=original();old=probe._plan_pass
        def plan(*args,**kw):
            result=old(*args,**kw);r=result['other'];result['other']=(r[0],r[1],False,r[3]);return result
        probe._plan_pass=plan
        return probe
    monkeypatch.setattr(c,'_priority_planner_copy',copy_with_lost_certificate)
    _,result=choose(c,order,base,base,vehicles,0.)
    assert packed(result)==packed(base) and c.reciprocal_stats['rejected_lost_certificate']>0


def test_vehicle_identity_renaming_does_not_change_decision():
    first=[]
    for names in (('alpha','beta'),('renamed_p','renamed_q')):
        c,order,vehicles=scene(gap=1.9)
        order=[replace(v,vehicle_id=name) for v,name in zip(order,names)]
        vehicles={v.vehicle_id:v for v in order};c.managed_ids=set(vehicles)
        base=c._plan_pass(order,vehicles,0.)
        _,result=choose(c,order,base,base,vehicles,0.)
        first.append([(result[v.vehicle_id][0].entry_time,result[v.vehicle_id][0].next_speed) for v in order])
    assert first[0]==first[1]


def test_accepted_bilateral_plan_sends_rush_and_yield_commands_with_safety_modes():
    c,order,vehicles=scene(gap=1.9)
    base=c._plan_pass(order,vehicles,0.)
    _,result=choose(c,order,base,base,vehicles,0.)
    assert c.reciprocal_stats['accepted']==1
    c.plans={k:r[0] for k,r in result.items()};c.gap_vehicles=vehicles
    c.certified=set(result);c.commanded=set();c.speed_modes={};c.standstill_release=set();c.hard_floor_ok={}
    c._current_control_rows=[dict(vehicle_id=k,certificate=r[2],distance_to_stop_line=vehicles[k].distance,
                                 planned_next_speed=r[0].next_speed) for k,r in result.items()]
    c._internal_junction_cap=lambda _:None
    speeds={};modes={}
    api=SimpleNamespace(vehicle=SimpleNamespace(setSpeed=lambda k,v:speeds.update({k:v}),setSpeedMode=lambda k,v:modes.update({k:v})))
    c.execute(api,0.)
    assert speeds=={k:r[0].next_speed for k,r in result.items()}
    assert speeds['alpha']>base['alpha'][0].next_speed and all(v>=0 for v in speeds.values())
    # Keep following, acceleration, braking, speed-limit and internal-foe checks.
    assert all(mode & 7 == 7 and mode & 32 == 0 for mode in modes.values())


def test_disabled_full_tick_logs_and_issued_commands_match_frozen_commit(tmp_path,monkeypatch):
    from src.baselines.rule_controller import RuleController
    from copy import deepcopy
    source=subprocess.check_output(['git','show','5f5dd7c0ee11ab531e2426661f89488308c0a000:src/control/conflict_gap_controller.py'])
    path=tmp_path/'frozen_tick.py';path.write_bytes(source)
    spec=importlib.util.spec_from_file_location('stage1_frozen_tick',path)
    old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
    monkeypatch.setattr(RuleController,'reset',lambda self:None)
    records=[]
    for module in (old,sys.modules[ConflictGapController.__module__]):
        c=object.__new__(module.ConflictGapController)
        c.gap_config=module.ConflictGapConfig(plan_log=True)
        c.project_root=Path(__file__).resolve().parents[1];c.audit_dir=None
        c.supervisor_hook=None;c.arbiter_hook=None;c.edge_hook=None
        c.reset()
        template,cars,vehicles=scene(False,gap=1.9)
        c.geometry=template.geometry;c.geometry.connections={v.connection.from_lane:v.connection for v in cars}
        c.timing=template.timing;c._inside_limit=template._inside_limit
        c._vehicles=lambda api:vehicles
        c.state_by_vehicle={};c.crossing_authorized_vehicle_ids=set();c.execution_right_vehicle_ids=set()
        c.previous_control_modes={};c.rows={'control_modes':[],'safety_decisions':[]}
        c._internal_junction_cap=lambda _:None
        commands=[]
        api=SimpleNamespace(vehicle=SimpleNamespace(setSpeed=lambda k,v:commands.append(('speed',k,v)),
            setSpeedMode=lambda k,v:commands.append(('mode',k,v))))
        for tick in range(8):
            now=tick*.2
            c.decide_vehicles(now,libsumo=api);c.execute(api,now)
            for v in cars: v.s+=v.speed*.2;v.distance=-v.s
        records.append(json.dumps({'plans':c.plan_log_rows,'commands':commands,'audit':c.gap_audit.to_json(),
                                  'safety':c.rows['safety_decisions']},sort_keys=True).encode())
    assert records[0]==records[1]


def test_geometric_deficit_uses_reversed_whole_vehicle_clearance():
    from src.control.reciprocal_passby import geometric_deficit_s
    c,order,vehicles=scene(gap=1.9)
    base=c._plan_pass(order,vehicles,0.)
    assert base['alpha'][0].entry_time==base['alpha'][0].free_flow_entry_time
    assert geometric_deficit_s(c,order[1],order[0],base,0.)>0
    a,b=order
    pa=replace(base['alpha'][0],entry_time=base['alpha'][0].free_flow_entry_time,
               acceleration=base['alpha'][0].acceleration*c.gap_config.certificate_acceleration_factor)
    pb=replace(base['beta'][0],entry_time=base['beta'][0].free_flow_entry_time)
    expected=max(0.,pa.time_at(6+c.gap_config.vehicle_length_m,0,a)+c.gap_config.pet_icv_s+
                 c.gap_config.certificate_extra_margin_s-pb.time_at(4,0,b))
    assert geometric_deficit_s(c,a,b,base,0)==pytest.approx(expected)


def test_upstream_delay_is_not_cooperative_yield_and_slow_entry_may_improve(monkeypatch):
    from src.control.reciprocal_passby import rejection
    import src.control.reciprocal_passby as rp
    c,order,vehicles=scene(gap=1.9)
    base=c._plan_pass(order,vehicles,0.)
    delayed={k:(replace(r[0],entry_time=r[0].entry_time+6,entry_speed=2),*r[1:]) for k,r in base.items()}
    improved={k:(replace(r[0],entry_time=r[0].entry_time-3.8,entry_speed=2.1),*r[1:]) for k,r in delayed.items()}
    monkeypatch.setattr(rp,'swept_separated',lambda *a:True)
    monkeypatch.setattr(rp,'hdv_guard',lambda *a:True)
    assert rejection(c,improved,delayed,delayed,vehicles,0,[('alpha','beta')]) is None
    worse={k:(replace(r[0],entry_speed=1.9),*r[1:]) for k,r in improved.items()}
    assert rejection(c,worse,delayed,delayed,vehicles,0,[('alpha','beta')])=='rolling_speed'
    assert rejection(c,improved,delayed,base,vehicles,0,[('alpha','beta')])=='regret'
    too_early=dict(improved);r=too_early['alpha'];too_early['alpha']=(replace(r[0],entry_time=0),*r[1:])
    assert rejection(c,too_early,delayed,delayed,vehicles,0,[('alpha','beta')])=='shift_bound'


def test_pair_persists_across_commitment_and_cleans_on_arrival(monkeypatch):
    c,order,vehicles=scene(gap=1.9)
    base=c._plan_pass(order,vehicles,0.)
    applied,first=choose(c,order,base,base,vehicles,0.)
    assert c.reciprocal_pairs=={('alpha','beta')}
    target=c.reciprocal_rush_targets.copy()
    monkeypatch.setattr(c,'_committed',lambda v:True)
    assert conflict_clusters(c,order,.2)==[]
    base=c._plan_pass(order,vehicles,.2)
    applied,result=choose(c,order[::-1],base,base,vehicles,.2)
    assert c.reciprocal_pairs=={('alpha','beta')} and c.reciprocal_stats['persisted']==1
    assert c.reciprocal_rush_targets==target
    assert [v.vehicle_id for v in applied]==['alpha','beta']
    assert swept_separated(c,result,vehicles,.2,[('alpha','beta')])
    vehicles.pop('alpha')
    choose(c,order[1:],{'beta':result['beta']},{'beta':result['beta']},vehicles,.4)
    assert not c.reciprocal_pairs and not c.reciprocal_rush_targets and not c.reciprocal_active


def test_invalidated_persisted_pair_drops_on_fresh_guard_failure(monkeypatch):
    import src.control.reciprocal_passby as rp
    c,order,vehicles=scene(gap=1.9);base=c._plan_pass(order,vehicles,0.)
    choose(c,order,base,base,vehicles,0.)
    monkeypatch.setattr(c,'_committed',lambda v:True)
    monkeypatch.setattr(rp,'hdv_guard',lambda *a:False)
    choose(c,order,base,base,vehicles,0.)
    assert not c.reciprocal_pairs and not c.reciprocal_rush_targets
    assert c.reciprocal_stats['persistence_dropped_hdv_intrusion']==1


@pytest.mark.parametrize('kind', ['native', 'policy'])
def test_elective_handback_keeps_active_participants(monkeypatch,kind):
    from src.baselines.rule_controller import RuleController
    import src.control.reciprocal_passby as rp
    monkeypatch.setattr(RuleController,'reset',lambda self:None)
    observed=[]
    for active in (False,True):
        c=object.__new__(ConflictGapController)
        c.gap_config=ConflictGapConfig(reciprocal_passby_enabled=True,observed_occupancy_guard=True,
            swept_footprint_guard=True,preconflict_hold_guard=True,native_deferral_enabled=kind=='native',
            native_deferral_minimum_distance_m=0,native_deferral_threshold_s=0)
        c.project_root=Path(__file__).resolve().parents[1];c.audit_dir=None
        c.supervisor_hook=None;c.arbiter_hook=None;c.edge_hook=None;c.reset()
        template,cars,vehicles=scene(gap=1.9)
        c.geometry=template.geometry;c.geometry.connections={v.connection.from_lane:v.connection for v in cars}
        c.timing=template.timing;c._inside_limit=template._inside_limit;c._vehicles=lambda api:vehicles
        c.state_by_vehicle={};c.crossing_authorized_vehicle_ids=set();c.execution_right_vehicle_ids=set()
        c.previous_control_modes={};c.rows={'control_modes':[],'safety_decisions':[]}
        c._internal_junction_cap=lambda _:None;c._handback_allowed=lambda *a:True
        if kind=='policy': c.policy_rules=SimpleNamespace(should_defer=lambda f:True,margin_rules=[])
        def choose_active(controller,order,result,shadow,vehicles,now):
            controller.reciprocal_active=set(vehicles) if active else set()
            controller.native_proxy_entry={k:-100 for k in vehicles}
            return order,result
        monkeypatch.setattr(rp,'choose',choose_active)
        c.decide_vehicles(0.,libsumo=SimpleNamespace())
        observed.append(getattr(c.gap_audit,kind+'_deferrals'))
    assert observed[0]>0 and observed[1]==0


def test_reversed_pair_remains_certified_through_real_commitment_ticks():
    c,order,vehicles=scene(gap=0)
    # Retain this historical fixture's 1s proposal; Stage 4 tests the .95s veto.
    c.gap_config=replace(c.gap_config,reciprocal_max_yield_s=1.)
    order[0].s=-40.;order[0].distance=40.;order[0].speed=4.
    committed_ticks=0
    for tick in range(13):
        now=tick*.2
        base=c._plan_pass(order,vehicles,now)
        applied,result=choose(c,order,base,base,vehicles,now)
        assert c.reciprocal_pairs=={('beta','alpha')}
        assert applied[0].vehicle_id=='beta'
        assert swept_separated(c,result,vehicles,now,[('beta','alpha')])
        assert c._regret_bounded(result,base,vehicles,now,protect_all=True)
        if tick==0:
            assert base['beta'][0].entry_time-base['beta'][0].free_flow_entry_time>4
            assert result['beta'][0].entry_time<base['beta'][0].entry_time-4
        committed_ticks+=int(c._committed(vehicles['beta']))
        for car in order:
            car.speed=result[car.vehicle_id][0].next_speed
            car.s+=car.speed*.2;car.distance=max(0.,-car.s);car.inside=car.s>=0
    assert committed_ticks>=5 and c.reciprocal_stats['persisted']==12


def test_priority_bonus_receives_same_geometric_deficit_as_split():
    from src.control.reciprocal_passby import geometric_deficit_s
    c,order,vehicles=scene(gap=1.9)
    base=c._plan_pass(order,vehicles,0.)
    expected=geometric_deficit_s(c,*order,base,0.)
    seen=[]
    class Operator(DynamicRowOperator):
        def cooperative_priority_bonus(self,u_feat,v_feat,gap_deficit_s):
            seen.append(gap_deficit_s)
            return 0.
    c.dynamic_row_operator=Operator()
    choose(c,order,base,base,vehicles,0.)
    assert seen==[pytest.approx(expected)]
