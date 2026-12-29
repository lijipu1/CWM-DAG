from types import SimpleNamespace

import pytest

from src.control.conflict_gap_controller import ConflictGapConfig, ConflictGapController


def vehicle(name, lane, eta, *, committed=False, s=-30, kind='ICV'):
    return SimpleNamespace(vehicle_id=name, vehicle_type=kind, connection=SimpleNamespace(from_lane=lane),
                           eta=eta, committed=committed, s=s)


def ordered(cars, priorities, mode='arrival_bounded_v1', yields=()):
    controller=object.__new__(ConflictGapController)
    controller.geometry=SimpleNamespace(connections={v.connection.from_lane:v.connection for v in cars},
        yields=lambda a,b:(a.from_lane,b.from_lane) in yields)
    controller.gap_config=ConflictGapConfig.from_mapping(dict(rl_bilateral_enabled=True,rl_priority_order=mode))
    controller._committed=lambda v:v.committed
    controller._free_flow_time=lambda v,now:now+v.eta
    controller.rl_priority=priorities
    return [v.vehicle_id for v in controller._planning_order(cars,41.)]


def test_zero_tiny_and_strong_requests_have_their_physical_ranges():
    cars=[vehicle('earlier','north',5),vehicle('later','east',5.25)]
    near={'earlier':-.8,'later':.8}
    tiny={k:v/65536 for k,v in near.items()}
    assert ordered(cars,{},'legacy_v2')==ordered(cars,{})==['earlier','later']
    assert ordered(cars,tiny,'legacy_v2')==ordered(cars,near,'legacy_v2')==['later','earlier']
    assert ordered(cars,tiny)==['earlier','later']
    assert ordered(cars,near)==['later','earlier']
    cars[1].eta=6
    assert ordered(cars,{'earlier':-1,'later':1})==['earlier','later']


def test_every_overtaken_head_is_within_the_window_and_earlier_right_of_way_is_preserved_at_zero():
    cars=[vehicle('far','priority',8),vehicle('near','next',5),vehicle('last','turn',5.2)]
    rule=(('next','priority'),('turn','priority'))
    assert ordered(cars,{},yields=rule)==ordered(cars,{},'legacy_v2',yields=rule)==['far','near','last']
    assert ordered(cars,{'last':1,'far':-1,'near':-1},yields=rule)==['far','last','near']


def test_leaders_committed_and_hdv_do_not_get_leapfrogged_by_priority():
    cars=[vehicle('certificate','A',5,committed=True),vehicle('human','B',5.1,kind='HDV'),
          vehicle('leader','C',5.2,s=-10),vehicle('follower','C',5.3,s=-20)]
    assert ordered(cars,{'follower':1,'certificate':-1,'human':-1,'leader':-1})==['certificate','human','leader','follower']
    # The follower's unimpeded ETA is shorter than its leader's. It cannot
    # use its learned request to advance past a crossing lane in that situation.
    cars=[vehicle('cross','B',5),vehicle('follower','C',5.1,s=-25),vehicle('leader','C',5.2,s=-10)]
    assert ordered(cars,{'follower':1,'cross':-1})==ordered(cars,{})


def test_explicit_mode_requires_a_finite_time_window():
    assert ConflictGapConfig.from_mapping({}).rl_priority_order=='legacy_v2'
    for options in ({'rl_priority_order':'unknown'}, {'rl_priority_order':'arrival_bounded_v1'},
                    {'rl_priority_order':'arrival_bounded_v1','rl_bilateral_enabled':True,'rl_rush_max_s':float('nan')}):
        with pytest.raises(ValueError):
            ConflictGapConfig.from_mapping(options)


@pytest.mark.parametrize('extra,feasible,accept', [(3.6, True, False), (2.2, True, False),
                                                 (.6, True, True), (.4, False, False)])
def test_admitted_priority_uses_a_neutral_schedule_and_isolated_trial_state(extra, feasible, accept, monkeypatch):
    controller = object.__new__(ConflictGapController)
    controller.gap_config = ConflictGapConfig.from_mapping(dict(
        rl_bilateral_enabled=True, rl_priority_order='neutral_regret_v2', courtesy_max_delay_s=1.))
    first, later = vehicle('a', 'A', 5), vehicle('b', 'B', 5.3)
    controller.geometry = SimpleNamespace(connections={}, yields=lambda *_: False)
    controller._committed = lambda v: v.committed
    controller._free_flow_time = lambda v, now: now + v.eta
    controller.rl_priority = {'a': -.9, 'b': .9}
    controller.promotions = {'a': frozenset({'b'})}
    controller.promotion_budgets = {'a': 5.}
    controller.gap_audit = SimpleNamespace(rl_priority_reorders_tested=0, rl_priority_reorders_rejected=0)
    controller.occupancy_cache = {}
    controller.rl_entry_reference = {}
    controller.native_proxy_entry = {}
    controller.predicted_intrusions = set()
    controller.plan_binding = {}
    controller._proxy_by_pass = {}
    controller._pass_proxy = None
    controller._log_intervals_now = True
    def simulate(planner, order, vehicles, now):
        priority = order[0] is later
        # A rejected hypothetical pass must not leave a command, proxy, or HDV latch.
        planner.native_proxy_entry['last'] = order[0].vehicle_id
        planner.predicted_intrusions.add(order[0].vehicle_id)
        planner.plan_binding['last'] = order[0].vehicle_id
        return {'a': (SimpleNamespace(entry_time=now+5+(extra if priority else 0),
                                     feasible=feasible if priority else True), set(), True, True),
                'b': (SimpleNamespace(entry_time=now+5.3, feasible=True), set(), True, True)}
    # Bind through the class descriptor so previews execute on the copied planner.
    monkeypatch.setattr(ConflictGapController, '_plan_pass', simulate)
    order, plans, shadow = controller._baseline_plans([first, later], {}, 20)
    assert (order[0] is later) == accept
    assert plans['a'][0].entry_time == 25 + (extra if accept else 0)
    assert shadow['a'][0].entry_time == 25
    assert controller.gap_audit.rl_priority_reorders_tested == 1
    assert controller.gap_audit.rl_priority_reorders_rejected == int(not accept)
    assert controller.predicted_intrusions == {order[0].vehicle_id}
    assert controller.plan_binding['last'] == controller.native_proxy_entry['last'] == order[0].vehicle_id
