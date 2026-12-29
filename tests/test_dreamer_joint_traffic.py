import numpy as np
import pytest
from src.wmrl.dreamer_traffic import (StableObservation, OnlineCosts, TrafficPolicy,
    sample_batch, scalar_reward, interaction_validity, validate_training_replay, ReplayContext, add_measured_returns)
from src.wmrl import graph as G
from src.wmrl.dreamer_traffic import MeasuredValueSampler, VALUE_SAMPLE_FEATURE


def scene(ids=(10, 20)):
    x = np.zeros((96, 30), np.float32); mask = np.zeros(96, bool)
    ctrl = mask.copy(); vid = np.full(96, -1); lane = vid.copy()
    movement = G.geometry_contract()['lane_movements']
    for slot, identity in enumerate(ids):
        mask[slot] = True; ctrl[slot] = identity == 10
        vid[slot] = identity; lane[slot] = slot
        x[slot, movement[slot]] = 1; x[slot, 12 if identity == 10 else 14] = 1
        x[slot, 15:17] = (1 + slot, .5)
    return x, mask, ctrl, vid, lane


def test_persistent_slots_survive_distance_sort_changes():
    tracker = StableObservation(); args = scene()
    first, _, _ = tracker.build(*args, np.zeros(3))
    order = np.r_[1, 0, np.arange(2,96)]
    second, live, dest = tracker.build(*(a[order] for a in args), np.zeros(3))
    np.testing.assert_array_equal(first['tokens'], second['tokens'])
    np.testing.assert_array_equal(dest, [1,0])
    assert second['births'].sum() == 0
    assert second['history'][0,90] > first['history'][0,90]


def test_separate_value_draw_keeps_main_replay_and_links_real_targets_to_their_posterior():
    episodes = []
    for offset in (0, 100):
        frames = np.arange(7, dtype=np.float32) + offset
        keep = np.isin(frames, (101, 104))
        episodes.append({'reward': frames, 'dyn/deter': frames[:, None],
            'dyn/stoch': np.stack([frames + 10, frames + 20], axis=-1)[:, None, :],
            'measured_return_valid': keep, 'measured_return': -frames})
    replay = ReplayContext(episodes, ['first', 'second'], episode_weights=[.99, .01])
    ordinary_rng = np.random.default_rng(19)
    separate_rng = np.random.default_rng(19)
    sample = MeasuredValueSampler(episodes, np.random.default_rng(71))
    seen = set()
    for _ in range(4):
        ordinary = replay.sample(8, 3, ordinary_rng)
        separate = replay.sample(8, 3, separate_rng, sample)
        for field in ('reward', 'dyn/deter', 'dyn/stoch', 'stepid'):
            np.testing.assert_array_equal(ordinary[field], separate[field])
        assert np.all(separate['measured_return_valid'][:, -1])
        assert not separate['measured_return_valid'][:, :-1].any()
        selected = separate[VALUE_SAMPLE_FEATURE][:, -1]
        expected = -separate['measured_return'][:, -1]
        np.testing.assert_array_equal(selected, np.stack([expected, expected + 10, expected + 20], -1))
        seen.update(expected.tolist())
    assert seen == {101, 104}
    empty = MeasuredValueSampler(episodes[:1], np.random.default_rng(1)).attach(ordinary)
    assert not empty['measured_return_valid'].any()
    assert not empty[VALUE_SAMPLE_FEATURE].any()
    assert not any(VALUE_SAMPLE_FEATURE in ep for ep in episodes)


def test_ids_only_index_history_and_births_are_observed_not_future():
    a = StableObservation(); b = StableObservation(); args = scene()
    shifted = list(args); shifted[3] = np.where(args[3]>=0, args[3]+123, -1)
    oa, _, _ = a.build(*args, np.zeros(3)); ob, _, _ = b.build(*shifted, np.zeros(3))
    for k in oa:
        np.testing.assert_array_equal(oa[k], ob[k])
    args2 = list(args); args2[3] = args2[3].copy(); args2[3][1] = 30
    oc, _, _ = a.build(*args2, np.zeros(3))
    assert oc['births'].sum() == 1


def test_measured_value_targets_use_next_reward_and_preserve_censored_experience():
    def episode():
        return dict(reward=np.array([0, -1, 0.5, -4, -2], np.float32),
                    is_first=np.array([1, 0, 0, 0, 0], bool), is_last=np.array([0, 0, 0, 0, 1], bool),
                    is_terminal=np.array([0, 0, 0, 0, 1], bool), control=np.array([[1], [1], [0], [1], [0]]))
    complete = dict(mode='train', difficulty_stage=2, terminal=True, truncation=False,
                    termination_reason='all_arrived', rl_priority_order='neutral_regret_v2')
    variants = [complete, dict(complete, difficulty_stage=1), dict(complete, rl_priority_order='legacy_v2'),
                dict(complete, terminal=False, truncation=True, termination_reason='supervisor_stop'),
                dict(complete, pair_supervision_passed=False), complete]
    episodes = [episode() for _ in variants]
    episodes[3]['is_terminal'][-1] = False
    receipt = add_measured_returns(episodes, variants, horizon=2, recent_count=5)
    assert receipt == dict(eligible_episodes=2, eligible_states=4, recent_truncations=1, recent_count=5)
    for e in episodes[:4]:
        np.testing.assert_array_equal(e['measured_return_valid'], False)
        np.testing.assert_array_equal(e['reward'], [0, -1, 0.5, -4, -2])
    for e in episodes[4:]:
        np.testing.assert_array_equal(e['measured_return'], [-2, -2, -5, -2, 0])
        np.testing.assert_array_equal(e['measured_return_valid'], [False, True, False, True, False])
    current = [dict(complete), dict(complete, approach_profile='capped_speed_v2')]
    targets = [episode(), episode()]
    assert add_measured_returns(targets, current, horizon=2, recent_count=2)['eligible_episodes'] == 1
    assert not targets[0]['measured_return_valid'].any() and targets[1]['measured_return_valid'].any()
    calibrated = dict(complete, native_service_delay_s=2.0)
    metadata = [complete, dict(complete, native_service_delay_s=0.0), calibrated]
    targets = [episode() for _ in metadata]
    assert add_measured_returns(targets, metadata, horizon=2, recent_count=3)['eligible_episodes'] == 1
    assert [bool(e['measured_return_valid'].any()) for e in targets] == [False, False, True]
    assert add_measured_returns(targets[:2], metadata[:2], horizon=2, recent_count=2)['eligible_episodes'] == 2
    episodes[-1]['is_last'][2] = True
    with pytest.raises(ValueError, match='episode boundaries'):
        add_measured_returns(episodes, variants, horizon=2, recent_count=5)


def test_hdv_control_and_duplicate_entities_rejected():
    args = list(scene()); args[2][1] = True
    with pytest.raises(ValueError, match='HDV'):
        StableObservation().build(*args, np.zeros(3))
    args = list(scene()); args[3][1] = args[3][0]
    with pytest.raises(ValueError, match='Duplicate'):
        StableObservation().build(*args, np.zeros(3))


def test_online_reward_uses_all_live_vehicles_and_incremental_potential():
    class Vehicles:
        time = 0.; wait = 0.
        def getIDList(self): return ['i','h']
        def getTypeID(self, vid): return 'ICV' if vid == 'i' else 'HDV'
        def getTimeLoss(self, vid): return self.time * (1 if vid == 'i' else 2)
        def getWaitingTime(self, vid): return self.wait
    class API: vehicle = Vehicles()
    ledger = OnlineCosts()
    ledger.observe(API, 0.)
    for i in range(1,13):
        API.vehicle.time = i*.2; API.vehicle.wait = i*.2
        ledger.observe(API, i*.2)
    costs = ledger.take()
    np.testing.assert_allclose(costs, [2.4,.4,4.8], atol=1e-6)
    assert scalar_reward(costs) < 0
    np.testing.assert_array_equal(ledger.take(), 0)
    API.vehicle.time = 2.3
    ledger.observe(API, 2.6)
    np.testing.assert_allclose(ledger.take()[[0,2]], [-.1,-.2], atol=1e-6)
    assert ledger.negative_increments == 2
    np.testing.assert_allclose(ledger.total[[0,2]], [2.3,4.6], atol=1e-6)
    with pytest.raises(ValueError, match='substep'):
        ledger.observe(API, 3.)


def test_projected_actions_are_audited_without_replacing_model_requests():
    p = object.__new__(TrafficPolicy)
    p.put_action = lambda x: x
    p.live = np.array([0,1]); p.destination = np.array([4,8])
    control = np.zeros(96); control[4] = 1
    request=np.full((96,2),.3,np.float32);request[4]=[.2,-.5]
    gates=np.zeros(96,np.int32);gates[4]=2
    p.rows = [dict(control=control,residual=request.copy(),gate=gates)]; p.carry = ({}, {}, {}, {})
    a = np.zeros((96,3)); a[0] = [.2,-.5,1]
    p.record_action(a)
    np.testing.assert_array_equal(p.rows[-1]['residual'],request)
    assert p.rows[-1]['executed_residual'][8,0] == 0
    assert p.rows[-1]['gate'][4] == 2
    np.testing.assert_allclose(p.to_actions(a)[1][0], -.4)
    p.rows[-1]['residual'][4]=[1.5,-2.]
    a[0]=[1.5,-2.,1.]
    p.record_action(a)
    np.testing.assert_array_equal(p.rows[-1]['executed_residual'][4],[1.,-1.])
    np.testing.assert_array_equal(p.rows[-1]['residual'][4],[1.5,-2.])
    a[1,0] = .1
    with pytest.raises(ValueError, match='uncontrollable'):
        p.record_action(a)


def test_replay_context_is_preceding_frame_not_fabricated_reset():
    e = dict(reward=np.arange(50), is_first=np.arange(50)==0,
             **{'dyn/deter':np.arange(50)[:,None]}, consec=np.zeros(50,np.int32))
    b = sample_batch([e], 4, 8, np.random.default_rng(4))
    assert b['reward'].shape == (4,9)
    np.testing.assert_array_equal(np.diff(b['reward'],axis=1), 1)
    np.testing.assert_array_equal(b['dyn/deter'][...,0], b['reward'])
    np.testing.assert_array_equal(b['is_first'], b['reward']==0)


def test_failed_valid_training_experience_is_kept_without_passing_acceptance():
    comparison=dict(route_identity={'passed':True}, vehicle_manifest_identity={'passed':True},
        pair_contract=dict(same_route_file=True,only_control_condition_differs=True),
        eligible_for_aggregate=False,no_regression_passed=False)
    episode=dict(actual_backend='libsumo',backend_fallback_used=False,route_error_count=0,
        hdv_control_command_count=0,all_arrived=False,training_terminated_early=True,
        supervision_failure={'code':'authorized_icv_prolonged_stop'})
    meta=dict(seed=1001,mode='train',complete_pair=False,hdv_action_slots=0,
        interaction_valid=interaction_validity(comparison,episode))
    assert meta['interaction_valid'] and not meta['complete_pair']
    validate_training_replay(meta,{1001})
    assert not comparison['no_regression_passed'] and not episode['all_arrived']
    for changed in ({'mode':'eval'},{'seed':1061},{'seed':2001},{'hdv_action_slots':1}):
        with pytest.raises(ValueError):
            validate_training_replay(dict(meta,**changed),{1001})
    comparison['route_identity']['passed']=False
    assert not interaction_validity(comparison,episode)
    with pytest.raises(ValueError,match='Corrupt'):
        validate_training_replay(dict(meta,interaction_valid=False),{1001})


def test_failed_rollout_keeps_observed_costs_and_bootstraps_without_fake_success(tmp_path):
    p=object.__new__(TrafficPolicy);p.finished=False;p.costs=OnlineCosts()
    p.rows=[]
    for t in range(4):
        costs=np.array([float(t),0.,0.],np.float32)
        p.rows.append(dict(costs=costs,reward=scalar_reward(costs),is_first=np.asarray(t==0),
            is_last=np.asarray(False),is_terminal=np.asarray(False),mask=np.ones(96,np.float32),
            control=np.zeros(96,np.float32),births=np.zeros(12,np.float32),
            executed_residual=np.zeros((96,2),np.float32),executed_gate=np.zeros(96,np.int32)))
    p.costs.pending[:]=[.2,0.,0.]
    info=p.finish(tmp_path/'failure.npz')
    assert info['truncation'] and not info['terminal']
    assert info['completed_trip_costs'] is None
    np.testing.assert_allclose(info['end_unassigned_costs'],[.2,0.,0.])
    with np.load(tmp_path/'failure.npz') as data:
        assert data['is_last'][-1] and not data['is_terminal'].any()
        assert data['mask'][-1].sum()==96
        np.testing.assert_array_equal(data['costs'][:,0],np.arange(4))


@pytest.mark.skipif(__import__('os').environ.get('DREAMER_GPU_TEST') != '1', reason='Explicit full GPU integration test')
def test_real_official_agent_roundtrip_and_masked_action_feedback(tmp_path):
    import jax
    from src.wmrl.dreamer_joint import make_agent, configuration
    agent = make_agent(configuration(tmp_path, batch_size=2, batch_length=8))
    assert agent.model.scales['history'] == 1/(96*259)
    assert agent.model.scales['rew'] == 1
    policy = TrafficPolicy(agent, zero=True)
    x, mask, ctrl, vid, lane = scene()
    for _ in range(2):
        a = policy.mean(x, mask, None, None, controllable=ctrl, vid=vid, lane=lane)
        policy.record_action(a)
        np.testing.assert_array_equal(a, 0)
    policy.zero = False
    a = policy.mean(x, mask, None, None, controllable=ctrl, vid=vid, lane=lane)
    policy.record_action(a)
    np.testing.assert_array_equal(a[~ctrl], 0)
    np.testing.assert_array_equal(jax.device_get(policy.carry[3]['residual'][0]), policy.rows[-1]['residual'])
    policy.finish(tmp_path/'replay.npz')
    assert policy.rows[-1]['is_last'] and not policy.rows[-1]['is_terminal']
    with pytest.raises(ValueError, match='finalized'):
        policy.finish(tmp_path/'duplicate.npz')
    terminal_policy=TrafficPolicy(agent,zero=True)
    for _ in range(2):
        a=terminal_policy.mean(x,mask,None,None,controllable=ctrl,vid=vid,lane=lane)
        terminal_policy.record_action(a)
    result = terminal_policy.finish(tmp_path/'terminal.npz',terminal_costs=[2.,3.,4.])
    assert result['terminal'] and not result['truncation']
    np.testing.assert_allclose(result['recorded_costs'],[2.,3.,4.])
    assert not terminal_policy.rows[-1]['mask'].any()
    # Curriculum changes support, not the existence of the gate network.
    from src.wmrl.dreamer_joint import CurriculumPolicy
    class Dist:
        axes=[-1]
        @property
        def output(self): return self
        def pred(self): return __import__('jax').numpy.ones((1,96),dtype='int32')
    wrapped=CurriculumPolicy(lambda f,b:{'gate':Dist()},gate_enabled=False)
    gate=jax.jit(lambda ctrl:wrapped(None,1)['gate'].pred())(
        jax.device_put(np.ones((1,96),bool)))
    np.testing.assert_array_equal(jax.device_get(gate),0)


def test_replay_refresh_updates_right_episode_and_survives_restart(tmp_path):
    def episode():
        return dict(reward=np.arange(5,dtype=np.float32),
            **{'dyn/deter':np.zeros((5,2),np.float32)},
            is_first=np.arange(5)==0)
    episodes=[episode(),episode()]
    replay=ReplayContext(episodes,['first','second'])
    sid=episodes[1]['stepid'][2].copy()
    assert sid.tobytes()!=episodes[0]['stepid'][2].tobytes()
    replay.update({'replay':{'stepid':sid[None,None],
        'dyn/deter':np.array([[[3.,7.]]],np.float32)}})
    np.testing.assert_array_equal(episodes[0]['dyn/deter'],0)
    np.testing.assert_array_equal(episodes[1]['dyn/deter'][2],[3.,7.])
    np.testing.assert_array_equal(episodes[1]['reward'],np.arange(5))
    replay.save(tmp_path/'cache')
    restored=[episode(),episode()]
    again=ReplayContext(restored,['first','second'],tmp_path/'cache')
    assert again.restored==2 and replay.refreshed==1
    np.testing.assert_array_equal(restored[1]['dyn/deter'],episodes[1]['dyn/deter'])
    with pytest.raises(ValueError,match='only change recurrent'):
        replay.update({'replay':{'stepid':sid[None,None],'reward':np.ones((1,1))}})
