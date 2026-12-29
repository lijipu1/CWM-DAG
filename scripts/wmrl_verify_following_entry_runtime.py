#!/usr/bin/env python3
"""Check the complete following/history policy against independent replay state.

The fixed synthetic Actor produces nonzero requests. The actual deployment
wrapper discretizes and records executed gates. Independent causal prefix
arrays drive a separate recurrent state, condition and Actor calculation.
No request is sent to SUMO; this is deployment consistency, not traffic benefit.
"""
from pathlib import Path
import argparse, hashlib, json, pickle, sys
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('code', 'model', 'migration', 'pair', 'output'):
        ap.add_argument('--'+name, type=Path, required=True)
    a = ap.parse_args()
    for name, value in vars(a).items():
        setattr(a, name, value.resolve())
    if a.output.exists():
        raise FileExistsError(a.output)
    sys.path.insert(0, str(a.code))
    from scripts.wmrl_atomic_json import write
    from scripts.wmrl_train_verified_actor import initialize_control_parameters
    from src.wmrl import rssm as M, causal_features as C, history_policy as HP, arrivals as A, graph as G, path_progress as PP
    from src.wmrl.policy_runtime import ResidualPolicy
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    migration = json.loads(a.migration.read_text()); wm = pickle.loads(a.model.read_bytes())
    if (migration['checkpoint_sha256'] != sha(a.model) or not migration['original_parameters_byte_equal']
            or not M.uses_path_following(wm['params'])):
        raise ValueError('Fixed full following model with unchanged learned weights required')
    runtime = a.pair/'controlled/runtime'
    files = [Path(__file__), a.model, a.migration, runtime/'rl_transitions.npz', runtime/'rl_contract.json',
        a.code/'scripts/wmrl_train_verified_actor.py', a.code/'scripts/wmrl_atomic_json.py',
        a.code/'src/control/conflict_gap_controller.py', *sorted((a.code/'src/wmrl').glob('*.py')),
        *[a.code/name for name in G.geometry_contract()['sha256']]]
    hashes = {str(p.resolve()): sha(p) for p in files}; a.output.mkdir(parents=True)
    result = dict(status='running', scope=__doc__, source_sha256=hashes, frames_completed=0, observations=0,
        actor_trained=False, actions_executed=False, joint_qualified=False, formal_acceptance_evaluated=False,
        synthetic_seed=87301, synthetic_mean_bias=[.1, -.08, .8],
        state_action_tolerance=dict(atol=1e-6, rtol=1e-7), history_tolerance=dict(atol=1e-7, rtol=1e-7),
        max_state_difference=0., max_progress_difference=0., max_history_difference=0., max_condition_difference=0.,
        max_action_difference=0., max_history_effect=0., max_following_condition_effect=0.,
        max_following_action_effect=0., gate_counts={'-1': 0, '0': 0, '1': 0})
    save = lambda: write(a.output/'runtime_verification.json', result)
    save()
    actor, _ = initialize_control_parameters(wm['params'], 87301)
    actor['actor_history1_w'][:] = .01; actor['a_mu_w'][:] = .01
    actor['a_mu_b'][:] = [.1, -.08, .8]
    no_history = {k: v for k, v in actor.items() if not k.startswith('actor_history')}
    path = a.output/'synthetic_diagnostic_policy.npz'
    M.export(path, wm, actor, dict(diagnostic_only=True, actor_trained=False, model_qualified=False,
                                 protocol=dict(action_interval_s=.4)))
    policy = ResidualPolicy(path, M.F, bilateral=True); engine = policy.recurrent
    with np.load(runtime/'rl_transitions.npz') as z:
        replay = {k: z[k] for k in ('tokens', 'mask', 'vid', 'controllable', 'lane', 'time')}
    if not np.allclose(np.diff(replay['time']), .4, rtol=0, atol=1e-4):
        raise ValueError('Recorded decision clock changed')
    raw = replay['tokens'].astype(np.float32); mask = replay['mask'].astype(np.float32)
    ctrl = replay['controllable'].astype(np.float32); ids = replay['vid']
    lookup = A.canonical_lane_lookup(json.loads((runtime/'rl_contract.json').read_text())['lane_ids'])
    lane = np.where(replay['lane'] >= 0, lookup[np.maximum(replay['lane'], 0)], -1)
    ledger = C.signed_trajectory_prefix_features(raw, mask, ids, ctrl, .4)
    progress = PP.trajectory(raw, mask, ids, .4)
    state = (np.zeros((1, M.N, M.H), np.float32), np.zeros((1, M.N, M.Z), np.float32))
    previous = np.zeros((1, M.N, 3), np.float32)
    prev_x = np.zeros((1, M.N, M.F), np.float32); prev_mask = np.zeros((1, M.N), np.float32)
    prev_ctrl = prev_mask.copy(); prev_vid = np.full((1, M.N), -1, np.int32)
    prev_lane = prev_vid.copy(); prev_progress = np.zeros((1, M.N, 2), np.float32)
    def maximum(name, left, right):
        result[name] = max(result[name], float(np.max(np.abs(left-right))))
    try:
        for t in range(len(raw)):
            x, m, c, li, pi = raw[t:t+1], mask[t:t+1], ctrl[t:t+1], lane[t:t+1], progress[t:t+1]
            history = np.zeros((1, M.N, 259), np.float32); rows = ledger['frame'] == t
            history[0, ledger['slot'][rows]] = ledger['history'][rows]
            state, _ = M.observe(wm['params'], state, previous, x, m, c, wm['mean'], wm['scale'],
                np.zeros((1, M.N, M.Z), np.float32), np, prev_vid=prev_vid, curr_vid=ids[t:t+1],
                prev_x=prev_x, prev_mask=prev_mask, prev_ctrl=prev_ctrl, prev_lane=prev_lane,
                prev_progress=prev_progress, progress=pi)
            condition = M.graph_conditioning(wm['params'], x, m, c, np, wm['modulator'], li, pi)
            normalized = HP.normalize(wm['params'], history, np)
            xn = M.normalized(x, m, wm['mean'], wm['scale'], np)
            context = dict(raw=x, mask=m, lane=li, progress=pi, cond=condition)
            expected = M.actor(actor, state, xn, c, np, history=normalized, **context)[0]
            actual = policy.mean(raw[t], mask[t], None, None, controllable=ctrl[t], vid=ids[t], lane=lane[t])
            if not all(np.isfinite(v).all() for v in (*state, *engine.state, condition, expected, actual)):
                raise ValueError('Nonfinite complete runtime state or action')
            for left, right in zip(engine.state, state):
                np.testing.assert_allclose(left, right, atol=1e-6, rtol=1e-7)
                maximum('max_state_difference', left, right)
            np.testing.assert_array_equal(engine.prev_progress, pi)
            np.testing.assert_allclose(engine.reward_history, history, atol=1e-7, rtol=1e-7)
            np.testing.assert_allclose(engine.last_cond, condition[0], atol=1e-6, rtol=1e-7)
            np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-7)
            if np.any((ctrl[t] > 0) & (raw[t, :, 12] < .5)):
                raise ValueError('Recorded controller gives authority to a non-ICV')
            np.testing.assert_array_equal(actual[ctrl[t] == 0], 0)
            no_history_action = M.actor(no_history, state, xn, c, np, **context)[0]
            old_condition = G.conditioning(x, m, c, np, wm['modulator'], li, lane_geometry=True)
            old_graph_action = M.actor(actor, state, xn, c, np, history=normalized,
                                       **(context | dict(cond=old_condition)))[0]
            maximum('max_history_difference', engine.reward_history, history)
            maximum('max_condition_difference', engine.last_cond, condition[0])
            maximum('max_action_difference', actual, expected)
            maximum('max_history_effect', expected, no_history_action)
            maximum('max_following_condition_effect', condition, old_condition)
            maximum('max_following_action_effect', expected, old_graph_action)
            # Both recurrent computations must receive the same actual applied
            # request. Feeding each its own rounded Actor output compares two
            # different closed-loop histories, not runtime implementation parity.
            previous = policy.executed(actual)[None]
            np.testing.assert_allclose(previous[0], policy.executed(expected), atol=1e-6, rtol=1e-7)
            policy.record_action(actual)
            np.testing.assert_array_equal(engine.previous, previous)
            for gate in (-1, 0, 1):
                result['gate_counts'][str(gate)] += int(np.sum((ctrl[t] > 0) & (previous[0, :, 2] == gate)))
            prev_x, prev_mask, prev_ctrl, prev_lane, prev_vid, prev_progress = x, m, c, li, ids[t:t+1], pi
            result.update(frames_completed=t+1, observations=result['observations']+int(mask[t].sum()))
            if (t+1) % 200 == 0:
                save()
        if (result['max_history_effect'] <= 1e-6 or result['max_following_condition_effect'] <= 1e-6
                or result['max_following_action_effect'] <= 1e-6 or result['gate_counts']['1'] == 0):
            raise ValueError('Synthetic Actor failed to exercise the full history/graph/executed-gate paths')
        if any(sha(p) != h for p, h in hashes.items()):
            raise ValueError('Frozen replay inputs changed')
        result.update(status='complete', synthetic_policy_sha256=sha(path)); save()
        print(json.dumps({k: v for k, v in result.items() if k != 'source_sha256'}))
    except BaseException as error:
        result.update(status='failed', error=repr(error)); save()
        raise


if __name__ == '__main__':
    main()
