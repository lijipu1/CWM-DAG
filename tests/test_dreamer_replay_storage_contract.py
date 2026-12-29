import copy
import json
from hashlib import sha256

import numpy as np
import pytest

from scripts.wmrl_train_dreamer_joint import training_replay_records, verified_training_replays
from src.wmrl.replay_storage_contract import COMPACT, DENSE, resolve_history_storage, resolve_replay_read_workers


@pytest.mark.parametrize('old', [False, True])
@pytest.mark.parametrize('requested', [None, False, True])
def test_storage_inheritance_and_explicit_new_segment_choice(old, requested):
    previous = dict(compact_history_replay=old, replay_storage_contract=COMPACT if old else DENSE,
                    parent_joint_updates=136704, initial_stage=2, initial_stage_episodes=72,
                    qualification_since_episode=170, initial_replay=['all_previous_episodes'])
    before = copy.deepcopy(previous)
    chosen = old if requested is None else requested
    result = resolve_history_storage(requested, previous)
    assert result == dict(compact_history_replay=chosen, replay_storage_contract=COMPACT if chosen else DENSE)
    assert previous == before
    assert not set(result) & {'initial_replay', 'parent_joint_updates', 'initial_stage_episodes', 'qualification_since_episode'}
    if chosen == old:
        assert resolve_history_storage(requested, previous, resume=True) == result
    else:
        with pytest.raises(ValueError, match='new inherited run'):
            resolve_history_storage(requested, previous, resume=True)


def test_legacy_dense_parent_remains_compatible_but_unknown_contracts_fail():
    assert resolve_history_storage(None, {}) == dict(compact_history_replay=False, replay_storage_contract=DENSE)
    assert resolve_history_storage(True, {})['replay_storage_contract'] == COMPACT
    for previous in ({'compact_history_replay': True},
                     {'compact_history_replay': False, 'replay_storage_contract': COMPACT},
                     {'replay_storage_contract': 'quantized'},
                     {'compact_history_replay': 'false'}, {'compact_history_replay': 0}):
        with pytest.raises(ValueError):
            resolve_history_storage(None, previous)
    for requested in (0, 1, 'true', [], {}):
        with pytest.raises(ValueError):
            resolve_history_storage(requested, {})


def test_reader_count_defaults_and_frozen_resumes():
    assert resolve_replay_read_workers(None, {}) == 1
    assert resolve_replay_read_workers(4, {}) == 4
    assert resolve_replay_read_workers(None, {'replay_read_workers': 4}, resume=True) == 4
    with pytest.raises(ValueError, match='new inherited run'):
        resolve_replay_read_workers(1, {'replay_read_workers': 4}, resume=True)
    for invalid in [0, -2, True, '4']:
        with pytest.raises(ValueError):
            resolve_replay_read_workers(invalid, {})


@pytest.mark.parametrize('compact', [False, True])
def test_concurrent_reads_keep_order_bits_and_authority_checks(tmp_path, compact):
    paths = []
    fields = {'history', 'control'}
    control = np.array([[0., 1.]], dtype=np.float32)
    history = np.zeros((1, 2, 3), np.float32)
    executed = np.zeros((1, 2, 2), np.float32)
    gate = np.zeros((1, 2), np.int32)
    for i in (4, 1, 6, 2, 0):
        path = tmp_path / f'{i}.npz'
        history[0, 1] = [-0., np.nan, i]
        np.savez_compressed(path, control=control, history=history, executed_residual=executed, executed_gate=gate)
        path.with_suffix('.json').write_text(json.dumps(dict(seed=1001+i, mode='train', complete_pair=True, hdv_action_slots=0)))
        paths.append(path)
    reference = list(training_replay_records(paths, fields, compact, 'receding_v2'))
    concurrent = list(training_replay_records(iter(paths), fields, compact, 'receding_v2', 4))
    identities = [identity for _, _, identity in reference]
    audit = [dict(path=str(path), sha256=sha256(path.read_bytes()).hexdigest()) for path in paths]
    assert verified_training_replays(paths, identities) == verified_training_replays(paths, identities, 4) == audit
    for path, (a, meta_a, id_a), (b, meta_b, id_b) in zip(paths, reference, concurrent, strict=True):
        assert meta_a == meta_b == json.loads(path.with_suffix('.json').read_text())
        assert id_a == id_b == str(path.resolve()) + ':' + sha256(path.read_bytes()).hexdigest()
        for key in fields:
            assert a[key][:].tobytes() == b[key][:].tobytes()
    executed[0, 0, 1] = 1.
    np.savez_compressed(paths[1], control=control, history=history, executed_residual=executed, executed_gate=gate)
    with pytest.raises(ValueError, match='authority mask'):
        list(training_replay_records(paths, fields, compact, 'receding_v2', 4))


def test_replaced_replay_cannot_be_attributed_to_the_old_observations(tmp_path, monkeypatch):
    path = tmp_path / 'case:one.npz'
    replacement = tmp_path / 'replacement.npz'
    fields = {'control', 'history'}
    for file, speed in [(path, 1.0), (replacement, 2.0)]:
        np.savez_compressed(file, control=np.ones((1, 1)), history=np.array([speed]),
                            executed_residual=np.zeros((1, 1, 2)), executed_gate=np.zeros((1, 1)))
    path.with_suffix('.json').write_text(json.dumps(dict(seed=1001, mode='train', complete_pair=True,
                                                        hdv_action_slots=0)))
    original_sha = sha256(path.read_bytes()).hexdigest()
    load = np.load

    def replace_after_open(*args, **kwargs):
        archive = load(*args, **kwargs)
        replacement.replace(path)
        return archive

    monkeypatch.setattr(np, 'load', replace_after_open)
    [(episode, _, identity)] = training_replay_records([path], fields, False, 'receding_v2')
    assert episode['history'].tolist() == [1.0]
    assert identity == str(path.resolve()) + ':' + original_sha
    with pytest.raises(ValueError, match='Replay changed during joint training'):
        verified_training_replays([path], [identity])


def test_identical_replay_bytes_keep_distinct_posteriors_after_relocation(tmp_path):
    from src.wmrl.dreamer_traffic import ReplayContext
    from src.wmrl.replay_storage_contract import RECORDED_REPLAY_PATH, replay_identity_inputs

    paths = [tmp_path / n / 'replay.npz' for n in ('first', 'second')]
    for path in paths:
        path.parent.mkdir()
        path.with_suffix('.json').write_text(json.dumps(dict(seed=1001, mode='train', complete_pair=True,
                                                             hdv_action_slots=0)))
    fields = {'control', 'reward', 'dyn/state'}
    np.savez_compressed(paths[0], control=np.ones((3,1)), reward=np.zeros(3),
        executed_residual=np.zeros((3,1,2)), executed_gate=np.zeros((3,1)),
        **{'dyn/state':np.zeros((3,2),np.float32)})
    paths[1].write_bytes(paths[0].read_bytes())
    original = list(training_replay_records(paths, fields, False, 'receding_v2'))
    ids = [identity for _, _, identity in original]
    reference = ReplayContext([e for e, _, _ in original], ids)
    for i, data in enumerate(reference.episodes):
        data['dyn/state'][:] = i + 1
    cache = tmp_path / 'context'
    reference.save(cache)
    audit = verified_training_replays(paths, ids)
    pins = replay_identity_inputs(dict(replay_identity_contract=RECORDED_REPLAY_PATH, initial_replay=audit))
    blob = tmp_path / 'verified-bytes'
    paths[0].rename(blob)
    paths[1].unlink()
    for p in paths:
        p.symlink_to(blob)
    restored = list(training_replay_records(paths, fields, False, 'receding_v2', 2, identity_inputs=pins))
    assert [identity for _, _, identity in restored] == ids
    assert verified_training_replays(paths, ids, 2, identity_inputs=pins) == audit
    context = ReplayContext([e for e, _, _ in restored], ids, cache)
    assert context.restored == 2
    for new, old in zip(context.episodes, reference.episodes):
        np.testing.assert_array_equal(new['stepid'], old['stepid'])
        np.testing.assert_array_equal(new['dyn/state'], old['dyn/state'])
    with pytest.raises(ValueError, match='Replay changed'):
        verified_training_replays(paths, ids)
    blob.write_bytes(b'damaged')
    with pytest.raises(ValueError, match='hash mismatch'):
        list(training_replay_records(paths, fields, False, 'receding_v2', identity_inputs=pins))
    with pytest.raises(ValueError, match='hash mismatch'):
        verified_training_replays(paths, ids, identity_inputs=pins)
