import numpy as np
import pytest

from src.wmrl.replay_storage import LosslessHistory, storage_summary
from src.wmrl.dreamer_traffic import ReplayContext


def assert_bits(left, right):
    assert left.dtype == right.dtype and left.shape == right.shape
    np.testing.assert_array_equal(left.view(np.uint32), right.view(np.uint32))


@pytest.mark.parametrize('dense', [False, True])
def test_every_float_bit_and_time_slice_survives(dense):
    data = np.zeros((17, 96, 259), np.float32)
    if dense:
        data[:] = np.random.default_rng(2).normal(size=data.shape)
    # Include subnormal values, signed zeros, infinities and distinct NaN payloads.
    data.view(np.uint32)[[0, 2, 7, 9, 16], 4, :2] = np.array([
        [0x80000000, 1], [0x7f800000, 0xff800000], [0x7fc00001, 0x7fc00002],
        [0xffc00042, 0x80000001], [0x3f800000, 0xbf800000]], np.uint32)
    stored = LosslessHistory(data)
    assert stored.shape == data.shape and len(stored) == len(data)
    assert stored.storage == ('dense_fallback' if dense else 'lossless_rows')
    assert stored.stored_nbytes <= data.nbytes
    for key in (slice(None), slice(0, 1), slice(16, 18), slice(-10, -2), slice(5, 2),
                slice(50, 90), slice(-90, -50), slice(None, None, -1), slice(16, 0, -3),
                slice(1, 15, 2), slice(0, 0, -1), 0, -1, np.int64(7)):
        assert_bits(stored[key], data[key])
    # Both returned windows and caller-owned input can change without corrupting storage.
    expected = data.copy()
    data[:] = 7
    window = stored[:]
    window[:] = 5
    assert_bits(stored[:], expected)
    for bad in (17, -18):
        with pytest.raises(IndexError):
            stored[bad]
    for bad in (True, np.bool_(False), [1, 2], (slice(None), 0)):
        with pytest.raises(TypeError):
            stored[bad]
    with pytest.raises(ValueError):
        stored[::0]
    with pytest.raises(TypeError, match='explicit history time slice'):
        np.asarray(stored)


def test_restore_reads_each_compressed_posterior_once(tmp_path, monkeypatch):
    reward = np.zeros(5, np.float32)
    values = np.arange(15, dtype=np.float32).reshape(5, 3)
    episode = {'reward': reward, 'dyn/deter': values}
    identities = ['observed episode']
    ReplayContext([episode], identities).save(tmp_path / 'cache')
    archive_path, = (tmp_path / 'cache').glob('*.npz')
    with np.load(archive_path) as archive:
        archive_type = type(archive)
    original = archive_type.__getitem__
    reads = []

    def count_member_read(archive, key):
        reads.append(key)
        return original(archive, key)

    monkeypatch.setattr(archive_type, '__getitem__', count_member_read)
    fresh = {'reward': reward.copy(), 'dyn/deter': np.zeros_like(values)}
    restored = ReplayContext([fresh], identities, tmp_path / 'cache')
    assert restored.restored == 1
    assert sorted(reads) == ['dyn/deter', 'stepid']
    np.testing.assert_array_equal(fresh['dyn/deter'], values)
    with pytest.raises(AssertionError):
        wrong_shape = {'reward': reward.copy(), 'dyn/deter': np.zeros((5, 2), np.float32)}
        ReplayContext([wrong_shape], identities, tmp_path / 'cache')


def test_empty_and_noncontiguous_input_and_invalid_dtypes():
    empty = np.zeros((0, 96, 259), np.float32)
    assert_bits(LosslessHistory(empty)[:], empty)
    original = np.arange(10*3*7, dtype=np.float32).reshape(10, 3, 7)[::-2, :, ::2]
    assert_bits(LosslessHistory(original)[:], original)
    with pytest.raises(TypeError):
        LosslessHistory(np.zeros((2, 96, 259), np.float64))
    for bad in ((2, 96), (3, 0, 259), (3, 96, 0)):
        with pytest.raises(ValueError):
            LosslessHistory(np.zeros(bad, np.float32))


@pytest.mark.parametrize('weighted', [False, True])
def test_sampling_rng_posterior_refresh_and_restart_are_identical(tmp_path, weighted):
    rng = np.random.default_rng(19)
    originals = []
    for n in (3, 11, 27):
        history = np.zeros((n, 96, 259), np.float32)
        history[:, [2, 7]] = rng.normal(size=(n, 2, 259))
        history.view(np.uint32)[-1, 90, 0] = 0x80000000
        originals.append(dict(history=history, reward=rng.normal(size=n).astype(np.float32),
                              **{'dyn/deter': rng.normal(size=(n, 8)).astype(np.float32)},
                              is_first=np.arange(n) == 0))

    def episodes(compact):
        rows = [{k: v.copy() for k, v in e.items()} for e in originals]
        if compact:
            for e in rows:
                e['history'] = LosslessHistory(e['history'])
        return rows

    weights = [0.1, 0.2, 0.7] if weighted else None
    identities = ['short', 'eleven', 'twenty-seven']
    contexts = [ReplayContext(episodes(c), identities, episode_weights=weights) for c in (False, True)]
    streams = [np.random.default_rng(123) for _ in contexts]
    for _ in range(13):
        batches = [c.sample(4, 8, r) for c, r in zip(contexts, streams)]
        assert streams[0].bit_generator.state == streams[1].bit_generator.state
        for k in batches[0]:
            assert batches[0][k].tobytes() == batches[1][k].tobytes(), k
        refresh = dict(replay={'stepid': batches[0]['stepid'][:, 1:],
                              'dyn/deter': rng.normal(size=(4, 8, 8)).astype(np.float32)})
        for c in contexts:
            c.update(refresh)
    assert contexts[0].refreshed == contexts[1].refreshed == 13*4*8
    for i, c in enumerate(contexts):
        c.save(tmp_path / str(i), workers=(1, 4)[i])
    for saved in (tmp_path / '0').glob('*.npz'):
        assert saved.read_bytes() == (tmp_path / '1' / saved.name).read_bytes()
    restored = [ReplayContext(episodes(c), identities, tmp_path / str(i), weights)
                for i, c in enumerate((False, True))]
    assert all(c.restored == 3 for c in restored)
    for ea, eb in zip(restored[0].episodes, restored[1].episodes):
        for k in ea:
            assert ea[k][:].tobytes() == eb[k][:].tobytes(), k
    stats = storage_summary(restored[1].episodes)
    assert stats['sparse_episodes'] == 3
    assert stats['stored_history_bytes'] < stats['logical_history_bytes'] * .04
