import numpy as np
import pytest

from src.wmrl.paired_rollout import ACTION, GATE, TARGET, RolloutBatches, shared_inactive_requests


def requests():
    # Slots are available in neither arm, left only, right only and both arms.
    masks = np.array([[[[0, 1, 0, 1]], [[0, 0, 1, 1]]]], dtype=np.float32)
    actions = (np.arange(16, dtype=np.float32).reshape(1, 2, 1, 4, 2) - 6) / 4
    gates = np.array([[[[2, 2, 1, 0]], [[1, 0, 2, 2]]]], dtype=np.int32)
    executed = np.where(masks[..., None], np.clip(actions, -1, 1), 0)
    sent = np.where(masks, gates, 0)
    return actions, gates, masks, executed, sent


def test_unused_requests_cannot_supply_an_arm_difference_and_real_commands_are_preserved():
    actions, gates, masks, executed, sent = requests()
    corrected, corrected_gate = shared_inactive_requests(actions, gates, masks, executed, sent)
    for bg in (0, 1):
        residual, gate = corrected[:, bg], corrected_gate[:, bg]
        for arm in (0,1):
            np.testing.assert_array_equal(residual[:, arm, :, 0], actions[:, bg, :, 0])
            np.testing.assert_array_equal(gate[:, arm, :, 0], gates[:, bg, :, 0])
        np.testing.assert_array_equal(residual[:, :, :, 1:], executed[:, :, :, 1:])
        np.testing.assert_array_equal(gate[:, :, :, 1:], sent[:, :, :, 1:])
        np.testing.assert_array_equal(np.where(masks[..., None], np.clip(residual, -1, 1), 0), executed)
        np.testing.assert_array_equal(np.where(masks, gate, 0), sent)
    reversed_inputs = (a[:, ::-1] for a in (actions, gates, masks, executed, sent))
    swapped, swapped_gate = shared_inactive_requests(*reversed_inputs)
    np.testing.assert_array_equal(swapped, corrected[:, ::-1, ::-1])
    np.testing.assert_array_equal(swapped_gate, corrected_gate[:, ::-1, ::-1])


def test_inconsistent_execution_and_nonbinary_authority_are_rejected():
    actions, gates, masks, executed, sent = requests()
    corrupt = executed.copy()
    corrupt[0, 1, 0, 1, 0] = .2
    with pytest.raises(ValueError, match='executed'):
        shared_inactive_requests(actions, gates, masks, corrupt, sent)
    masks[0, 1, 0, 1] = .5
    with pytest.raises(ValueError, match='binary'):
        shared_inactive_requests(actions, gates, masks, executed, sent)


def test_correction_preserves_scene_and_window_sampling_in_replay_batches():
    actions, gates, masks, executed, sent = requests()
    projected = shared_inactive_requests(actions, gates, masks, executed, sent)
    base_scenes, paired_scenes = [], []
    for n in (2, 3):
        root = np.zeros((n, 2, 8), np.float32)
        labels = n * 10 + np.arange(n, dtype=np.float32)
        rep = lambda x: np.repeat(x, n, axis=0)
        base_scenes.append((root, rep(actions), rep(gates), labels))
        paired_scenes.append((root, rep(projected[0]), rep(projected[1]), labels))
    raw = RolloutBatches(base_scenes, np.random.default_rng(92))
    paired = RolloutBatches(paired_scenes, np.random.default_rng(92), np.random.default_rng(93))
    batch = {'reward':np.ones((16, 4), dtype=np.float32)}
    observed_backgrounds = set()
    for _ in range(3):
        old, fixed = raw.attach(batch), paired.attach(batch)
        np.testing.assert_array_equal(old[TARGET], fixed[TARGET])
        assert old[ACTION].shape == fixed[ACTION].shape and old[GATE].shape == fixed[GATE].shape
        np.testing.assert_array_equal(fixed[ACTION][:, -1, 0, 0], fixed[ACTION][:, -1, 1, 0])
        np.testing.assert_array_equal(fixed[GATE][:, -1, 0, 0], fixed[GATE][:, -1, 1, 0])
        observed_backgrounds.update(fixed[GATE][:, -1, 0, 0].tolist())
    assert observed_backgrounds == {1, 2}
