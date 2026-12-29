import numpy as np
import pytest

from src.agents.roadside.actor_critic import (
    RoadsideActorCriticBatch,
    RoadsideActorCriticConfig,
    RoadsideActorCriticTrainer,
    RoadsideValueSupport,
)


def _trainer() -> RoadsideActorCriticTrainer:
    return RoadsideActorCriticTrainer(
        RoadsideActorCriticConfig(
            latent_dimension=8,
            action_dimension=4,
            hidden_dimensions=(16, 16),
        ),
        RoadsideValueSupport(-4.0, 4.0),
        phase_ids=("clearance", "a", "b", "c"),
        seed=7,
    )


def _batch() -> RoadsideActorCriticBatch:
    rng = np.random.default_rng(3)
    mask = np.asarray([[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 1, 1]], np.float32)
    action = np.asarray([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]], np.float32)
    return RoadsideActorCriticBatch(
        rng.normal(size=(3, 8)).astype(np.float32),
        np.zeros((3, 8), np.float32),
        mask,
        action,
        np.asarray([-2.0, 1.0, 0.5], np.float32),
        np.asarray([1.0, -0.5, 0.25], np.float32),
    )


def test_roadside_actor_value_update_respects_action_mask() -> None:
    trainer = _trainer()
    before = trainer.outputs(_batch())
    metrics = trainer.update(_batch())
    after = trainer.outputs(_batch())
    assert metrics["actor_update_norm"] > 0.0
    assert metrics["value_update_norm"] > 0.0
    assert metrics["illegal_action_probability"] == 0.0
    assert np.all(before["action_probability"][_batch().action_mask == 0] == 0.0)
    assert np.isfinite(after["raw_value_prediction"]).all()


def test_roadside_actor_checkpoint_restores_all_state_and_support(tmp_path) -> None:
    trainer = _trainer()
    trainer.update(_batch())
    before = trainer.outputs(_batch())
    trainer.save_checkpoint(tmp_path, dependencies={"world_model": "abc"})
    restored = RoadsideActorCriticTrainer.restore(
        tmp_path,
        expected_support=RoadsideValueSupport(-4.0, 4.0),
        expected_phase_ids=("clearance", "a", "b", "c"),
    )
    assert restored.global_step == 1
    for key in before:
        np.testing.assert_array_equal(before[key], restored.outputs(_batch())[key])


def test_roadside_actor_checkpoint_rejects_support_mismatch(tmp_path) -> None:
    trainer = _trainer()
    trainer.save_checkpoint(tmp_path, dependencies={})
    with pytest.raises(ValueError, match="support metadata"):
        RoadsideActorCriticTrainer.restore(
            tmp_path,
            expected_support=RoadsideValueSupport(-3.0, 3.0),
            expected_phase_ids=("clearance", "a", "b", "c"),
        )
