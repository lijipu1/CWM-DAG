from __future__ import annotations

import numpy as np
import pytest

from src.agents.roadside.actor_critic import RoadsideValueSupport
from src.agents.roadside.reservation_actor_critic import (
    ReservationActorCriticBatch,
    ReservationActorCriticConfig,
    ReservationActorCriticTrainer,
)


def _trainer() -> ReservationActorCriticTrainer:
    return ReservationActorCriticTrainer(
        ReservationActorCriticConfig(
            latent_dimension=8,
            hidden_dimensions=(16, 16),
        ),
        RoadsideValueSupport(-4.0, 4.0),
        seed=7,
    )


def _batch() -> ReservationActorCriticBatch:
    rng = np.random.default_rng(11)
    mask = np.asarray([[1, 1, 0, 0], [1, 0, 1, 1], [1, 1, 1, 1]], np.float32)
    selected = np.asarray(
        [[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]], np.float32
    )
    return ReservationActorCriticBatch(
        rng.normal(size=(3, 8)).astype(np.float32),
        np.zeros((3, 8), np.float32),
        rng.uniform(size=(3, 4, 16)).astype(np.float32),
        mask,
        selected,
        np.asarray([-2.0, 1.0, 0.5], np.float32),
        np.asarray([1.0, -0.5, 0.25], np.float32),
    )


def test_reservation_actor_scores_variable_candidates_and_respects_mask() -> None:
    trainer = _trainer()
    before = trainer.outputs(_batch())
    metrics = trainer.update(_batch())
    after = trainer.outputs(_batch())

    assert before["actor_logits"].shape == (3, 4)
    assert metrics["actor_update_norm"] > 0.0
    assert metrics["value_update_norm"] > 0.0
    assert metrics["illegal_action_probability"] == 0.0
    assert np.all(before["action_probability"][_batch().action_mask == 0] == 0.0)
    assert np.isfinite(after["raw_value_prediction"]).all()


def test_reservation_actor_checkpoint_is_distinct_and_restorable(tmp_path) -> None:
    trainer = _trainer()
    trainer.update(_batch())
    before = trainer.outputs(_batch())
    manifest = trainer.save_checkpoint(tmp_path, dependencies={"world_model": "abc"})

    assert manifest["schema_version"] == "roadside_reservation_actor_value_stack_v1"
    restored = ReservationActorCriticTrainer.restore(
        tmp_path, expected_support=RoadsideValueSupport(-4.0, 4.0)
    )
    assert restored.global_step == 1
    for key in before:
        np.testing.assert_array_equal(before[key], restored.outputs(_batch())[key])


def test_reservation_actor_rejects_illegal_behavior_action() -> None:
    trainer = _trainer()
    batch = list(_batch())
    selected = np.asarray(batch[4]).copy()
    selected[0] = [0, 0, 1, 0]
    batch[4] = selected

    with pytest.raises(ValueError, match="illegal"):
        trainer.update(ReservationActorCriticBatch(*batch))
