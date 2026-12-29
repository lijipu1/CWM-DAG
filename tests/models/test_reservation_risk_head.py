from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.models.reservation_risk_head import (
    ReservationRiskHeadConfig,
    ReservationRiskHeadTrainer,
)


def test_plan_engineered_mode_masks_only_rssm_latent() -> None:
    config = ReservationRiskHeadConfig(
        latent_dimension=2,
        plan_dimension=3,
        maximum_agents=2,
        agent_condition_dimension=1,
        hidden_dimensions=(4,),
        input_feature_mode="plan_engineered",
    )
    trainer = ReservationRiskHeadTrainer(config)
    features = np.ones((1, config.input_dimension), np.float32)

    prepared = trainer._prepare_features(features)

    assert prepared[0, :2].tolist() == [0.0, 0.0]
    assert np.all(prepared[0, 2:] == 1.0)
    assert np.all(features == 1.0)


def test_feature_mode_round_trips_in_checkpoint(tmp_path: Path) -> None:
    config = ReservationRiskHeadConfig(
        latent_dimension=2,
        plan_dimension=3,
        maximum_agents=2,
        agent_condition_dimension=1,
        hidden_dimensions=(4,),
    )
    trainer = ReservationRiskHeadTrainer(config)
    trainer.set_input_feature_mode("plan_engineered")
    trainer.save_checkpoint(tmp_path, dependencies={})

    restored = ReservationRiskHeadTrainer.restore(tmp_path)

    assert restored.config.input_feature_mode == "plan_engineered"


def test_invalid_feature_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="input feature mode"):
        ReservationRiskHeadConfig(input_feature_mode="latent_only")


def test_pairwise_ranking_objective_is_finite() -> None:
    config = ReservationRiskHeadConfig(
        latent_dimension=2,
        plan_dimension=3,
        maximum_agents=2,
        agent_condition_dimension=1,
        hidden_dimensions=(4,),
    )
    trainer = ReservationRiskHeadTrainer(config)
    trainer.set_ranking_objective(weight=1.0, margin=1.0)
    features = np.zeros((4, config.input_dimension), np.float32)
    features[:, -1] = np.asarray([0.0, 1.0, 2.0, 3.0], np.float32)

    metrics = trainer.update(
        features,
        np.asarray([0.0, 0.0, 1.0, 1.0], np.float32),
    )

    assert np.isfinite(metrics["ranking_loss"])
    assert metrics["ranking_loss"] > 0.0


def test_invalid_ranking_objective_is_rejected() -> None:
    with pytest.raises(ValueError, match="ranking loss"):
        ReservationRiskHeadConfig(ranking_loss_weight=-1.0)
