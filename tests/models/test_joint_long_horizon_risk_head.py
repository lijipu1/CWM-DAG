from __future__ import annotations

from pathlib import Path

import numpy as np

from src.models.joint_long_horizon_risk_head import (
    JointLongHorizonRiskConfig,
    JointLongHorizonRiskTrainer,
)


def _config() -> JointLongHorizonRiskConfig:
    return JointLongHorizonRiskConfig(
        latent_dimension=2,
        plan_dimension=3,
        maximum_agents=2,
        agent_condition_dimension=1,
        hidden_dimensions=(16,),
        pet_ranking_loss_weight=1.0,
    )


def test_joint_long_horizon_risk_update_and_restore(tmp_path: Path) -> None:
    config = _config()
    trainer = JointLongHorizonRiskTrainer(config, seed=7)
    rng = np.random.default_rng(7)
    classification = rng.normal(size=(8, config.input_dimension)).astype(np.float32)
    target = np.asarray([0, 1, 0, 1, 0, 1, 0, 1], np.float32)
    riskier = rng.normal(size=(4, config.input_dimension)).astype(np.float32)
    safer = riskier.copy()
    riskier[:, -1] += 1.0

    metrics = trainer.update(
        classification,
        target,
        riskier,
        safer,
        np.ones(4, np.float32),
    )
    trainer.save_checkpoint(tmp_path, dependencies={"seed100_access_count": 0})
    restored = JointLongHorizonRiskTrainer.restore(tmp_path)

    assert metrics["pet_ranking_loss"] > 0.0
    assert metrics["gradient_norm"] > 0.0
    np.testing.assert_array_equal(
        trainer.predict(classification),
        restored.predict(classification),
    )
    assert restored.global_step == 1


def test_pet_ranking_gradient_learns_lower_pet_as_higher_risk() -> None:
    config = _config()
    trainer = JointLongHorizonRiskTrainer(config, seed=13)
    classification = np.zeros((4, config.input_dimension), np.float32)
    target = np.asarray([0, 1, 0, 1], np.float32)
    safer = np.zeros((8, config.input_dimension), np.float32)
    riskier = safer.copy()
    riskier[:, config.latent_dimension] = 1.0
    initial_margin = float(
        np.mean(
            trainer.predict_pet_logits(riskier)
            - trainer.predict_pet_logits(safer)
        )
    )

    for _ in range(40):
        trainer.update(
            classification,
            target,
            riskier,
            safer,
            np.ones(8, np.float32),
        )
    final_margin = float(
        np.mean(
            trainer.predict_pet_logits(riskier)
            - trainer.predict_pet_logits(safer)
        )
    )

    assert final_margin > initial_margin


def test_feature_normalization_roundtrips_with_dual_heads(tmp_path: Path) -> None:
    config = _config()
    trainer = JointLongHorizonRiskTrainer(config, seed=21)
    rng = np.random.default_rng(21)
    features = rng.normal(size=(12, config.input_dimension)).astype(np.float32)
    trainer.set_feature_normalization(features[:8], features[4:])
    trainer.save_checkpoint(tmp_path, dependencies={"gradient_seeds": [7, 13]})
    restored = JointLongHorizonRiskTrainer.restore(tmp_path)

    np.testing.assert_array_equal(
        trainer.predict(features), restored.predict(features)
    )
    np.testing.assert_array_equal(
        trainer.predict_pet_logits(features), restored.predict_pet_logits(features)
    )
    assert restored.normalization_fitted
