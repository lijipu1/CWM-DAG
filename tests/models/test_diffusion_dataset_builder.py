from pathlib import Path

import numpy as np

from src.models.diffusion_dataset import load_diffusion_dataset
from src.models.diffusion_dataset import RESERVATION_CAUSAL_SCHEMA
from src.models.diffusion_dataset_builder import DATASET_SCHEMA, encode_phase_embedding
from src.models.diffusion_jax import JAXDiffusionConfig


def test_phase_embedding_is_deterministic_and_encodes_movements() -> None:
    phase = {"phase_id": "phase_test", "movement_ids": ["E_S", "N_R"]}
    first = encode_phase_embedding(
        "phase_test", phase, phase_index=5, phase_count=112, dimension=64
    )
    second = encode_phase_embedding(
        "phase_test", phase, phase_index=5, phase_count=112, dimension=64
    )
    np.testing.assert_array_equal(first, second)
    assert first.shape == (64,)
    assert first[1] == 1.0
    assert first[11] == 1.0


def test_directory_dataset_is_memory_mappable_and_split_safe(tmp_path: Path) -> None:
    count, horizon, agents = 4, 3, 2
    arrays = {
        "trajectory": np.zeros((count, horizon, agents, 4), np.float32),
        "rssm_latent": np.zeros((count, 8), np.float32),
        "phase_embedding": np.zeros((count, 4), np.float32),
        "agent_mask": np.ones((count, agents), np.float32),
        "trajectory_mask": np.ones((count, horizon, agents), np.float32),
        "seed": np.asarray([7, 13, 21, 42], np.int32),
    }
    for key, value in arrays.items():
        np.save(tmp_path / f"{key}.npy", value)
    (tmp_path / "manifest.json").write_text(
        '{"schema_version":"' + DATASET_SCHEMA + '"}', encoding="utf-8"
    )
    config = JAXDiffusionConfig(
        condition_dimension=12,
        horizon=horizon,
        maximum_agents=agents,
        hidden_dimensions=(8,),
        time_embedding_dimension=8,
        diffusion_steps=4,
    )
    dataset = load_diffusion_dataset(tmp_path, config)
    assert dataset.audit()["train_sample_count"] == 3
    assert dataset.audit()["validation_sample_count"] == 1
    assert dataset.audit()["approved_for_candidate_phase_risk_training"] is False


def test_reservation_dataset_requires_causal_plan_contract(tmp_path: Path) -> None:
    count, horizon, agents = 4, 3, 2
    arrays = {
        "trajectory": np.zeros((count, horizon, agents, 4), np.float32),
        "rssm_latent": np.zeros((count, 8), np.float32),
        "phase_embedding": np.zeros((count, 64), np.float32),
        "agent_mask": np.ones((count, agents), np.float32),
        "trajectory_mask": np.ones((count, horizon, agents), np.float32),
        "seed": np.asarray([7, 13, 21, 42], np.int32),
    }
    for key, value in arrays.items():
        np.save(tmp_path / f"{key}.npy", value)
    manifest = {
        "schema_version": RESERVATION_CAUSAL_SCHEMA,
        "causal_source_latent": True,
        "posterior_action_semantics": "previous_phase_action_t_minus_1",
        "current_reservation_action_in_source_latent_count": 0,
        "approved_for_reservation_plan_risk_training": True,
        "control_plan_condition_schema": (
            "reservation_movement_time_buckets_plus_plan_features_v1_64d"
        ),
    }
    import json

    (tmp_path / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    config = JAXDiffusionConfig(
        condition_dimension=72,
        horizon=horizon,
        maximum_agents=agents,
        hidden_dimensions=(8,),
        time_embedding_dimension=8,
        diffusion_steps=4,
    )
    dataset = load_diffusion_dataset(tmp_path, config)
    audit = dataset.audit()
    assert audit["approved_for_candidate_phase_risk_training"] is True
    assert "reservation_movement_time_buckets" in audit[
        "control_plan_condition_schema"
    ]

    manifest["current_reservation_action_in_source_latent_count"] = 1
    (tmp_path / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    import pytest

    with pytest.raises(ValueError, match="integrity gate"):
        load_diffusion_dataset(tmp_path, config)
