from __future__ import annotations

import numpy as np
import pytest

from src.models.diffusion_dataset import load_diffusion_dataset
from src.models.diffusion_jax import JAXDiffusionConfig


def _write_dataset(path, seeds=(7, 13, 21, 42)) -> None:
    count = len(seeds)
    np.savez(
        path,
        trajectory=np.zeros((count, 3, 2, 4), dtype=np.float32),
        rssm_latent=np.zeros((count, 8), dtype=np.float32),
        phase_embedding=np.zeros((count, 4), dtype=np.float32),
        agent_mask=np.ones((count, 2), dtype=np.float32),
        seed=np.asarray(seeds, dtype=np.int32),
    )


def _config() -> JAXDiffusionConfig:
    return JAXDiffusionConfig(
        condition_dimension=12,
        horizon=3,
        maximum_agents=2,
        trajectory_dimensions=4,
        hidden_dimensions=(8,),
        time_embedding_dimension=8,
        diffusion_steps=4,
    )


def test_diffusion_dataset_enforces_train_and_validation_boundary(tmp_path) -> None:
    path = tmp_path / "dataset.npz"
    _write_dataset(path)
    dataset = load_diffusion_dataset(path, _config())
    assert dataset.seed[dataset.train_indices].tolist() == [7, 13, 21]
    assert dataset.seed[dataset.validation_indices].tolist() == [42]
    assert dataset.batch([0, 1]).condition.shape == (2, 12)
    assert dataset.audit()["seed100_access_count"] == 0
    assert dataset.audit()["approved_for_candidate_phase_risk_training"] is False


def test_diffusion_dataset_rejects_seed100(tmp_path) -> None:
    path = tmp_path / "dataset.npz"
    _write_dataset(path, seeds=(7, 13, 42, 100))
    with pytest.raises(RuntimeError, match="seed100"):
        load_diffusion_dataset(path, _config())


def test_diffusion_dataset_rejects_shape_mismatch(tmp_path) -> None:
    path = tmp_path / "dataset.npz"
    _write_dataset(path)
    with pytest.raises(ValueError, match="trajectory shape"):
        load_diffusion_dataset(path, JAXDiffusionConfig(condition_dimension=12, horizon=4, maximum_agents=2))


def test_diffusion_dataset_loads_temporal_agent_mask(tmp_path) -> None:
    path = tmp_path / "dataset.npz"
    _write_dataset(path)
    dataset = load_diffusion_dataset(path, _config())
    assert dataset.trajectory_mask.shape == (4, 3, 2)
