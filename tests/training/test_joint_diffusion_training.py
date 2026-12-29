from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.training.joint_diffusion_training import (
    JOINT_LABEL_SEMANTICS,
    JOINT_PLAN_CONDITION_SCHEMA,
    _final_alpha_bar,
    _load_and_validate_joint_manifest,
    joint_diffusion_model_config,
)
from src.models.diffusion_jax import JOINT_TRAJECTORY_DENOISER


def _write_dataset(path: Path) -> dict:
    path.mkdir()
    samples = 4
    np.save(path / "trajectory.npy", np.zeros((samples, 25, 64, 4), np.float32))
    np.save(path / "rssm_latent.npy", np.zeros((samples, 1_536), np.float32))
    np.save(path / "phase_embedding.npy", np.zeros((samples, 128), np.float32))
    np.save(path / "agent_mask.npy", np.ones((samples, 64), np.float32))
    np.save(path / "agent_condition.npy", np.zeros((samples, 64, 27), np.float32))
    manifest = {
        "schema_version": "roadside_joint_plan_diffusion_dataset_v1_relative_trajectory_causal",
        "approved_for_joint_plan_trajectory_training": True,
        "causal_source_latent": True,
        "posterior_action_semantics": "previous_joint_action_t_minus_1",
        "current_joint_action_in_source_latent_count": 0,
        "control_plan_condition_schema": JOINT_PLAN_CONDITION_SCHEMA,
        "label_semantics": JOINT_LABEL_SEMANTICS,
        "stable_slot_identity_checked": True,
        "train_seeds": [7, 13, 21],
        "validation_seed": 42,
        "seed100_access_count": 0,
        "risk_calibration_requires_counterfactual_branches": True,
        "collision_labels": {
            "used_for_diffusion_noise_loss": False,
            "used_for_control_calibration": False,
            "sumo_collision_positive_count": 0,
        },
        "config": {
            "condition_dimension": 1_664,
            "horizon": 25,
            "maximum_agents": 64,
            "trajectory_dimensions": 4,
            "agent_condition_dimension": 27,
            "trajectory_position_semantics": "relative_to_current_agent_state",
        },
    }
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def test_joint_diffusion_config_is_derived_from_joint_dataset(tmp_path: Path) -> None:
    _write_dataset(tmp_path / "dataset")
    config = joint_diffusion_model_config(tmp_path / "dataset")
    assert config.condition_dimension == 1_664
    assert config.maximum_agents == 64
    assert config.agent_condition_dimension == 27
    assert config.trajectory_position_semantics == "relative_to_current_agent_state"
    assert config.denoiser_architecture == JOINT_TRAJECTORY_DENOISER
    assert _final_alpha_bar(config) < 0.05


def test_joint_diffusion_contract_rejects_current_action_leakage(
    tmp_path: Path,
) -> None:
    manifest = _write_dataset(tmp_path / "dataset")
    manifest["current_joint_action_in_source_latent_count"] = 1
    (tmp_path / "dataset/manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="contract mismatch"):
        _load_and_validate_joint_manifest(tmp_path / "dataset")


def test_joint_diffusion_contract_rejects_risk_label_reuse(tmp_path: Path) -> None:
    manifest = _write_dataset(tmp_path / "dataset")
    manifest["collision_labels"]["used_for_control_calibration"] = True
    (tmp_path / "dataset/manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="control_calibration"):
        _load_and_validate_joint_manifest(tmp_path / "dataset")


def test_joint_diffusion_schedule_rejects_non_gaussian_terminal_state(
    tmp_path: Path,
) -> None:
    _write_dataset(tmp_path / "dataset")
    with pytest.raises(ValueError, match="terminal state"):
        joint_diffusion_model_config(tmp_path / "dataset", beta_end=0.02)
