from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src.models.diffusion_dataset import (
    JOINT_PLAN_RELATIVE_TRAJECTORY_SCHEMA,
    JOINT_PLAN_RESIDUAL_TRAJECTORY_SCHEMA,
    JOINT_PLAN_STANDARDIZED_RESIDUAL_TRAJECTORY_SCHEMA,
    JOINT_STATE_ONLY_STANDARDIZED_RESIDUAL_TRAJECTORY_SCHEMA,
)
from src.models.diffusion_jax import (
    JOINT_TRAJECTORY_DENOISER,
    JAXDiffusionConfig,
)
from src.models.joint_residual_diffusion_dataset_builder import (
    JOINT_RESIDUAL_LABEL_SEMANTICS,
    JOINT_STANDARDIZED_RESIDUAL_LABEL_SEMANTICS,
    JOINT_STATE_ONLY_STANDARDIZED_RESIDUAL_LABEL_SEMANTICS,
)
from src.training.diffusion_training import (
    DiffusionOfflineTrainingConfig,
    train_diffusion_full_offline,
)


JOINT_DIFFUSION_TRAINING_SCHEMA = (
    "roadside_joint_multi_agent_trajectory_diffusion_training_v1"
)
JOINT_PLAN_CONDITION_SCHEMA = (
    "joint_plan_v1_128d_plus_stable_agent_plan_v1_27d"
)
JOINT_LABEL_SEMANTICS = (
    "same_episode_sumo_executed_joint_plan_future_multi_agent_trajectory"
)
JOINT_COUNTERFACTUAL_LABEL_SEMANTICS = (
    "same_state_sumo_counterfactual_plus_executed_joint_plan_future_"
    "multi_agent_trajectory"
)


def joint_diffusion_model_config(
    dataset_dir: Path,
    *,
    hidden_dimensions: tuple[int, ...] = (256, 256, 256),
    time_embedding_dimension: int = 32,
    diffusion_steps: int = 20,
    beta_start: float = 1.0e-4,
    beta_end: float = 0.4,
    learning_rate: float = 1.0e-4,
    gradient_clip: float = 100.0,
    denoiser_architecture: str = JOINT_TRAJECTORY_DENOISER,
    paired_effect_loss_weight: float = 0.0,
    paired_effect_diffusion_step: int = 0,
) -> JAXDiffusionConfig:
    """Build the joint model only from a validated dataset contract."""

    dataset_dir = Path(dataset_dir)
    manifest = _load_and_validate_joint_manifest(dataset_dir)
    data_config = manifest["config"]
    config = JAXDiffusionConfig(
        condition_dimension=int(data_config["condition_dimension"]),
        horizon=int(data_config["horizon"]),
        maximum_agents=int(data_config["maximum_agents"]),
        trajectory_dimensions=int(data_config["trajectory_dimensions"]),
        agent_condition_dimension=int(data_config["agent_condition_dimension"]),
        trajectory_position_semantics=str(
            data_config["trajectory_position_semantics"]
        ),
        hidden_dimensions=tuple(int(value) for value in hidden_dimensions),
        time_embedding_dimension=int(time_embedding_dimension),
        diffusion_steps=int(diffusion_steps),
        beta_start=float(beta_start),
        beta_end=float(beta_end),
        learning_rate=float(learning_rate),
        gradient_clip=float(gradient_clip),
        denoiser_architecture=denoiser_architecture,
        paired_effect_loss_weight=float(paired_effect_loss_weight),
        paired_effect_diffusion_step=int(paired_effect_diffusion_step),
    )
    # Reverse diffusion starts from Gaussian noise. A schedule whose final
    # cumulative alpha is large creates a train/sample distribution mismatch.
    if _final_alpha_bar(config) > 0.05:
        raise ValueError(
            "Joint Diffusion schedule does not reach a sufficiently noisy terminal state."
        )
    _validate_array_shapes(dataset_dir, config)
    return config


def train_joint_diffusion_full_offline(
    *,
    dataset_dir: Path,
    output_dir: Path,
    training_config: DiffusionOfflineTrainingConfig,
    model_config: JAXDiffusionConfig | None = None,
    seed: int = 7,
    resume_checkpoint: Path | None = None,
) -> dict[str, Any]:
    dataset_dir = Path(dataset_dir)
    dataset_manifest = _load_and_validate_joint_manifest(dataset_dir)
    expected_config = joint_diffusion_model_config(dataset_dir)
    if model_config is None:
        model_config = expected_config
    else:
        _validate_model_data_dimensions(model_config, expected_config)
        if _final_alpha_bar(model_config) > 0.05:
            raise ValueError(
                "Joint Diffusion schedule does not reach a sufficiently noisy terminal state."
            )

    result = train_diffusion_full_offline(
        dataset_path=dataset_dir,
        output_dir=Path(output_dir),
        model_config=model_config,
        training_config=training_config,
        seed=seed,
        resume_checkpoint=resume_checkpoint,
    )
    residual_model = dataset_manifest["schema_version"] in {
        JOINT_PLAN_RESIDUAL_TRAJECTORY_SCHEMA,
        JOINT_PLAN_STANDARDIZED_RESIDUAL_TRAJECTORY_SCHEMA,
        JOINT_STATE_ONLY_STANDARDIZED_RESIDUAL_TRAJECTORY_SCHEMA,
    }
    trajectory_gate = bool(result.pop("eligible_for_control_review", False))
    result.update(
        {
            "schema_version": JOINT_DIFFUSION_TRAINING_SCHEMA,
            "stage": "joint_multi_agent_trajectory_diffusion_offline",
            "model_role": (
                "joint_plan_conditioned_multi_agent_residual_generator"
                if residual_model
                else "joint_plan_conditioned_multi_agent_trajectory_generator"
            ),
            "dataset_schema_version": dataset_manifest["schema_version"],
            "dataset_content_sha256": dataset_manifest["content_sha256"],
            "control_plan_condition_schema": JOINT_PLAN_CONDITION_SCHEMA,
            "posterior_action_semantics": "previous_joint_action_t_minus_1",
            "final_alpha_bar": _final_alpha_bar(model_config),
            "trajectory_noise_training_gate_passed": trajectory_gate,
            "eligible_for_joint_trajectory_sampling_review": trajectory_gate,
            "eligible_for_control_review": False,
            "approved_for_joint_trajectory_sampling": False,
            "approved_for_collision_risk_decision": False,
            "approved_for_control": False,
            "collision_risk_calibrated": False,
            "risk_calibration_requires_counterfactual_branches": True,
            "safe_execution_collision_positive_count": int(
                dataset_manifest["collision_labels"][
                    "sumo_collision_positive_count"
                ]
            ),
            "mean_checkpoint_sha256": dataset_manifest.get(
                "mean_checkpoint_sha256"
            ),
            "mean_gate_sha256": dataset_manifest.get("mean_gate_sha256"),
            "source_dataset_content_sha256": dataset_manifest.get(
                "source_dataset_content_sha256"
            ),
            "residual_target_transform": dataset_manifest.get(
                "residual_target_transform"
            ),
            "residual_target_scale_normalized_by_dimension": (
                dataset_manifest.get(
                    "residual_target_scale_normalized_by_dimension"
                )
            ),
            "residual_condition_semantics": dataset_manifest.get(
                "residual_condition_semantics"
            ),
            "residual_current_plan_condition_removed": dataset_manifest.get(
                "residual_current_plan_condition_removed"
            ),
        }
    )
    output_dir = Path(output_dir)
    for name in ("best_checkpoint", "final_checkpoint"):
        checkpoint_manifest_path = output_dir / name / "manifest.json"
        checkpoint_manifest = json.loads(
            checkpoint_manifest_path.read_text(encoding="utf-8")
        )
        checkpoint_manifest.update(
            {
                "model_role": result["model_role"],
                "dataset_schema_version": dataset_manifest["schema_version"],
                "dataset_content_sha256": dataset_manifest["content_sha256"],
                "control_plan_condition_schema": JOINT_PLAN_CONDITION_SCHEMA,
                "trajectory_noise_training_gate_passed": trajectory_gate,
                "approved_for_joint_trajectory_sampling": False,
                "approved_for_collision_risk_decision": False,
                "approved_for_control": False,
                "risk_calibration_requires_counterfactual_branches": True,
                "mean_checkpoint_sha256": result["mean_checkpoint_sha256"],
                "mean_gate_sha256": result["mean_gate_sha256"],
                "source_dataset_content_sha256": result[
                    "source_dataset_content_sha256"
                ],
                "residual_target_transform": result[
                    "residual_target_transform"
                ],
                "residual_target_scale_normalized_by_dimension": result[
                    "residual_target_scale_normalized_by_dimension"
                ],
                "residual_condition_semantics": result[
                    "residual_condition_semantics"
                ],
                "residual_current_plan_condition_removed": result[
                    "residual_current_plan_condition_removed"
                ],
            }
        )
        checkpoint_manifest_path.write_text(
            json.dumps(checkpoint_manifest, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    (output_dir / "run_manifest.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def _load_and_validate_joint_manifest(dataset_dir: Path) -> dict[str, Any]:
    path = Path(dataset_dir) / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    supported_schemas = {
        JOINT_PLAN_RELATIVE_TRAJECTORY_SCHEMA,
        JOINT_PLAN_RESIDUAL_TRAJECTORY_SCHEMA,
        JOINT_PLAN_STANDARDIZED_RESIDUAL_TRAJECTORY_SCHEMA,
        JOINT_STATE_ONLY_STANDARDIZED_RESIDUAL_TRAJECTORY_SCHEMA,
    }
    residual_dataset = manifest.get("schema_version") in (
        supported_schemas - {JOINT_PLAN_RELATIVE_TRAJECTORY_SCHEMA}
    )
    required = {
        (
            "approved_for_joint_plan_residual_training"
            if residual_dataset
            else "approved_for_joint_plan_trajectory_training"
        ): True,
        "causal_source_latent": True,
        "posterior_action_semantics": "previous_joint_action_t_minus_1",
        "current_joint_action_in_source_latent_count": 0,
        "control_plan_condition_schema": JOINT_PLAN_CONDITION_SCHEMA,
        "stable_slot_identity_checked": True,
        "validation_seed": 42,
        "seed100_access_count": 0,
    }
    mismatches = {
        key: {"expected": expected, "actual": manifest.get(key)}
        for key, expected in required.items()
        if manifest.get(key) != expected
    }
    if manifest.get("schema_version") not in supported_schemas:
        mismatches["schema_version"] = {
            "expected": sorted(supported_schemas),
            "actual": manifest.get("schema_version"),
        }
    label_semantics = manifest.get("label_semantics")
    if label_semantics not in {
        JOINT_LABEL_SEMANTICS,
        JOINT_COUNTERFACTUAL_LABEL_SEMANTICS,
        JOINT_RESIDUAL_LABEL_SEMANTICS,
        JOINT_STANDARDIZED_RESIDUAL_LABEL_SEMANTICS,
        JOINT_STATE_ONLY_STANDARDIZED_RESIDUAL_LABEL_SEMANTICS,
    }:
        mismatches["label_semantics"] = {
            "expected": [
                JOINT_LABEL_SEMANTICS,
                JOINT_COUNTERFACTUAL_LABEL_SEMANTICS,
                JOINT_RESIDUAL_LABEL_SEMANTICS,
                JOINT_STANDARDIZED_RESIDUAL_LABEL_SEMANTICS,
                JOINT_STATE_ONLY_STANDARDIZED_RESIDUAL_LABEL_SEMANTICS,
            ],
            "actual": label_semantics,
        }
    if list(manifest.get("train_seeds", ())) != [7, 13, 21]:
        mismatches["train_seeds"] = {
            "expected": [7, 13, 21],
            "actual": manifest.get("train_seeds"),
        }
    collision = manifest.get("collision_labels", {})
    if collision.get("used_for_diffusion_noise_loss") is not False:
        mismatches["collision_labels.used_for_diffusion_noise_loss"] = {
            "expected": False,
            "actual": collision.get("used_for_diffusion_noise_loss"),
        }
    if collision.get("used_for_control_calibration") is not False:
        mismatches["collision_labels.used_for_control_calibration"] = {
            "expected": False,
            "actual": collision.get("used_for_control_calibration"),
        }
    if manifest.get("risk_calibration_requires_counterfactual_branches") is not True:
        mismatches["risk_calibration_requires_counterfactual_branches"] = {
            "expected": True,
            "actual": manifest.get(
                "risk_calibration_requires_counterfactual_branches"
            ),
        }
    if residual_dataset:
        residual_checks = {
            "source_dataset_content_sha256": manifest.get(
                "source_dataset_content_sha256"
            ),
            "mean_checkpoint_sha256": manifest.get("mean_checkpoint_sha256"),
            "mean_gate_sha256": manifest.get("mean_gate_sha256"),
            "mean_approved_for_joint_trajectory_fusion": manifest.get(
                "mean_approved_for_joint_trajectory_fusion"
            ),
            "residual_reconstruction_maximum_absolute_error": manifest.get(
                "residual_reconstruction_maximum_absolute_error"
            ),
        }
        for key in (
            "source_dataset_content_sha256",
            "mean_checkpoint_sha256",
            "mean_gate_sha256",
        ):
            if not residual_checks[key]:
                mismatches[key] = {"expected": "nonempty", "actual": None}
        if residual_checks["mean_approved_for_joint_trajectory_fusion"] is not True:
            mismatches["mean_approved_for_joint_trajectory_fusion"] = {
                "expected": True,
                "actual": residual_checks[
                    "mean_approved_for_joint_trajectory_fusion"
                ],
            }
        reconstruction_error = residual_checks[
            "residual_reconstruction_maximum_absolute_error"
        ]
        if reconstruction_error is None or float(reconstruction_error) > 1.0e-6:
            mismatches["residual_reconstruction_maximum_absolute_error"] = {
                "expected": "<=1e-6",
                "actual": reconstruction_error,
            }
        if (
            manifest.get("schema_version")
            in {
                JOINT_PLAN_STANDARDIZED_RESIDUAL_TRAJECTORY_SCHEMA,
                JOINT_STATE_ONLY_STANDARDIZED_RESIDUAL_TRAJECTORY_SCHEMA,
            }
        ):
            scale = manifest.get(
                "residual_target_scale_normalized_by_dimension", ()
            )
            scale_valid = (
                isinstance(scale, list)
                and len(scale) == 4
                and all(
                    np.isfinite(float(value)) and float(value) > 0.0
                    for value in scale
                )
            )
            standardization_checks = {
                "residual_target_transform": manifest.get(
                    "residual_target_transform"
                )
                == "divide_by_train_seeds_7_13_21_masked_rms_per_dimension",
                "residual_target_scale_fit_seeds": manifest.get(
                    "residual_target_scale_fit_seeds"
                )
                == [7, 13, 21],
                "residual_target_scale_seed42_access_count": int(
                    manifest.get("residual_target_scale_seed42_access_count", -1)
                )
                == 0,
                "residual_target_scale": scale_valid,
            }
            for key, passed in standardization_checks.items():
                if not passed:
                    mismatches[key] = {"expected": True, "actual": passed}
        if (
            manifest.get("schema_version")
            == JOINT_STATE_ONLY_STANDARDIZED_RESIDUAL_TRAJECTORY_SCHEMA
        ):
            phase_embedding = np.load(
                Path(dataset_dir) / "phase_embedding.npy", mmap_mode="r"
            )
            agent_condition = np.load(
                Path(dataset_dir) / "agent_condition.npy", mmap_mode="r"
            )
            state_only_checks = {
                "residual_condition_semantics": manifest.get(
                    "residual_condition_semantics"
                )
                == (
                    "causal_rssm_state_plus_zero_current_global_plan_128d_and_"
                    "zero_current_agent_plan_8d"
                ),
                "residual_current_plan_condition_removed": manifest.get(
                    "residual_current_plan_condition_removed"
                )
                is True,
                "residual_global_plan_nonzero_count": int(
                    manifest.get("residual_global_plan_nonzero_count", -1)
                )
                == 0
                and int(np.count_nonzero(phase_embedding)) == 0,
                "residual_agent_plan_nonzero_count": int(
                    manifest.get("residual_agent_plan_nonzero_count", -1)
                )
                == 0
                and int(np.count_nonzero(agent_condition[..., 19:])) == 0,
                "residual_state_condition_maximum_absolute_change": float(
                    manifest.get(
                        "residual_state_condition_maximum_absolute_change",
                        float("inf"),
                    )
                )
                == 0.0,
            }
            for key, passed in state_only_checks.items():
                if not passed:
                    mismatches[key] = {"expected": True, "actual": passed}
    if mismatches:
        raise ValueError(f"Joint Diffusion dataset contract mismatch: {mismatches}")
    return manifest


def _validate_array_shapes(
    dataset_dir: Path, config: JAXDiffusionConfig
) -> None:
    arrays = {
        name: np.load(Path(dataset_dir) / f"{name}.npy", mmap_mode="r")
        for name in (
            "trajectory",
            "rssm_latent",
            "phase_embedding",
            "agent_mask",
            "agent_condition",
        )
    }
    samples = arrays["trajectory"].shape[0]
    expected = {
        "trajectory": (
            samples,
            config.horizon,
            config.maximum_agents,
            config.trajectory_dimensions,
        ),
        "agent_mask": (samples, config.maximum_agents),
        "agent_condition": (
            samples,
            config.maximum_agents,
            config.agent_condition_dimension,
        ),
    }
    mismatches = {
        name: {"expected": shape, "actual": arrays[name].shape}
        for name, shape in expected.items()
        if arrays[name].shape != shape
    }
    condition_dimension = (
        arrays["rssm_latent"].shape[-1] + arrays["phase_embedding"].shape[-1]
    )
    if condition_dimension != config.condition_dimension:
        mismatches["condition_dimension"] = {
            "expected": config.condition_dimension,
            "actual": condition_dimension,
        }
    if arrays["phase_embedding"].shape != (samples, 128):
        mismatches["phase_embedding"] = {
            "expected": (samples, 128),
            "actual": arrays["phase_embedding"].shape,
        }
    if config.maximum_agents != 64 or config.agent_condition_dimension != 27:
        mismatches["joint_architecture"] = {
            "expected": {"maximum_agents": 64, "agent_condition_dimension": 27},
            "actual": {
                "maximum_agents": config.maximum_agents,
                "agent_condition_dimension": config.agent_condition_dimension,
            },
        }
    if mismatches:
        raise ValueError(f"Joint Diffusion array shape mismatch: {mismatches}")


def _validate_model_data_dimensions(
    actual: JAXDiffusionConfig, expected: JAXDiffusionConfig
) -> None:
    fields = (
        "condition_dimension",
        "horizon",
        "maximum_agents",
        "trajectory_dimensions",
        "agent_condition_dimension",
        "trajectory_position_semantics",
    )
    mismatch = {
        field: {
            "expected": getattr(expected, field),
            "actual": getattr(actual, field),
        }
        for field in fields
        if getattr(actual, field) != getattr(expected, field)
    }
    if mismatch:
        raise ValueError(f"Joint Diffusion model/data mismatch: {mismatch}")


def _final_alpha_bar(config: JAXDiffusionConfig) -> float:
    betas = np.linspace(
        config.beta_start, config.beta_end, config.diffusion_steps, dtype=np.float64
    )
    return float(np.prod(1.0 - betas))


def checkpoint_sha256(checkpoint_dir: Path) -> str:
    digest = hashlib.sha256()
    with (Path(checkpoint_dir) / "checkpoint.pkl").open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def config_as_dict(config: JAXDiffusionConfig) -> Mapping[str, Any]:
    return asdict(config)
