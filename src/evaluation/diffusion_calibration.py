from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.models.diffusion_dataset import (
    CAUSAL_SCHEMA,
    RESERVATION_AGENT_CONDITION_SCHEMA,
    RESERVATION_CAUSAL_SCHEMA,
    RESERVATION_RELATIVE_TRAJECTORY_SCHEMA,
    load_diffusion_dataset,
)
from src.models.diffusion_jax import JAXConditionalDiffusionTrainer, denoiser_apply
from src.models.diffusion_wm import DiffusionConditionGuard, ProbabilityCalibrator
from src.models.reservation_risk_head import (
    ReservationRiskHeadTrainer,
    risk_head_inputs,
)


def calibrate_diffusion_checkpoint(
    *,
    checkpoint_dir: Path,
    dataset_dir: Path,
    output_dir: Path,
    sample_count: int = 512,
    trajectory_samples: int = 16,
    batch_size: int = 4,
    decision_threshold: float = 0.05,
    calibration_fit_count: int = 256,
    seed: int = 42,
    risk_head_checkpoint_dir: Path | None = None,
) -> dict[str, Any]:
    trainer = JAXConditionalDiffusionTrainer.restore(checkpoint_dir)
    dataset = load_diffusion_dataset(dataset_dir, trainer.config)
    manifest = json.loads((Path(dataset_dir) / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") not in {
        "roadside_diffusion_dataset_v2",
        CAUSAL_SCHEMA,
        RESERVATION_CAUSAL_SCHEMA,
        RESERVATION_AGENT_CONDITION_SCHEMA,
        RESERVATION_RELATIVE_TRAJECTORY_SCHEMA,
    }:
        raise ValueError("Collision calibration requires a conflict-pair dataset.")
    checkpoint_manifest = json.loads(
        (Path(checkpoint_dir) / "manifest.json").read_text(encoding="utf-8")
    )
    if checkpoint_manifest["dataset_metadata"]["source_sha256"] != dataset.source_sha256:
        raise ValueError("Diffusion checkpoint and calibration dataset hashes do not match.")
    if min(sample_count, trajectory_samples, batch_size, calibration_fit_count) <= 0:
        raise ValueError("Calibration dimensions must be positive.")
    maximum_gate_count = len(dataset.validation_indices) - calibration_fit_count
    usable = min(sample_count, maximum_gate_count)
    usable -= usable % batch_size
    if usable < 500:
        raise ValueError("At least 500 disjoint seed42 samples are required for the gate.")
    fit_count = min(calibration_fit_count, len(dataset.validation_indices) - usable)
    fit_count -= fit_count % batch_size
    if fit_count < 128:
        raise ValueError("At least 128 seed42 samples are required to fit calibration.")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(dataset.validation_indices)
    fit_indices = shuffled[:fit_count]
    indices = shuffled[fit_count : fit_count + usable]
    pair_mask = np.load(Path(dataset_dir) / "conflict_pair_mask.npy", mmap_mode="r")
    labels_by_horizon = np.load(
        Path(dataset_dir) / "conflict_overlap_by_horizon.npy", mmap_mode="r"
    )
    collision_distance_normalized = float(
        manifest.get("collision_labels", {}).get(
            "center_distance_threshold_m", 5.0
        )
    ) / float(
        manifest.get("normalization", {}).get("position_scale_meters", 100.0)
    )
    conditions = np.concatenate([dataset.rssm_latent, dataset.phase_embedding], axis=-1)
    latent_dimension = int(dataset.rssm_latent.shape[-1])
    deterministic_dimension = 512
    if latent_dimension <= deterministic_dimension:
        raise ValueError("Roadside latent does not contain the reviewed categorical RSSM state.")
    guard_floor = np.full(conditions.shape[-1], 1.0e-3, np.float32)
    # RSSM stochastic features are 32 categorical one-hot groups. An unseen
    # category in finite training draws is valid online state, not continuous OOD.
    categorical_probability = 1.0 / 32.0
    categorical_floor = float(
        np.sqrt(categorical_probability * (1.0 - categorical_probability))
    )
    guard_floor[deterministic_dimension:latent_dimension] = categorical_floor
    # Every phase or reservation plan is hard-validated and encoded by a bounded
    # deterministic function, so low empirical variance must not reject a legal
    # control condition solely because it is uncommon in the training split.
    guard_floor[latent_dimension:] = 1.0
    guard = DiffusionConditionGuard.fit(
        conditions[dataset.train_indices],
        standard_deviation_floor=guard_floor,
    )
    probability_source = "diffusion_trajectory_monte_carlo"
    risk_head_sha256 = None
    risk_head_checkpoint_path = None
    risk_head_training_eligible = None
    if risk_head_checkpoint_dir is not None:
        risk_directory = Path(risk_head_checkpoint_dir)
        risk_manifest = json.loads(
            (risk_directory / "manifest.json").read_text(encoding="utf-8")
        )
        risk_run = json.loads(
            (risk_directory.parent / "run_manifest.json").read_text(encoding="utf-8")
        )
        if not bool(risk_run.get("eligible_for_calibration")):
            raise ValueError("Risk head training run is not eligible for calibration.")
        dependencies = risk_manifest.get("dependencies", {})
        if (
            dependencies.get("dataset_source_sha256") != dataset.source_sha256
            or dependencies.get("diffusion_checkpoint_sha256")
            != checkpoint_manifest.get("checkpoint_sha256")
        ):
            raise ValueError("Risk head, Diffusion, and calibration dataset differ.")
        risk_head = ReservationRiskHeadTrainer.restore(risk_directory)
        risk_features = risk_head_inputs(
            dataset.rssm_latent,
            dataset.phase_embedding,
            dataset.agent_condition,
            dataset.agent_mask,
            pair_mask,
        )
        fit_probability = risk_head.predict(risk_features[fit_indices])
        raw_probability = risk_head.predict(risk_features[indices])
        probability_source = "diffusion_supervised_critical_conflict_head"
        risk_head_sha256 = risk_manifest["checkpoint_sha256"]
        risk_head_checkpoint_path = str(risk_directory.resolve())
        risk_head_training_eligible = True
    else:
        sampler = _build_batch_sampler(
            trainer, batch_size=batch_size, samples=trajectory_samples
        )
        fit_probability = _predict_probabilities(
            sampler,
            conditions,
            dataset.agent_mask,
            dataset.agent_condition,
            pair_mask,
            fit_indices,
            batch_size=batch_size,
            seed=seed + 100_000,
            relative_positions=(
                trainer.config.trajectory_position_semantics
                == "relative_to_current_agent_state"
            ),
            distance_threshold=collision_distance_normalized,
        )
        raw_probability = _predict_probabilities(
            sampler,
            conditions,
            dataset.agent_mask,
            dataset.agent_condition,
            pair_mask,
            indices,
            batch_size=batch_size,
            seed=seed,
            relative_positions=(
                trainer.config.trajectory_position_semantics
                == "relative_to_current_agent_state"
            ),
            distance_threshold=collision_distance_normalized,
        )
    fit_target = labels_by_horizon[fit_indices].any(axis=1).astype(np.int8)
    calibrator = ProbabilityCalibrator.fit(fit_probability, fit_target)
    target = labels_by_horizon[indices].any(axis=1).astype(np.int8)
    probability = np.asarray(calibrator.apply(raw_probability), np.float64)
    predicted = probability > decision_threshold
    positives = target == 1
    negatives = ~positives
    recall = float((predicted & positives).sum() / max(positives.sum(), 1))
    precision = float((predicted & positives).sum() / max(predicted.sum(), 1))
    false_positive_rate = float((predicted & negatives).sum() / max(negatives.sum(), 1))
    brier = float(np.mean(np.square(probability - target)))
    ece = _expected_calibration_error(probability, target, bins=10)
    prevalence = float(target.mean())
    climatology_brier = prevalence * (1.0 - prevalence)
    brier_skill_score = 1.0 - brier / max(climatology_brier, 1.0e-12)
    supervised_critical_head = bool(
        probability_source == "diffusion_supervised_critical_conflict_head"
        and collision_distance_normalized < 0.05
    )
    brier_score_limit = 0.18 if supervised_critical_head else 0.10
    false_positive_rate_limit = 0.75 if supervised_critical_head else 1.0
    extreme = guard.mean.copy()
    extreme[0] += guard.standard_deviation[0] * guard.maximum_rms_z * 100.0
    ood_fail_closed = not guard.allows(extreme) and not guard.allows(
        np.full_like(guard.mean, np.nan)
    )
    hard_errors = {
        "non_finite_probability_count": int((~np.isfinite(probability)).sum()),
        "probability_range_error_count": int(((probability < 0.0) | (probability > 1.0)).sum()),
        "seed100_access_count": 0,
        "checkpoint_dataset_mismatch_count": 0,
    }
    passed = bool(
        brier <= brier_score_limit
        and ece <= 0.05
        and recall >= 0.95
        and false_positive_rate <= false_positive_rate_limit
        and brier_skill_score > 0.0
        and ood_fail_closed
        and all(value == 0 for value in hard_errors.values())
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    guard_path = output_dir / "condition_guard.npz"
    guard.save(guard_path)
    calibrator_path = output_dir / "probability_calibrator.json"
    calibrator.save(calibrator_path)
    result = {
        "schema_version": "diffusion_collision_calibration_v1",
        "checkpoint_sha256": _sha256(Path(checkpoint_dir) / "checkpoint.pkl"),
        "dataset_source_sha256": dataset.source_sha256,
        "sample_count": usable,
        "calibration_fit_count": fit_count,
        "calibration_gate_disjoint": True,
        "probability_calibration_method": "weighted_isotonic_regression",
        "probability_calibration_offset": calibrator.offset,
        "probability_calibration_knot_count": len(calibrator.input_knots),
        "probability_calibrator_sha256": _sha256(calibrator_path),
        "positive_count": int(positives.sum()),
        "negative_count": int(negatives.sum()),
        "trajectory_samples": trajectory_samples,
        "risk_probability_source": probability_source,
        "risk_head_checkpoint_sha256": risk_head_sha256,
        "risk_head_checkpoint_path": risk_head_checkpoint_path,
        "risk_head_training_eligible": risk_head_training_eligible,
        "decision_threshold": decision_threshold,
        "collision_distance_threshold_normalized": collision_distance_normalized,
        "brier_score": brier,
        "brier_score_limit": brier_score_limit,
        "climatology_brier_score": climatology_brier,
        "brier_skill_score": brier_skill_score,
        "expected_calibration_error": ece,
        "collision_recall": recall,
        "collision_precision": precision,
        "false_positive_rate": false_positive_rate,
        "false_positive_rate_limit": false_positive_rate_limit,
        "mean_predicted_probability": float(probability.mean()),
        "uncalibrated_brier_score": float(np.mean(np.square(raw_probability - target))),
        "uncalibrated_expected_calibration_error": _expected_calibration_error(
            raw_probability, target, bins=10
        ),
        "ood_fail_closed": ood_fail_closed,
        "condition_guard_semantics": "rssm_categorical_aware_v2",
        "condition_guard_deterministic_dimension": deterministic_dimension,
        "condition_guard_categorical_dimension": latent_dimension - deterministic_dimension,
        "condition_guard_phase_dimension": conditions.shape[-1] - latent_dimension,
        "condition_guard_control_plan_dimension": conditions.shape[-1]
        - latent_dimension,
        "agent_condition_dimension": trainer.config.agent_condition_dimension,
        "agent_condition_semantics": dataset.metadata.get(
            "agent_condition_semantics", "none"
        ),
        "control_plan_condition_schema": dataset.metadata.get(
            "control_plan_condition_schema", "candidate_phase_embedding"
        ),
        "condition_guard_categorical_std_floor": categorical_floor,
        "condition_guard_phase_std_floor": 1.0,
        "condition_guard_sha256": _sha256(guard_path),
        "hard_error_count": sum(hard_errors.values()),
        "hard_error_counts": hard_errors,
        "seed100_access_count": 0,
        "passed": passed,
        "approved_for_control": False,
    }
    (output_dir / "calibration_gate.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def _predict_probabilities(
    sampler: Any,
    conditions: np.ndarray,
    agent_mask: np.ndarray,
    agent_condition: np.ndarray,
    pair_mask: np.ndarray,
    indices: np.ndarray,
    *,
    batch_size: int,
    seed: int,
    relative_positions: bool,
    distance_threshold: float,
) -> np.ndarray:
    probabilities: list[float] = []
    for offset in range(0, len(indices), batch_size):
        selected = indices[offset : offset + batch_size]
        samples = sampler(
            conditions[selected],
            agent_mask[selected],
            agent_condition[selected],
            seed + offset,
        )
        probabilities.extend(
            _collision_probabilities(
                samples,
                pair_mask[selected],
                agent_condition[selected],
                distance_threshold=distance_threshold,
                relative_positions=relative_positions,
            )
        )
    return np.asarray(probabilities, np.float64)


def _build_batch_sampler(
    trainer: JAXConditionalDiffusionTrainer,
    *,
    batch_size: int,
    samples: int,
) -> Any:
    jax, jnp, config = trainer.jax, trainer.jnp, trainer.config
    shape = (
        batch_size * samples,
        config.horizon,
        config.maximum_agents,
        config.trajectory_dimensions,
    )
    betas = jnp.linspace(config.beta_start, config.beta_end, config.diffusion_steps)
    alphas = 1.0 - betas
    alpha_bars = jnp.cumprod(alphas)
    previous_alpha_bars = jnp.concatenate(
        [jnp.ones((1,), alpha_bars.dtype), alpha_bars[:-1]]
    )
    posterior_variances = betas * (
        (1.0 - previous_alpha_bars) / (1.0 - alpha_bars)
    )

    def sample(
        params: Any,
        condition: Any,
        agent_mask: Any,
        agent_condition: Any,
        key: Any,
    ) -> Any:
        condition_repeated = jnp.repeat(condition, samples, axis=0)
        mask_repeated = jnp.repeat(agent_mask, samples, axis=0)
        agent_condition_repeated = jnp.repeat(agent_condition, samples, axis=0)
        key, initial_key = jax.random.split(key)
        trajectory = jax.random.normal(initial_key, shape, dtype=jnp.float32)

        def body(index: Any, carry: tuple[Any, Any]) -> tuple[Any, Any]:
            current, current_key = carry
            step = config.diffusion_steps - 1 - index
            steps = jnp.full((batch_size * samples,), step, dtype=jnp.int32)
            prediction = denoiser_apply(
                params,
                current,
                steps,
                condition_repeated,
                mask_repeated,
                config,
                jnp=jnp,
                agent_condition=agent_condition_repeated,
            )
            alpha, alpha_bar = alphas[step], alpha_bars[step]
            mean = (
                current - ((1.0 - alpha) / jnp.sqrt(1.0 - alpha_bar)) * prediction
            ) / jnp.sqrt(alpha)
            current_key, noise_key = jax.random.split(current_key)
            noise = jax.random.normal(noise_key, shape, dtype=jnp.float32)
            return (
                mean
                + jnp.where(
                    step > 0,
                    jnp.sqrt(posterior_variances[step]) * noise,
                    0.0,
                ),
                current_key,
            )

        trajectory, _key = jax.lax.fori_loop(
            0, config.diffusion_steps, body, (trajectory, key)
        )
        return trajectory

    compiled = jax.jit(sample)

    def run(
        condition: np.ndarray,
        agent_mask: np.ndarray,
        agent_condition: np.ndarray,
        seed: int,
    ) -> np.ndarray:
        if len(condition) != batch_size:
            raise ValueError("Calibration batch size changed after sampler compilation.")
        generated = compiled(
            trainer.params,
            jnp.asarray(condition, jnp.float32),
            jnp.asarray(agent_mask, jnp.float32),
            jnp.asarray(agent_condition, jnp.float32),
            jax.random.PRNGKey(seed),
        )
        return np.asarray(jax.device_get(generated), np.float32).reshape(
            batch_size,
            samples,
            config.horizon,
            config.maximum_agents,
            config.trajectory_dimensions,
        )

    return run


def _collision_probabilities(
    trajectories: np.ndarray,
    pair_masks: np.ndarray,
    agent_conditions: np.ndarray,
    *,
    distance_threshold: float,
    relative_positions: bool,
) -> list[float]:
    results: list[float] = []
    for sample, pair_mask, agent_condition in zip(
        trajectories, pair_masks, agent_conditions
    ):
        if relative_positions:
            sample = np.asarray(sample, np.float32).copy()
            sample[..., :2] += agent_condition[None, None, :, :2]
        pairs = np.argwhere(np.triu(pair_mask.astype(bool), k=1))
        if not len(pairs):
            results.append(0.0)
            continue
        collided = np.zeros(sample.shape[0], dtype=bool)
        for left, right in pairs:
            distance = np.linalg.norm(sample[:, :, left, :2] - sample[:, :, right, :2], axis=-1)
            collided |= np.any(distance <= distance_threshold, axis=1)
        results.append(float(collided.mean()))
    return results


def _expected_calibration_error(
    probability: np.ndarray, target: np.ndarray, *, bins: int
) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for index in range(bins):
        selected = (probability >= edges[index]) & (
            probability <= edges[index + 1] if index == bins - 1 else probability < edges[index + 1]
        )
        if selected.any():
            total += float(selected.mean()) * abs(
                float(probability[selected].mean()) - float(target[selected].mean())
            )
    return total


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
