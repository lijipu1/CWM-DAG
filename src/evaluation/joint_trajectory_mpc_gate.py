from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src.models.diffusion_dataset import JOINT_DEVELOPMENT_SEED_CONTRACT
from src.models.joint_diffusion_wm import (
    JointKinematicProjectionConfig,
    JointKinematicTrajectoryProjector,
)
from src.models.joint_trajectory_mean import JAXJointTrajectoryMeanPredictor


JOINT_TRAJECTORY_MPC_GUARD_SCHEMA = "joint_trajectory_physical_mpc_guard_v1"
_APPROACH_HEADINGS = np.asarray(
    ((-1.0, 0.0), (0.0, 1.0), (1.0, 0.0), (0.0, -1.0)),
    np.float32,
)


@dataclass(frozen=True)
class JointTrajectoryMPCConfig:
    throughput_reward_per_vehicle: float = 5.0
    progress_reward_per_meter: float = 0.02
    waiting_cost_per_log_second_integral: float = 0.1
    collision_overlap_penalty: float = 20.0
    collision_distance_meters: float = 5.0
    minimum_crossing_progress_meters: float = 0.5
    conformal_miscoverage: float = 0.10
    material_harm_tolerance: float = 0.05
    minimum_intervention_rate: float = 0.05

    def __post_init__(self) -> None:
        positive = (
            self.throughput_reward_per_vehicle,
            self.progress_reward_per_meter,
            self.waiting_cost_per_log_second_integral,
            self.collision_overlap_penalty,
            self.collision_distance_meters,
            self.minimum_crossing_progress_meters,
        )
        if min(positive) <= 0.0:
            raise ValueError("Joint trajectory MPC physical values must be positive.")
        if not 0.0 < self.conformal_miscoverage < 0.5:
            raise ValueError("Joint trajectory MPC conformal level is invalid.")
        if self.material_harm_tolerance < 0.0:
            raise ValueError("Joint trajectory MPC harm tolerance is invalid.")
        if not 0.0 < self.minimum_intervention_rate <= 1.0:
            raise ValueError("Joint trajectory MPC intervention rate is invalid.")


def calibrate_joint_trajectory_mpc_guard(
    *,
    checkpoint_dir: Path,
    trajectory_dataset_dir: Path,
    policy_dataset_dir: Path,
    output_dir: Path,
    calibration_seed: int,
    config: JointTrajectoryMPCConfig | None = None,
) -> dict[str, Any]:
    config = config or JointTrajectoryMPCConfig()
    source = _load_sources(
        checkpoint_dir=checkpoint_dir,
        trajectory_dataset_dir=trajectory_dataset_dir,
        policy_dataset_dir=policy_dataset_dir,
    )
    manifest = source["trajectory_manifest"]
    validation_seeds = {int(value) for value in manifest.get("validation_seeds", ())}
    if (
        manifest.get("development_seed_contract") != JOINT_DEVELOPMENT_SEED_CONTRACT
        or calibration_seed not in validation_seeds
    ):
        raise ValueError("MPC guard calibration must use the declared validation seed.")
    selected = np.flatnonzero(source["trajectory"]["seed"] == calibration_seed)
    scores = _predict_physical_scores(source=source, indices=selected, config=config)
    pair_x, pair_y = _actor_alternative_deltas(
        policy=source["policy"], scores=scores, indices=selected
    )
    positive = pair_x > 0.0
    if int(np.count_nonzero(positive)) < 20:
        raise ValueError("MPC guard has too few positive-score calibration pairs.")
    x = pair_x[positive]
    y = pair_y[positive]
    denominator = float(np.dot(x, x))
    slope = max(float(np.dot(x, y)) / max(denominator, 1.0e-12), 0.0)
    residual = y - slope * x
    lower_correction = _lower_conformal_quantile(
        residual, miscoverage=config.conformal_miscoverage
    )
    guard = {
        "score_scale": slope,
        "lower_utility_correction": lower_correction,
        "decision_semantics": (
            "intervene_only_if_scaled_physical_gain_plus_one_sided_"
            "conformal_correction_is_positive"
        ),
    }
    metrics, decisions = _policy_metrics(
        policy=source["policy"],
        scores=scores,
        indices=selected,
        guard=guard,
        config=config,
    )
    checks = _gate_checks(metrics, slope=slope, config=config)
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "schema_version": JOINT_TRAJECTORY_MPC_GUARD_SCHEMA,
        "checkpoint": source["checkpoint_dependency"],
        "trajectory_dataset_content_sha256": manifest["content_sha256"],
        "policy_dataset_sha256": source["policy_manifest"]["data_sha256"],
        "calibration_seed": int(calibration_seed),
        "config": asdict(config),
        "calibration_pair_count": int(len(pair_x)),
        "positive_score_calibration_pair_count": int(np.count_nonzero(positive)),
        "guard": guard,
        "metrics": metrics,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "approved_for_blind_evaluation": all(checks.values()),
        "approved_for_control": False,
        "gradient_update_count": 0,
        "sumo_access_count": 0,
        "seed100_access_count": 0,
    }
    (output_dir / "decisions.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in decisions),
        encoding="utf-8",
    )
    (output_dir / "mpc_guard.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def evaluate_frozen_joint_trajectory_mpc_guard(
    *,
    checkpoint_dir: Path,
    trajectory_dataset_dir: Path,
    policy_dataset_dir: Path,
    guard_path: Path,
    output_dir: Path,
    evaluation_seed: int,
) -> dict[str, Any]:
    frozen = _read_json(guard_path)
    if (
        frozen.get("schema_version") != JOINT_TRAJECTORY_MPC_GUARD_SCHEMA
        or not frozen.get("approved_for_blind_evaluation")
        or frozen.get("approved_for_control")
    ):
        raise ValueError("Frozen Joint trajectory MPC guard is not eligible.")
    source = _load_sources(
        checkpoint_dir=checkpoint_dir,
        trajectory_dataset_dir=trajectory_dataset_dir,
        policy_dataset_dir=policy_dataset_dir,
    )
    dependencies_match = bool(
        frozen.get("trajectory_dataset_content_sha256")
        == source["trajectory_manifest"].get("content_sha256")
        and frozen.get("policy_dataset_sha256")
        == source["policy_manifest"].get("data_sha256")
        and frozen.get("checkpoint") == source["checkpoint_dependency"]
    )
    blind_seeds = {
        int(value)
        for value in source["trajectory_manifest"].get("blind_test_seeds", ())
    }
    if (
        not dependencies_match
        or evaluation_seed not in blind_seeds
        or evaluation_seed == int(frozen["calibration_seed"])
        or evaluation_seed == 100
    ):
        raise ValueError("Frozen Joint trajectory MPC blind contract failed.")
    config = JointTrajectoryMPCConfig(**frozen["config"])
    selected = np.flatnonzero(source["trajectory"]["seed"] == evaluation_seed)
    scores = _predict_physical_scores(source=source, indices=selected, config=config)
    metrics, decisions = _policy_metrics(
        policy=source["policy"],
        scores=scores,
        indices=selected,
        guard=frozen["guard"],
        config=config,
    )
    checks = _gate_checks(
        metrics,
        slope=float(frozen["guard"]["score_scale"]),
        config=config,
    )
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "schema_version": "joint_trajectory_physical_mpc_blind_gate_v1",
        "frozen_guard_sha256": _sha256(Path(guard_path)),
        "evaluation_seed": int(evaluation_seed),
        "metrics": metrics,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "approved_for_shadow_evaluation": all(checks.values()),
        "approved_for_control": False,
        "gradient_update_count": 0,
        "sumo_access_count": 0,
        "seed100_access_count": 0,
    }
    (output_dir / "decisions.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in decisions),
        encoding="utf-8",
    )
    (output_dir / "blind_gate.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def _predict_physical_scores(
    *,
    source: Mapping[str, Any],
    indices: np.ndarray,
    config: JointTrajectoryMPCConfig,
) -> dict[int, dict[str, float]]:
    trajectory = source["trajectory"]
    policy = source["policy"]
    dataset_config = source["trajectory_manifest"]["config"]
    step_seconds = float(dataset_config["trajectory_step_seconds"])
    predictor = JAXJointTrajectoryMeanPredictor(source["checkpoint_dir"])
    projector = JointKinematicTrajectoryProjector(
        JointKinematicProjectionConfig(step_seconds=step_seconds)
    )
    result: dict[int, dict[str, float]] = {}
    for start in range(0, len(indices), 64):
        batch_indices = np.asarray(indices[start : start + 64], np.int64)
        condition = np.concatenate(
            (
                trajectory["rssm_latent"][batch_indices],
                trajectory["phase_embedding"][batch_indices],
            ),
            axis=-1,
        )
        predictions = predictor.predict(
            condition,
            trajectory["agent_mask"][batch_indices],
            trajectory["agent_condition"][batch_indices],
        )
        for local_index, dataset_index in enumerate(batch_indices):
            agent_condition = np.asarray(
                trajectory["agent_condition"][dataset_index], np.float32
            )
            absolute = predictions[local_index][None].copy()
            absolute[..., :2] += agent_condition[None, None, :, :2]
            projected, _audit = projector.project(
                absolute,
                agent_condition,
                trajectory["agent_mask"][dataset_index],
            )
            components = predicted_physical_mpc_components(
                projected_trajectory=projected[0],
                agent_condition=agent_condition,
                agent_observation=np.asarray(
                    policy["agent_observation_condition"][dataset_index],
                    np.float32,
                ),
                agent_mask=np.asarray(
                    trajectory["agent_mask"][dataset_index], np.float32
                ),
                collision_pair_mask=np.asarray(
                    policy["collision_pair_mask"][dataset_index], np.float32
                ),
                step_seconds=step_seconds,
                config=config,
            )
            result[int(dataset_index)] = components
    return result


def predicted_physical_mpc_components(
    *,
    projected_trajectory: np.ndarray,
    agent_condition: np.ndarray,
    agent_observation: np.ndarray,
    agent_mask: np.ndarray,
    collision_pair_mask: np.ndarray,
    step_seconds: float,
    config: JointTrajectoryMPCConfig,
) -> dict[str, float]:
    trajectory = np.asarray(projected_trajectory, np.float32)
    condition = np.asarray(agent_condition, np.float32)
    observation = np.asarray(agent_observation, np.float32)
    mask = np.asarray(agent_mask, bool)
    if (
        trajectory.ndim != 3
        or trajectory.shape[1:] != (64, 4)
        or condition.shape != (64, 27)
        or observation.shape != (64, 22)
        or mask.shape != (64,)
        or collision_pair_mask.shape != (64, 64)
        or step_seconds <= 0.0
    ):
        raise ValueError("Joint trajectory MPC component inputs are invalid.")
    movement = condition[:, 4:16]
    movement_valid = np.max(movement, axis=1) > 0.5
    approach = np.argmax(movement, axis=1) // 3
    headings = _APPROACH_HEADINGS[approach]
    initial_position = condition[:, :2]
    displacement_m = (trajectory[..., :2] - initial_position[None]) * 100.0
    longitudinal_m = np.einsum("had,ad->ha", displacement_m, headings)
    maximum_progress = np.maximum(np.max(longitudinal_m, axis=0), 0.0)
    distance_to_stopline = np.clip(condition[:, 18] * 50.0, 0.0, 50.0)
    outside = condition[:, 17] < 0.5
    eligible = mask & movement_valid & outside
    progress = float(
        np.sum(np.minimum(maximum_progress, distance_to_stopline) * eligible)
    )
    crossing_required = np.maximum(
        distance_to_stopline, config.minimum_crossing_progress_meters
    )
    crossed = eligible & (maximum_progress >= crossing_required)

    normalized_wait = np.clip(observation[:, 15], 0.0, 1.0)
    current_wait = np.expm1(normalized_wait * np.log1p(60.0))
    future_times = (
        np.arange(1, trajectory.shape[0] + 1, dtype=np.float32) * step_seconds
    )
    speed_mps = np.clip(trajectory[..., 2] * 20.0, 0.0, None)
    stopped = speed_mps < 0.1
    waiting = float(
        np.sum(
            step_seconds
            * np.log1p(current_wait[None] + future_times[:, None])
            * stopped
            * mask[None]
        )
    )

    pair_indices = np.argwhere(np.triu(collision_pair_mask > 0.5, k=1))
    minimum_distance = float("inf")
    overlap_risk = 0.0
    if len(pair_indices):
        positions_m = trajectory[..., :2] * 100.0
        distances = np.linalg.norm(
            positions_m[:, pair_indices[:, 0]] - positions_m[:, pair_indices[:, 1]],
            axis=-1,
        )
        minimum_distance = float(np.min(distances))
        overlap_risk = float(
            np.sum(
                np.maximum(0.0, config.collision_distance_meters - distances)
                / config.collision_distance_meters
            )
        )
    score = (
        config.throughput_reward_per_vehicle * int(np.count_nonzero(crossed))
        + config.progress_reward_per_meter * progress
        - config.waiting_cost_per_log_second_integral * waiting
        - config.collision_overlap_penalty * overlap_risk
    )
    return {
        "physical_score": float(score),
        "predicted_crossed_count": float(np.count_nonzero(crossed)),
        "predicted_progress_meters": progress,
        "predicted_waiting_log_integral": waiting,
        "predicted_collision_overlap_risk": overlap_risk,
        "predicted_minimum_conflict_distance_meters": minimum_distance,
    }


def _actor_alternative_deltas(
    *,
    policy: Mapping[str, np.ndarray],
    scores: Mapping[int, Mapping[str, float]],
    indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rows: list[tuple[float, float]] = []
    for members in _groups(policy, indices).values():
        actor = [
            index
            for index in members
            if str(policy["branch_strategy"][index]) == "actor_base"
        ]
        if len(actor) != 1:
            raise ValueError("Joint trajectory MPC group lacks one Actor base.")
        base = actor[0]
        for alternative in members:
            if alternative == base:
                continue
            rows.append(
                (
                    float(scores[alternative]["physical_score"])
                    - float(scores[base]["physical_score"]),
                    float(policy["utility"][alternative] - policy["utility"][base]),
                )
            )
    if not rows:
        raise ValueError("Joint trajectory MPC has no Actor-alternative pairs.")
    values = np.asarray(rows, np.float64)
    return values[:, 0], values[:, 1]


def _policy_metrics(
    *,
    policy: Mapping[str, np.ndarray],
    scores: Mapping[int, Mapping[str, float]],
    indices: np.ndarray,
    guard: Mapping[str, Any],
    config: JointTrajectoryMPCConfig,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    slope = float(guard["score_scale"])
    correction = float(guard["lower_utility_correction"])
    deltas: list[float] = []
    decisions: list[dict[str, Any]] = []
    intervention_count = 0
    harm_count = 0
    unsafe_count = 0
    material_count = 0
    for group_id, members in _groups(policy, indices).items():
        actor = [
            index
            for index in members
            if str(policy["branch_strategy"][index]) == "actor_base"
        ]
        if len(actor) != 1:
            raise ValueError("Joint trajectory MPC group lacks one Actor base.")
        base = actor[0]
        alternatives = [index for index in members if index != base]
        alternative = max(
            alternatives,
            key=lambda index: float(scores[index]["physical_score"]),
        )
        raw_gain = float(scores[alternative]["physical_score"]) - float(
            scores[base]["physical_score"]
        )
        lower_bound = slope * raw_gain + correction
        chosen = alternative if lower_bound > 0.0 else base
        delta = float(policy["utility"][chosen] - policy["utility"][base])
        intervened = chosen != base
        deltas.append(delta)
        intervention_count += int(intervened)
        harm_count += int(intervened and delta < -config.material_harm_tolerance)
        unsafe_count += int(not bool(policy["safe_candidate"][chosen]))
        material_count += int(intervened and delta >= 0.5)
        decisions.append(
            {
                "group_id": group_id,
                "seed": int(policy["seed"][base]),
                "simulation_time": float(policy["simulation_time"][base]),
                "actor_strategy": "actor_base",
                "candidate_strategy": str(policy["branch_strategy"][alternative]),
                "selected_strategy": str(policy["branch_strategy"][chosen]),
                "raw_physical_gain": raw_gain,
                "predicted_utility_lower_bound": lower_bound,
                "actual_utility_delta": delta,
                "intervened": intervened,
                "candidate_components": dict(scores[alternative]),
                "actor_components": dict(scores[base]),
            }
        )
    count = len(deltas)
    intervention_denominator = max(intervention_count, 1)
    return (
        {
            "group_count": float(count),
            "intervention_count": float(intervention_count),
            "intervention_rate": intervention_count / max(count, 1),
            "total_utility_delta_vs_actor": float(np.sum(deltas)),
            "mean_utility_delta_vs_actor": float(np.mean(deltas)),
            "harm_count": float(harm_count),
            "harm_rate": harm_count / intervention_denominator,
            "unsafe_selection_count": float(unsafe_count),
            "unsafe_selection_rate": unsafe_count / max(count, 1),
            "material_improvement_count": float(material_count),
            "material_improvement_rate": material_count / intervention_denominator,
        },
        decisions,
    )


def _gate_checks(
    metrics: Mapping[str, float],
    *,
    slope: float,
    config: JointTrajectoryMPCConfig,
) -> dict[str, bool]:
    return {
        "positive_physical_score_scale": slope > 0.0,
        "materially_active": metrics["intervention_rate"]
        >= config.minimum_intervention_rate,
        "improves_actor": metrics["total_utility_delta_vs_actor"] > 0.0,
        "zero_material_harm": metrics["harm_count"] == 0.0,
        "zero_unsafe_selection": metrics["unsafe_selection_count"] == 0.0,
    }


def _lower_conformal_quantile(residual: np.ndarray, *, miscoverage: float) -> float:
    values = np.sort(np.asarray(residual, np.float64).reshape(-1))
    if not len(values):
        raise ValueError("Conformal calibration residuals are empty.")
    rank = max(1, int(np.floor(miscoverage * (len(values) + 1))))
    return float(values[min(rank - 1, len(values) - 1)])


def _groups(
    policy: Mapping[str, np.ndarray], indices: np.ndarray
) -> dict[str, list[int]]:
    result: dict[str, list[int]] = {}
    for index in np.asarray(indices, np.int64):
        result.setdefault(str(policy["group_id"][index]), []).append(int(index))
    return result


def _load_sources(
    *,
    checkpoint_dir: Path,
    trajectory_dataset_dir: Path,
    policy_dataset_dir: Path,
) -> dict[str, Any]:
    checkpoint_dir = Path(checkpoint_dir).resolve()
    trajectory_dir = Path(trajectory_dataset_dir).resolve()
    policy_dir = Path(policy_dataset_dir).resolve()
    trajectory_manifest = _read_json(trajectory_dir / "manifest.json")
    policy_manifest = _read_json(policy_dir / "manifest.json")
    checkpoint_manifest = _read_json(checkpoint_dir / "manifest.json")
    policy_path = Path(str(policy_manifest["data_path"]))
    if not policy_path.is_absolute():
        policy_path = (policy_dir / policy_path).resolve()
    checkpoint_dependency = {
        "path": str(checkpoint_dir),
        "checkpoint_sha256": str(checkpoint_manifest["checkpoint_sha256"]),
        "global_step": int(checkpoint_manifest["global_step"]),
    }
    checks = {
        "trajectory_development_only": bool(
            trajectory_manifest.get("development_only")
        ),
        "trajectory_control_unapproved": not bool(
            trajectory_manifest.get("approved_for_control")
        ),
        "seed100_absent": int(trajectory_manifest.get("seed100_access_count", -1)) == 0,
        "policy_hash": _sha256(policy_path) == policy_manifest.get("data_sha256"),
        "trajectory_policy_hash": trajectory_manifest.get(
            "source_dependencies", {}
        ).get("policy_dataset_sha256")
        == policy_manifest.get("data_sha256"),
        "checkpoint_hash": _sha256(checkpoint_dir / "checkpoint.pkl")
        == checkpoint_manifest.get("checkpoint_sha256"),
        "checkpoint_dataset_hash": checkpoint_manifest.get("dataset_metadata", {}).get(
            "dataset_source_sha256"
        )
        == trajectory_manifest.get("content_sha256"),
    }
    if not all(checks.values()):
        raise ValueError(f"Joint trajectory MPC source contract failed: {checks}")
    trajectory_names = (
        "rssm_latent",
        "phase_embedding",
        "agent_mask",
        "agent_condition",
        "seed",
        "simulation_time",
        "counterfactual_group_id",
        "branch_strategy",
    )
    trajectory = {
        name: np.load(trajectory_dir / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        for name in trajectory_names
    }
    with np.load(policy_path, allow_pickle=False) as archive:
        policy = {name: np.asarray(archive[name]) for name in archive.files}
    alignment = {
        "count": len(trajectory["seed"]) == len(policy["seed"]),
        "seed": np.array_equal(trajectory["seed"], policy["seed"]),
        "time": np.allclose(
            trajectory["simulation_time"], policy["simulation_time"], atol=1.0e-6
        ),
        "group": np.array_equal(
            trajectory["counterfactual_group_id"], policy["group_id"]
        ),
        "strategy": np.array_equal(
            trajectory["branch_strategy"], policy["branch_strategy"]
        ),
    }
    if not all(alignment.values()):
        raise ValueError(f"Joint trajectory MPC row alignment failed: {alignment}")
    return {
        "checkpoint_dir": checkpoint_dir,
        "checkpoint_dependency": checkpoint_dependency,
        "trajectory_manifest": trajectory_manifest,
        "policy_manifest": policy_manifest,
        "trajectory": trajectory,
        "policy": policy,
    }


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
