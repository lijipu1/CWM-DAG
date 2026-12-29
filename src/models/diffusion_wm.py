from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from src.models.conflict_pairs import is_coordination_conflict


DIFFUSION_MOVEMENT_ORDER = (
    "E_L", "E_S", "E_R", "S_L", "S_S", "S_R",
    "W_L", "W_S", "W_R", "N_L", "N_S", "N_R",
)


@dataclass(frozen=True)
class DiffusionConfig:
    horizon: int = 25
    samples: int = 32
    diffusion_steps: int = 20
    maximum_agents: int = 32
    trajectory_dimensions: int = 4
    beta_start: float = 1.0e-4
    beta_end: float = 2.0e-2
    trajectory_position_semantics: str = "absolute_normalized_junction"

    def __post_init__(self) -> None:
        if min(self.horizon, self.samples, self.diffusion_steps, self.maximum_agents) <= 0:
            raise ValueError("Diffusion dimensions must be positive.")
        if self.trajectory_dimensions < 2:
            raise ValueError("Trajectory state must include x and y.")
        if not 0.0 < self.beta_start <= self.beta_end < 1.0:
            raise ValueError("Invalid diffusion beta schedule.")
        if self.trajectory_position_semantics not in {
            "absolute_normalized_junction",
            "relative_to_current_agent_state",
        }:
            raise ValueError("Unsupported trajectory position semantics.")


@dataclass(frozen=True)
class DiffusionCondition:
    rssm_latent: np.ndarray
    phase_embedding: np.ndarray
    agent_mask: np.ndarray
    collision_pairs: np.ndarray
    collision_radii: np.ndarray
    agent_state: np.ndarray | None = None


@dataclass(frozen=True)
class DiffusionForecast:
    phase_id: str
    trajectory_samples: np.ndarray
    collision_probability: float
    per_horizon_collision_probability: np.ndarray
    collision_density: np.ndarray


@dataclass(frozen=True)
class PhaseRiskScene:
    agent_mask: np.ndarray
    collision_pairs: np.ndarray
    collision_radii: np.ndarray
    agent_state: np.ndarray | None = None


@dataclass(frozen=True)
class DiffusionConditionGuard:
    mean: np.ndarray
    standard_deviation: np.ndarray
    maximum_rms_z: float

    @classmethod
    def fit(
        cls,
        conditions: np.ndarray,
        *,
        quantile: float = 0.999,
        margin: float = 1.1,
        standard_deviation_floor: float | np.ndarray = 1.0e-3,
    ) -> "DiffusionConditionGuard":
        values = np.asarray(conditions, np.float32)
        if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
            raise ValueError("OOD guard training conditions must be finite rank-2 data.")
        if not 0.5 < quantile <= 1.0 or margin < 1.0:
            raise ValueError("OOD guard quantile or margin is invalid.")
        floor = np.asarray(standard_deviation_floor, np.float32)
        if floor.ndim == 0:
            floor = np.full(values.shape[-1], float(floor), np.float32)
        if floor.shape != (values.shape[-1],) or not np.isfinite(floor).all() or np.any(floor <= 0.0):
            raise ValueError("OOD guard standard-deviation floor is invalid.")
        mean = values.mean(axis=0)
        standard_deviation = np.maximum(values.std(axis=0), floor)
        rms_z = np.sqrt(np.mean(np.square((values - mean) / standard_deviation), axis=1))
        return cls(mean, standard_deviation, float(np.quantile(rms_z, quantile) * margin))

    def allows(self, condition: np.ndarray) -> bool:
        rms_z = self.rms_z(condition)
        return math.isfinite(rms_z) and rms_z <= self.maximum_rms_z

    def rms_z(self, condition: np.ndarray) -> float:
        value = np.asarray(condition, np.float32).reshape(-1)
        if value.shape != self.mean.shape or not np.isfinite(value).all():
            return float("inf")
        return float(
            np.sqrt(np.mean(np.square((value - self.mean) / self.standard_deviation)))
        )

    def save(self, path: Path) -> None:
        np.savez_compressed(
            path,
            mean=self.mean,
            standard_deviation=self.standard_deviation,
            maximum_rms_z=np.asarray(self.maximum_rms_z, np.float32),
        )

    @classmethod
    def load(cls, path: Path) -> "DiffusionConditionGuard":
        with np.load(path, allow_pickle=False) as data:
            return cls(
                np.asarray(data["mean"], np.float32),
                np.asarray(data["standard_deviation"], np.float32),
                float(data["maximum_rms_z"]),
            )


@dataclass(frozen=True)
class ProbabilityCalibrator:
    """A monotonic calibrator fitted on data disjoint from its gate set."""

    offset: float = 0.0
    input_knots: tuple[float, ...] = ()
    output_values: tuple[float, ...] = ()
    method: str = "weighted_isotonic_regression"

    def __post_init__(self) -> None:
        if not math.isfinite(self.offset) or not -1.0 <= self.offset <= 1.0:
            raise ValueError("Probability calibration offset must be finite and bounded.")
        if self.method not in {
            "weighted_isotonic_regression",
            "logit_affine_regression",
            "identity_offset",
        }:
            raise ValueError("Unsupported probability calibration method.")
        if len(self.input_knots) != len(self.output_values):
            raise ValueError("Probability calibration knots and values must have equal length.")
        if self.input_knots and (
            any(not 0.0 <= value <= 1.0 for value in self.input_knots)
            or any(not 0.0 <= value <= 1.0 for value in self.output_values)
            or any(
                left >= right
                for left, right in zip(self.input_knots, self.input_knots[1:])
            )
            or any(
                left > right
                for left, right in zip(self.output_values, self.output_values[1:])
            )
        ):
            raise ValueError("Probability calibration mapping must be bounded and monotonic.")

    @classmethod
    def fit(cls, probability: np.ndarray, target: np.ndarray) -> "ProbabilityCalibrator":
        values = np.asarray(probability, np.float64).reshape(-1)
        labels = np.asarray(target, np.float64).reshape(-1)
        if values.shape != labels.shape or not len(values):
            raise ValueError("Calibration probability and target must have equal non-empty shapes.")
        if not np.isfinite(values).all() or not np.isfinite(labels).all():
            raise ValueError("Probability calibration data must be finite.")
        if np.any((values < 0.0) | (values > 1.0)) or np.any(
            (labels != 0.0) & (labels != 1.0)
        ):
            raise ValueError("Probability calibration expects probabilities and binary targets.")
        knots, inverse = np.unique(values, return_inverse=True)
        weights = np.bincount(inverse).astype(np.float64)
        positives = np.bincount(inverse, weights=labels).astype(np.float64)
        blocks: list[list[float | int]] = []
        for index, (weight, positive) in enumerate(zip(weights, positives)):
            blocks.append([index, index, weight, positive])
            while len(blocks) >= 2:
                previous, current = blocks[-2], blocks[-1]
                previous_mean = float(previous[3]) / float(previous[2])
                current_mean = float(current[3]) / float(current[2])
                if previous_mean <= current_mean:
                    break
                blocks[-2:] = [[
                    int(previous[0]),
                    int(current[1]),
                    float(previous[2]) + float(current[2]),
                    float(previous[3]) + float(current[3]),
                ]]
        fitted = np.zeros(len(knots), np.float64)
        for start, end, weight, positive in blocks:
            fitted[int(start) : int(end) + 1] = float(positive) / float(weight)
        return cls(
            input_knots=tuple(float(value) for value in knots),
            output_values=tuple(float(value) for value in fitted),
        )

    @classmethod
    def fit_logit_affine(
        cls,
        probability: np.ndarray,
        target: np.ndarray,
        *,
        regularization: float = 1.0e-4,
        knot_count: int = 1025,
    ) -> "ProbabilityCalibrator":
        values = np.asarray(probability, np.float64).reshape(-1)
        labels = np.asarray(target, np.float64).reshape(-1)
        if values.shape != labels.shape or not len(values):
            raise ValueError(
                "Calibration probability and target must have equal non-empty shapes."
            )
        if not np.isfinite(values).all() or not np.isfinite(labels).all():
            raise ValueError("Probability calibration data must be finite.")
        if np.any((values < 0.0) | (values > 1.0)) or np.any(
            (labels != 0.0) & (labels != 1.0)
        ):
            raise ValueError(
                "Probability calibration expects probabilities and binary targets."
            )
        if len(np.unique(labels)) != 2:
            raise ValueError("Logit calibration requires both binary classes.")
        if regularization <= 0.0 or knot_count < 16:
            raise ValueError("Logit calibration regularization or knot count is invalid.")

        epsilon = 1.0e-6
        clipped = np.clip(values, epsilon, 1.0 - epsilon)
        feature = np.log(clipped / (1.0 - clipped))
        design = np.stack([feature, np.ones_like(feature)], axis=1)
        parameters = np.asarray([1.0, 0.0], np.float64)

        def objective(candidate: np.ndarray) -> float:
            logits = np.clip(design @ candidate, -40.0, 40.0)
            probability_value = 1.0 / (1.0 + np.exp(-logits))
            log_loss = -np.mean(
                labels * np.log(np.maximum(probability_value, epsilon))
                + (1.0 - labels)
                * np.log(np.maximum(1.0 - probability_value, epsilon))
            )
            penalty = 0.5 * regularization * (
                (candidate[0] - 1.0) ** 2 + candidate[1] ** 2
            )
            return float(log_loss + penalty)

        for _ in range(100):
            logits = np.clip(design @ parameters, -40.0, 40.0)
            fitted = 1.0 / (1.0 + np.exp(-logits))
            weights = np.maximum(fitted * (1.0 - fitted), 1.0e-8)
            gradient = design.T @ (fitted - labels) / len(labels)
            gradient += regularization * (
                parameters - np.asarray([1.0, 0.0], np.float64)
            )
            hessian = (design.T * weights) @ design / len(labels)
            hessian += regularization * np.eye(2, dtype=np.float64)
            step = np.linalg.solve(hessian, gradient)
            if np.linalg.norm(step) < 1.0e-9:
                break
            previous_loss = objective(parameters)
            step_scale = 1.0
            while step_scale >= 1.0e-6:
                candidate = parameters - step_scale * step
                if candidate[0] > 1.0e-4 and objective(candidate) <= previous_loss:
                    parameters = candidate
                    break
                step_scale *= 0.5
            else:
                break

        knots = np.linspace(0.0, 1.0, knot_count, dtype=np.float64)
        knot_input = np.clip(knots, epsilon, 1.0 - epsilon)
        knot_logits = np.log(knot_input / (1.0 - knot_input))
        mapped = 1.0 / (
            1.0
            + np.exp(
                -np.clip(
                    parameters[0] * knot_logits + parameters[1],
                    -40.0,
                    40.0,
                )
            )
        )
        return cls(
            input_knots=tuple(float(value) for value in knots),
            output_values=tuple(float(value) for value in mapped),
            method="logit_affine_regression",
        )

    def apply(self, probability: np.ndarray | float) -> np.ndarray | float:
        values = np.asarray(probability, np.float64)
        if self.input_knots:
            calibrated = np.interp(values, self.input_knots, self.output_values)
        else:
            calibrated = np.clip(values + self.offset, 0.0, 1.0)
        return float(calibrated) if calibrated.ndim == 0 else calibrated

    def save(self, path: Path) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "schema_version": "diffusion_probability_calibrator_v2",
                    "method": self.method,
                    "offset": self.offset,
                    "input_knots": self.input_knots,
                    "output_values": self.output_values,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "ProbabilityCalibrator":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema_version") not in {
            "diffusion_probability_calibrator_v1",
            "diffusion_probability_calibrator_v2",
        }:
            raise ValueError("Unsupported probability calibrator schema.")
        return cls(
            float(payload.get("offset", 0.0)),
            tuple(float(value) for value in payload.get("input_knots", ())),
            tuple(float(value) for value in payload.get("output_values", ())),
            str(
                payload.get(
                    "method",
                    "identity_offset"
                    if not payload.get("input_knots")
                    else "weighted_isotonic_regression",
                )
            ),
        )


class NoisePredictor(Protocol):
    checkpoint_id: str

    def predict_noise(
        self,
        noisy_trajectory: np.ndarray,
        diffusion_step: int,
        condition: DiffusionCondition,
    ) -> np.ndarray:
        ...


class PhaseRiskSceneProvider(Protocol):
    def scene_for(self, candidate: Any) -> PhaseRiskScene:
        ...


class CurrentTrafficSceneProvider:
    """Build collision pairs from the current SUMO state using dataset slot ordering."""

    def __init__(
        self,
        conflict_matrix: Mapping[str, Any],
        *,
        maximum_agents: int = 32,
        junction_center: tuple[float, float] = (0.0, 0.0),
        collision_distance: float = 0.05,
    ) -> None:
        if maximum_agents <= 0 or collision_distance <= 0.0:
            raise ValueError("Scene dimensions and collision distance must be positive.")
        self.conflict_matrix = conflict_matrix.get("matrix", conflict_matrix)
        self.maximum_agents = int(maximum_agents)
        self.junction_center = tuple(float(value) for value in junction_center)
        self.collision_radius = float(collision_distance) / 2.0
        self._states: tuple[Any, ...] = ()

    def update(self, states: Sequence[Any]) -> None:
        center_x, center_y = self.junction_center

        usable = [
            state
            for state in states
            if getattr(state, "movement_id", "") in self.conflict_matrix
            and math.isfinite(float(getattr(state, "x", math.nan)))
            and math.isfinite(float(getattr(state, "y", math.nan)))
        ]
        # The causal counterfactual dataset assigns slots from the lexicographically
        # sorted initial SUMO vehicle IDs. Runtime must preserve that contract.
        self._states = tuple(
            sorted(usable, key=lambda state: str(getattr(state, "vehicle_id", "")))[
                : self.maximum_agents
            ]
        )

    def scene_for(self, candidate: Any) -> PhaseRiskScene:
        if not (
            getattr(candidate, "phase_id", "")
            or getattr(candidate, "candidate_id", "")
        ):
            raise ValueError("Candidate control-plan ID is missing.")
        mask = np.zeros(self.maximum_agents, np.float32)
        radii = np.full(self.maximum_agents, self.collision_radius, np.float32)
        agent_state = np.zeros((self.maximum_agents, 23), np.float32)
        mask[: len(self._states)] = 1.0
        center_x, center_y = self.junction_center
        for index, state in enumerate(self._states):
            agent_state[index, :4] = (
                (float(getattr(state, "x")) - center_x) / 100.0,
                (float(getattr(state, "y")) - center_y) / 100.0,
                float(getattr(state, "speed", 0.0)) / 20.0,
                float(getattr(state, "acceleration", 0.0)) / 10.0,
            )
            movement = str(getattr(state, "movement_id", ""))
            if movement in DIFFUSION_MOVEMENT_ORDER:
                agent_state[index, 4 + DIFFUSION_MOVEMENT_ORDER.index(movement)] = 1.0
            agent_state[index, 16] = float(
                str(getattr(state, "vehicle_type", "")) == "ICV"
            )
            agent_state[index, 17] = float(
                bool(getattr(state, "inside_target_junction", False))
            )
            distance = getattr(state, "distance_to_stop_line", None)
            if distance is not None and math.isfinite(float(distance)):
                agent_state[index, 18] = float(
                    np.clip(float(distance) / 50.0, -1.0, 1.0)
                )
        reservations = {
            str(getattr(item, "vehicle_id", "")): item
            for item in getattr(getattr(candidate, "plan", None), "reservations", ())
        }
        planning_time = float(getattr(candidate, "planning_time", 0.0))
        for index, state in enumerate(self._states):
            reservation = reservations.get(str(getattr(state, "vehicle_id", "")))
            if reservation is not None:
                agent_state[index, 19:23] = (
                    1.0,
                    np.clip(
                        (float(reservation.entry_time) - planning_time) / 12.0,
                        0.0,
                        1.0,
                    ),
                    np.clip(
                        (float(reservation.exit_time) - planning_time) / 20.0,
                        0.0,
                        1.0,
                    ),
                    np.clip(float(reservation.delay_seconds) / 12.0, 0.0, 1.0),
                )
        pairs: list[tuple[int, int]] = []
        for left in range(len(self._states)):
            left_movement = str(getattr(self._states[left], "movement_id"))
            for right in range(left + 1, len(self._states)):
                right_movement = str(getattr(self._states[right], "movement_id"))
                if is_coordination_conflict(
                    self.conflict_matrix, left_movement, right_movement
                ):
                    pairs.append((left, right))
        pair_array = np.asarray(pairs, np.int32).reshape((-1, 2))
        return PhaseRiskScene(mask, pair_array, radii, agent_state)

    def agent_ids(self) -> tuple[str, ...]:
        return tuple(str(getattr(state, "vehicle_id", "")) for state in self._states)


class DiffusionPhaseRiskBackend:
    """Candidate-conditioned risk backend with distributional fail-closed behavior."""

    def __init__(
        self,
        *,
        predictor: NoisePredictor,
        config: DiffusionConfig,
        scene_provider: PhaseRiskSceneProvider,
        phase_library: Mapping[str, Mapping[str, Any]],
        phase_ids: Sequence[str],
        guard: DiffusionConditionGuard,
        probability_calibrator: ProbabilityCalibrator | None = None,
    ) -> None:
        from src.models.diffusion_dataset_builder import encode_phase_embedding

        self.model = ConditionalLatentDiffusion(predictor, config)
        self.scene_provider = scene_provider
        self.phase_library = dict(phase_library)
        self.phase_index = {phase_id: index for index, phase_id in enumerate(phase_ids)}
        self.guard = guard
        self.probability_calibrator = probability_calibrator or ProbabilityCalibrator()
        self._encode_phase_embedding = encode_phase_embedding
        self.checkpoint_id = str(getattr(predictor, "checkpoint_id", ""))
        self.control_approved = bool(getattr(predictor, "control_approved", False))
        self.evaluation_count = 0
        self.ood_count = 0
        self.prediction_count = 0
        self.inference_error_count = 0
        self.maximum_condition_rms_z = 0.0
        # The factorized denoiser is memory-bandwidth bound on this architecture;
        # one candidate per invocation is faster than expanding candidate batches.
        self.candidate_batch_size = 1

    def collision_probability(
        self,
        *,
        rssm_latent: np.ndarray,
        candidate: Any,
        seed: int,
    ) -> float:
        self.evaluation_count += 1
        if candidate.phase_id not in self.phase_index or candidate.phase_id not in self.phase_library:
            return 1.0
        phase = self._encode_phase_embedding(
            candidate.phase_id,
            self.phase_library[candidate.phase_id],
            phase_index=self.phase_index[candidate.phase_id],
            phase_count=len(self.phase_index),
            dimension=self.guard.mean.size - np.asarray(rssm_latent).size,
        )
        condition_vector = np.concatenate(
            [np.asarray(rssm_latent, np.float32).reshape(-1), phase]
        )
        rms_z = self.guard.rms_z(condition_vector)
        self.maximum_condition_rms_z = max(self.maximum_condition_rms_z, rms_z)
        if not math.isfinite(rms_z) or rms_z > self.guard.maximum_rms_z:
            self.ood_count += 1
            return 1.0
        try:
            scene = self.scene_provider.scene_for(candidate)
            condition = DiffusionCondition(
                np.asarray(rssm_latent, np.float32).reshape(-1),
                phase,
                scene.agent_mask,
                scene.collision_pairs,
                scene.collision_radii,
                scene.agent_state,
            )
            raw_probability = self.model.forecast(
                phase_id=candidate.phase_id, condition=condition, seed=seed
            ).collision_probability
            self.prediction_count += 1
            return float(self.probability_calibrator.apply(raw_probability))
        except (KeyError, TypeError, ValueError, FloatingPointError):
            return 1.0

    def collision_probabilities(
        self,
        *,
        rssm_latent: np.ndarray,
        candidates: Sequence[Any],
        seeds: Sequence[int],
    ) -> Mapping[str, float]:
        if len(candidates) != len(seeds):
            raise ValueError("Diffusion candidate and seed counts differ.")
        results: dict[str, float] = {}
        prepared: list[tuple[str, DiffusionCondition, int]] = []
        latent = np.asarray(rssm_latent, np.float32).reshape(-1)
        for candidate, seed in zip(candidates, seeds):
            self.evaluation_count += 1
            if candidate.phase_id not in self.phase_index or candidate.phase_id not in self.phase_library:
                results[candidate.phase_id] = 1.0
                continue
            phase = self._encode_phase_embedding(
                candidate.phase_id,
                self.phase_library[candidate.phase_id],
                phase_index=self.phase_index[candidate.phase_id],
                phase_count=len(self.phase_index),
                dimension=self.guard.mean.size - latent.size,
            )
            condition_vector = np.concatenate([latent, phase])
            rms_z = self.guard.rms_z(condition_vector)
            self.maximum_condition_rms_z = max(self.maximum_condition_rms_z, rms_z)
            if not math.isfinite(rms_z) or rms_z > self.guard.maximum_rms_z:
                self.ood_count += 1
                results[candidate.phase_id] = 1.0
                continue
            scene = self.scene_provider.scene_for(candidate)
            prepared.append(
                (
                    candidate.phase_id,
                    DiffusionCondition(
                        latent,
                        phase,
                        scene.agent_mask,
                        scene.collision_pairs,
                        scene.collision_radii,
                        scene.agent_state,
                    ),
                    int(seed),
                )
            )
        for offset in range(0, len(prepared), self.candidate_batch_size):
            chunk = prepared[offset : offset + self.candidate_batch_size]
            try:
                forecasts = self.model.forecast_batch(chunk)
                self.prediction_count += len(chunk)
                for forecast in forecasts:
                    results[forecast.phase_id] = float(
                        self.probability_calibrator.apply(
                            forecast.collision_probability
                        )
                    )
            except (KeyError, TypeError, ValueError, FloatingPointError):
                for phase_id, _condition, _seed in chunk:
                    results[phase_id] = 1.0
        return results

    def audit(self) -> dict[str, float | int]:
        return {
            "diffusion_risk_evaluation_count": self.evaluation_count,
            "diffusion_prediction_count": self.prediction_count,
            "diffusion_ood_count": self.ood_count,
            "maximum_condition_rms_z": self.maximum_condition_rms_z,
            "condition_rms_z_limit": self.guard.maximum_rms_z,
        }


class DiffusionReservationRiskBackend:
    """Plan-timeline-conditioned Diffusion backend for reservation candidates."""

    def __init__(
        self,
        *,
        predictor: NoisePredictor,
        config: DiffusionConfig,
        scene_provider: PhaseRiskSceneProvider,
        guard: DiffusionConditionGuard,
        planning_horizon_seconds: float = 4.5,
        probability_calibrator: ProbabilityCalibrator | None = None,
        risk_head: Any | None = None,
        condition_audit_path: Path | None = None,
    ) -> None:
        from src.models.diffusion_dataset_builder import (
            encode_reservation_plan_embedding,
        )
        from src.models.reservation_risk_head import risk_head_inputs

        if planning_horizon_seconds <= 0.0:
            raise ValueError("Reservation Diffusion planning horizon must be positive.")
        self.model = ConditionalLatentDiffusion(predictor, config)
        self.scene_provider = scene_provider
        self.guard = guard
        self.planning_horizon_seconds = float(planning_horizon_seconds)
        self.probability_calibrator = probability_calibrator or ProbabilityCalibrator()
        self.risk_head = risk_head
        self.condition_audit_path = (
            Path(condition_audit_path) if condition_audit_path is not None else None
        )
        self.observed_conditions: list[np.ndarray] = []
        self.observed_candidate_ids: list[str] = []
        self.observed_planning_times: list[float] = []
        self.observed_rms_z: list[float] = []
        self.observed_prediction_condition_indices: list[int] = []
        self.observed_risk_features: list[np.ndarray] = []
        self.observed_agent_ids: list[tuple[str, ...]] = []
        self._risk_head_inputs = risk_head_inputs
        self._encode_plan_embedding = encode_reservation_plan_embedding
        self.checkpoint_id = str(getattr(predictor, "checkpoint_id", ""))
        self.control_approved = bool(getattr(predictor, "control_approved", False))
        self.evaluation_count = 0
        self.ood_count = 0
        self.prediction_count = 0
        self.inference_error_count = 0
        self.maximum_condition_rms_z = 0.0
        self.maximum_latent_rms_z = 0.0
        self.maximum_plan_embedding_rms_z = 0.0
        self.last_batch_evaluation_count = 0
        self.last_batch_prediction_count = 0
        self.last_batch_ood_count = 0
        self.last_batch_inference_error_count = 0
        self.last_batch_invalid_candidate_count = 0

    def collision_probability(
        self,
        *,
        rssm_latent: np.ndarray,
        candidate: Any,
        seed: int,
    ) -> float:
        return self.collision_probabilities(
            rssm_latent=rssm_latent,
            candidates=(candidate,),
            seeds=(seed,),
        )[candidate.candidate_id]

    def collision_probabilities(
        self,
        *,
        rssm_latent: np.ndarray,
        candidates: Sequence[Any],
        seeds: Sequence[int],
    ) -> dict[str, float]:
        if len(candidates) != len(seeds):
            raise ValueError("Reservation Diffusion candidate and seed counts differ.")
        self.last_batch_evaluation_count = 0
        self.last_batch_prediction_count = 0
        self.last_batch_ood_count = 0
        self.last_batch_inference_error_count = 0
        self.last_batch_invalid_candidate_count = 0
        latent = np.asarray(rssm_latent, np.float32).reshape(-1)
        embedding_dimension = self.guard.mean.size - latent.size
        results: dict[str, float] = {}
        for candidate, seed in zip(candidates, seeds):
            candidate_id = str(getattr(candidate, "candidate_id", ""))
            self.evaluation_count += 1
            self.last_batch_evaluation_count += 1
            if not candidate_id or not bool(getattr(candidate, "feasible", False)):
                self.last_batch_invalid_candidate_count += 1
                results[candidate_id] = 1.0
                continue
            embedding = self._encode_plan_embedding(
                candidate,
                simulation_time=float(candidate.planning_time),
                dimension=embedding_dimension,
                planning_horizon_seconds=self.planning_horizon_seconds,
            )
            condition_vector = np.concatenate([latent, embedding])
            rms_z = self.guard.rms_z(condition_vector)
            self.observed_conditions.append(condition_vector.copy())
            self.observed_candidate_ids.append(candidate_id)
            self.observed_planning_times.append(
                float(getattr(candidate, "planning_time", 0.0))
            )
            self.observed_rms_z.append(rms_z)
            self.maximum_condition_rms_z = max(self.maximum_condition_rms_z, rms_z)
            latent_z = (
                latent - self.guard.mean[: latent.size]
            ) / self.guard.standard_deviation[: latent.size]
            embedding_z = (
                embedding - self.guard.mean[latent.size :]
            ) / self.guard.standard_deviation[latent.size :]
            self.maximum_latent_rms_z = max(
                self.maximum_latent_rms_z,
                float(np.sqrt(np.mean(np.square(latent_z)))),
            )
            self.maximum_plan_embedding_rms_z = max(
                self.maximum_plan_embedding_rms_z,
                float(np.sqrt(np.mean(np.square(embedding_z)))),
            )
            if not math.isfinite(rms_z) or rms_z > self.guard.maximum_rms_z:
                self.ood_count += 1
                self.last_batch_ood_count += 1
                results[candidate_id] = 1.0
                continue
            try:
                scene = self.scene_provider.scene_for(candidate)
                if self.risk_head is not None:
                    if scene.agent_state is None:
                        raise ValueError(
                            "Reservation risk head requires per-agent state."
                        )
                    pair_mask = np.zeros(
                        (len(scene.agent_mask), len(scene.agent_mask)), bool
                    )
                    for left, right in np.asarray(
                        scene.collision_pairs, np.int32
                    ).reshape((-1, 2)):
                        pair_mask[left, right] = True
                        pair_mask[right, left] = True
                    features = self._risk_head_inputs(
                        latent[None, :],
                        embedding[None, :],
                        np.asarray(scene.agent_state, np.float32)[None, ...],
                        np.asarray(scene.agent_mask, np.float32)[None, ...],
                        pair_mask[None, ...],
                    )
                    self.observed_prediction_condition_indices.append(
                        len(self.observed_conditions) - 1
                    )
                    self.observed_risk_features.append(features[0].copy())
                    agent_ids = getattr(self.scene_provider, "agent_ids", lambda: ())()
                    self.observed_agent_ids.append(tuple(str(value) for value in agent_ids))
                    raw_probability = float(self.risk_head.predict(features)[0])
                else:
                    condition = DiffusionCondition(
                        latent,
                        embedding,
                        scene.agent_mask,
                        scene.collision_pairs,
                        scene.collision_radii,
                        scene.agent_state,
                    )
                    raw_probability = self.model.forecast(
                        phase_id=candidate_id,
                        condition=condition,
                        seed=int(seed),
                    ).collision_probability
                self.prediction_count += 1
                self.last_batch_prediction_count += 1
                results[candidate_id] = float(
                    self.probability_calibrator.apply(raw_probability)
                )
            except (KeyError, TypeError, ValueError, FloatingPointError):
                self.inference_error_count += 1
                self.last_batch_inference_error_count += 1
                results[candidate_id] = 1.0
        return results

    def audit(self) -> dict[str, float | int | str]:
        self._save_condition_audit()
        return {
            "reservation_diffusion_condition_schema": (
                "reservation_plan_v2_64d_plus_agent_assigned_window_v3_23d"
            ),
            "reservation_diffusion_probability_source": (
                "supervised_critical_conflict_head"
                if self.risk_head is not None
                else "diffusion_trajectory_monte_carlo"
            ),
            "reservation_diffusion_risk_evaluation_count": self.evaluation_count,
            "reservation_diffusion_prediction_count": self.prediction_count,
            "reservation_diffusion_inference_error_count": (
                self.inference_error_count
            ),
            "reservation_diffusion_ood_count": self.ood_count,
            "reservation_diffusion_maximum_condition_rms_z": (
                self.maximum_condition_rms_z
            ),
            "reservation_diffusion_condition_rms_z_limit": (
                self.guard.maximum_rms_z
            ),
            "reservation_diffusion_maximum_latent_rms_z": (
                self.maximum_latent_rms_z
            ),
            "reservation_diffusion_maximum_plan_embedding_rms_z": (
                self.maximum_plan_embedding_rms_z
            ),
            "reservation_diffusion_last_batch_evaluation_count": (
                self.last_batch_evaluation_count
            ),
            "reservation_diffusion_last_batch_prediction_count": (
                self.last_batch_prediction_count
            ),
            "reservation_diffusion_last_batch_ood_count": (
                self.last_batch_ood_count
            ),
            "reservation_diffusion_last_batch_inference_error_count": (
                self.last_batch_inference_error_count
            ),
        }

    def _save_condition_audit(self) -> None:
        if self.condition_audit_path is None or not self.observed_conditions:
            return
        self.condition_audit_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.condition_audit_path,
            condition=np.stack(self.observed_conditions).astype(np.float32),
            candidate_id=np.asarray(self.observed_candidate_ids, dtype="U64"),
            planning_time=np.asarray(self.observed_planning_times, np.float32),
            rms_z=np.asarray(self.observed_rms_z, np.float32),
            prediction_condition_index=np.asarray(
                self.observed_prediction_condition_indices, np.int32
            ),
            risk_feature=np.asarray(self.observed_risk_features, np.float32),
            agent_id=_padded_string_rows(self.observed_agent_ids),
        )


class ConditionalLatentDiffusion:
    """Framework-neutral sampler conditioned on the frozen roadside RSSM latent."""

    def __init__(self, predictor: NoisePredictor, config: DiffusionConfig | None = None) -> None:
        self.predictor = predictor
        self.config = config or DiffusionConfig()
        if not getattr(predictor, "checkpoint_id", ""):
            raise ValueError("A reviewed diffusion checkpoint identifier is required.")
        self.betas = np.linspace(
            self.config.beta_start,
            self.config.beta_end,
            self.config.diffusion_steps,
            dtype=np.float64,
        )
        self.alphas = 1.0 - self.betas
        self.alpha_bars = np.cumprod(self.alphas)
        previous_alpha_bars = np.concatenate(
            [np.ones(1, dtype=np.float64), self.alpha_bars[:-1]]
        )
        self.posterior_variances = self.betas * (
            (1.0 - previous_alpha_bars) / (1.0 - self.alpha_bars)
        )

    def forecast(self, *, phase_id: str, condition: DiffusionCondition, seed: int) -> DiffusionForecast:
        self._validate_condition(condition)
        rng = np.random.default_rng(seed)
        shape = (
            self.config.samples,
            self.config.horizon,
            self.config.maximum_agents,
            self.config.trajectory_dimensions,
        )
        trajectory = rng.standard_normal(shape).astype(np.float32)
        fast_sampler = getattr(self.predictor, "sample_trajectories", None)
        if callable(fast_sampler):
            noises = np.zeros((self.config.diffusion_steps, *shape), np.float32)
            for step in range(self.config.diffusion_steps - 1, 0, -1):
                noises[step] = rng.standard_normal(shape).astype(np.float32)
            trajectory = np.asarray(
                fast_sampler(trajectory, noises, condition), dtype=np.float32
            )
            if trajectory.shape != shape or not np.isfinite(trajectory).all():
                raise ValueError("Diffusion fast sampler returned an invalid tensor.")
        else:
            for step in range(self.config.diffusion_steps - 1, -1, -1):
                predicted_noise = np.asarray(
                    self.predictor.predict_noise(trajectory, step, condition), dtype=np.float32
                )
                if predicted_noise.shape != trajectory.shape or not np.isfinite(predicted_noise).all():
                    raise ValueError("Diffusion noise predictor returned an invalid tensor.")
                alpha = self.alphas[step]
                alpha_bar = self.alpha_bars[step]
                mean = (trajectory - ((1.0 - alpha) / math.sqrt(1.0 - alpha_bar)) * predicted_noise) / math.sqrt(alpha)
                if step:
                    mean += math.sqrt(
                        self.posterior_variances[step]
                    ) * rng.standard_normal(shape).astype(np.float32)
                trajectory = mean.astype(np.float32)
        trajectory = self._absolute_trajectory(trajectory, condition)
        per_step, density, any_horizon_probability = collision_statistics(
            trajectory, condition
        )
        return DiffusionForecast(
            phase_id=phase_id,
            trajectory_samples=trajectory,
            collision_probability=float(
                np.clip(any_horizon_probability, 0.0, 1.0)
            ),
            per_horizon_collision_probability=per_step,
            collision_density=density,
        )

    def forecast_batch(
        self,
        items: Sequence[tuple[str, DiffusionCondition, int]],
    ) -> tuple[DiffusionForecast, ...]:
        if not items:
            return ()
        batch_sampler = getattr(self.predictor, "sample_trajectory_batch", None)
        if not callable(batch_sampler):
            return tuple(
                self.forecast(phase_id=phase_id, condition=condition, seed=seed)
                for phase_id, condition, seed in items
            )
        shape = (
            self.config.samples,
            self.config.horizon,
            self.config.maximum_agents,
            self.config.trajectory_dimensions,
        )
        initial: list[np.ndarray] = []
        noises: list[np.ndarray] = []
        condition_vectors: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        agent_conditions: list[np.ndarray] = []
        agent_condition_dimension = int(
            getattr(self.predictor, "agent_condition_dimension", 0)
        )
        for _phase_id, condition, seed in items:
            self._validate_condition(condition)
            rng = np.random.default_rng(seed)
            initial.append(rng.standard_normal(shape).astype(np.float32))
            candidate_noise = np.zeros(
                (self.config.diffusion_steps, *shape), np.float32
            )
            for step in range(self.config.diffusion_steps - 1, 0, -1):
                candidate_noise[step] = rng.standard_normal(shape).astype(np.float32)
            noises.append(candidate_noise)
            condition_vectors.append(
                np.concatenate(
                    [condition.rssm_latent.reshape(-1), condition.phase_embedding.reshape(-1)]
                ).astype(np.float32)
            )
            masks.append(np.asarray(condition.agent_mask, np.float32))
            if agent_condition_dimension:
                state = np.asarray(condition.agent_state, np.float32)
                expected = (
                    self.config.maximum_agents,
                    agent_condition_dimension,
                )
                if state.shape != expected:
                    raise ValueError(
                        "Diffusion per-agent state does not match predictor metadata."
                    )
                agent_conditions.append(state)
            else:
                agent_conditions.append(
                    np.zeros((self.config.maximum_agents, 0), np.float32)
                )
        sampled = np.asarray(
            batch_sampler(
                np.stack(initial),
                np.stack(noises, axis=1),
                np.stack(condition_vectors),
                np.stack(masks),
                np.stack(agent_conditions),
            ),
            np.float32,
        )
        expected = (len(items), *shape)
        if sampled.shape != expected or not np.isfinite(sampled).all():
            raise ValueError("Diffusion batch sampler returned an invalid tensor.")
        forecasts: list[DiffusionForecast] = []
        for sample, (phase_id, condition, _seed) in zip(sampled, items):
            sample = self._absolute_trajectory(sample, condition)
            per_step, density, any_horizon_probability = collision_statistics(
                sample, condition
            )
            forecasts.append(
                DiffusionForecast(
                    phase_id=phase_id,
                    trajectory_samples=sample,
                    collision_probability=float(
                        np.clip(any_horizon_probability, 0.0, 1.0)
                    ),
                    per_horizon_collision_probability=per_step,
                    collision_density=density,
                )
            )
        return tuple(forecasts)
    def _absolute_trajectory(
        self, trajectory: np.ndarray, condition: DiffusionCondition
    ) -> np.ndarray:
        if self.config.trajectory_position_semantics == "absolute_normalized_junction":
            return trajectory
        if condition.agent_state is None or condition.agent_state.shape[1] < 2:
            raise ValueError("Relative trajectories require current per-agent positions.")
        result = np.asarray(trajectory, np.float32).copy()
        result[..., :2] += condition.agent_state[None, None, :, :2]
        return result

    def _validate_condition(self, condition: DiffusionCondition) -> None:
        if condition.agent_mask.shape != (self.config.maximum_agents,):
            raise ValueError("agent_mask shape does not match maximum_agents.")
        if condition.collision_radii.shape != (self.config.maximum_agents,):
            raise ValueError("collision_radii shape does not match maximum_agents.")
        if condition.collision_pairs.ndim != 2 or condition.collision_pairs.shape[-1] != 2:
            raise ValueError("collision_pairs must have shape [pair, 2].")
        if np.any(condition.collision_radii < 0.0):
            raise ValueError("collision_radii must be non-negative.")
        if condition.agent_state is not None and (
            condition.agent_state.ndim != 2
            or condition.agent_state.shape[0] != self.config.maximum_agents
        ):
            raise ValueError("agent_state must have shape [maximum_agents, features].")
        for value in (condition.rssm_latent, condition.phase_embedding, condition.agent_mask, condition.collision_radii):
            if not np.isfinite(value).all():
                raise ValueError("Diffusion condition contains NaN or Inf.")
        if condition.agent_state is not None and not np.isfinite(
            condition.agent_state
        ).all():
            raise ValueError("Diffusion agent state contains NaN or Inf.")


def _padded_string_rows(rows: Sequence[Sequence[str]]) -> np.ndarray:
    width = max((len(row) for row in rows), default=0)
    result = np.full((len(rows), width), "", dtype="U64")
    for index, row in enumerate(rows):
        result[index, : len(row)] = tuple(str(value) for value in row)
    return result


def collision_risk(
    trajectories: np.ndarray,
    condition: DiffusionCondition,
) -> tuple[np.ndarray, np.ndarray]:
    per_step, pair_hits, _any_horizon_probability = collision_statistics(
        trajectories, condition
    )
    return per_step, pair_hits


def collision_statistics(
    trajectories: np.ndarray,
    condition: DiffusionCondition,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Match calibration semantics: probability of any collision over the horizon."""

    samples, horizon, agents, dimensions = trajectories.shape
    if dimensions < 2 or agents != condition.agent_mask.shape[0]:
        raise ValueError("Trajectory tensor and condition are incompatible.")
    collided = np.zeros((samples, horizon), dtype=bool)
    pair_hits = np.zeros((horizon, len(condition.collision_pairs)), dtype=np.float64)
    for pair_index, (left, right) in enumerate(condition.collision_pairs.astype(int)):
        if not (0 <= left < agents and 0 <= right < agents):
            raise ValueError("collision_pairs contains an invalid agent index.")
        if not (condition.agent_mask[left] and condition.agent_mask[right]):
            continue
        delta = trajectories[:, :, left, :2] - trajectories[:, :, right, :2]
        distance = np.linalg.norm(delta, axis=-1)
        threshold = condition.collision_radii[left] + condition.collision_radii[right]
        hit = distance <= threshold
        collided |= hit
        pair_hits[:, pair_index] = hit.mean(axis=0)
    return collided.mean(axis=0), pair_hits, float(collided.any(axis=1).mean())
