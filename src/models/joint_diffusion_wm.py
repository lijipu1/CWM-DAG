from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import numpy as np

from src.control.joint_coordination import (
    JointCoordinationAction,
    JointCoordinationContext,
    JointCoordinationPlan,
)
from src.models.conflict_pairs import is_coordination_conflict
from src.models.diffusion_wm import (
    DIFFUSION_MOVEMENT_ORDER,
    ConditionalLatentDiffusion,
    DiffusionCondition,
    DiffusionConditionGuard,
    DiffusionConfig,
    DiffusionForecast,
    NoisePredictor,
    ProbabilityCalibrator,
    collision_statistics,
)


JOINT_DIFFUSION_CONDITION_SCHEMA = (
    "joint_plan_v1_128d_plus_stable_agent_plan_v1_27d"
)
JOINT_PLAN_EMBEDDING_MINIMUM_DIMENSION = 128
JOINT_AGENT_CONDITION_DIMENSION = 27


@dataclass(frozen=True)
class JointKinematicProjectionConfig:
    step_seconds: float = 0.2
    position_scale_meters: float = 100.0
    speed_scale_mps: float = 20.0
    acceleration_scale_mps2: float = 10.0
    maximum_speed_mps: float = 15.0
    maximum_acceleration_mps2: float = 3.0
    maximum_braking_mps2: float = 4.5
    maximum_jerk_mps3: float = 10.0
    maximum_yaw_rate_radians_per_second: float = 0.9
    maximum_lateral_acceleration_mps2: float = 3.0
    raw_acceleration_weight: float = 0.25

    def __post_init__(self) -> None:
        positive = (
            self.step_seconds,
            self.position_scale_meters,
            self.speed_scale_mps,
            self.acceleration_scale_mps2,
            self.maximum_speed_mps,
            self.maximum_acceleration_mps2,
            self.maximum_braking_mps2,
            self.maximum_jerk_mps3,
            self.maximum_yaw_rate_radians_per_second,
            self.maximum_lateral_acceleration_mps2,
        )
        if min(positive) <= 0.0:
            raise ValueError("Joint kinematic projection values must be positive.")
        if not 0.0 <= self.raw_acceleration_weight <= 1.0:
            raise ValueError("Joint raw acceleration weight must be in [0, 1].")


class JointKinematicTrajectoryProjector:
    """Map raw Diffusion cells to a continuous, bounded vehicle trajectory.

    The denoiser predicts every future time cell jointly but does not enforce
    integration identities. This projection retains its sampled speed/path
    variation while imposing bounded longitudinal and lateral dynamics before
    a trajectory is used for collision geometry.
    """

    def __init__(
        self, config: JointKinematicProjectionConfig | None = None
    ) -> None:
        self.config = config or JointKinematicProjectionConfig()
        self.projection_count = 0
        self.raw_speed_violation_count = 0
        self.raw_acceleration_violation_count = 0
        self.projected_speed_violation_count = 0
        self.projected_acceleration_violation_count = 0
        self.maximum_projected_kinematic_residual_m = 0.0
        self.last_audit: dict[str, float | int | bool] = {}

    def project(
        self,
        trajectory_samples: np.ndarray,
        agent_state: np.ndarray,
        agent_mask: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, float | int | bool]]:
        raw = np.asarray(trajectory_samples, np.float32)
        state = np.asarray(agent_state, np.float32)
        mask = np.asarray(agent_mask, np.float32)
        if raw.ndim != 4 or raw.shape[-1] < 4:
            raise ValueError(
                "Joint kinematic projection expects [sample, horizon, agent, state]."
            )
        if state.shape != (raw.shape[2], JOINT_AGENT_CONDITION_DIMENSION):
            raise ValueError("Joint kinematic agent state shape is invalid.")
        if mask.shape != (raw.shape[2],):
            raise ValueError("Joint kinematic agent mask shape is invalid.")
        if not np.isfinite(raw).all() or not np.isfinite(state).all():
            raise ValueError("Joint kinematic projection input contains NaN or Inf.")

        config = self.config
        result = np.zeros_like(raw)
        active = np.flatnonzero(mask > 0.5)
        raw_speed_violation_count = 0
        raw_acceleration_violation_count = 0
        maximum_residual = 0.0
        absolute_adjustment: list[float] = []
        for sample_index in range(raw.shape[0]):
            for agent_index in active:
                raw_agent = raw[sample_index, :, agent_index, :]
                raw_speed = raw_agent[:, 2] * config.speed_scale_mps
                raw_acceleration = (
                    raw_agent[:, 3] * config.acceleration_scale_mps2
                )
                raw_speed_violation_count += int(
                    np.count_nonzero(
                        (raw_speed < 0.0)
                        | (raw_speed > config.maximum_speed_mps)
                    )
                )
                raw_acceleration_violation_count += int(
                    np.count_nonzero(
                        (raw_acceleration < -config.maximum_braking_mps2)
                        | (
                            raw_acceleration
                            > config.maximum_acceleration_mps2
                        )
                    )
                )
                projected = self._project_agent(raw_agent, state[agent_index])
                result[sample_index, :, agent_index, :] = projected
                absolute_adjustment.append(
                    float(np.mean(np.abs(projected - raw_agent)))
                )
                maximum_residual = max(
                    maximum_residual,
                    self._maximum_kinematic_residual_m(
                        projected, state[agent_index]
                    ),
                )

        active_cells = max(raw.shape[0] * raw.shape[1] * len(active), 1)
        projected_speed = result[:, :, active, 2] * config.speed_scale_mps
        projected_acceleration = (
            result[:, :, active, 3] * config.acceleration_scale_mps2
        )
        projected_speed_violation_count = int(
            np.count_nonzero(
                (projected_speed < -1.0e-6)
                | (projected_speed > config.maximum_speed_mps + 1.0e-6)
            )
        )
        projected_acceleration_violation_count = int(
            np.count_nonzero(
                (projected_acceleration < -config.maximum_braking_mps2 - 1.0e-6)
                | (
                    projected_acceleration
                    > config.maximum_acceleration_mps2 + 1.0e-6
                )
            )
        )
        audit: dict[str, float | int | bool] = {
            "kinematic_projection_applied": True,
            "active_agent_count": int(len(active)),
            "trajectory_sample_count": int(raw.shape[0]),
            "raw_speed_violation_count": raw_speed_violation_count,
            "raw_speed_violation_rate": raw_speed_violation_count / active_cells,
            "raw_acceleration_violation_count": raw_acceleration_violation_count,
            "raw_acceleration_violation_rate": (
                raw_acceleration_violation_count / active_cells
            ),
            "projected_speed_violation_count": projected_speed_violation_count,
            "projected_acceleration_violation_count": (
                projected_acceleration_violation_count
            ),
            "maximum_projected_kinematic_residual_m": maximum_residual,
            "mean_absolute_normalized_projection_adjustment": (
                float(np.mean(absolute_adjustment))
                if absolute_adjustment
                else 0.0
            ),
            "all_projected_dynamics_valid": bool(
                projected_speed_violation_count == 0
                and projected_acceleration_violation_count == 0
                and maximum_residual <= 1.0e-5
            ),
        }
        self.projection_count += 1
        self.raw_speed_violation_count += raw_speed_violation_count
        self.raw_acceleration_violation_count += raw_acceleration_violation_count
        self.projected_speed_violation_count += projected_speed_violation_count
        self.projected_acceleration_violation_count += (
            projected_acceleration_violation_count
        )
        self.maximum_projected_kinematic_residual_m = max(
            self.maximum_projected_kinematic_residual_m, maximum_residual
        )
        self.last_audit = audit
        return result, audit

    def _project_agent(
        self, raw: np.ndarray, state: np.ndarray
    ) -> np.ndarray:
        config = self.config
        horizon = raw.shape[0]
        times = (
            np.arange(1, horizon + 1, dtype=np.float64)
            * config.step_seconds
        )
        initial_position = np.asarray(state[:2], np.float64)
        initial_speed = float(
            np.clip(
                state[2] * config.speed_scale_mps,
                0.0,
                config.maximum_speed_mps,
            )
        )
        initial_acceleration = float(
            np.clip(
                state[3] * config.acceleration_scale_mps2,
                -config.maximum_braking_mps2,
                config.maximum_acceleration_mps2,
            )
        )
        initial_heading = _initial_movement_heading(state, raw)
        initial_velocity = np.asarray(
            (math.cos(initial_heading), math.sin(initial_heading)), np.float64
        ) * (initial_speed / config.position_scale_meters)

        # Constrained cubic fit: p(0) and p'(0) are the observed vehicle state;
        # only curvature terms are fitted to the sampled Diffusion path.
        design = np.stack((times**2, times**3), axis=1)
        residual_target = (
            np.asarray(raw[:, :2], np.float64)
            - initial_position[None, :]
            - times[:, None] * initial_velocity[None, :]
        )
        coefficients = np.linalg.lstsq(
            design, residual_target, rcond=None
        )[0]
        derivative = (
            initial_velocity[None, :]
            + 2.0 * times[:, None] * coefficients[0][None, :]
            + 3.0 * np.square(times)[:, None] * coefficients[1][None, :]
        )

        projected = np.zeros_like(raw)
        position = initial_position.copy()
        speed = initial_speed
        acceleration = initial_acceleration
        heading = initial_heading
        for index in range(horizon):
            desired_speed = float(
                np.clip(
                    raw[index, 2] * config.speed_scale_mps,
                    0.0,
                    config.maximum_speed_mps,
                )
            )
            desired_acceleration = float(
                np.clip(
                    raw[index, 3] * config.acceleration_scale_mps2,
                    -config.maximum_braking_mps2,
                    config.maximum_acceleration_mps2,
                )
            )
            tracking_acceleration = (
                desired_speed - speed
            ) / config.step_seconds
            weight = config.raw_acceleration_weight
            proposed_acceleration = (
                weight * desired_acceleration
                + (1.0 - weight) * tracking_acceleration
            )
            maximum_acceleration_change = (
                config.maximum_jerk_mps3 * config.step_seconds
            )
            proposed_acceleration = float(
                np.clip(
                    proposed_acceleration,
                    acceleration - maximum_acceleration_change,
                    acceleration + maximum_acceleration_change,
                )
            )
            acceleration = float(
                np.clip(
                    proposed_acceleration,
                    -config.maximum_braking_mps2,
                    config.maximum_acceleration_mps2,
                )
            )
            next_speed = float(
                np.clip(
                    speed + acceleration * config.step_seconds,
                    0.0,
                    config.maximum_speed_mps,
                )
            )
            # Recompute acceleration when clipping at zero or maximum speed.
            acceleration = (next_speed - speed) / config.step_seconds
            tangent = derivative[index]
            if float(np.linalg.norm(tangent)) > 1.0e-8:
                desired_heading = math.atan2(tangent[1], tangent[0])
            else:
                desired_heading = heading
            average_speed = 0.5 * (speed + next_speed)
            yaw_rate_limit = min(
                config.maximum_yaw_rate_radians_per_second,
                config.maximum_lateral_acceleration_mps2
                / max(average_speed, 1.0),
            )
            heading_delta = float(
                np.clip(
                    _wrapped_angle(desired_heading - heading),
                    -yaw_rate_limit * config.step_seconds,
                    yaw_rate_limit * config.step_seconds,
                )
            )
            midpoint_heading = heading + 0.5 * heading_delta
            distance = (
                average_speed
                * config.step_seconds
                / config.position_scale_meters
            )
            position += distance * np.asarray(
                (math.cos(midpoint_heading), math.sin(midpoint_heading)),
                np.float64,
            )
            heading = _wrapped_angle(heading + heading_delta)
            speed = next_speed
            projected[index, :4] = (
                position[0],
                position[1],
                speed / config.speed_scale_mps,
                acceleration / config.acceleration_scale_mps2,
            )
            if projected.shape[1] > 4:
                projected[index, 4:] = raw[index, 4:]
        return projected

    def _maximum_kinematic_residual_m(
        self, projected: np.ndarray, state: np.ndarray
    ) -> float:
        config = self.config
        previous_position = np.asarray(state[:2], np.float32)
        previous_speed = float(state[2] * config.speed_scale_mps)
        maximum = 0.0
        for row in projected:
            speed = float(row[2] * config.speed_scale_mps)
            actual_distance = float(
                np.linalg.norm(row[:2] - previous_position)
                * config.position_scale_meters
            )
            expected_distance = (
                0.5 * (previous_speed + speed) * config.step_seconds
            )
            maximum = max(maximum, abs(actual_distance - expected_distance))
            previous_position = row[:2]
            previous_speed = speed
        return maximum

    def audit(self) -> dict[str, float | int | bool]:
        return {
            "kinematic_projection_count": self.projection_count,
            "raw_speed_violation_count": self.raw_speed_violation_count,
            "raw_acceleration_violation_count": (
                self.raw_acceleration_violation_count
            ),
            "projected_speed_violation_count": (
                self.projected_speed_violation_count
            ),
            "projected_acceleration_violation_count": (
                self.projected_acceleration_violation_count
            ),
            "maximum_projected_kinematic_residual_m": (
                self.maximum_projected_kinematic_residual_m
            ),
        }


def _initial_movement_heading(
    agent_state: np.ndarray, raw: np.ndarray
) -> float:
    movement = int(np.argmax(agent_state[4:16]))
    if float(agent_state[4 + movement]) > 0.5:
        approach = movement // 3
        return (math.pi, math.pi / 2.0, 0.0, -math.pi / 2.0)[approach]
    delta = np.asarray(raw[0, :2] - agent_state[:2], np.float64)
    if float(np.linalg.norm(delta)) > 1.0e-8:
        return math.atan2(delta[1], delta[0])
    return 0.0


def _wrapped_angle(value: float) -> float:
    return (float(value) + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class JointPlanRiskScene:
    agent_ids: tuple[str | None, ...]
    controlled_icv_ids: frozenset[str]
    agent_mask: np.ndarray
    collision_pairs: np.ndarray
    collision_radii: np.ndarray
    agent_state: np.ndarray

    def __post_init__(self) -> None:
        count = len(self.agent_ids)
        if self.agent_mask.shape != (count,):
            raise ValueError("Joint Diffusion agent mask shape is invalid.")
        if self.collision_radii.shape != (count,):
            raise ValueError("Joint Diffusion collision radii shape is invalid.")
        if self.agent_state.shape != (count, JOINT_AGENT_CONDITION_DIMENSION):
            raise ValueError("Joint Diffusion per-agent condition shape is invalid.")
        if (
            self.collision_pairs.ndim != 2
            or self.collision_pairs.shape[-1] != 2
        ):
            raise ValueError("Joint Diffusion collision pairs must have shape [pair, 2].")


@dataclass(frozen=True)
class JointPlanRiskAssessment:
    status: str
    collision_probability: float
    raw_collision_probability: float
    per_horizon_collision_probability: tuple[float, ...]
    pair_collision_probabilities: Mapping[tuple[str, str], float]
    vehicle_collision_probabilities: Mapping[str, float]
    condition_rms_z: float
    checkpoint_id: str
    control_approved: bool
    error: str = ""

    @property
    def valid_prediction(self) -> bool:
        return self.status == "predicted"

    def highest_risk_controlled_vehicle_ids(
        self,
        plan: JointCoordinationPlan,
        action: JointCoordinationAction,
    ) -> tuple[str, ...]:
        """Return the smallest controllable subset implicated by maximum pair risk."""

        planned = {passage.vehicle_id for passage in plan.passages}
        if not planned:
            return ()
        intent_by_id = {intent.vehicle_id: intent for intent in action.intents}
        candidates = [
            (risk, pair)
            for pair, risk in self.pair_collision_probabilities.items()
            if planned.intersection(pair)
        ]
        if not candidates:
            return (
                min(
                    planned,
                    key=lambda vehicle_id: (
                        intent_by_id.get(vehicle_id).priority
                        if vehicle_id in intent_by_id
                        else 0.0,
                        vehicle_id,
                    ),
                ),
            )
        maximum = max(risk for risk, _pair in candidates)
        implicated = set()
        for risk, pair in candidates:
            if risk + 1.0e-9 < maximum:
                continue
            implicated.update(planned.intersection(pair))
        if not implicated:
            return ()
        # An ICV-HDV pair has only one controllable member. For an ICV-ICV pair,
        # remove the lower-priority trajectory and preserve the more urgent one.
        selected = min(
            implicated,
            key=lambda vehicle_id: (
                intent_by_id.get(vehicle_id).priority
                if vehicle_id in intent_by_id
                else 0.0,
                -float(
                    self.vehicle_collision_probabilities.get(vehicle_id, 0.0)
                ),
                vehicle_id,
            ),
        )
        return (selected,)

    def to_audit_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "collision_probability": self.collision_probability,
            "raw_collision_probability": self.raw_collision_probability,
            "maximum_horizon_probability": max(
                self.per_horizon_collision_probability, default=0.0
            ),
            "maximum_pair_probability": max(
                self.pair_collision_probabilities.values(), default=0.0
            ),
            "pair_collision_probabilities": {
                f"{left}|{right}": value
                for (left, right), value in self.pair_collision_probabilities.items()
            },
            "vehicle_collision_probabilities": dict(
                self.vehicle_collision_probabilities
            ),
            "condition_rms_z": self.condition_rms_z,
            "checkpoint_id": self.checkpoint_id,
            "control_approved": self.control_approved,
            "error": self.error,
        }


def encode_joint_plan_embedding(
    plan: JointCoordinationPlan,
    action: JointCoordinationAction,
    *,
    dimension: int,
    planning_horizon_seconds: float,
) -> np.ndarray:
    """Encode an entire projected multi-ICV timeline, never a virtual phase."""

    if dimension < JOINT_PLAN_EMBEDDING_MINIMUM_DIMENSION:
        raise ValueError("Joint plan embedding dimension must be at least 128.")
    if planning_horizon_seconds <= 0.0:
        raise ValueError("Joint Diffusion planning horizon must be positive.")
    if abs(plan.simulation_time - action.simulation_time) > 1.0e-6:
        raise ValueError("Joint plan/action timestamps do not align.")
    result = np.zeros(dimension, np.float32)
    movement_index = {
        movement_id: index
        for index, movement_id in enumerate(DIFFUSION_MOVEMENT_ORDER)
    }
    bucket_width = planning_horizon_seconds / 4.0
    earliest = np.full(len(DIFFUSION_MOVEMENT_ORDER), 1.0, np.float32)
    count = np.zeros(len(DIFFUSION_MOVEMENT_ORDER), np.float32)
    intent_by_id = {intent.vehicle_id: intent for intent in action.intents}
    target_offsets: list[float] = []
    target_speeds: list[float] = []
    projection_delays: list[float] = []
    priorities: list[float] = []
    flexibilities: list[float] = []
    for passage in plan.passages:
        index = movement_index.get(passage.movement_id)
        if index is None:
            raise ValueError(
                f"Unknown movement in joint plan: {passage.movement_id}"
            )
        offset = float(
            np.clip(
                passage.target_stopline_time - plan.simulation_time,
                0.0,
                planning_horizon_seconds,
            )
        )
        bucket = min(3, int(offset / max(bucket_width, 1.0e-6)))
        result[index * 4 + bucket] = 1.0
        normalized_offset = offset / planning_horizon_seconds
        earliest[index] = min(earliest[index], normalized_offset)
        count[index] += 1.0
        target_offsets.append(normalized_offset)
        target_speeds.append(float(passage.target_crossing_speed) / 20.0)
        projection_delays.append(
            float(passage.projection_delay_seconds) / planning_horizon_seconds
        )
        intent = intent_by_id.get(passage.vehicle_id)
        priorities.append(float(intent.priority) if intent is not None else 0.0)
        flexibilities.append(
            float(intent.flexibility) if intent is not None else 0.0
        )
    result[48:60] = earliest
    result[60:72] = np.clip(count / 8.0, 0.0, 1.0)
    conflict_pets = np.asarray(
        [
            item.pet_seconds
            for item in plan.conflict_schedule
            if math.isfinite(item.pet_seconds)
        ],
        np.float32,
    )
    result[72:88] = np.asarray(
        (
            len(plan.passages) / 32.0,
            plan.no_stop_vehicle_count / 32.0,
            len(plan.rejected_vehicle_ids) / 32.0,
            len(plan.conflict_schedule) / 64.0,
            float(np.mean(target_offsets)) if target_offsets else 0.0,
            float(np.max(target_offsets)) if target_offsets else 0.0,
            float(np.mean(target_speeds)) if target_speeds else 0.0,
            float(np.min(target_speeds)) if target_speeds else 0.0,
            float(np.mean(projection_delays)) if projection_delays else 0.0,
            float(np.max(projection_delays)) if projection_delays else 0.0,
            float(np.mean(priorities)) if priorities else 0.0,
            float(np.max(priorities)) if priorities else 0.0,
            float(np.mean(flexibilities)) if flexibilities else 0.0,
            float(np.min(conflict_pets) / 5.0) if len(conflict_pets) else 1.0,
            float(np.mean(conflict_pets) / 5.0) if len(conflict_pets) else 1.0,
            float(plan.all_hard_constraints_satisfied),
        ),
        np.float32,
    )
    return np.clip(result, 0.0, 1.0)


class JointPlanRiskSceneBuilder:
    """Build the Diffusion scene in the exact stable slots used by Dreamer."""

    def __init__(
        self,
        conflict_matrix: Mapping[str, Any],
        *,
        maximum_agents: int,
        junction_center: tuple[float, float] = (0.0, 0.0),
        collision_distance_normalized: float = 0.05,
        planning_horizon_seconds: float = 12.0,
    ) -> None:
        if maximum_agents <= 0 or collision_distance_normalized <= 0.0:
            raise ValueError("Joint Diffusion scene dimensions must be positive.")
        if planning_horizon_seconds <= 0.0:
            raise ValueError("Joint Diffusion scene horizon must be positive.")
        self.conflict_matrix = conflict_matrix.get("matrix", conflict_matrix)
        self.maximum_agents = int(maximum_agents)
        self.junction_center = tuple(float(value) for value in junction_center)
        self.collision_radius = float(collision_distance_normalized) / 2.0
        self.planning_horizon_seconds = float(planning_horizon_seconds)

    def build(
        self,
        context: JointCoordinationContext,
        plan: JointCoordinationPlan,
        action: JointCoordinationAction,
    ) -> JointPlanRiskScene:
        scene_encoding = context.scene_encoding
        if scene_encoding is None:
            raise ValueError("Joint Diffusion requires stable scene slots.")
        slot_ids = tuple(scene_encoding.icv_slot_vehicle_ids) + tuple(
            scene_encoding.hdv_slot_vehicle_ids
        )
        if len(slot_ids) != self.maximum_agents:
            raise ValueError(
                "Joint Diffusion maximum_agents does not match stable scene slots."
            )
        state_by_id = {
            str(getattr(state, "vehicle_id", "")): state
            for state in context.vehicle_states
        }
        passage_by_id = {
            passage.vehicle_id: passage for passage in plan.passages
        }
        intent_by_id = {intent.vehicle_id: intent for intent in action.intents}
        fixed_by_id = {
            occupancy.vehicle_id: occupancy
            for occupancy in context.fixed_occupancies
        }
        controlled_ids = frozenset(passage_by_id)
        mask = np.zeros(self.maximum_agents, np.float32)
        radii = np.full(
            self.maximum_agents, self.collision_radius, np.float32
        )
        features = np.zeros(
            (self.maximum_agents, JOINT_AGENT_CONDITION_DIMENSION), np.float32
        )
        center_x, center_y = self.junction_center
        for index, vehicle_id in enumerate(slot_ids):
            if vehicle_id is None or vehicle_id not in state_by_id:
                continue
            state = state_by_id[vehicle_id]
            mask[index] = 1.0
            features[index, :4] = (
                (float(getattr(state, "x", center_x)) - center_x) / 100.0,
                (float(getattr(state, "y", center_y)) - center_y) / 100.0,
                float(getattr(state, "speed", 0.0)) / 20.0,
                float(getattr(state, "acceleration", 0.0)) / 10.0,
            )
            movement = str(getattr(state, "movement_id", ""))
            if movement in DIFFUSION_MOVEMENT_ORDER:
                features[
                    index, 4 + DIFFUSION_MOVEMENT_ORDER.index(movement)
                ] = 1.0
            is_icv = str(getattr(state, "vehicle_type", "")).upper() == "ICV"
            features[index, 16] = float(is_icv)
            features[index, 17] = float(
                bool(getattr(state, "inside_target_junction", False))
            )
            distance = getattr(state, "distance_to_stop_line", None)
            if distance is not None and math.isfinite(float(distance)):
                features[index, 18] = float(
                    np.clip(float(distance) / 50.0, -1.0, 1.0)
                )
            passage = passage_by_id.get(vehicle_id)
            occupancy = fixed_by_id.get(vehicle_id)
            if passage is not None:
                intent = intent_by_id.get(vehicle_id)
                features[index, 19:27] = (
                    1.0,
                    np.clip(
                        (passage.target_stopline_time - plan.simulation_time)
                        / self.planning_horizon_seconds,
                        0.0,
                        1.0,
                    ),
                    np.clip(
                        (
                            passage.target_stopline_time
                            + 6.5
                            - plan.simulation_time
                        )
                        / self.planning_horizon_seconds,
                        0.0,
                        1.0,
                    ),
                    np.clip(passage.target_crossing_speed / 20.0, 0.0, 1.0),
                    float(intent.priority) if intent is not None else 0.0,
                    float(intent.flexibility) if intent is not None else 0.0,
                    float(passage.requires_stop),
                    0.0,
                )
            elif occupancy is not None:
                features[index, 19:27] = (
                    1.0,
                    np.clip(
                        (occupancy.entry_time - plan.simulation_time)
                        / self.planning_horizon_seconds,
                        0.0,
                        1.0,
                    ),
                    np.clip(
                        (occupancy.exit_time - plan.simulation_time)
                        / self.planning_horizon_seconds,
                        0.0,
                        1.0,
                    ),
                    np.clip(float(getattr(state, "speed", 0.0)) / 20.0, 0.0, 1.0),
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                )
        pairs: list[tuple[int, int]] = []
        for left in range(self.maximum_agents):
            left_id = slot_ids[left]
            if left_id is None or not mask[left]:
                continue
            left_state = state_by_id[left_id]
            for right in range(left + 1, self.maximum_agents):
                right_id = slot_ids[right]
                if right_id is None or not mask[right]:
                    continue
                if not ({left_id, right_id} & controlled_ids):
                    continue
                right_state = state_by_id[right_id]
                same_lane = bool(
                    getattr(left_state, "lane_id", "")
                    and getattr(left_state, "lane_id", "")
                    == getattr(right_state, "lane_id", "")
                )
                if same_lane or is_coordination_conflict(
                    self.conflict_matrix,
                    str(getattr(left_state, "movement_id", "")),
                    str(getattr(right_state, "movement_id", "")),
                ):
                    pairs.append((left, right))
        return JointPlanRiskScene(
            slot_ids,
            controlled_ids,
            mask,
            np.asarray(pairs, np.int32).reshape((-1, 2)),
            radii,
            features,
        )


class JointPlanDiffusionRiskBackend:
    """Trajectory Diffusion risk for a projected joint multi-ICV plan."""

    def __init__(
        self,
        *,
        predictor: NoisePredictor,
        config: DiffusionConfig,
        scene_builder: JointPlanRiskSceneBuilder,
        guard: DiffusionConditionGuard,
        planning_horizon_seconds: float = 12.0,
        probability_calibrator: ProbabilityCalibrator | None = None,
        trajectory_projector: JointKinematicTrajectoryProjector | None = None,
        enable_kinematic_projection: bool = True,
        trajectory_sampling_approved: bool = False,
        risk_probability_calibrated: bool = False,
        runtime_provenance: Mapping[str, Any] | None = None,
    ) -> None:
        if config.maximum_agents != scene_builder.maximum_agents:
            raise ValueError("Joint Diffusion model and scene agent counts differ.")
        if planning_horizon_seconds <= 0.0:
            raise ValueError("Joint Diffusion planning horizon must be positive.")
        if int(getattr(predictor, "agent_condition_dimension", 0)) != (
            JOINT_AGENT_CONDITION_DIMENSION
        ):
            raise ValueError(
                "Joint Diffusion checkpoint has incompatible per-agent semantics."
            )
        self.model = ConditionalLatentDiffusion(predictor, config)
        self.scene_builder = scene_builder
        self.guard = guard
        self.planning_horizon_seconds = float(planning_horizon_seconds)
        self.probability_calibrator = (
            probability_calibrator or ProbabilityCalibrator()
        )
        self.trajectory_projector = (
            trajectory_projector or JointKinematicTrajectoryProjector()
            if enable_kinematic_projection
            else None
        )
        self.checkpoint_id = str(getattr(predictor, "checkpoint_id", ""))
        self.control_approved = bool(
            getattr(predictor, "control_approved", False)
        )
        self.trajectory_sampling_approved = bool(
            trajectory_sampling_approved
        )
        self.risk_probability_calibrated = bool(
            risk_probability_calibrated
        )
        self.runtime_provenance = dict(runtime_provenance or {})
        self.evaluation_count = 0
        self.prediction_count = 0
        self.ood_count = 0
        self.inference_error_count = 0
        self.maximum_condition_rms_z = 0.0

    def assess(
        self,
        *,
        rssm_latent: np.ndarray,
        context: JointCoordinationContext,
        action: JointCoordinationAction,
        plan: JointCoordinationPlan,
        seed: int,
    ) -> JointPlanRiskAssessment:
        self.evaluation_count += 1
        latent = np.asarray(rssm_latent, np.float32).reshape(-1)
        embedding_dimension = self.guard.mean.size - latent.size
        try:
            embedding = encode_joint_plan_embedding(
                plan,
                action,
                dimension=embedding_dimension,
                planning_horizon_seconds=self.planning_horizon_seconds,
            )
        except (TypeError, ValueError, FloatingPointError) as exc:
            self.inference_error_count += 1
            return self._failure("invalid_plan", exc)
        condition_vector = np.concatenate([latent, embedding])
        rms_z = self.guard.rms_z(condition_vector)
        self.maximum_condition_rms_z = max(self.maximum_condition_rms_z, rms_z)
        if not math.isfinite(rms_z) or rms_z > self.guard.maximum_rms_z:
            self.ood_count += 1
            return self._failure("ood", None, rms_z=rms_z)
        try:
            scene = self.scene_builder.build(context, plan, action)
            condition = DiffusionCondition(
                latent,
                embedding,
                scene.agent_mask,
                scene.collision_pairs,
                scene.collision_radii,
                scene.agent_state,
            )
            forecast = self.model.forecast(
                phase_id="joint_spatiotemporal_plan",
                condition=condition,
                seed=int(seed),
            )
            if self.trajectory_projector is not None:
                projected, _projection_audit = self.trajectory_projector.project(
                    forecast.trajectory_samples,
                    scene.agent_state,
                    scene.agent_mask,
                )
                per_step, density, any_horizon = collision_statistics(
                    projected, condition
                )
                forecast = DiffusionForecast(
                    phase_id=forecast.phase_id,
                    trajectory_samples=projected,
                    collision_probability=float(any_horizon),
                    per_horizon_collision_probability=per_step,
                    collision_density=density,
                )
            pair_probabilities = _pair_any_horizon_probabilities(
                forecast.trajectory_samples, condition
            )
            pair_mapping: dict[tuple[str, str], float] = {}
            vehicle_mapping: dict[str, float] = {}
            for pair_index, (left, right) in enumerate(
                scene.collision_pairs.astype(int)
            ):
                left_id = scene.agent_ids[left]
                right_id = scene.agent_ids[right]
                if left_id is None or right_id is None:
                    continue
                value = float(pair_probabilities[pair_index])
                pair_mapping[(left_id, right_id)] = value
                vehicle_mapping[left_id] = max(
                    vehicle_mapping.get(left_id, 0.0), value
                )
                vehicle_mapping[right_id] = max(
                    vehicle_mapping.get(right_id, 0.0), value
                )
            self.prediction_count += 1
            raw = float(forecast.collision_probability)
            return JointPlanRiskAssessment(
                status="predicted",
                collision_probability=float(
                    self.probability_calibrator.apply(raw)
                ),
                raw_collision_probability=raw,
                per_horizon_collision_probability=tuple(
                    float(value)
                    for value in forecast.per_horizon_collision_probability
                ),
                pair_collision_probabilities=pair_mapping,
                vehicle_collision_probabilities=vehicle_mapping,
                condition_rms_z=rms_z,
                checkpoint_id=self.checkpoint_id,
                control_approved=self.control_approved,
            )
        except (KeyError, TypeError, ValueError, FloatingPointError) as exc:
            self.inference_error_count += 1
            return self._failure("inference_error", exc, rms_z=rms_z)

    def _failure(
        self,
        status: str,
        error: Exception | None,
        *,
        rms_z: float = float("inf"),
    ) -> JointPlanRiskAssessment:
        return JointPlanRiskAssessment(
            status=status,
            collision_probability=1.0,
            raw_collision_probability=1.0,
            per_horizon_collision_probability=(),
            pair_collision_probabilities={},
            vehicle_collision_probabilities={},
            condition_rms_z=float(rms_z),
            checkpoint_id=self.checkpoint_id,
            control_approved=self.control_approved,
            error=(f"{type(error).__name__}: {error}" if error is not None else ""),
        )

    def audit(self) -> dict[str, Any]:
        result = {
            "joint_diffusion_condition_schema": JOINT_DIFFUSION_CONDITION_SCHEMA,
            "joint_diffusion_checkpoint_id": self.checkpoint_id,
            "joint_diffusion_control_approved": self.control_approved,
            "joint_diffusion_trajectory_sampling_approved": (
                self.trajectory_sampling_approved
            ),
            "joint_diffusion_risk_probability_calibrated": (
                self.risk_probability_calibrated
            ),
            "joint_diffusion_evaluation_count": self.evaluation_count,
            "joint_diffusion_prediction_count": self.prediction_count,
            "joint_diffusion_ood_count": self.ood_count,
            "joint_diffusion_inference_error_count": self.inference_error_count,
            "joint_diffusion_maximum_condition_rms_z": (
                self.maximum_condition_rms_z
            ),
            "joint_diffusion_condition_rms_z_limit": self.guard.maximum_rms_z,
            "joint_diffusion_runtime_provenance": dict(
                self.runtime_provenance
            ),
        }
        if self.trajectory_projector is not None:
            result.update(self.trajectory_projector.audit())
        else:
            result["kinematic_projection_count"] = 0
        return result


def _pair_any_horizon_probabilities(
    trajectories: np.ndarray,
    condition: DiffusionCondition,
) -> np.ndarray:
    values = np.asarray(trajectories, np.float32)
    if values.ndim != 4 or values.shape[-1] < 2:
        raise ValueError("Joint Diffusion trajectory tensor is invalid.")
    result = np.zeros(len(condition.collision_pairs), np.float32)
    for pair_index, (left, right) in enumerate(
        condition.collision_pairs.astype(int)
    ):
        delta = values[:, :, left, :2] - values[:, :, right, :2]
        distance = np.linalg.norm(delta, axis=-1)
        threshold = (
            condition.collision_radii[left] + condition.collision_radii[right]
        )
        result[pair_index] = np.mean((distance <= threshold).any(axis=1))
    return result
