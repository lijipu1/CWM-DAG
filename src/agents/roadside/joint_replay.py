from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.agents.roadside.joint_actor_critic import joint_guidance_vector
from src.agents.roadside.joint_observation import JOINT_OBSERVATION_SCHEMA
from src.control.joint_coordination import (
    JOINT_CONTROL_SEMANTICS,
    JointCoordinationAction,
    JointCoordinationConfig,
    JointCoordinationContext,
    JointCoordinationPlan,
    JointIntentCodec,
)
from src.models.joint_diffusion_wm import (
    JOINT_AGENT_CONDITION_DIMENSION,
    JointPlanRiskAssessment,
    JointPlanRiskSceneBuilder,
    encode_joint_plan_embedding,
)
from src.models.vlm_planner import VLMGuidance
from src.rewards.rs_reward import (
    JOINT_RS_COMPONENTS,
    JointRoadsideRewardCalculator,
    JointRoadsideRewardConfig,
)
from src.traffic.joint_seed_contract import validate_audited_joint_seed


JOINT_REPLAY_SCHEMA = "roadside_joint_replay_v1_causal"
JOINT_REWARD_SEMANTICS = "joint_environment_reward_v8_paired_counterfactual_credit"
JOINT_ACTION_SEMANTICS = (
    "stable_icv_slot_x_priority_arrival_speed_flexibility_unit_interval"
)
JOINT_POSTERIOR_ACTION_SEMANTICS = "previous_joint_action_t_minus_1"


@dataclass(frozen=True)
class JointReplayConfig:
    seed: int
    scenario_id: str
    icv_penetration: float
    target_vehicles_per_hour: float
    traffic_level: str
    observation_control_zone_distance_m: float = 50.0
    observation_position_scale_m: float = 50.0
    curriculum_stage_id: int = 0
    emergency_deceleration_mps2: float = -6.1
    post_episode_safety_credit_horizon_seconds: float = 15.0
    plan_embedding_dimension: int = 128

    def __post_init__(self) -> None:
        validate_audited_joint_seed(self.seed)
        if not self.scenario_id:
            raise ValueError("Joint Replay scenario_id must be non-empty.")
        if not 0.0 <= self.icv_penetration <= 1.0:
            raise ValueError("Joint Replay penetration must be in [0, 1].")
        if self.target_vehicles_per_hour <= 0.0:
            raise ValueError("Joint Replay traffic demand must be positive.")
        if (
            self.observation_control_zone_distance_m <= 0.0
            or self.observation_position_scale_m <= 0.0
        ):
            raise ValueError("Joint Replay observation scales must be positive.")
        if self.emergency_deceleration_mps2 >= 0.0:
            raise ValueError("Emergency deceleration threshold must be negative.")
        if self.post_episode_safety_credit_horizon_seconds <= 0.0:
            raise ValueError("Post-episode safety credit horizon must be positive.")
        if self.plan_embedding_dimension < 128:
            raise ValueError("Joint Replay plan embedding must be at least 128-D.")


@dataclass
class _PendingStep:
    source_observation: np.ndarray
    source_observation_mask: np.ndarray
    previous_joint_action: np.ndarray
    proposed_joint_action: np.ndarray
    joint_action: np.ndarray
    joint_action_mask: np.ndarray
    request_mask: np.ndarray
    guidance: np.ndarray
    joint_plan_embedding: np.ndarray
    source_agent_condition: np.ndarray
    source_agent_mask: np.ndarray
    source_collision_pair_mask: np.ndarray
    source_agent_ids: np.ndarray
    source_icv_slot_ids: np.ndarray
    source_hdv_slot_ids: np.ndarray
    simulation_time: float
    policy_source: str
    no_stop_vehicle_ids: frozenset[str]
    source_waiting_by_vehicle: Mapping[str, float]
    predicted_collision_probability: float
    target_retime_seconds: float
    scheduled_arrival_delay_seconds: float
    scheduled_arrival_delay_by_vehicle: Mapping[str, float]
    grant_revocation_count: int
    native_fallback_count: int
    tracking_safety_rejection_count: int
    reward_multipliers: Mapping[str, float]
    is_first: bool


class JointReplayRecorder:
    """Record causal joint transitions directly at Roadside decision time."""

    def __init__(
        self,
        *,
        coordination_config: JointCoordinationConfig,
        scene_builder: JointPlanRiskSceneBuilder,
        replay_config: JointReplayConfig,
        reward_config: JointRoadsideRewardConfig | None = None,
    ) -> None:
        self.coordination_config = coordination_config
        self.scene_builder = scene_builder
        self.replay_config = replay_config
        self.codec = JointIntentCodec(coordination_config)
        self.reward_calculator = JointRoadsideRewardCalculator(
            reward_config or JointRoadsideRewardConfig.default()
        )
        self.reset()

    def reset(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self.pending: _PendingStep | None = None
        self.previous_joint_action = np.zeros(self.codec.action_dimension, np.float32)
        self.seen_passed_vehicle_ids: set[str] = set()
        self.previous_collision_count = 0
        self.emergency_braking_active_ids: set[str] = set()
        self.dropped_unclosed_action_count = 0
        self.terminal_collision_penalty_count = 0
        self.terminal_failure_penalty_count = 0
        self.terminal_safety_failure_penalty_count = 0
        self.post_episode_safety_credit_event_count = 0
        self.post_episode_safety_credit_row_count = 0
        self.post_episode_safety_credit_unattributed_event_count = 0
        self.agent_completion_credit_count = 0
        self.deferred_agent_completion_credit_count = 0
        self.terminal_failure_code: str | None = None
        self.last_execution_event_counters = {
            "grant_revocation_count": 0,
            "native_fallback_count": 0,
            "tracking_safety_rejection_count": 0,
        }
        self.assigned_execution_event_counts = {
            key: 0 for key in self.last_execution_event_counters
        }
        self.unattributed_execution_event_counts = {
            key: 0 for key in self.last_execution_event_counters
        }

    def record_execution_events(
        self,
        *,
        cumulative_grant_revocation_count: int,
        cumulative_native_fallback_count: int,
        cumulative_tracking_safety_rejection_count: int,
    ) -> None:
        """Attach execution failures to the action that was active when they occurred."""

        current = {
            "grant_revocation_count": int(cumulative_grant_revocation_count),
            "native_fallback_count": int(cumulative_native_fallback_count),
            "tracking_safety_rejection_count": int(
                cumulative_tracking_safety_rejection_count
            ),
        }
        if any(value < 0 for value in current.values()):
            raise ValueError(
                "Joint Replay execution-event counts must be non-negative."
            )
        deltas: dict[str, int] = {}
        for key, value in current.items():
            previous = int(self.last_execution_event_counters[key])
            if value < previous:
                raise ValueError(
                    "Joint Replay execution-event counter moved backwards."
                )
            deltas[key] = value - previous
        self.last_execution_event_counters = current
        destination = (
            self.assigned_execution_event_counts
            if self.pending is not None
            else self.unattributed_execution_event_counts
        )
        for key, delta in deltas.items():
            destination[key] += delta
            if self.pending is not None:
                setattr(self.pending, key, int(getattr(self.pending, key)) + delta)

    def append_decision(
        self,
        *,
        context: JointCoordinationContext,
        proposed_action: JointCoordinationAction,
        executed_action: JointCoordinationAction,
        plan: JointCoordinationPlan,
        assessment: JointPlanRiskAssessment | None,
        passed_vehicle_ids: Sequence[str],
        cumulative_collision_count: int,
        target_retime_seconds: float,
    ) -> None:
        scene = context.scene_encoding
        if scene is None:
            raise ValueError("Joint Replay requires the encoded global scene.")
        if cumulative_collision_count < self.previous_collision_count:
            raise ValueError("Joint Replay collision counter moved backwards.")
        passed = set(str(value) for value in passed_vehicle_ids)
        if self.pending is not None:
            newly_passed_vehicle_ids = passed - self.seen_passed_vehicle_ids
            self._close_pending(
                target_observation=np.asarray(scene.value, np.float32),
                target_observation_mask=np.asarray(scene.valid_mask, np.float32),
                target_simulation_time=float(context.simulation_time),
                target_states=context.vehicle_states,
                newly_passed_vehicle_ids=frozenset(newly_passed_vehicle_ids),
                observed_collision_count=(
                    cumulative_collision_count - self.previous_collision_count
                ),
            )
        self.seen_passed_vehicle_ids.update(passed)
        self.previous_collision_count = int(cumulative_collision_count)

        request_by_id = {request.vehicle_id: request for request in context.requests}
        proposed_encoded, _proposed_mask = self.codec.encode(
            proposed_action,
            slot_vehicle_ids=context.icv_slot_vehicle_ids,
            requests=request_by_id,
        )
        encoded_action, action_mask = self.codec.encode(
            executed_action,
            slot_vehicle_ids=context.icv_slot_vehicle_ids,
            requests=request_by_id,
        )
        request_mask = np.asarray(
            [
                float(bool(vehicle_id) and vehicle_id in request_by_id)
                for vehicle_id in context.icv_slot_vehicle_ids
            ],
            np.float32,
        )
        if np.any(action_mask > request_mask):
            raise ValueError(
                "Joint Replay executed action activates a non-request ICV slot."
            )
        risk_scene = self.scene_builder.build(context, plan, executed_action)
        pair_mask = np.zeros((self.scene_builder.maximum_agents,) * 2, np.float32)
        for left, right in risk_scene.collision_pairs.astype(int):
            pair_mask[left, right] = 1.0
            pair_mask[right, left] = 1.0
        plan_embedding = encode_joint_plan_embedding(
            plan,
            executed_action,
            dimension=self.replay_config.plan_embedding_dimension,
            planning_horizon_seconds=(
                self.coordination_config.planning_horizon_seconds
            ),
        )
        waiting_by_vehicle = {
            str(getattr(state, "vehicle_id", "")): float(
                getattr(state, "waiting_time", 0.0)
            )
            for state in context.vehicle_states
        }
        self.pending = _PendingStep(
            source_observation=np.asarray(scene.value, np.float32).copy(),
            source_observation_mask=np.asarray(scene.valid_mask, np.float32).copy(),
            previous_joint_action=self.previous_joint_action.copy(),
            proposed_joint_action=proposed_encoded.copy(),
            joint_action=encoded_action.copy(),
            joint_action_mask=action_mask.copy(),
            request_mask=request_mask,
            guidance=joint_guidance_vector(context.vlm_guidance or VLMGuidance()),
            joint_plan_embedding=plan_embedding,
            source_agent_condition=risk_scene.agent_state.copy(),
            source_agent_mask=risk_scene.agent_mask.copy(),
            source_collision_pair_mask=pair_mask,
            source_agent_ids=np.asarray(
                [value or "" for value in risk_scene.agent_ids], dtype="U96"
            ),
            source_icv_slot_ids=np.asarray(
                [value or "" for value in scene.icv_slot_vehicle_ids],
                dtype="U96",
            ),
            source_hdv_slot_ids=np.asarray(
                [value or "" for value in scene.hdv_slot_vehicle_ids],
                dtype="U96",
            ),
            simulation_time=float(context.simulation_time),
            policy_source=proposed_action.source,
            no_stop_vehicle_ids=frozenset(
                passage.vehicle_id
                for passage in plan.passages
                if not passage.requires_stop
            ),
            source_waiting_by_vehicle=waiting_by_vehicle,
            predicted_collision_probability=(
                float(assessment.collision_probability)
                if assessment is not None and assessment.valid_prediction
                else 0.0
            ),
            target_retime_seconds=float(target_retime_seconds),
            scheduled_arrival_delay_seconds=sum(
                float(passage.scheduled_arrival_delay_seconds)
                for passage in plan.passages
            ),
            scheduled_arrival_delay_by_vehicle={
                passage.vehicle_id: float(passage.scheduled_arrival_delay_seconds)
                for passage in plan.passages
            },
            grant_revocation_count=0,
            native_fallback_count=0,
            tracking_safety_rejection_count=0,
            reward_multipliers=dict(
                {
                    key: value
                    for key, value in getattr(
                        context.vlm_guidance, "reward_multipliers", {}
                    ).items()
                    if key in JOINT_RS_COMPONENTS
                }
            ),
            is_first=not self.rows,
        )
        self.previous_joint_action = encoded_action.copy()

    def _close_pending(
        self,
        *,
        target_observation: np.ndarray,
        target_observation_mask: np.ndarray,
        target_simulation_time: float,
        target_states: Sequence[Any],
        newly_passed_vehicle_ids: frozenset[str],
        observed_collision_count: int,
    ) -> None:
        pending = self.pending
        if pending is None:
            raise RuntimeError("Joint Replay has no pending transition.")
        if target_simulation_time <= pending.simulation_time + 1.0e-9:
            raise ValueError("Joint Replay target time must be strictly in the future.")
        current_emergency_ids = {
            str(getattr(state, "vehicle_id", ""))
            for state in target_states
            if float(getattr(state, "acceleration", 0.0))
            <= self.replay_config.emergency_deceleration_mps2
        }
        new_emergency_count = len(
            current_emergency_ids - self.emergency_braking_active_ids
        )
        self.emergency_braking_active_ids = current_emergency_ids
        state_by_id = {
            str(getattr(state, "vehicle_id", "")): state for state in target_states
        }
        unnecessary_stop_vehicle_ids: set[str] = set()
        for vehicle_id in pending.no_stop_vehicle_ids:
            state = state_by_id.get(vehicle_id)
            if state is None or bool(getattr(state, "inside_target_junction", False)):
                continue
            distance = getattr(state, "distance_to_stop_line", None)
            if distance is None or float(distance) <= 1.0:
                continue
            waiting = float(getattr(state, "waiting_time", 0.0))
            if (
                float(getattr(state, "speed", 0.0)) <= 0.1
                and waiting
                > float(pending.source_waiting_by_vehicle.get(vehicle_id, 0.0)) + 1.0e-9
            ):
                unnecessary_stop_vehicle_ids.add(vehicle_id)
        transition_seconds = target_simulation_time - pending.simulation_time
        speed_normalizer = max(
            float(self.coordination_config.maximum_entry_speed_mps), 1.0e-6
        )
        speed_loss_by_vehicle = _integrated_no_stop_speed_loss_by_vehicle(
            target_states=state_by_id,
            no_stop_vehicle_ids=pending.no_stop_vehicle_ids,
            transition_seconds=transition_seconds,
            speed_normalizer=speed_normalizer,
        )
        avoidable_speed_loss_seconds = float(sum(speed_loss_by_vehicle.values()))
        reward = self.reward_calculator.compute(
            completed_vehicle_count=len(newly_passed_vehicle_ids),
            waiting_times=tuple(
                float(getattr(state, "waiting_time", 0.0)) for state in target_states
            ),
            maximum_predicted_collision_probability=(
                pending.predicted_collision_probability
            ),
            observed_collision_count=int(observed_collision_count),
            emergency_braking_count=new_emergency_count,
            target_retime_seconds=pending.target_retime_seconds,
            unnecessary_stop_count=len(unnecessary_stop_vehicle_ids),
            scheduled_arrival_delay_seconds=(pending.scheduled_arrival_delay_seconds),
            avoidable_speed_loss_seconds=avoidable_speed_loss_seconds,
            grant_revocation_count=pending.grant_revocation_count,
            native_fallback_count=pending.native_fallback_count,
            tracking_safety_rejection_count=(pending.tracking_safety_rejection_count),
            reward_multipliers=pending.reward_multipliers,
        )
        agent_reward_components = _agent_reward_components(
            slot_vehicle_ids=pending.source_icv_slot_ids,
            action_mask=pending.joint_action_mask,
            target_states=state_by_id,
            newly_passed_vehicle_ids=newly_passed_vehicle_ids,
            scheduled_arrival_delay_by_vehicle=(
                pending.scheduled_arrival_delay_by_vehicle
            ),
            speed_loss_by_vehicle=speed_loss_by_vehicle,
            unnecessary_stop_vehicle_ids=unnecessary_stop_vehicle_ids,
            shared_safety_reward=reward.raw["safety"],
            shared_coordination_reward_without_stops=(
                reward.raw["coordination_stability"]
                + self.reward_calculator.config.unnecessary_stop_cost
                * len(unnecessary_stop_vehicle_ids)
            ),
            reward_config=self.reward_calculator.config,
        )
        effective_reward_weights = np.asarray(
            [reward.effective_weights[name] for name in JOINT_RS_COMPONENTS],
            np.float32,
        )
        agent_reward = np.sum(
            agent_reward_components * effective_reward_weights[None, :],
            axis=-1,
            dtype=np.float32,
        )
        self.rows.append(
            {
                "source_observation": pending.source_observation,
                "source_observation_mask": pending.source_observation_mask,
                "previous_joint_action": pending.previous_joint_action,
                "proposed_joint_action": pending.proposed_joint_action,
                "joint_action": pending.joint_action,
                "joint_action_mask": pending.joint_action_mask,
                "request_mask": pending.request_mask,
                "guidance": pending.guidance,
                "joint_plan_embedding": pending.joint_plan_embedding,
                "source_agent_condition": pending.source_agent_condition,
                "source_agent_mask": pending.source_agent_mask,
                "source_collision_pair_mask": (pending.source_collision_pair_mask),
                "source_agent_ids": pending.source_agent_ids,
                "source_icv_slot_ids": pending.source_icv_slot_ids,
                "source_hdv_slot_ids": pending.source_hdv_slot_ids,
                "target_observation": target_observation.copy(),
                "target_observation_mask": target_observation_mask.copy(),
                "reward": reward.total,
                "agent_reward": agent_reward,
                "agent_reward_components": agent_reward_components,
                "reward_components": np.asarray(
                    [reward.raw[name] for name in JOINT_RS_COMPONENTS],
                    np.float32,
                ),
                "effective_reward_weights": effective_reward_weights,
                "continuation": 1.0,
                "is_first": pending.is_first,
                "is_terminal": False,
                "simulation_time": pending.simulation_time,
                "target_simulation_time": target_simulation_time,
                "policy_source": pending.policy_source,
            }
        )
        direct_completion_count = int(agent_reward_components[:, 0].sum())
        self.agent_completion_credit_count += direct_completion_count
        self._credit_deferred_agent_completions(
            newly_passed_vehicle_ids,
            already_credited_vehicle_ids={
                str(pending.source_icv_slot_ids[index])
                for index in np.flatnonzero(agent_reward_components[:, 0] > 0.5)
            },
        )
        self.pending = None

    def _credit_deferred_agent_completions(
        self,
        newly_passed_vehicle_ids: frozenset[str],
        *,
        already_credited_vehicle_ids: set[str],
    ) -> None:
        """Credit an ICV's last active decision when passage is observed later."""

        throughput_index = JOINT_RS_COMPONENTS.index("throughput")
        for vehicle_id in newly_passed_vehicle_ids - already_credited_vehicle_ids:
            for row in reversed(self.rows):
                slot_ids = np.asarray(row["source_icv_slot_ids"]).astype(str)
                active = np.asarray(row["joint_action_mask"], np.float32) > 0.5
                matched = active & (slot_ids == vehicle_id)
                if not np.any(matched):
                    continue
                raw_delta = 1.0
                weighted_delta = raw_delta * float(
                    row["effective_reward_weights"][throughput_index]
                )
                row["agent_reward_components"][matched, throughput_index] += raw_delta
                row["agent_reward"][matched] += weighted_delta
                self.agent_completion_credit_count += 1
                self.deferred_agent_completion_credit_count += 1
                break

    def finalize(
        self,
        *,
        cumulative_collision_count: int | None = None,
        terminal_failure_code: str | None = None,
        post_episode_safety_events: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        if self.pending is not None:
            self.pending = None
            self.dropped_unclosed_action_count += 1
        if self.rows:
            attributed_safety_events = self._apply_post_episode_safety_credit(
                post_episode_safety_events
            )
            collision_delta = (
                0
                if cumulative_collision_count is None
                else max(
                    0,
                    int(cumulative_collision_count)
                    - int(self.previous_collision_count),
                )
            )
            if collision_delta:
                self._apply_terminal_component_penalty(
                    "safety",
                    -self.reward_calculator.config.observed_collision_penalty
                    * collision_delta,
                )
                self.terminal_collision_penalty_count += collision_delta
            if terminal_failure_code:
                self.terminal_failure_code = str(terminal_failure_code)
                if (
                    attributed_safety_events
                    and self.terminal_failure_code
                    == "surrogate_safety_critical_icv_conflict"
                ):
                    self.terminal_safety_failure_penalty_count += 1
                else:
                    safety_penalty = _terminal_safety_penalty(
                        self.terminal_failure_code,
                        config=self.reward_calculator.config,
                        collision_already_recorded=bool(collision_delta),
                    )
                    if safety_penalty < 0.0:
                        self._apply_terminal_component_penalty("safety", safety_penalty)
                        self.terminal_safety_failure_penalty_count += 1
                    else:
                        multiplier = (
                            5.0
                            if self.terminal_failure_code
                            in {
                                "deadlock",
                                "deadlock_rate_high",
                                "icv_starvation",
                                "authorized_icv_prolonged_stop",
                                "unnecessary_icv_wait",
                                "reservation_schedule_instability",
                                "reservation_slot_safety_denial",
                                "starvation_guard_timeout",
                            }
                            else 1.0
                        )
                        self._apply_terminal_component_penalty(
                            "coordination_stability",
                            -self.reward_calculator.config.unnecessary_stop_cost
                            * multiplier,
                        )
                self.terminal_failure_penalty_count += 1
            self.rows[-1]["continuation"] = 0.0
            self.rows[-1]["is_terminal"] = True

    def _apply_post_episode_safety_credit(
        self, events: Sequence[Mapping[str, Any]]
    ) -> int:
        """Assign geometry-validated conflicts to the last causal ICV actions."""

        assignments: list[tuple[int, frozenset[str]]] = []
        considered = 0
        horizon = self.replay_config.post_episode_safety_credit_horizon_seconds
        for event in events:
            if event.get("classification") != "control_relevant":
                continue
            try:
                measure_time = float(event["measure_time"])
            except (KeyError, TypeError, ValueError):
                continue
            if not np.isfinite(measure_time):
                continue
            icv_ids = {
                str(vehicle_id)
                for vehicle_id in event.get("icv_ids", ())
                if str(vehicle_id)
            }
            if not icv_ids:
                continue
            considered += 1
            candidates: list[tuple[float, int]] = []
            for index, row in enumerate(self.rows):
                action_time = float(row["simulation_time"])
                if (
                    action_time > measure_time + 1.0e-6
                    or measure_time - action_time > horizon
                ):
                    continue
                slot_ids = np.asarray(row["source_icv_slot_ids"]).astype(str)
                action_mask = np.asarray(row["joint_action_mask"]) > 0.5
                active_ids = set(slot_ids[action_mask].tolist())
                if active_ids & icv_ids:
                    candidates.append((action_time, index))
            if candidates:
                assignments.append((max(candidates)[1], frozenset(icv_ids)))

        self.post_episode_safety_credit_unattributed_event_count += considered - len(
            assignments
        )
        if not assignments:
            return 0
        raw_penalty = -self.reward_calculator.config.predicted_collision_penalty / len(
            assignments
        )
        for index, icv_ids in assignments:
            self._apply_component_penalty(
                index,
                "safety",
                raw_penalty,
                agent_vehicle_ids=icv_ids,
            )
        self.post_episode_safety_credit_event_count += len(assignments)
        self.post_episode_safety_credit_row_count += len(
            {index for index, _icv_ids in assignments}
        )
        return len(assignments)

    def _apply_terminal_component_penalty(
        self, component: str, raw_delta: float
    ) -> None:
        self._apply_component_penalty(len(self.rows) - 1, component, raw_delta)

    def _apply_component_penalty(
        self,
        row_index: int,
        component: str,
        raw_delta: float,
        *,
        agent_vehicle_ids: frozenset[str] | None = None,
    ) -> None:
        index = JOINT_RS_COMPONENTS.index(component)
        row = self.rows[row_index]
        row["reward_components"][index] += float(raw_delta)
        weighted_delta = float(raw_delta) * float(
            row["effective_reward_weights"][index]
        )
        row["reward"] += weighted_delta
        if "agent_reward_components" not in row or "agent_reward" not in row:
            return
        slot_ids = np.asarray(row["source_icv_slot_ids"]).astype(str)
        agent_mask = np.asarray(row["joint_action_mask"], np.float32) > 0.5
        if agent_vehicle_ids is not None:
            agent_mask &= np.isin(slot_ids, tuple(agent_vehicle_ids))
        row["agent_reward_components"][agent_mask, index] += float(raw_delta)
        row["agent_reward"][agent_mask] += weighted_delta

    def save(self, output_dir: Path) -> dict[str, Any] | None:
        if not self.rows:
            return None
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        arrays = _stack_rows(self.rows, self.replay_config)
        _validate_joint_replay(
            arrays,
            observation_dimension=self.rows[0]["source_observation"].size,
            action_dimension=self.codec.action_dimension,
            maximum_icvs=self.coordination_config.maximum_controlled_icvs,
            maximum_agents=self.scene_builder.maximum_agents,
        )
        replay_path = output_dir / "roadside_joint_replay_v1.npz"
        np.savez_compressed(replay_path, **arrays)
        manifest = {
            "schema_version": JOINT_REPLAY_SCHEMA,
            "observation_schema": JOINT_OBSERVATION_SCHEMA,
            "replay_path": str(replay_path),
            "replay_sha256": _sha256(replay_path),
            "transition_count": len(self.rows),
            "observation_dimension": int(arrays["source_observation"].shape[-1]),
            "observation_control_zone_distance_m": (
                self.replay_config.observation_control_zone_distance_m
            ),
            "observation_position_scale_m": (
                self.replay_config.observation_position_scale_m
            ),
            "action_dimension": int(arrays["joint_action"].shape[-1]),
            "maximum_icvs": self.coordination_config.maximum_controlled_icvs,
            "maximum_agents": self.scene_builder.maximum_agents,
            "agent_condition_dimension": JOINT_AGENT_CONDITION_DIMENSION,
            "plan_embedding_dimension": self.replay_config.plan_embedding_dimension,
            "guidance_dimension": int(arrays["guidance"].shape[-1]),
            "reward_components": list(JOINT_RS_COMPONENTS),
            "reward_semantics": JOINT_REWARD_SEMANTICS,
            "control_semantics": JOINT_CONTROL_SEMANTICS,
            "delay_reward_semantics": (
                "cumulative_wait_plus_scheduled_arrival_delay_plus_integrated_no_stop_speed_loss"
            ),
            "agent_reward_semantics": (
                "identity_local_icv_efficiency_with_passage_completion_attributed_"
                "to_latest_causal_action_shared_direct_safety_and_paired_"
                "counterfactual_terminal_credit"
            ),
            "agent_reward_key": "agent_reward",
            "agent_reward_components_key": "agent_reward_components",
            "delay_reward_costs": {
                "scheduled_arrival_delay_cost_per_second": (
                    self.reward_calculator.config.scheduled_arrival_delay_cost_per_second
                ),
                "avoidable_speed_loss_cost_per_second": (
                    self.reward_calculator.config.avoidable_speed_loss_cost_per_second
                ),
            },
            "execution_failure_reward_costs": {
                "grant_revocation_cost": (
                    self.reward_calculator.config.grant_revocation_cost
                ),
                "native_fallback_cost": (
                    self.reward_calculator.config.native_fallback_cost
                ),
                "tracking_safety_rejection_penalty": (
                    self.reward_calculator.config.tracking_safety_rejection_penalty
                ),
            },
            "paired_counterfactual_reward_costs": {
                "background_critical_penalty": (
                    self.reward_calculator.config.counterfactual_background_critical_penalty
                ),
                "wait_delta_cost_per_second": (
                    self.reward_calculator.config.counterfactual_wait_delta_cost_per_second
                ),
                "time_loss_delta_cost_per_second": (
                    self.reward_calculator.config.counterfactual_time_loss_delta_cost_per_second
                ),
                "efficiency_delta_clip_seconds": (
                    self.reward_calculator.config.counterfactual_efficiency_delta_clip_seconds
                ),
            },
            "paired_counterfactual_credit_applied": False,
            "agent_completion_credit_count": self.agent_completion_credit_count,
            "deferred_agent_completion_credit_count": (
                self.deferred_agent_completion_credit_count
            ),
            "assigned_execution_event_counts": dict(
                self.assigned_execution_event_counts
            ),
            "unattributed_execution_event_counts": dict(
                self.unattributed_execution_event_counts
            ),
            "action_key": "joint_action",
            "action_semantics": JOINT_ACTION_SEMANTICS,
            "posterior_action_semantics": JOINT_POSTERIOR_ACTION_SEMANTICS,
            "action_alignment": {
                "source_latent": (
                    "posterior(observation_t, previous_joint_action_t_minus_1)"
                ),
                "transition": (
                    "observation_t + joint_action_t -> observation_t_plus_1 + reward_t"
                ),
                "actor_target": "joint_action_t",
                "future_information_allowed": False,
            },
            "seed": self.replay_config.seed,
            "scenario_id": self.replay_config.scenario_id,
            "icv_penetration": self.replay_config.icv_penetration,
            "target_vehicles_per_hour": (self.replay_config.target_vehicles_per_hour),
            "traffic_level": self.replay_config.traffic_level,
            "curriculum_stage_id": self.replay_config.curriculum_stage_id,
            "dropped_unclosed_action_count": self.dropped_unclosed_action_count,
            "terminal_collision_penalty_count": (self.terminal_collision_penalty_count),
            "terminal_failure_penalty_count": self.terminal_failure_penalty_count,
            "terminal_safety_failure_penalty_count": (
                self.terminal_safety_failure_penalty_count
            ),
            "post_episode_safety_credit_semantics": (
                "equal_episode_penalty_split_across_latest_causal_icv_actions"
            ),
            "post_episode_safety_credit_horizon_seconds": (
                self.replay_config.post_episode_safety_credit_horizon_seconds
            ),
            "post_episode_safety_credit_event_count": (
                self.post_episode_safety_credit_event_count
            ),
            "post_episode_safety_credit_row_count": (
                self.post_episode_safety_credit_row_count
            ),
            "post_episode_safety_credit_unattributed_event_count": (
                self.post_episode_safety_credit_unattributed_event_count
            ),
            "terminal_failure_code": self.terminal_failure_code,
            "current_action_in_source_latent_count": 0,
            "seed100_access_count": 0,
            "contains_stable_vehicle_ids": True,
            "contains_joint_plan_embedding": True,
            "contains_agent_plan_conditions": True,
            "contains_collision_pair_mask": True,
            "contains_request_mask": True,
            "contains_agent_reward": True,
            "request_mask_semantics": (
                "all_active_icv_requests_before_hard_projection"
            ),
            "joint_action_mask_semantics": ("hard_projected_executed_icv_intents_only"),
        }
        (output_dir / "roadside_joint_replay_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        return manifest


def _agent_reward_components(
    *,
    slot_vehicle_ids: np.ndarray,
    action_mask: np.ndarray,
    target_states: Mapping[str, Any],
    newly_passed_vehicle_ids: frozenset[str],
    scheduled_arrival_delay_by_vehicle: Mapping[str, float],
    speed_loss_by_vehicle: Mapping[str, float],
    unnecessary_stop_vehicle_ids: set[str],
    shared_safety_reward: float,
    shared_coordination_reward_without_stops: float,
    reward_config: JointRoadsideRewardConfig,
) -> np.ndarray:
    """Build identity-local efficiency credit with shared safety constraints."""

    slot_ids = np.asarray(slot_vehicle_ids).astype(str).reshape(-1)
    mask = np.asarray(action_mask, np.float32).reshape(-1)
    if slot_ids.shape != mask.shape:
        raise ValueError("Joint agent reward slot identities and mask must align.")
    result = np.zeros((len(slot_ids), len(JOINT_RS_COMPONENTS)), np.float32)
    for slot_index in np.flatnonzero(mask > 0.5):
        vehicle_id = slot_ids[slot_index]
        if not vehicle_id:
            raise ValueError("An active Joint reward slot has no stable vehicle ID.")
        state = target_states.get(vehicle_id)
        waiting_time = (
            0.0 if state is None else float(getattr(state, "waiting_time", 0.0))
        )
        scheduled_delay = float(scheduled_arrival_delay_by_vehicle.get(vehicle_id, 0.0))
        speed_loss = float(speed_loss_by_vehicle.get(vehicle_id, 0.0))
        result[slot_index, JOINT_RS_COMPONENTS.index("throughput")] = float(
            vehicle_id in newly_passed_vehicle_ids
        )
        result[slot_index, JOINT_RS_COMPONENTS.index("delay")] = (
            -math.log1p(waiting_time)
            - reward_config.scheduled_arrival_delay_cost_per_second * scheduled_delay
            - reward_config.avoidable_speed_loss_cost_per_second * speed_loss
        )
        result[slot_index, JOINT_RS_COMPONENTS.index("safety")] = float(
            shared_safety_reward
        )
        result[slot_index, JOINT_RS_COMPONENTS.index("coordination_stability")] = float(
            shared_coordination_reward_without_stops
        ) - (
            reward_config.unnecessary_stop_cost
            if vehicle_id in unnecessary_stop_vehicle_ids
            else 0.0
        )
    return result


def _integrated_no_stop_speed_loss_by_vehicle(
    *,
    target_states: Mapping[str, Any],
    no_stop_vehicle_ids: Sequence[str] | frozenset[str],
    transition_seconds: float,
    speed_normalizer: float,
) -> dict[str, float]:
    """Integrate approach-speed deficit for passages that should not stop."""

    if transition_seconds <= 0.0 or not np.isfinite(transition_seconds):
        raise ValueError("Speed-loss transition duration must be positive.")
    if speed_normalizer <= 0.0 or not np.isfinite(speed_normalizer):
        raise ValueError("Speed-loss normalizer must be positive.")
    result: dict[str, float] = {}
    for vehicle_id in no_stop_vehicle_ids:
        state = target_states.get(vehicle_id)
        if state is None or bool(getattr(state, "inside_target_junction", False)):
            continue
        speed = max(0.0, float(getattr(state, "speed", 0.0)))
        result[str(vehicle_id)] = float(
            transition_seconds * max(0.0, 1.0 - speed / speed_normalizer)
        )
    return result


def _integrated_no_stop_speed_loss_seconds(
    *,
    target_states: Mapping[str, Any],
    no_stop_vehicle_ids: Sequence[str] | frozenset[str],
    transition_seconds: float,
    speed_normalizer: float,
) -> float:
    return float(
        sum(
            _integrated_no_stop_speed_loss_by_vehicle(
                target_states=target_states,
                no_stop_vehicle_ids=no_stop_vehicle_ids,
                transition_seconds=transition_seconds,
                speed_normalizer=speed_normalizer,
            ).values()
        )
    )


def _terminal_safety_penalty(
    failure_code: str,
    *,
    config: JointRoadsideRewardConfig,
    collision_already_recorded: bool,
) -> float:
    if failure_code in {"collision", "collision_rate_nonzero"}:
        return 0.0 if collision_already_recorded else -config.observed_collision_penalty
    if failure_code == "sumo_emergency_braking":
        return -config.emergency_braking_penalty
    if failure_code == "surrogate_safety_critical_icv_conflict":
        return -config.predicted_collision_penalty
    return 0.0


def _stack_rows(
    rows: Sequence[Mapping[str, Any]], config: JointReplayConfig
) -> dict[str, np.ndarray]:
    matrix_keys = (
        "source_observation",
        "source_observation_mask",
        "previous_joint_action",
        "proposed_joint_action",
        "joint_action",
        "joint_action_mask",
        "request_mask",
        "guidance",
        "joint_plan_embedding",
        "source_agent_condition",
        "source_agent_mask",
        "source_collision_pair_mask",
        "source_agent_ids",
        "source_icv_slot_ids",
        "source_hdv_slot_ids",
        "target_observation",
        "target_observation_mask",
        "reward_components",
        "agent_reward",
        "agent_reward_components",
        "effective_reward_weights",
    )
    arrays = {key: np.stack([row[key] for row in rows]) for key in matrix_keys}
    count = len(rows)
    arrays.update(
        {
            "reward": np.asarray([row["reward"] for row in rows], np.float32),
            "continuation": np.asarray(
                [row["continuation"] for row in rows], np.float32
            ),
            "is_first": np.asarray([row["is_first"] for row in rows], bool),
            "is_terminal": np.asarray([row["is_terminal"] for row in rows], bool),
            "simulation_time": np.asarray(
                [row["simulation_time"] for row in rows], np.float32
            ),
            "target_simulation_time": np.asarray(
                [row["target_simulation_time"] for row in rows], np.float32
            ),
            "policy_source": np.asarray(
                [row["policy_source"] for row in rows], dtype="U128"
            ),
            "seed": np.full(count, config.seed, np.int32),
            "episode_id": np.zeros(count, np.int32),
            "scenario_id": np.full(count, config.scenario_id, dtype="U128"),
            "traffic_level": np.full(count, config.traffic_level, dtype="U32"),
            "icv_penetration": np.full(count, config.icv_penetration, np.float32),
            "target_vehicles_per_hour": np.full(
                count, config.target_vehicles_per_hour, np.float32
            ),
            "curriculum_stage_id": np.full(count, config.curriculum_stage_id, np.int32),
        }
    )
    return arrays


def _validate_joint_replay(
    arrays: Mapping[str, np.ndarray],
    *,
    observation_dimension: int,
    action_dimension: int,
    maximum_icvs: int,
    maximum_agents: int,
) -> None:
    count = len(arrays["reward"])
    if count <= 0 or any(len(value) != count for value in arrays.values()):
        raise ValueError("Joint Replay arrays have inconsistent lengths.")
    expected = {
        "source_observation": (count, observation_dimension),
        "source_observation_mask": (count, observation_dimension),
        "target_observation": (count, observation_dimension),
        "target_observation_mask": (count, observation_dimension),
        "previous_joint_action": (count, action_dimension),
        "proposed_joint_action": (count, action_dimension),
        "joint_action": (count, action_dimension),
        "joint_action_mask": (count, maximum_icvs),
        "request_mask": (count, maximum_icvs),
        "source_agent_condition": (
            count,
            maximum_agents,
            JOINT_AGENT_CONDITION_DIMENSION,
        ),
        "source_agent_mask": (count, maximum_agents),
        "source_collision_pair_mask": (
            count,
            maximum_agents,
            maximum_agents,
        ),
        "agent_reward": (count, maximum_icvs),
        "agent_reward_components": (
            count,
            maximum_icvs,
            len(JOINT_RS_COMPONENTS),
        ),
    }
    for key, shape in expected.items():
        if arrays[key].shape != shape:
            raise ValueError(
                f"Joint Replay {key} shape is invalid: {arrays[key].shape}"
            )
    if np.any(arrays["target_simulation_time"] <= arrays["simulation_time"]):
        raise ValueError("Joint Replay target time is not strictly causal.")
    if np.any((arrays["joint_action"] < 0.0) | (arrays["joint_action"] > 1.0)):
        raise ValueError("Joint Replay actions must be in [0, 1].")
    if np.any(
        (arrays["joint_action_mask"] != 0.0) & (arrays["joint_action_mask"] != 1.0)
    ):
        raise ValueError("Joint Replay slot mask must be binary.")
    if np.any((arrays["request_mask"] != 0.0) & (arrays["request_mask"] != 1.0)):
        raise ValueError("Joint Replay request mask must be binary.")
    if np.any(arrays["joint_action_mask"] > arrays["request_mask"]):
        raise ValueError("Joint Replay execution mask exceeds its request mask.")
    inactive_agent_reward = np.asarray(arrays["joint_action_mask"]) < 0.5
    if np.any(np.abs(arrays["agent_reward"][inactive_agent_reward]) > 1.0e-7):
        raise ValueError("Joint Replay inactive slots contain agent reward.")
    if np.any(
        np.abs(arrays["agent_reward_components"][inactive_agent_reward]) > 1.0e-7
    ):
        raise ValueError("Joint Replay inactive slots contain agent reward components.")
    if not bool(arrays["is_first"][0]) or np.count_nonzero(arrays["is_first"]) != 1:
        raise ValueError("A Joint Replay episode must have exactly one first row.")
    if not bool(arrays["is_terminal"][-1]) or arrays["continuation"][-1] != 0.0:
        raise ValueError("Joint Replay final closed transition must be terminal.")
    if np.any(arrays["seed"] == 100):
        raise RuntimeError("seed100 entered Joint Replay construction.")
    for value in arrays.values():
        if value.dtype.kind == "f" and not np.isfinite(value).all():
            raise ValueError("Joint Replay contains NaN or Inf.")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
