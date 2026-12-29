from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.agents.roadside.v39_observation import V39SceneEncoding
from src.control.v39_contract import (
    V39_ACTION_FIELDS,
    V39_ACTION_SCHEMA,
    V39_CONTROL_SEMANTICS,
)


V39_REPLAY_SCHEMA = (
    "roadside_v39_vehicle_aware_option_credit_replay_"
    "v10_priority_quantized_model_action"
)
V39_COMPATIBLE_PREDECESSOR_REPLAY_SCHEMAS: tuple[str, ...] = ()
V39_REWARD_SEMANTICS = (
    "throughput_progress_delay_comfort_with_vehicle_option_safety_credit_"
    "v10_global_network_delay_dominant_tail_service_debt"
)
V39_COMPATIBLE_PREDECESSOR_REWARD_SEMANTICS: tuple[str, ...] = ()
V39_MODEL_REWARD_SEMANTICS = (
    "causal_transition_components_with_global_network_delay_tail_priority_v4"
)
V39_POST_EPISODE_SAFETY_CREDIT_SEMANTICS = (
    "latest_committed_vehicle_option_before_typed_control_event"
)
V39_OPTION_RETURN_SEMANTICS = "normalized_discounted_full_scene_option_return_v2"
V39_COMPATIBLE_PREDECESSOR_OPTION_RETURN_SEMANTICS = (
    "normalized_discounted_scene_option_return_v1",
)
V39_OPTION_RETURN_HORIZON_STEPS = 64
V39_OPTION_RETURN_DISCOUNT = 0.997
V39_OPTION_ADVANTAGE_SEMANTICS = (
    "same_seed_time_mask_pre_action_state_bounded_contrast_v2_noncausal_audit"
)
V39_OPTION_ADVANTAGE_ACTION_DISTANCE_THRESHOLD = 0.02
V39_OPTION_ADVANTAGE_STATE_DISTANCE_MAXIMUM = 0.005
V39_OPTION_ADVANTAGE_TIME_QUANTIZATION_SECONDS = 0.001
V39_COST_FIELDS = (
    "collision",
    "ttc_violation",
    "pet_violation",
    "drac_violation",
    "hdv_disturbance",
    "icv_harsh_deceleration",
    "illegal_action",
    "st_graph_rejection",
    "shield_intervention",
)
V39_REWARD_COMPONENTS = (
    "throughput",
    "progress",
    "delay",
    "waiting",
    "comfort",
    "service_debt",
)


@dataclass(frozen=True)
class V39ReplayConfig:
    seed: int
    scenario_id: str
    curriculum_stage_id: int
    icv_penetration: float
    target_vehicles_per_hour: float
    maximum_icvs: int = 32
    action_fields_per_icv: int = 4
    speed_scale_mps: float = 13.89
    ttc_threshold_seconds: float = 3.0
    pet_threshold_seconds: float = 2.0
    drac_threshold_mps2: float = 3.0
    icv_comfortable_deceleration_mps2: float = 3.0
    # Service age starts when an ICV enters the roadside request zone.  The
    # grace interval avoids penalizing ordinary free-flow travel from the zone
    # boundary; after it expires, every still-active ICV contributes a bounded
    # continuous debt, including vehicles selected but placed late in the plan.
    service_debt_grace_seconds: float = 4.0
    maximum_service_debt_excess_seconds: float = 40.0
    service_debt_tail_fraction: float = 0.8
    throughput_weight: float = 6.0
    progress_weight: float = 1.0
    # These two terms cover every observed road user.  The roadside action can
    # improve an ICV while delaying an entire SUMO-owned HDV approach; limiting
    # reward to ICV states makes that externality invisible to imagined policy
    # optimization.  The aggregation intentionally follows the project reward
    # contract (-sum over the network), rather than averaging the signal away
    # as traffic density rises.
    delay_weight: float = 0.03
    # Penalize only the Actor's requested residual delay beyond EFSS.  The
    # physical/safety delay already present in the EFSS baseline is not part of
    # this term, so the policy is encouraged to serve early without being
    # rewarded for violating an HDV safety gap.
    slot_delay_weight: float = 1.5
    waiting_weight: float = 0.08
    comfort_acceleration_weight: float = 0.02
    comfort_jerk_weight: float = 0.05
    service_debt_weight: float = 0.5
    option_return_horizon_steps: int = V39_OPTION_RETURN_HORIZON_STEPS
    option_return_discount: float = V39_OPTION_RETURN_DISCOUNT

    def __post_init__(self) -> None:
        if self.seed < 0 or not self.scenario_id:
            raise ValueError("v39 Replay identity is invalid.")
        if not 0.0 <= self.icv_penetration <= 1.0:
            raise ValueError("v39 Replay penetration must be in [0, 1].")
        if self.action_fields_per_icv != len(V39_ACTION_FIELDS):
            raise ValueError("v39 Replay action field count is invalid.")
        if min(
            self.target_vehicles_per_hour,
            self.maximum_icvs,
            self.speed_scale_mps,
            self.ttc_threshold_seconds,
            self.pet_threshold_seconds,
            self.drac_threshold_mps2,
            self.icv_comfortable_deceleration_mps2,
            self.maximum_service_debt_excess_seconds,
            self.option_return_horizon_steps,
        ) <= 0.0:
            raise ValueError("v39 Replay scales must be positive.")
        if not 0.0 < self.option_return_discount <= 1.0:
            raise ValueError("v39 option-return discount must be in (0, 1].")
        if min(
            self.throughput_weight,
            self.progress_weight,
            self.delay_weight,
            self.slot_delay_weight,
            self.waiting_weight,
            self.comfort_acceleration_weight,
            self.comfort_jerk_weight,
            self.service_debt_weight,
        ) < 0.0:
            raise ValueError("v39 Replay reward weights must be non-negative.")
        if self.service_debt_grace_seconds < 0.0:
            raise ValueError("v39 service-debt grace must be non-negative.")
        if not 0.0 <= self.service_debt_tail_fraction <= 1.0:
            raise ValueError("v39 service-debt tail fraction must be in [0, 1].")

    @property
    def action_dimension(self) -> int:
        return self.maximum_icvs * self.action_fields_per_icv


@dataclass(frozen=True)
class V39DecisionEvents:
    st_graph_rejection_count: int = 0
    shield_intervention_count: int = 0
    illegal_action_count: int = 0
    minimum_ttc_seconds: float | None = None
    minimum_pet_seconds: float | None = None
    maximum_drac_mps2: float = 0.0

    def __post_init__(self) -> None:
        if min(
            self.st_graph_rejection_count,
            self.shield_intervention_count,
            self.illegal_action_count,
        ) < 0:
            raise ValueError("v39 decision event counts must be non-negative.")
        for value in (self.minimum_ttc_seconds, self.minimum_pet_seconds):
            if value is not None and (not math.isfinite(value) or value < 0.0):
                raise ValueError("v39 safety interval must be finite and non-negative.")
        if not math.isfinite(self.maximum_drac_mps2) or self.maximum_drac_mps2 < 0.0:
            raise ValueError("v39 DRAC must be finite and non-negative.")


@dataclass
class _PendingTransition:
    observation: np.ndarray
    observation_mask: np.ndarray
    raw_action: np.ndarray
    model_action: np.ndarray
    executed_action: np.ndarray
    action_mask: np.ndarray
    selected_mask: np.ndarray
    simulation_time: float
    source_state: dict[str, tuple[float, float, float, float, str]]
    source_service_age: dict[str, float]
    active_vehicle_ids: frozenset[str]
    selected_vehicle_ids: frozenset[str]
    committed_vehicle_ids: frozenset[str]
    events: V39DecisionEvents
    is_first: bool


class V39ReplayRecorder:
    """Causal Replay that retains both successful and failed policy outcomes."""

    def __init__(self, config: V39ReplayConfig) -> None:
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self.pending: _PendingTransition | None = None
        self.seen_passed_vehicle_ids: set[str] = set()
        self.previous_collision_count = 0
        self.policy_failure_row_count = 0
        self.engineering_invalid_row_count = 0
        self.post_episode_safety_credit_count = 0
        self.post_episode_option_credit_count = 0
        self.post_episode_fallback_credit_count = 0
        self.committed_option_rows_by_vehicle: dict[str, list[int]] = {}
        self.finalized = False

    def append_decision(
        self,
        *,
        encoding: V39SceneEncoding,
        raw_action: np.ndarray,
        model_action: np.ndarray,
        executed_action: np.ndarray,
        active_slot_mask: np.ndarray,
        selected_slot_mask: np.ndarray,
        simulation_time: float,
        vehicle_states: Sequence[Any],
        service_age_by_vehicle: Mapping[str, float],
        passed_vehicle_ids: Sequence[str],
        cumulative_collision_count: int,
        events: V39DecisionEvents,
    ) -> None:
        if self.finalized:
            raise RuntimeError("Cannot append to finalized v39 Replay.")
        now = float(simulation_time)
        if not math.isfinite(now) or now < 0.0:
            raise ValueError("v39 Replay time is invalid.")
        raw = self._action(raw_action, "raw")
        model = self._action(model_action, "model")
        executed = self._action(executed_action, "executed")
        active = self._slot_mask(active_slot_mask, "active")
        selected = self._slot_mask(selected_slot_mask, "selected")
        if np.any(selected > active + 1.0e-9):
            raise ValueError("v39 selected mask exceeds active mask.")
        if cumulative_collision_count < self.previous_collision_count:
            raise ValueError("v39 collision counter moved backwards.")
        passed = {str(value) for value in passed_vehicle_ids}
        if self.pending is not None:
            self._close_pending(
                target_encoding=encoding,
                target_states=vehicle_states,
                target_time=now,
                newly_passed=passed - self.seen_passed_vehicle_ids,
                collision_delta=(
                    cumulative_collision_count - self.previous_collision_count
                ),
                terminal=False,
            )
        self.seen_passed_vehicle_ids.update(passed)
        self.previous_collision_count = int(cumulative_collision_count)
        self.pending = _PendingTransition(
            observation=np.asarray(encoding.value, np.float32).copy(),
            observation_mask=np.asarray(encoding.valid_mask, np.float32).copy(),
            raw_action=raw,
            model_action=model,
            executed_action=executed,
            action_mask=active,
            selected_mask=selected,
            simulation_time=now,
            source_state=_state_snapshot(vehicle_states),
            source_service_age={
                str(key): max(0.0, float(value))
                for key, value in service_age_by_vehicle.items()
            },
            active_vehicle_ids=frozenset(
                vehicle_id
                for vehicle_id, enabled in zip(
                    encoding.icv_slot_vehicle_ids, active, strict=True
                )
                if vehicle_id is not None and enabled > 0.5
            ),
            selected_vehicle_ids=frozenset(
                vehicle_id
                for vehicle_id, enabled in zip(
                    encoding.icv_slot_vehicle_ids, selected, strict=True
                )
                if vehicle_id is not None and enabled > 0.5
            ),
            committed_vehicle_ids=frozenset(
                vehicle_id
                for vehicle_id, executed_row in zip(
                    encoding.icv_slot_vehicle_ids,
                    executed.reshape(
                        self.config.maximum_icvs,
                        self.config.action_fields_per_icv,
                    ),
                    strict=True,
                )
                if vehicle_id is not None and np.any(executed_row > 1.0e-9)
            ),
            events=events,
            is_first=not self.rows,
        )

    def finalize(
        self,
        *,
        final_encoding: V39SceneEncoding,
        final_states: Sequence[Any],
        final_simulation_time: float,
        passed_vehicle_ids: Sequence[str],
        cumulative_collision_count: int,
        terminal_failure_code: str | None = None,
        post_episode_safety_events: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        if self.finalized:
            return
        passed = {str(value) for value in passed_vehicle_ids}
        if self.pending is not None:
            target_time = max(
                float(final_simulation_time),
                self.pending.simulation_time + 1.0e-3,
            )
            self._close_pending(
                target_encoding=final_encoding,
                target_states=final_states,
                target_time=target_time,
                newly_passed=passed - self.seen_passed_vehicle_ids,
                collision_delta=max(
                    0, int(cumulative_collision_count) - self.previous_collision_count
                ),
                terminal=True,
            )
            self.seen_passed_vehicle_ids.update(passed)
        if terminal_failure_code and self.rows:
            self.rows[-1]["terminal_policy_failure"] = np.uint8(1)
            self._add_reward_delta(len(self.rows) - 1, -10.0)
            self.policy_failure_row_count += 1
        self._apply_post_episode_safety_credit(post_episode_safety_events)
        self._compute_option_return_targets()
        self.finalized = True

    def save(self, output_dir: Path) -> dict[str, Any]:
        if not self.finalized:
            raise RuntimeError("v39 Replay must be finalized before saving.")
        if not self.rows:
            raise RuntimeError("v39 Replay contains no transitions.")
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        replay_path = output / "v39_replay.npz"
        arrays = {
            key: np.stack([np.asarray(row[key]) for row in self.rows])
            for key in self.rows[0]
        }
        np.savez_compressed(replay_path, **arrays)
        replay_hash = _sha256(replay_path)
        cost = np.asarray(arrays["cost_vector"], np.float32)
        option_rows = np.asarray(arrays["joint_action_mask"], np.float32).sum(
            axis=-1
        ) > 0.5
        option_targets = np.asarray(arrays["option_return_target"], np.float32)
        active_option_targets = option_targets[option_rows]
        manifest = {
            "schema_version": V39_REPLAY_SCHEMA,
            "control_semantics": V39_CONTROL_SEMANTICS,
            "action_schema": V39_ACTION_SCHEMA,
            "action_fields": list(V39_ACTION_FIELDS),
            "action_dimension": self.config.action_dimension,
            "observation_dimension": int(arrays["observation"].shape[-1]),
            "action_key": "joint_action",
            "reward_semantics": V39_REWARD_SEMANTICS,
            "world_model_reward_key": "model_reward",
            "model_reward_semantics": V39_MODEL_REWARD_SEMANTICS,
            "reward_components": list(V39_REWARD_COMPONENTS),
            "reward_config": {
                "speed_scale_mps": self.config.speed_scale_mps,
                "service_debt_grace_seconds": (
                    self.config.service_debt_grace_seconds
                ),
                "maximum_service_debt_excess_seconds": (
                    self.config.maximum_service_debt_excess_seconds
                ),
                "service_debt_tail_fraction": self.config.service_debt_tail_fraction,
                "throughput_weight": self.config.throughput_weight,
                "progress_weight": self.config.progress_weight,
                "delay_weight": self.config.delay_weight,
                "slot_delay_weight": self.config.slot_delay_weight,
                "waiting_weight": self.config.waiting_weight,
                "comfort_acceleration_weight": (
                    self.config.comfort_acceleration_weight
                ),
                "comfort_jerk_weight": self.config.comfort_jerk_weight,
                "service_debt_weight": self.config.service_debt_weight,
            },
            "delay_population": "all_observed_vehicles",
            "delay_aggregation": "unnormalized_sum_speed_loss",
            "waiting_population": "all_observed_vehicles",
            "waiting_aggregation": "unnormalized_sum_log1p_cumulative_wait",
            "cost_fields": list(V39_COST_FIELDS),
            "cost_dimension": len(V39_COST_FIELDS),
            "transition_count": len(self.rows),
            "episode_count": 1,
            "train_seeds": [self.config.seed],
            "validation_seed": None,
            "seed": self.config.seed,
            "scenario_id": self.config.scenario_id,
            "curriculum_stage_id": self.config.curriculum_stage_id,
            "icv_penetration": self.config.icv_penetration,
            "target_vehicles_per_hour": self.config.target_vehicles_per_hour,
            "raw_actor_action_is_world_model_input": False,
            "decoded_semantic_action_is_world_model_input": True,
            "executed_action_is_actor_target": False,
            "teacher_target_count": 0,
            "behavior_cloning_loss_enabled": False,
            "projected_action_nll_enabled": False,
            "policy_failures_retained": True,
            "policy_failure_row_count": self.policy_failure_row_count,
            "engineering_invalid_row_count": self.engineering_invalid_row_count,
            "post_episode_safety_credit_count": (
                self.post_episode_safety_credit_count
            ),
            "post_episode_option_credit_count": (
                self.post_episode_option_credit_count
            ),
            "post_episode_fallback_credit_count": (
                self.post_episode_fallback_credit_count
            ),
            "post_episode_safety_credit_semantics": (
                V39_POST_EPISODE_SAFETY_CREDIT_SEMANTICS
            ),
            "option_reward_target_key": "option_return_target",
            "option_return_semantics": V39_OPTION_RETURN_SEMANTICS,
            "option_return_horizon_steps": self.config.option_return_horizon_steps,
            "option_return_discount": self.config.option_return_discount,
            "option_return_normalized_by_discount_mass": True,
            "option_return_active_row_count": int(option_rows.sum()),
            "option_return_active_target_mean": (
                float(active_option_targets.mean())
                if active_option_targets.size
                else 0.0
            ),
            "option_return_active_target_minimum": (
                float(active_option_targets.min())
                if active_option_targets.size
                else 0.0
            ),
            "option_return_active_target_maximum": (
                float(active_option_targets.max())
                if active_option_targets.size
                else 0.0
            ),
            "cost_nonzero_counts": {
                name: int((cost[:, index] > 0.0).sum())
                for index, name in enumerate(V39_COST_FIELDS)
            },
            "replay_path": str(replay_path.resolve()),
            "replay_sha256": replay_hash,
            "config": asdict(self.config),
        }
        (output / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        return manifest

    def _close_pending(
        self,
        *,
        target_encoding: V39SceneEncoding,
        target_states: Sequence[Any],
        target_time: float,
        newly_passed: set[str],
        collision_delta: int,
        terminal: bool,
    ) -> None:
        pending = self.pending
        if pending is None:
            raise RuntimeError("v39 Replay has no pending transition.")
        delta_time = float(target_time) - pending.simulation_time
        if delta_time <= 0.0:
            raise ValueError("v39 Replay target time must advance.")
        target = _state_snapshot(target_states)
        reward_components = self._reward_components(
            pending,
            target,
            delta_time=delta_time,
            newly_passed=newly_passed,
        )
        cost = self._cost_vector(
            pending.events,
            target_states=target_states,
            collision_delta=collision_delta,
        )
        reward = float(sum(reward_components))
        policy_failure = bool(np.any(cost > 0.0))
        self.policy_failure_row_count += int(policy_failure)
        row_index = len(self.rows)
        self.rows.append(
            {
                "observation": pending.observation,
                "observation_mask": pending.observation_mask,
                "target_observation": np.asarray(
                    target_encoding.value, np.float32
                ).copy(),
                "target_observation_mask": np.asarray(
                    target_encoding.valid_mask, np.float32
                ).copy(),
                # The RSSM conditions on the decoded semantic proposal so its
                # action agrees with the finite scheduling rank used by the
                # controller. Raw Actor output and post-commit execution are
                # audit-only and are never imitation targets.
                "joint_action": pending.model_action,
                "raw_actor_action": pending.raw_action,
                "executed_action": pending.executed_action,
                "joint_action_mask": pending.action_mask,
                "selected_action_mask": pending.selected_mask,
                "reward": np.float32(reward),
                # Delayed episode-level safety attribution is not an immediate
                # Markov target. The World Model predicts only quantities that
                # have occurred on this transition; full option return and the
                # constrained cost heads retain the delayed safety outcome.
                "model_reward": np.float32(sum(reward_components)),
                # Filled after all terminal and delayed safety credit is known.
                "option_return_target": np.float32(0.0),
                "reward_components": np.asarray(reward_components, np.float32),
                "cost_vector": cost,
                "continuation": np.float32(0.0 if terminal else 1.0),
                "is_first": np.uint8(pending.is_first),
                "is_terminal": np.uint8(terminal),
                "policy_failure": np.uint8(policy_failure),
                "terminal_policy_failure": np.uint8(0),
                "episode_id": np.int32(0),
                "seed": np.int32(self.config.seed),
                "simulation_time": np.float32(pending.simulation_time),
            }
        )
        for vehicle_id in pending.committed_vehicle_ids:
            self.committed_option_rows_by_vehicle.setdefault(vehicle_id, []).append(
                row_index
            )
        self.pending = None

    def _reward_components(
        self,
        pending: _PendingTransition,
        target: Mapping[str, tuple[float, float, float, float, str]],
        *,
        delta_time: float,
        newly_passed: set[str],
    ) -> tuple[float, ...]:
        source_icvs = {
            vehicle_id: values
            for vehicle_id, values in pending.source_state.items()
            if values[4] == "ICV"
        }
        progress = 0.0
        acceleration_discomfort = 0.0
        jerk_discomfort = 0.0
        waiting = 0.0
        delay = 0.0
        service_debt_fractions: list[float] = []
        icv_count = max(1, len(source_icvs))
        for vehicle_id, source in pending.source_state.items():
            current = target.get(vehicle_id)
            if current is None:
                if vehicle_id in newly_passed and source[4] == "ICV":
                    progress += max(0.0, source[0])
                continue
            source_distance, _source_speed, source_accel, _source_wait, _ = source
            target_distance, target_speed, target_accel, target_wait, _ = current
            waiting += math.log1p(max(0.0, target_wait))
            delay += max(0.0, 1.0 - target_speed / self.config.speed_scale_mps)
            if source[4] != "ICV":
                continue
            progress += max(0.0, source_distance - target_distance)
            acceleration_discomfort += abs(target_accel)
            jerk_discomfort += abs(target_accel - source_accel) / max(
                delta_time, 1.0e-3
            )
            if vehicle_id in pending.active_vehicle_ids:
                target_service_age = (
                    pending.source_service_age.get(vehicle_id, 0.0) + delta_time
                )
                excess = max(
                    0.0,
                    target_service_age - self.config.service_debt_grace_seconds,
                )
                service_debt_fractions.append(
                    min(
                        1.0,
                        excess
                        / self.config.maximum_service_debt_excess_seconds,
                    )
                )
        raw_action = pending.raw_action.reshape(
            self.config.maximum_icvs, self.config.action_fields_per_icv
        )
        selected_mask = np.asarray(pending.selected_mask, np.float32)
        selected_count = max(1.0, float(selected_mask.sum()))
        requested_slot_delay = float(
            np.clip(raw_action[:, 2], 0.0, 1.0).dot(selected_mask)
        )
        active_count = max(1, len(pending.active_vehicle_ids))
        # Vehicles that pass on this transition have zero remaining debt.  The
        # mean preserves fleet efficiency while the maximum explicitly exposes
        # the individual tail that aggregate waiting-time rewards used to hide.
        mean_service_debt = sum(service_debt_fractions) / active_count
        maximum_service_debt = max(service_debt_fractions, default=0.0)
        tail_fraction = self.config.service_debt_tail_fraction
        service_debt = (
            (1.0 - tail_fraction) * mean_service_debt
            + tail_fraction * maximum_service_debt
        )
        normalized_progress = progress / (
            self.config.speed_scale_mps * max(delta_time, 1.0e-3) * icv_count
        )
        return (
            self.config.throughput_weight * len(newly_passed),
            self.config.progress_weight * normalized_progress,
            -(
                self.config.delay_weight * delay
                + self.config.slot_delay_weight
                * requested_slot_delay
                / selected_count
            ),
            -self.config.waiting_weight * waiting,
            -(
                self.config.comfort_acceleration_weight
                * acceleration_discomfort
                + self.config.comfort_jerk_weight * jerk_discomfort
            )
            / icv_count,
            -self.config.service_debt_weight * service_debt,
        )

    def _cost_vector(
        self,
        events: V39DecisionEvents,
        *,
        target_states: Sequence[Any],
        collision_delta: int,
    ) -> np.ndarray:
        ttc = _threshold_violation(
            events.minimum_ttc_seconds, self.config.ttc_threshold_seconds
        )
        pet = _threshold_violation(
            events.minimum_pet_seconds, self.config.pet_threshold_seconds
        )
        drac = max(
            0.0,
            (events.maximum_drac_mps2 - self.config.drac_threshold_mps2)
            / self.config.drac_threshold_mps2,
        )
        hdv_disturbance = sum(
            max(
                0.0,
                (-float(getattr(state, "acceleration", 0.0)) - 3.0) / 3.0,
            )
            for state in target_states
            if str(getattr(state, "vehicle_type", "")).upper() == "HDV"
        )
        icv_states = [
            state
            for state in target_states
            if str(getattr(state, "vehicle_type", "")).upper() == "ICV"
        ]
        icv_harsh_deceleration = sum(
            max(
                0.0,
                (
                    -float(getattr(state, "acceleration", 0.0))
                    - self.config.icv_comfortable_deceleration_mps2
                )
                / self.config.icv_comfortable_deceleration_mps2,
            )
            for state in icv_states
        ) / max(1, len(icv_states))
        return np.asarray(
            (
                float(max(0, collision_delta)),
                ttc,
                pet,
                drac,
                hdv_disturbance,
                icv_harsh_deceleration,
                float(events.illegal_action_count),
                float(events.st_graph_rejection_count),
                float(events.shield_intervention_count),
            ),
            np.float32,
        )

    def _apply_post_episode_safety_credit(
        self, events: Sequence[Mapping[str, Any]]
    ) -> None:
        if not events or not self.rows:
            return
        times = np.asarray([row["simulation_time"] for row in self.rows], np.float32)
        for event in events:
            try:
                event_time = float(
                    event.get(
                        "measure_time",
                        event.get("simulation_time", event.get("time", math.nan)),
                    )
                )
            except (TypeError, ValueError):
                continue
            if not math.isfinite(event_time):
                continue
            explicit_cost_field = str(event.get("cost_field", "")).strip()
            if explicit_cost_field:
                try:
                    cost_index = V39_COST_FIELDS.index(explicit_cost_field)
                except ValueError:
                    continue
            else:
                measure = str(
                    event.get("measure", event.get("type", ""))
                ).upper()
                cost_index = {
                    "TTC": 1,
                    "PET": 2,
                    "DRAC": 3,
                    "EMERGENCY_BRAKING": 5,
                    "SUMO_EMERGENCY_BRAKING": 5,
                    "TRAJECTORY_EMERGENCY_DECELERATION": 5,
                }.get(measure)
            if cost_index is None:
                continue
            vehicle_ids = {
                str(value)
                for value in event.get("icv_ids", ())
                if str(value)
            }
            if str(event.get("vehicle_id", "")):
                vehicle_ids.add(str(event["vehicle_id"]))
            option_indices = {
                index
                for vehicle_id in vehicle_ids
                for index in self.committed_option_rows_by_vehicle.get(
                    vehicle_id, ()
                )
                if float(self.rows[index]["simulation_time"]) <= event_time + 1.0e-6
            }
            if option_indices:
                latest_by_vehicle = {
                    max(
                        index
                        for index in self.committed_option_rows_by_vehicle.get(
                            vehicle_id, ()
                        )
                        if float(self.rows[index]["simulation_time"])
                        <= event_time + 1.0e-6
                    )
                    for vehicle_id in vehicle_ids
                    if any(
                        float(self.rows[index]["simulation_time"])
                        <= event_time + 1.0e-6
                        for index in self.committed_option_rows_by_vehicle.get(
                            vehicle_id, ()
                        )
                    )
                }
                indices = latest_by_vehicle
                self.post_episode_option_credit_count += len(indices)
            elif vehicle_ids:
                # An explicitly identified vehicle without a committed option
                # must not contaminate an unrelated all-zero action row.
                continue
            else:
                fallback = int(np.searchsorted(times, event_time, side="right") - 1)
                if fallback < 0:
                    continue
                indices = {fallback}
                self.post_episode_fallback_credit_count += 1
            for index in indices:
                cost = np.asarray(
                    self.rows[index]["cost_vector"], np.float32
                ).copy()
                cost[cost_index] = max(1.0, float(cost[cost_index]))
                self.rows[index]["cost_vector"] = cost
                if not bool(self.rows[index]["policy_failure"]):
                    self.policy_failure_row_count += 1
                self.rows[index]["policy_failure"] = np.uint8(1)
                self._add_reward_delta(index, -5.0)
                self.post_episode_safety_credit_count += 1

    def _add_reward_delta(self, index: int, delta: float) -> None:
        """Attach delayed outcome credit without corrupting one-step dynamics."""
        row = self.rows[index]
        row["reward"] = np.float32(float(row["reward"]) + float(delta))

    def _compute_option_return_targets(self) -> None:
        """Attach a delayed-outcome label to every scene-level option row."""

        rewards = np.asarray([row["reward"] for row in self.rows], dtype=np.float64)
        continuations = np.asarray(
            [row["continuation"] for row in self.rows], dtype=np.float64
        )
        episode_ids = np.asarray(
            [row["episode_id"] for row in self.rows], dtype=np.int64
        )
        targets = normalized_discounted_option_returns(
            rewards,
            continuations,
            episode_ids,
            horizon_steps=self.config.option_return_horizon_steps,
            discount=self.config.option_return_discount,
        )
        for row, target in zip(self.rows, targets, strict=True):
            row["option_return_target"] = np.float32(target)

    def _action(self, value: np.ndarray, label: str) -> np.ndarray:
        result = np.asarray(value, np.float32).reshape(-1)
        if result.shape != (self.config.action_dimension,):
            raise ValueError(f"v39 {label} action dimension is invalid.")
        if not np.isfinite(result).all():
            raise ValueError(f"v39 {label} action contains NaN or Inf.")
        return result.copy()

    def _slot_mask(self, value: np.ndarray, label: str) -> np.ndarray:
        result = np.asarray(value, np.float32).reshape(-1)
        if result.shape != (self.config.maximum_icvs,):
            raise ValueError(f"v39 {label} slot mask dimension is invalid.")
        if not np.isfinite(result).all() or np.any((result < 0.0) | (result > 1.0)):
            raise ValueError(f"v39 {label} slot mask is invalid.")
        return result.copy()


def _state_snapshot(
    states: Sequence[Any],
) -> dict[str, tuple[float, float, float, float, str]]:
    result: dict[str, tuple[float, float, float, float, str]] = {}
    for state in states:
        vehicle_id = str(getattr(state, "vehicle_id", ""))
        if not vehicle_id:
            continue
        distance = getattr(state, "distance_to_stop_line", None)
        distance_value = 0.0 if distance is None else max(0.0, float(distance))
        result[vehicle_id] = (
            distance_value,
            max(0.0, float(getattr(state, "speed", 0.0))),
            float(getattr(state, "acceleration", 0.0)),
            max(0.0, float(getattr(state, "waiting_time", 0.0))),
            str(getattr(state, "vehicle_type", "")).upper(),
        )
    return result


def _threshold_violation(value: float | None, threshold: float) -> float:
    if value is None:
        return 0.0
    return max(0.0, (threshold - float(value)) / threshold)


def normalized_discounted_option_returns(
    rewards: np.ndarray,
    continuations: np.ndarray,
    episode_ids: np.ndarray,
    *,
    horizon_steps: int,
    discount: float,
) -> np.ndarray:
    """Return a fixed-horizon reward rate without crossing episode boundaries."""

    reward = np.asarray(rewards, dtype=np.float64).reshape(-1)
    continuation = np.asarray(continuations, dtype=np.float64).reshape(-1)
    episode = np.asarray(episode_ids, dtype=np.int64).reshape(-1)
    if not (len(reward) == len(continuation) == len(episode)):
        raise ValueError("v39 option-return arrays have different row counts.")
    if horizon_steps <= 0 or not 0.0 < discount <= 1.0:
        raise ValueError("v39 option-return horizon/discount is invalid.")
    if not np.isfinite(reward).all() or not np.isfinite(continuation).all():
        raise ValueError("v39 option-return input contains NaN or Inf.")
    if np.any((continuation < 0.0) | (continuation > 1.0)):
        raise ValueError("v39 option-return continuation is outside [0, 1].")

    result = np.zeros(len(reward), dtype=np.float32)
    for start in range(len(reward)):
        total = 0.0
        mass = 0.0
        weight = 1.0
        stop = min(len(reward), start + int(horizon_steps))
        for index in range(start, stop):
            if episode[index] != episode[start]:
                break
            total += weight * reward[index]
            mass += weight
            if continuation[index] <= 0.0:
                break
            weight *= discount * continuation[index]
        result[start] = np.float32(total / max(mass, 1.0e-12))
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
