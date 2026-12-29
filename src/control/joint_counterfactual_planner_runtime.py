from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from src.agents.roadside.joint_observation import (
    JOINT_AGENT_FEATURES,
    JOINT_GLOBAL_FEATURES,
)
from src.agents.roadside.joint_counterfactual_critic import (
    JointCounterfactualCriticTrainer,
    joint_counterfactual_critic_features,
)
from src.agents.roadside.joint_graph_advantage_critic import (
    JOINT_GRAPH_ADVANTAGE_CRITIC_SCHEMA,
    JointGraphAdvantageCriticTrainer,
    JointGraphAdvantageInputs,
    build_joint_graph_advantage_inputs,
)
from src.control.joint_coordination import (
    JointCoordinationAction,
    JointCoordinationContext,
    JointCoordinationPlan,
    JointCoordinationProjector,
    JointIntentCodec,
    VehiclePassageIntent,
    projected_joint_action,
)
from src.control.joint_graph_scheduler import generate_joint_graph_schedules
from src.control.joint_graph_schedule_features import (
    encode_joint_graph_schedule_features,
)
from src.models.joint_diffusion_wm import (
    JointPlanRiskSceneBuilder,
    encode_joint_plan_embedding,
)
from src.models.joint_trajectory_mean import JAXJointTrajectoryMeanPredictor
from src.models.joint_trajectory_rollout_features import (
    JOINT_TRAJECTORY_ROLLOUT_NODE_DIMENSION,
    joint_trajectory_rollout_node_features,
)
from src.control.spatiotemporal_reservation import ReservationWindow


JOINT_COUNTERFACTUAL_PLANNER_RUNTIME_SCHEMA = (
    "roadside_joint_actor_twin_q_rolling_graph_planner_commitment_v9"
)


@dataclass(frozen=True)
class JointCounterfactualPlannerConfig:
    maximum_conflict_pairs: int = 3
    intermediate_buffer_seconds: float = 0.75
    extra_buffer_seconds: float = 1.5
    minimum_normalized_q_improvement: float = 0.0
    maximum_normalized_twin_disagreement: float = 0.5
    maximum_feature_rms_z: float = 6.0
    maximum_feature_absolute_z: float = 25.0
    commitment_horizon_seconds: float = 10.0
    graph_commitment_horizon_seconds: float = 2.0
    graph_replan_interval_seconds: float = 2.0
    replan_on_request_set_change: bool = True
    enable_graph_schedule_candidates: bool = False
    maximum_graph_schedule_vehicles: int = 12
    use_checkpoint_decision_guard: bool = True

    def __post_init__(self) -> None:
        if self.maximum_conflict_pairs <= 0:
            raise ValueError("Counterfactual planner pair count must be positive.")
        nonnegative = (
            self.intermediate_buffer_seconds,
            self.extra_buffer_seconds,
            self.minimum_normalized_q_improvement,
            self.maximum_normalized_twin_disagreement,
            self.maximum_feature_rms_z,
            self.maximum_feature_absolute_z,
        )
        if min(nonnegative) < 0.0:
            raise ValueError("Counterfactual planner thresholds must be non-negative.")
        if self.extra_buffer_seconds < self.intermediate_buffer_seconds:
            raise ValueError("Counterfactual planner buffers are not ordered.")
        if self.commitment_horizon_seconds <= 0.0:
            raise ValueError("Counterfactual commitment horizon must be positive.")
        if self.graph_commitment_horizon_seconds <= 0.0:
            raise ValueError("Graph schedule commitment horizon must be positive.")
        if self.graph_replan_interval_seconds <= 0.0:
            raise ValueError("Graph schedule replan interval must be positive.")
        if self.maximum_graph_schedule_vehicles <= 0:
            raise ValueError("Graph schedule vehicle limit must be positive.")


@dataclass(frozen=True)
class JointPlanningCandidate:
    strategy: str
    action: JointCoordinationAction
    conflict_pair_ids: tuple[str, str] = ()
    commitment_vehicle_ids: tuple[str, ...] = ()
    coordination_waves: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self) -> None:
        if self.conflict_pair_ids and not self.commitment_vehicle_ids:
            object.__setattr__(self, "commitment_vehicle_ids", self.conflict_pair_ids)


@dataclass
class _ActiveJointPlanCommitment:
    strategy: str
    vehicle_ids: tuple[str, ...]
    coordination_waves: tuple[tuple[str, ...], ...]
    started_at: float
    expires_at: float
    intents_by_vehicle_id: dict[str, VehiclePassageIntent]


def confidence_bounded_q_statistics(
    q1: np.ndarray,
    q2: np.ndarray,
    *,
    minimum_improvement: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return Twin-Q bounds and candidates that robustly improve on the base.

    Index zero is the Actor base action.  A counterfactual action may alter the
    schedule only when its lower Twin-Q estimate clears the base action's upper
    Twin-Q estimate.  This prevents an overlapping estimate from starting a
    multi-step commitment whose downstream effect is much larger than the
    original one-step ranking error.
    """

    left = np.asarray(q1, dtype=np.float32)
    right = np.asarray(q2, dtype=np.float32)
    if left.ndim != 1 or right.ndim != 1 or left.shape != right.shape:
        raise ValueError("Twin-Q estimates must be equal-length vectors.")
    if not len(left):
        raise ValueError("Twin-Q estimates must include the base action.")
    if minimum_improvement < 0.0:
        raise ValueError("Minimum Twin-Q improvement must be non-negative.")
    lower = np.minimum(left, right)
    upper = np.maximum(left, right)
    improvement = lower - upper[0]
    dominates_base = improvement >= float(minimum_improvement) - 1.0e-9
    dominates_base[0] = True
    return lower, upper, improvement, dominates_base


def graph_input_z_statistics(
    inputs: JointGraphAdvantageInputs,
) -> tuple[np.ndarray, np.ndarray]:
    """Measure OOD magnitude over active graph values without padded-node bias."""

    mask = np.asarray(inputs.agent_mask, np.float32)
    base = np.asarray(inputs.base_node, np.float32)
    candidate = np.asarray(inputs.candidate_node, np.float32)
    latent = np.asarray(inputs.latent, np.float32)
    guidance = np.asarray(inputs.guidance, np.float32)
    global_context = np.asarray(inputs.global_context, np.float32)
    requests = np.asarray(inputs.request_mask, np.float32)
    pairs = np.asarray(inputs.collision_pair_mask, np.float32)
    if base.shape != candidate.shape or base.shape[:2] != mask.shape:
        raise ValueError("Graph OOD inputs have incompatible node shapes.")
    rms: list[float] = []
    maximum: list[float] = []
    for index in range(len(base)):
        active = mask[index] > 0.5
        values = np.concatenate(
            (
                base[index, active].reshape(-1),
                candidate[index, active].reshape(-1),
                global_context[index].reshape(-1),
                latent[index].reshape(-1),
                guidance[index].reshape(-1),
                requests[index].reshape(-1),
                pairs[index][np.ix_(active, active)].reshape(-1),
            )
        )
        rms.append(float(np.sqrt(np.mean(np.square(values)))))
        maximum.append(float(np.max(np.abs(values))))
    return np.asarray(rms, np.float32), np.asarray(maximum, np.float32)


class JointCounterfactualPlannerIntentProvider:
    """Rank event-time Actor schedules and execute them as commitments.

    The provider has no safety authority. Every candidate is first passed
    through the controller's existing legal/PET projector, and the sparse-risk
    Critic heads are deliberately ignored. Candidate ranking occurs when new
    requests enter the roadside zone; the selected pair is then retained with
    actual projected timings to match the persistent offline branch contract.
    """

    def __init__(
        self,
        *,
        model_provider: Any,
        critic_checkpoint: Path,
        config: JointCounterfactualPlannerConfig | None = None,
        decision_log_path: Path | None = None,
        trajectory_mean_checkpoint: Path | None = None,
    ) -> None:
        self.model_provider = model_provider
        self.config = config or JointCounterfactualPlannerConfig()
        self.critic_checkpoint = Path(critic_checkpoint).resolve()
        manifest = _read_json(self.critic_checkpoint / "manifest.json")
        if not bool(manifest.get("approved_for_actor_improvement", False)):
            raise ValueError(
                "Counterfactual planner requires an efficiency-approved Critic."
            )
        if bool(manifest.get("approved_for_control", False)):
            raise ValueError(
                "Initial counterfactual planner expects an offline Critic."
            )
        self.graph_advantage_critic = (
            manifest.get("schema_version") == JOINT_GRAPH_ADVANTAGE_CRITIC_SCHEMA
        )
        if self.graph_advantage_critic:
            if not self.config.enable_graph_schedule_candidates:
                raise ValueError(
                    "Graph advantage Critic requires graph schedule candidates."
                )
            self.critic = JointGraphAdvantageCriticTrainer.restore(
                self.critic_checkpoint
            )
            if self.config.use_checkpoint_decision_guard:
                guard = manifest.get("decision_guard")
                if not isinstance(guard, Mapping):
                    raise ValueError(
                        "Graph advantage Critic has no calibrated decision guard."
                    )
                self.config = replace(
                    self.config,
                    minimum_normalized_q_improvement=float(
                        guard["minimum_normalized_q_improvement"]
                    ),
                    maximum_normalized_twin_disagreement=float(
                        guard["maximum_normalized_twin_disagreement"]
                    ),
                )
            rollout_dimension = int(
                self.critic.preprocessing.get("trajectory_rollout_node_dimension", 0)
            )
            if rollout_dimension:
                if trajectory_mean_checkpoint is None:
                    raise ValueError(
                        "Trajectory-conditioned Graph Critic requires its mean "
                        "world-model checkpoint."
                    )
                trajectory_checkpoint = Path(trajectory_mean_checkpoint).resolve()
                expected_hash = manifest.get("dependencies", {}).get(
                    "trajectory_mean_checkpoint"
                )
                if _sha256(trajectory_checkpoint / "checkpoint.pkl") != expected_hash:
                    raise ValueError(
                        "Graph Critic and trajectory mean checkpoint hashes differ."
                    )
                self.trajectory_mean_predictor = JAXJointTrajectoryMeanPredictor(
                    trajectory_checkpoint
                )
            else:
                if trajectory_mean_checkpoint is not None:
                    raise ValueError(
                        "Graph Critic does not declare trajectory rollout features."
                    )
                self.trajectory_mean_predictor = None
        else:
            self.critic = JointCounterfactualCriticTrainer.restore(
                self.critic_checkpoint
            )
            if trajectory_mean_checkpoint is not None:
                raise ValueError(
                    "Legacy counterfactual Critic does not accept a trajectory mean."
                )
            self.trajectory_mean_predictor = None
        self.critic_checkpoint_id = _sha256(self.critic_checkpoint / "checkpoint.pkl")
        self.codec = JointIntentCodec(model_provider.config)
        self.projector: JointCoordinationProjector | None = None
        self.risk_scene_builder: JointPlanRiskSceneBuilder | None = None
        self.decision_log_path = (
            Path(decision_log_path).resolve() if decision_log_path is not None else None
        )
        self.reset()

    @property
    def latest_latent(self) -> np.ndarray | None:
        return self.model_provider.latest_latent

    @property
    def approval(self) -> Any:
        return self.model_provider.approval

    @property
    def allow_shadow_checkpoint(self) -> bool:
        return bool(self.model_provider.allow_shadow_checkpoint)

    def bind_projector(self, projector: JointCoordinationProjector) -> None:
        if not isinstance(projector, JointCoordinationProjector):
            raise TypeError("Counterfactual planner requires the hard projector.")
        if projector.config != self.model_provider.config:
            raise ValueError("Counterfactual planner projector config differs.")
        self.projector = projector

    def bind_risk_scene_builder(self, scene_builder: JointPlanRiskSceneBuilder) -> None:
        if not isinstance(scene_builder, JointPlanRiskSceneBuilder):
            raise TypeError(
                "Counterfactual planner requires a Joint risk scene builder."
            )
        self.risk_scene_builder = scene_builder

    def reset(self) -> None:
        self.model_provider.reset()
        self.selection_count = 0
        self.active_selection_count = 0
        self.candidate_count = 0
        self.feasible_candidate_count = 0
        self.q_selected_count = 0
        self.base_fallback_count = 0
        self.ood_fallback_count = 0
        self.disagreement_fallback_count = 0
        self.nonimprovement_fallback_count = 0
        self.confidence_overlap_fallback_count = 0
        self.inference_error_count = 0
        self.request_event_count = 0
        self.non_event_base_count = 0
        self.commitment_started_count = 0
        self.commitment_hold_count = 0
        self.commitment_completed_count = 0
        self.commitment_expired_count = 0
        self.commitment_rejected_count = 0
        self.commitment_projection_release_count = 0
        self.graph_candidate_count = 0
        self.graph_q_selected_count = 0
        self.graph_commitment_started_count = 0
        self.maximum_feature_rms_z = 0.0
        self.maximum_feature_absolute_z = 0.0
        self.maximum_twin_disagreement = 0.0
        self.selection_strategy_counts: dict[str, int] = {}
        self.errors: list[dict[str, Any]] = []
        self._last_ranked_request_ids: frozenset[str] = frozenset()
        self._last_graph_replan_time = -float("inf")
        self._pending_candidate: JointPlanningCandidate | None = None
        self._pending_projected_plan: JointCoordinationPlan | None = None
        self._active_commitment: _ActiveJointPlanCommitment | None = None
        if self.decision_log_path is not None:
            self.decision_log_path.parent.mkdir(parents=True, exist_ok=True)
            self.decision_log_path.write_text("", encoding="utf-8")

    def select(self, context: JointCoordinationContext) -> JointCoordinationAction:
        if self.projector is None:
            raise RuntimeError("Counterfactual planner projector was not bound.")
        self.selection_count += 1
        if context.requests:
            self.active_selection_count += 1
        base_action = self.model_provider.select(context)
        self._pending_candidate = None
        self._pending_projected_plan = None
        try:
            committed = self._select_committed_action(base_action, context)
            if committed is not None:
                selected, row = committed
            else:
                request_ids = frozenset(
                    request.vehicle_id for request in context.requests
                )
                new_request_ids = request_ids - self._last_ranked_request_ids
                graph_interval_due = bool(
                    self.graph_advantage_critic
                    and float(context.simulation_time)
                    >= self._last_graph_replan_time
                    + self.config.graph_replan_interval_seconds
                    - 1.0e-9
                )
                event_due = bool(
                    context.requests
                    and (
                        graph_interval_due
                        or not self.config.replan_on_request_set_change
                        or bool(new_request_ids)
                    )
                )
                if event_due:
                    self.request_event_count += 1
                    self._last_ranked_request_ids = request_ids
                    if self.graph_advantage_critic:
                        self._last_graph_replan_time = float(context.simulation_time)
                    selected, row = self._select_candidate(
                        base_action,
                        context,
                        required_pair_vehicle_ids=(
                            None
                            if graph_interval_due
                            or not self.config.replan_on_request_set_change
                            else new_request_ids
                        ),
                    )
                    row["new_request_vehicle_ids"] = sorted(new_request_ids)
                else:
                    self.non_event_base_count += 1
                    selected, row = self._select_base_without_replanning(
                        base_action,
                        context,
                        reason=(
                            "inactive_base"
                            if not context.requests
                            else "request_set_unchanged"
                        ),
                    )
        except Exception as error:
            self.inference_error_count += 1
            self.base_fallback_count += 1
            self.errors.append(
                {
                    "simulation_time": float(context.simulation_time),
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            row = {
                "simulation_time": float(context.simulation_time),
                "selected_strategy": "base_actor_error_fallback",
                "error": f"{type(error).__name__}: {error}",
            }
            selected = base_action
        self._append_decision(row)
        strategy = selected.source.rsplit("/", 1)[-1]
        self.selection_strategy_counts[strategy] = (
            self.selection_strategy_counts.get(strategy, 0) + 1
        )
        return selected

    def record_executed(
        self,
        context: JointCoordinationContext,
        action: JointCoordinationAction,
        *,
        continuity_action: JointCoordinationAction | None = None,
    ) -> None:
        self.model_provider.record_executed(
            context,
            action,
            continuity_action=continuity_action,
        )
        selection_executed = self._counterfactual_selection_was_executed(action)
        if self._active_commitment is not None and selection_executed:
            self._update_active_commitment(action)
        elif (
            self._pending_candidate is not None
            and self._pending_projected_plan is not None
            and self._pending_candidate.commitment_vehicle_ids
            and selection_executed
        ):
            # Reaching this branch is the execution acknowledgement.  The
            # protected canary explicitly discards rejected proposals before
            # record_executed(), while an accepted proposal is reprojected with
            # teacher speed and therefore need not match the original target
            # times exactly.  Seed the commitment from what SUMO actually
            # received so future holds remain causally aligned.
            commitment_ids = self._pending_candidate.commitment_vehicle_ids
            action_by_id = {intent.vehicle_id: intent for intent in action.intents}
            commitment_horizon = (
                self.config.graph_commitment_horizon_seconds
                if self._pending_candidate.coordination_waves
                else self.config.commitment_horizon_seconds
            )
            self._active_commitment = _ActiveJointPlanCommitment(
                strategy=self._pending_candidate.strategy,
                vehicle_ids=commitment_ids,
                coordination_waves=self._pending_candidate.coordination_waves,
                started_at=float(context.simulation_time),
                expires_at=(float(context.simulation_time) + commitment_horizon),
                intents_by_vehicle_id={
                    vehicle_id: action_by_id[vehicle_id]
                    for vehicle_id in commitment_ids
                    if vehicle_id in action_by_id
                },
            )
            self.commitment_started_count += 1
            if self._pending_candidate.coordination_waves:
                self.graph_commitment_started_count += 1
        self._pending_candidate = None
        self._pending_projected_plan = None

    def discard_pending_selection(
        self,
        *,
        release_active_commitment: bool = False,
    ) -> None:
        """Tell the planner that an outer activation gate rejected its proposal."""

        self._pending_candidate = None
        self._pending_projected_plan = None
        if release_active_commitment and self._active_commitment is not None:
            self._active_commitment = None
            self.commitment_rejected_count += 1

    def audit(self) -> dict[str, Any]:
        base = dict(self.model_provider.audit())
        base.update(
            {
                "policy": "dreamerv3_rs_joint_actor_twin_q_candidate_planner",
                "counterfactual_planner_schema": (
                    JOINT_COUNTERFACTUAL_PLANNER_RUNTIME_SCHEMA
                ),
                "counterfactual_planner_read_only_review": True,
                "counterfactual_critic_checkpoint_id": self.critic_checkpoint_id,
                "counterfactual_critic_kind": (
                    "node_edge_graph_advantage"
                    if self.graph_advantage_critic
                    else "aggregate_feature_absolute_q"
                ),
                "counterfactual_critic_risk_head_used": False,
                "counterfactual_planner_config": asdict(self.config),
                "counterfactual_planner_selection_count": self.selection_count,
                "counterfactual_planner_active_selection_count": (
                    self.active_selection_count
                ),
                "counterfactual_candidate_count": self.candidate_count,
                "counterfactual_feasible_candidate_count": (
                    self.feasible_candidate_count
                ),
                "counterfactual_q_selected_count": self.q_selected_count,
                "counterfactual_base_fallback_count": self.base_fallback_count,
                "counterfactual_ood_fallback_count": self.ood_fallback_count,
                "counterfactual_disagreement_fallback_count": (
                    self.disagreement_fallback_count
                ),
                "counterfactual_nonimprovement_fallback_count": (
                    self.nonimprovement_fallback_count
                ),
                "counterfactual_confidence_overlap_fallback_count": (
                    self.confidence_overlap_fallback_count
                ),
                "counterfactual_request_event_count": self.request_event_count,
                "counterfactual_non_event_base_count": self.non_event_base_count,
                "counterfactual_commitment_started_count": (
                    self.commitment_started_count
                ),
                "counterfactual_commitment_hold_count": self.commitment_hold_count,
                "counterfactual_commitment_completed_count": (
                    self.commitment_completed_count
                ),
                "counterfactual_commitment_expired_count": (
                    self.commitment_expired_count
                ),
                "counterfactual_commitment_rejected_count": (
                    self.commitment_rejected_count
                ),
                "counterfactual_commitment_projection_release_count": (
                    self.commitment_projection_release_count
                ),
                "counterfactual_graph_candidate_count": self.graph_candidate_count,
                "counterfactual_graph_q_selected_count": (self.graph_q_selected_count),
                "counterfactual_graph_commitment_started_count": (
                    self.graph_commitment_started_count
                ),
                "counterfactual_active_commitment": (
                    None
                    if self._active_commitment is None
                    else {
                        "strategy": self._active_commitment.strategy,
                        "vehicle_ids": list(self._active_commitment.vehicle_ids),
                        "coordination_waves": [
                            list(wave)
                            for wave in self._active_commitment.coordination_waves
                        ],
                        "started_at": self._active_commitment.started_at,
                        "expires_at": self._active_commitment.expires_at,
                    }
                ),
                "counterfactual_inference_error_count": self.inference_error_count,
                "counterfactual_maximum_feature_rms_z": (self.maximum_feature_rms_z),
                "counterfactual_maximum_feature_absolute_z": (
                    self.maximum_feature_absolute_z
                ),
                "counterfactual_maximum_twin_disagreement": (
                    self.maximum_twin_disagreement
                ),
                "counterfactual_selection_strategy_counts": dict(
                    self.selection_strategy_counts
                ),
                "counterfactual_recent_errors": list(self.errors[-20:]),
            }
        )
        return base

    def _select_candidate(
        self,
        base_action: JointCoordinationAction,
        context: JointCoordinationContext,
        *,
        required_pair_vehicle_ids: frozenset[str] | None = None,
    ) -> tuple[JointCoordinationAction, dict[str, Any]]:
        assert self.projector is not None
        if self.risk_scene_builder is None:
            raise RuntimeError(
                "Counterfactual planner risk scene builder was not bound."
            )
        actor_inputs = self.model_provider.latest_actor_inputs
        if actor_inputs is None:
            raise RuntimeError("Counterfactual planner has no current Actor inputs.")
        candidates = generate_joint_counterfactual_candidates(
            base_action=base_action,
            context=context,
            movements_conflict=self.projector.reservation_manager.movements_conflict,
            config=self.config,
            requests_conflict=self._requests_have_lane_resolved_conflict,
            required_pair_vehicle_ids=required_pair_vehicle_ids,
        )
        if self.graph_advantage_critic:
            candidates = tuple(
                candidate
                for candidate in candidates
                if candidate.strategy == "base_actor"
                or bool(candidate.coordination_waves)
            )
        self.candidate_count += len(candidates)
        self.graph_candidate_count += sum(
            bool(candidate.coordination_waves) for candidate in candidates
        )
        feasible: list[tuple[JointPlanningCandidate, JointCoordinationPlan]] = []
        projection_errors: list[dict[str, str]] = []
        for candidate in candidates:
            try:
                plan = self.projector.project(
                    candidate.action,
                    requests=context.requests,
                    fixed_occupancies=context.fixed_occupancies,
                )
            except Exception as error:
                projection_errors.append(
                    {
                        "strategy": candidate.strategy,
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
                continue
            if plan.all_hard_constraints_satisfied:
                feasible.append((candidate, plan))
        self.feasible_candidate_count += len(feasible)
        if not feasible or feasible[0][0].strategy != "base_actor":
            raise RuntimeError("Counterfactual planner base action is not feasible.")

        request_by_id = {request.vehicle_id: request for request in context.requests}
        encoded = np.stack(
            [
                self.codec.encode(
                    candidate.action,
                    slot_vehicle_ids=context.icv_slot_vehicle_ids,
                    requests=request_by_id,
                )[0]
                for candidate, _plan in feasible
            ]
        ).astype(np.float32)
        count = len(feasible)
        risk_scenes = [
            self.risk_scene_builder.build(
                context,
                plan,
                projected_joint_action(candidate.action, plan),
            )
            for candidate, plan in feasible
        ]
        collision_pair_mask = np.zeros((count, 64, 64), np.float32)
        for scene_index, scene in enumerate(risk_scenes):
            for left, right in scene.collision_pairs.astype(int):
                collision_pair_mask[scene_index, left, right] = 1.0
                collision_pair_mask[scene_index, right, left] = 1.0
        scene_value = np.asarray(context.scene_encoding.value, np.float32)
        agent_feature_start = len(JOINT_GLOBAL_FEATURES)
        agent_feature_count = 64 * len(JOINT_AGENT_FEATURES)
        agent_observation_condition = scene_value[
            agent_feature_start : agent_feature_start + agent_feature_count
        ].reshape(64, len(JOINT_AGENT_FEATURES))
        if self.graph_advantage_critic:
            schedule_features = [
                encode_joint_graph_schedule_features(
                    slot_vehicle_ids=scene.agent_ids,
                    strategy=candidate.strategy,
                    commitment_vehicle_ids=candidate.commitment_vehicle_ids,
                    coordination_waves=candidate.coordination_waves,
                    commitment_seconds=(
                        self.config.graph_commitment_horizon_seconds
                        if candidate.coordination_waves
                        else 0.0
                    ),
                    maximum_vehicles=self.config.maximum_graph_schedule_vehicles,
                )
                for (candidate, _plan), scene in zip(feasible, risk_scenes, strict=True)
            ]
            rollout = self._trajectory_rollout_features(
                actor_inputs=actor_inputs,
                feasible=feasible,
                risk_scenes=risk_scenes,
            )
            feature = build_joint_graph_advantage_inputs(
                base_agent_observation=agent_observation_condition,
                base_agent_condition=np.asarray(risk_scenes[0].agent_state, np.float32),
                candidate_agent_condition=np.stack(
                    [scene.agent_state for scene in risk_scenes]
                ).astype(np.float32),
                agent_mask=np.stack([scene.agent_mask for scene in risk_scenes]).astype(
                    np.float32
                ),
                collision_pair_mask=collision_pair_mask,
                request_mask=np.repeat(
                    actor_inputs["request_mask"][None], count, axis=0
                ),
                candidate_schedule_node=np.stack(
                    [value[0] for value in schedule_features]
                ).astype(np.float32),
                candidate_schedule_context=np.stack(
                    [value[1] for value in schedule_features]
                ).astype(np.float32),
                global_context=np.repeat(
                    scene_value[: len(JOINT_GLOBAL_FEATURES)][None],
                    count,
                    axis=0,
                ),
                latent=np.repeat(actor_inputs["latent"][None], count, axis=0),
                guidance=np.repeat(actor_inputs["guidance"][None], count, axis=0),
                preprocessing=self.critic.preprocessing,
                base_trajectory_rollout_node=(None if rollout is None else rollout[0]),
                candidate_trajectory_rollout_node=rollout,
            )
        else:
            feature = joint_counterfactual_critic_features(
                latent=np.repeat(actor_inputs["latent"][None], count, axis=0),
                guidance=np.repeat(actor_inputs["guidance"][None], count, axis=0),
                request_mask=np.repeat(
                    actor_inputs["request_mask"][None], count, axis=0
                ),
                continuity_action=np.repeat(
                    actor_inputs["continuity_action"][None], count, axis=0
                ),
                continuity_slot_mask=np.repeat(
                    actor_inputs["continuity_slot_mask"][None], count, axis=0
                ),
                proposed_action=encoded,
                preprocessing=self.critic.preprocessing,
                agent_condition=np.stack(
                    [scene.agent_state for scene in risk_scenes]
                ).astype(np.float32),
                agent_observation_condition=np.repeat(
                    agent_observation_condition[None], count, axis=0
                ),
                agent_mask=np.stack([scene.agent_mask for scene in risk_scenes]).astype(
                    np.float32
                ),
                collision_pair_mask=collision_pair_mask,
            )
        output = self.critic.outputs(feature)
        q1 = np.asarray(output["normalized_q1"], np.float32)
        q2 = np.asarray(output["normalized_q2"], np.float32)
        (
            conservative_q,
            optimistic_q,
            confidence_bounded_improvement,
            confidence_dominates_base,
        ) = confidence_bounded_q_statistics(
            q1,
            q2,
            minimum_improvement=self.config.minimum_normalized_q_improvement,
        )
        disagreement = np.abs(q1 - q2)
        if self.graph_advantage_critic:
            rms_z, maximum_z = graph_input_z_statistics(feature)
        else:
            rms_z = np.sqrt(np.mean(np.square(feature), axis=1))
            maximum_z = np.max(np.abs(feature), axis=1)
        self.maximum_feature_rms_z = max(self.maximum_feature_rms_z, float(rms_z.max()))
        self.maximum_feature_absolute_z = max(
            self.maximum_feature_absolute_z, float(maximum_z.max())
        )
        self.maximum_twin_disagreement = max(
            self.maximum_twin_disagreement, float(disagreement.max())
        )
        in_distribution = (rms_z <= self.config.maximum_feature_rms_z) & (
            maximum_z <= self.config.maximum_feature_absolute_z
        )
        twin_agreement = (
            disagreement <= self.config.maximum_normalized_twin_disagreement
        )
        eligible = in_distribution & twin_agreement & confidence_dominates_base
        base_eligible = bool(eligible[0])
        eligible_indices = np.flatnonzero(eligible)
        best_index = (
            int(eligible_indices[np.argmax(conservative_q[eligible_indices])])
            if base_eligible and len(eligible_indices)
            else 0
        )
        reason = "q_selected"
        if not bool(in_distribution[0]):
            reason = "base_feature_ood_fallback"
            self.ood_fallback_count += 1
        elif not bool(twin_agreement[0]):
            reason = "base_twin_disagreement_fallback"
            self.disagreement_fallback_count += 1
            best_index = 0
        elif best_index == 0 and bool(np.any(in_distribution[1:] & twin_agreement[1:])):
            reason = "confidence_interval_overlap_fallback"
            self.confidence_overlap_fallback_count += 1
            self.nonimprovement_fallback_count += 1
        elif best_index == 0:
            reason = "base_q_optimal"
        if best_index == 0:
            self.base_fallback_count += 1
        else:
            self.q_selected_count += 1
        selected = feasible[best_index][0]
        if selected.coordination_waves:
            self.graph_q_selected_count += 1
        if selected.commitment_vehicle_ids:
            self._pending_candidate = selected
            self._pending_projected_plan = feasible[best_index][1]
        row = {
            "schema_version": JOINT_COUNTERFACTUAL_PLANNER_RUNTIME_SCHEMA,
            "simulation_time": float(context.simulation_time),
            "active_request_count": len(context.requests),
            "candidate_count": len(candidates),
            "feasible_candidate_count": len(feasible),
            "selected_strategy": selected.strategy,
            "selection_reason": reason,
            "selected_candidate_index": best_index,
            "selected_conflict_pair_ids": list(selected.conflict_pair_ids),
            "selected_commitment_vehicle_ids": list(selected.commitment_vehicle_ids),
            "selected_coordination_waves": [
                list(wave) for wave in selected.coordination_waves
            ],
            "selected_normalized_q": float(conservative_q[best_index]),
            "base_normalized_q": float(conservative_q[0]),
            "base_normalized_q_upper": float(optimistic_q[0]),
            "selected_confidence_bounded_improvement": float(
                confidence_bounded_improvement[best_index]
            ),
            "selected_twin_disagreement": float(disagreement[best_index]),
            "selected_feature_rms_z": float(rms_z[best_index]),
            "selected_feature_maximum_absolute_z": float(maximum_z[best_index]),
            "risk_head_used": False,
            "teacher_or_future_input_used": False,
            "projection_errors": projection_errors,
            "candidates": [
                {
                    "strategy": candidate.strategy,
                    "conflict_pair_ids": list(candidate.conflict_pair_ids),
                    "commitment_vehicle_ids": list(candidate.commitment_vehicle_ids),
                    "coordination_waves": [
                        list(wave) for wave in candidate.coordination_waves
                    ],
                    "normalized_q1": float(q1[index]),
                    "normalized_q2": float(q2[index]),
                    "conservative_normalized_q": float(conservative_q[index]),
                    "optimistic_normalized_q": float(optimistic_q[index]),
                    "confidence_bounded_improvement": float(
                        confidence_bounded_improvement[index]
                    ),
                    "confidence_dominates_base": bool(confidence_dominates_base[index]),
                    "twin_disagreement": float(disagreement[index]),
                    "feature_rms_z": float(rms_z[index]),
                    "feature_maximum_absolute_z": float(maximum_z[index]),
                    "hard_projection_feasible": True,
                }
                for index, (candidate, _plan) in enumerate(feasible)
            ],
        }
        return selected.action, row

    def _trajectory_rollout_features(
        self,
        *,
        actor_inputs: Mapping[str, np.ndarray],
        feasible: list[tuple[JointPlanningCandidate, JointCoordinationPlan]],
        risk_scenes: list[Any],
    ) -> np.ndarray | None:
        predictor = self.trajectory_mean_predictor
        if predictor is None:
            return None
        if self.risk_scene_builder is None or len(feasible) != len(risk_scenes):
            raise RuntimeError("Trajectory rollout candidate scenes are not aligned.")

        latent = np.asarray(actor_inputs["latent"], np.float32).reshape(-1)
        mean_config = predictor.trainer.config
        plan_dimension = int(mean_config.condition_dimension) - latent.size
        expected_rollout_dimension = int(
            self.critic.preprocessing.get("trajectory_rollout_node_dimension", 0)
        )
        if (
            plan_dimension < 128
            or int(mean_config.maximum_agents) != 64
            or int(mean_config.agent_condition_dimension) != 27
            or expected_rollout_dimension != JOINT_TRAJECTORY_ROLLOUT_NODE_DIMENSION
        ):
            raise ValueError(
                "Trajectory-conditioned Graph Critic and mean world model differ."
            )

        embeddings = np.stack(
            [
                encode_joint_plan_embedding(
                    plan,
                    projected_joint_action(candidate.action, plan),
                    dimension=plan_dimension,
                    planning_horizon_seconds=(
                        self.risk_scene_builder.planning_horizon_seconds
                    ),
                )
                for candidate, plan in feasible
            ]
        ).astype(np.float32)
        count = len(feasible)
        conditions = np.concatenate(
            (np.repeat(latent[None], count, axis=0), embeddings), axis=-1
        ).astype(np.float32)
        agent_condition = np.stack([scene.agent_state for scene in risk_scenes]).astype(
            np.float32
        )
        agent_mask = np.stack([scene.agent_mask for scene in risk_scenes]).astype(
            np.float32
        )
        prediction = predictor.predict(conditions, agent_mask, agent_condition)
        rollout = joint_trajectory_rollout_node_features(
            predicted_trajectory=prediction,
            agent_condition=agent_condition,
            agent_mask=agent_mask,
        )
        if rollout.shape != (
            count,
            64,
            JOINT_TRAJECTORY_ROLLOUT_NODE_DIMENSION,
        ):
            raise ValueError("Trajectory rollout features have an invalid shape.")
        return rollout

    def _select_base_without_replanning(
        self,
        base_action: JointCoordinationAction,
        context: JointCoordinationContext,
        *,
        reason: str,
    ) -> tuple[JointCoordinationAction, dict[str, Any]]:
        assert self.projector is not None
        action = JointCoordinationAction(
            simulation_time=base_action.simulation_time,
            intents=base_action.intents,
            source=f"{base_action.source}/base_actor",
        )
        plan = self.projector.project(
            action,
            requests=context.requests,
            fixed_occupancies=context.fixed_occupancies,
        )
        self.candidate_count += 1
        if not plan.all_hard_constraints_satisfied:
            raise RuntimeError("Counterfactual planner base action is not feasible.")
        self.feasible_candidate_count += 1
        self.base_fallback_count += 1
        return action, {
            "schema_version": JOINT_COUNTERFACTUAL_PLANNER_RUNTIME_SCHEMA,
            "simulation_time": float(context.simulation_time),
            "active_request_count": len(context.requests),
            "candidate_count": 1,
            "feasible_candidate_count": 1,
            "selected_strategy": "base_actor",
            "selection_reason": reason,
            "risk_head_used": False,
            "teacher_or_future_input_used": False,
            "projection_errors": [],
            "candidates": [
                {
                    "strategy": "base_actor",
                    "conflict_pair_ids": [],
                    "hard_projection_feasible": True,
                }
            ],
        }

    def _select_committed_action(
        self,
        base_action: JointCoordinationAction,
        context: JointCoordinationContext,
    ) -> tuple[JointCoordinationAction, dict[str, Any]] | None:
        commitment = self._active_commitment
        if commitment is None:
            return None
        now = float(context.simulation_time)
        if now > commitment.expires_at + 1.0e-9:
            self._active_commitment = None
            self.commitment_expired_count += 1
            return None
        action = committed_joint_action(
            base_action=base_action,
            committed_intents=commitment.intents_by_vehicle_id,
            simulation_time=now,
            strategy=commitment.strategy,
            projection_step_seconds=self.model_provider.config.projection_step_seconds,
        )
        if action is None:
            self._active_commitment = None
            self.commitment_completed_count += 1
            return None
        assert self.projector is not None
        try:
            plan = self.projector.project(
                action,
                requests=context.requests,
                fixed_occupancies=context.fixed_occupancies,
            )
        except Exception:
            self._active_commitment = None
            self.commitment_projection_release_count += 1
            raise
        self.candidate_count += 1
        if not plan.all_hard_constraints_satisfied:
            self._active_commitment = None
            self.commitment_projection_release_count += 1
            return None
        self.feasible_candidate_count += 1
        self.commitment_hold_count += 1
        return action, {
            "schema_version": JOINT_COUNTERFACTUAL_PLANNER_RUNTIME_SCHEMA,
            "simulation_time": now,
            "active_request_count": len(context.requests),
            "candidate_count": 1,
            "feasible_candidate_count": 1,
            "selected_strategy": commitment.strategy,
            "selection_reason": "active_schedule_commitment",
            "selected_commitment_vehicle_ids": list(commitment.vehicle_ids),
            "selected_coordination_waves": [
                list(wave) for wave in commitment.coordination_waves
            ],
            "commitment_started_at": commitment.started_at,
            "commitment_expires_at": commitment.expires_at,
            "risk_head_used": False,
            "teacher_or_future_input_used": False,
            "projection_errors": [],
            "candidates": [
                {
                    "strategy": commitment.strategy,
                    "commitment_vehicle_ids": list(commitment.vehicle_ids),
                    "coordination_waves": [
                        list(wave) for wave in commitment.coordination_waves
                    ],
                    "hard_projection_feasible": True,
                }
            ],
        }

    def _update_active_commitment(self, action: JointCoordinationAction) -> None:
        assert self._active_commitment is not None
        commitment_ids = set(self._active_commitment.vehicle_ids)
        for intent in action.intents:
            if intent.vehicle_id in commitment_ids:
                self._active_commitment.intents_by_vehicle_id[intent.vehicle_id] = (
                    intent
                )

    @staticmethod
    def _counterfactual_selection_was_executed(
        action: JointCoordinationAction,
    ) -> bool:
        source = action.source
        return bool(
            "/counterfactual_planner/" in source
            or "/counterfactual_planner_commitment/" in source
            or "joint_protected_timing_teacher_speed" in source
        )

    def _append_decision(self, row: Mapping[str, Any]) -> None:
        if self.decision_log_path is None:
            return
        with self.decision_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(row), sort_keys=True) + "\n")

    def _requests_have_lane_resolved_conflict(self, left: Any, right: Any) -> bool:
        assert self.projector is not None
        traversal = self.projector.config.traversal_seconds
        windows = tuple(
            ReservationWindow(
                vehicle_id=request.vehicle_id,
                movement_id=request.movement_id,
                entry_time=0.0,
                exit_time=traversal,
                natural_entry_time=0.0,
                lane_id=request.lane_id,
            )
            for request in (left, right)
        )
        return bool(
            self.projector.reservation_manager.pair_conflict_intervals(*windows)
        )


def generate_joint_counterfactual_candidates(
    *,
    base_action: JointCoordinationAction,
    context: JointCoordinationContext,
    movements_conflict: Callable[[str, str], bool],
    requests_conflict: Callable[[Any, Any], bool] | None = None,
    config: JointCounterfactualPlannerConfig | None = None,
    required_pair_vehicle_ids: frozenset[str] | None = None,
) -> tuple[JointPlanningCandidate, ...]:
    cfg = config or JointCounterfactualPlannerConfig()
    intents = tuple(base_action.intents)
    request_by_id = {request.vehicle_id: request for request in context.requests}
    previous_by_id = {
        passage.vehicle_id: passage
        for passage in (
            context.previous_plan.passages if context.previous_plan is not None else ()
        )
    }
    pairs: list[tuple[float, str, str, float, float]] = []
    for left_index, left in enumerate(intents):
        left_request = request_by_id.get(left.vehicle_id)
        if left_request is None:
            continue
        for right in intents[left_index + 1 :]:
            right_request = request_by_id.get(right.vehicle_id)
            if required_pair_vehicle_ids is not None and not (
                {left.vehicle_id, right.vehicle_id} & required_pair_vehicle_ids
            ):
                continue
            if right_request is None or not movements_conflict(
                left_request.movement_id, right_request.movement_id
            ):
                continue
            left_time = float(
                previous_by_id[left.vehicle_id].target_stopline_time
                if left.vehicle_id in previous_by_id
                else left.desired_arrival_time
            )
            right_time = float(
                previous_by_id[right.vehicle_id].target_stopline_time
                if right.vehicle_id in previous_by_id
                else right.desired_arrival_time
            )
            pairs.append(
                (
                    abs(left_time - right_time),
                    left.vehicle_id,
                    right.vehicle_id,
                    left_time,
                    right_time,
                )
            )
    pairs.sort(key=lambda value: (value[0], value[1], value[2]))
    result = [
        JointPlanningCandidate(
            strategy="base_actor",
            action=JointCoordinationAction(
                simulation_time=base_action.simulation_time,
                intents=base_action.intents,
                source=f"{base_action.source}/base_actor",
            ),
        )
    ]
    variants = (
        ("boundary_minimum_pet", False, 0.0),
        ("boundary_intermediate_buffer", False, cfg.intermediate_buffer_seconds),
        ("boundary_extra_buffer", False, cfg.extra_buffer_seconds),
        ("boundary_reverse_minimum_pet", True, 0.0),
        ("boundary_reverse_extra_buffer", True, cfg.extra_buffer_seconds),
    )
    for _gap, left_id, right_id, left_time, right_time in pairs[
        : cfg.maximum_conflict_pairs
    ]:
        for strategy, reverse, buffer_seconds in variants:
            ordered = sorted(
                ((left_time, left_id), (right_time, right_id)),
                key=lambda value: (value[0], value[1]),
            )
            if reverse:
                ordered.reverse()
            (first_time, first_id), (second_time, second_id) = ordered
            first_time = max(float(context.simulation_time), float(first_time))
            second_time = (
                max(
                    float(context.simulation_time),
                    float(second_time),
                    first_time if reverse else float(context.simulation_time),
                )
                + buffer_seconds
            )
            transformed = []
            for intent in intents:
                if intent.vehicle_id == first_id:
                    transformed.append(
                        VehiclePassageIntent(
                            vehicle_id=intent.vehicle_id,
                            priority=1.0,
                            desired_arrival_time=first_time,
                            target_crossing_speed=max(
                                9.0, intent.target_crossing_speed
                            ),
                            flexibility=1.0,
                        )
                    )
                elif intent.vehicle_id == second_id:
                    transformed.append(
                        VehiclePassageIntent(
                            vehicle_id=intent.vehicle_id,
                            priority=0.99,
                            desired_arrival_time=second_time,
                            target_crossing_speed=max(
                                9.0, intent.target_crossing_speed
                            ),
                            flexibility=1.0,
                        )
                    )
                else:
                    transformed.append(intent)
            result.append(
                JointPlanningCandidate(
                    strategy=strategy,
                    action=JointCoordinationAction(
                        simulation_time=base_action.simulation_time,
                        intents=tuple(transformed),
                        source=(
                            f"{base_action.source}/counterfactual_planner/{strategy}"
                        ),
                    ),
                    conflict_pair_ids=(first_id, second_id),
                    commitment_vehicle_ids=(first_id, second_id),
                )
            )
    if cfg.enable_graph_schedule_candidates:
        for schedule in generate_joint_graph_schedules(
            base_action=base_action,
            context=context,
            movements_conflict=movements_conflict,
            requests_conflict=requests_conflict,
            maximum_vehicles=cfg.maximum_graph_schedule_vehicles,
        ):
            if required_pair_vehicle_ids is not None and not (
                set(schedule.affected_vehicle_ids) & required_pair_vehicle_ids
            ):
                continue
            result.append(
                JointPlanningCandidate(
                    strategy=schedule.strategy,
                    action=schedule.action,
                    commitment_vehicle_ids=schedule.affected_vehicle_ids,
                    coordination_waves=schedule.waves,
                )
            )
    unique: list[JointPlanningCandidate] = []
    signatures: set[bytes] = set()
    for candidate in result:
        signature = b"|".join(
            np.asarray(
                (
                    intent.priority,
                    intent.desired_arrival_time,
                    intent.target_crossing_speed,
                    intent.flexibility,
                ),
                np.float64,
            ).tobytes()
            for intent in candidate.action.intents
        )
        if signature not in signatures:
            signatures.add(signature)
            unique.append(candidate)
    return tuple(unique)


def committed_joint_action(
    *,
    base_action: JointCoordinationAction,
    committed_intents: Mapping[str, VehiclePassageIntent],
    simulation_time: float,
    strategy: str,
    projection_step_seconds: float,
) -> JointCoordinationAction | None:
    """Overlay still-reachable committed slots on the current Actor proposal."""

    transformed: list[VehiclePassageIntent] = []
    retained_count = 0
    for intent in base_action.intents:
        committed = committed_intents.get(intent.vehicle_id)
        if (
            committed is None
            or committed.desired_arrival_time
            < simulation_time - projection_step_seconds - 1.0e-9
        ):
            transformed.append(intent)
            continue
        retained_count += 1
        transformed.append(
            VehiclePassageIntent(
                vehicle_id=intent.vehicle_id,
                priority=max(intent.priority, committed.priority),
                desired_arrival_time=committed.desired_arrival_time,
                target_crossing_speed=committed.target_crossing_speed,
                flexibility=1.0,
            )
        )
    if retained_count == 0:
        return None
    return JointCoordinationAction(
        simulation_time=base_action.simulation_time,
        intents=tuple(transformed),
        source=(f"{base_action.source}/counterfactual_planner_commitment/{strategy}"),
    )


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
