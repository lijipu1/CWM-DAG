from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Protocol

import numpy as np

from src.agents.roadside.joint_actor_critic import JointActorCriticTrainer
from src.agents.roadside.joint_actor_critic import joint_guidance_vector
from src.control.joint_coordination import (
    JointCoordinationPlan,
    JointCoordinationAction,
    JointCoordinationConfig,
    JointCoordinationContext,
    JointCoordinationProjector,
    JointIntentCodec,
    TeacherJointIntentProvider,
    VehiclePassageIntent,
    projected_joint_action,
)
from src.models.vlm_planner import VLMGuidance


JOINT_POSTERIOR_ACTION_SEMANTICS = "previous_joint_action_t_minus_1"
JOINT_ACTOR_CONTINUITY_SEMANTICS = (
    "identity_stable_previous_hard_projected_joint_action_t_minus_1"
)


class JointLatentUpdater(Protocol):
    observation_dimension: int
    action_dimension: int
    latent_dimension: int
    checkpoint_id: str
    action_key: str

    def reset(self) -> None: ...

    def step(
        self,
        observation: np.ndarray,
        mask: np.ndarray,
        action: np.ndarray,
        *,
        is_first: bool,
    ) -> np.ndarray: ...


class JointActorBackend(Protocol):
    action_dimension: int
    latent_dimension: int
    checkpoint_id: str
    control_approved: bool

    def deterministic_action(
        self,
        *,
        latent: np.ndarray,
        slot_mask: np.ndarray,
        guidance: VLMGuidance,
        continuity_action: np.ndarray,
        continuity_slot_mask: np.ndarray,
    ) -> np.ndarray: ...


class JointActorCheckpointBackend:
    """Inference adapter for the slot-aligned continuous Roadside Actor."""

    def __init__(self, checkpoint_dir: Path) -> None:
        checkpoint_dir = Path(checkpoint_dir)
        manifest = json.loads(
            (checkpoint_dir / "manifest.json").read_text(encoding="utf-8")
        )
        self.trainer = JointActorCriticTrainer.restore(checkpoint_dir)
        self.action_dimension = self.trainer.config.action_dimension
        self.latent_dimension = self.trainer.config.latent_dimension
        self.checkpoint_id = _sha256(checkpoint_dir / "checkpoint.pkl")
        self.control_approved = bool(manifest.get("approved_for_control", False))
        self.causal_continuity_input = bool(self.trainer.config.causal_continuity_input)
        self.continuity_planning_horizon_seconds = float(
            self.trainer.config.continuity_planning_horizon_seconds
        )
        dependencies = manifest.get("dependencies", {})
        if (
            dependencies.get("posterior_action_semantics")
            != JOINT_POSTERIOR_ACTION_SEMANTICS
        ):
            raise ValueError(
                "Joint Actor was not trained on causal previous joint actions."
            )
        if manifest.get("action_semantics") != (
            "stable_icv_slot_x_priority_arrival_speed_flexibility_unit_interval"
        ):
            raise ValueError("Joint Actor action semantics are incompatible.")
        if (
            self.causal_continuity_input
            and manifest.get("actor_continuity_semantics")
            != JOINT_ACTOR_CONTINUITY_SEMANTICS
        ):
            raise ValueError("Joint Actor continuity semantics are incompatible.")

    def deterministic_action(
        self,
        *,
        latent: np.ndarray,
        slot_mask: np.ndarray,
        guidance: VLMGuidance,
        continuity_action: np.ndarray,
        continuity_slot_mask: np.ndarray,
    ) -> np.ndarray:
        return self.trainer.deterministic_action(
            latent=latent,
            slot_mask=slot_mask,
            guidance=guidance,
            continuity_action=continuity_action,
            continuity_slot_mask=continuity_slot_mask,
        )


@dataclass(frozen=True)
class JointRuntimeApproval:
    world_model_approved: bool
    actor_approved: bool
    online_control_allowed: bool


class DreamerJointIntentProvider:
    """Causal Roadside DreamerV3 policy over continuous multi-ICV intents.

    The posterior observes the physical scene at time ``t`` while consuming the
    joint action that was actually committed at ``t-1``. Repeated projection at
    the same SUMO timestamp reuses the same posterior and Actor output, so a
    fallback iteration cannot advance the RSSM twice.
    """

    def __init__(
        self,
        *,
        latent_updater: JointLatentUpdater,
        actor_backend: JointActorBackend,
        config: JointCoordinationConfig,
        world_model_approved: bool = False,
        allow_shadow_checkpoint: bool = False,
    ) -> None:
        self.latent_updater = latent_updater
        self.actor_backend = actor_backend
        self.config = config
        self.codec = JointIntentCodec(config)
        if latent_updater.action_key != "joint_action":
            raise ValueError("Roadside RSSM does not use the joint action key.")
        if latent_updater.action_dimension != self.codec.action_dimension:
            raise ValueError("Roadside RSSM and joint action dimensions differ.")
        if actor_backend.action_dimension != self.codec.action_dimension:
            raise ValueError("Roadside Actor and joint action dimensions differ.")
        if actor_backend.latent_dimension != latent_updater.latent_dimension:
            raise ValueError("Roadside Actor and RSSM latent dimensions differ.")
        actor_horizon = float(
            getattr(
                actor_backend,
                "continuity_planning_horizon_seconds",
                config.planning_horizon_seconds,
            )
        )
        if not np.isclose(actor_horizon, config.planning_horizon_seconds):
            raise ValueError("Roadside Actor continuity horizon differs from control.")
        self.approval = JointRuntimeApproval(
            world_model_approved=bool(world_model_approved),
            actor_approved=bool(actor_backend.control_approved),
            online_control_allowed=bool(
                world_model_approved and actor_backend.control_approved
            ),
        )
        if not allow_shadow_checkpoint and not self.approval.online_control_allowed:
            raise ValueError(
                "Joint Dreamer checkpoints are not approved for online control."
            )
        self.allow_shadow_checkpoint = bool(allow_shadow_checkpoint)
        self.reset()

    @classmethod
    def from_checkpoints(
        cls,
        *,
        world_model_checkpoint: Path,
        actor_checkpoint: Path,
        config: JointCoordinationConfig,
        allow_shadow_checkpoint: bool = False,
    ) -> "DreamerJointIntentProvider":
        # Imported lazily to keep rule-teacher simulations independent of JAX.
        from src.control.runtime_backends import _OfficialRSSMUpdater

        world_model_checkpoint = Path(world_model_checkpoint)
        manifest = json.loads(
            (world_model_checkpoint / "manifest.json").read_text(encoding="utf-8")
        )
        updater = _OfficialRSSMUpdater(
            kind="roadside",
            checkpoint_dir=world_model_checkpoint,
            allow_unapproved_development_checkpoint=allow_shadow_checkpoint,
        )
        return cls(
            latent_updater=updater,
            actor_backend=JointActorCheckpointBackend(Path(actor_checkpoint)),
            config=config,
            world_model_approved=bool(manifest.get("approved_for_downstream", False)),
            allow_shadow_checkpoint=allow_shadow_checkpoint,
        )

    @property
    def latest_latent(self) -> np.ndarray | None:
        return None if self._latest_latent is None else self._latest_latent.copy()

    @property
    def latest_actor_inputs(self) -> dict[str, np.ndarray] | None:
        if self._latest_latent is None or self._latest_slot_mask is None:
            return None
        return {
            "latent": self._latest_latent.copy(),
            "guidance": self._latest_guidance.copy(),
            "request_mask": self._latest_slot_mask.copy(),
            "continuity_action": self._latest_actor_continuity_action.copy(),
            "continuity_slot_mask": (self._latest_actor_continuity_slot_mask.copy()),
        }

    @property
    def latest_model_proposal(self) -> JointCoordinationAction | None:
        return self._latest_model_proposal

    def fork(self) -> "DreamerJointIntentProvider":
        """Fork synchronized online state for a causal SUMO branch rollout."""

        other = copy.copy(self)
        fork_updater = getattr(self.latent_updater, "fork", None)
        if callable(fork_updater):
            try:
                other.latent_updater = fork_updater(preserve_carry=True)
            except TypeError:
                other.latent_updater = copy.deepcopy(self.latent_updater)
        else:
            other.latent_updater = copy.deepcopy(self.latent_updater)
        for name in (
            "_previous_action",
            "_previous_continuity_action",
            "_previous_continuity_slot_mask",
            "_latest_latent",
            "_latest_guidance",
            "_latest_slot_mask",
            "_latest_actor_continuity_action",
            "_latest_actor_continuity_slot_mask",
            "_cached_unit_action",
        ):
            value = getattr(self, name)
            setattr(other, name, None if value is None else value.copy())
        return other

    def reset(self) -> None:
        self.latent_updater.reset()
        # The RSSM must always consume the action that changed the physical
        # scene. Actor continuity may independently use a projected model plan
        # during read-only self-recurrence evaluation.
        self._previous_action = np.zeros(self.codec.action_dimension, np.float32)
        self._previous_continuity_action = np.zeros(
            self.codec.action_dimension, np.float32
        )
        self._previous_continuity_slot_mask = np.zeros(
            self.config.maximum_controlled_icvs, np.float32
        )
        self._previous_continuity_slot_vehicle_ids = tuple(
            None for _ in range(self.config.maximum_controlled_icvs)
        )
        self._latest_latent: np.ndarray | None = None
        self._latest_guidance = np.zeros(8, np.float32)
        self._latest_slot_mask: np.ndarray | None = None
        self._latest_actor_continuity_action = np.zeros(
            self.codec.action_dimension, np.float32
        )
        self._latest_actor_continuity_slot_mask = np.zeros(
            self.config.maximum_controlled_icvs, np.float32
        )
        self._cached_unit_action: np.ndarray | None = None
        self._latest_model_proposal: JointCoordinationAction | None = None
        self._cached_slot_vehicle_ids: tuple[str | None, ...] = ()
        self._last_observation_time: float | None = None
        self._last_committed_time: float | None = None
        self.posterior_step_count = 0
        self.actor_call_count = 0
        self.same_time_cache_hit_count = 0
        self.committed_action_count = 0

    def select(self, context: JointCoordinationContext) -> JointCoordinationAction:
        scene = context.scene_encoding
        if scene is None:
            raise ValueError("Joint Dreamer requires a global scene encoding.")
        now = float(context.simulation_time)
        slots = tuple(context.icv_slot_vehicle_ids)
        if len(slots) != self.config.maximum_controlled_icvs:
            raise ValueError("Joint Dreamer ICV slot mapping is invalid.")
        if self._last_observation_time is not None and (
            now < self._last_observation_time - 1.0e-9
        ):
            raise ValueError("Joint Dreamer time moved backwards.")

        if self._last_observation_time is None or now > (
            self._last_observation_time + 1.0e-9
        ):
            latent = self.latent_updater.step(
                np.asarray(scene.value, np.float32),
                np.asarray(scene.valid_mask, np.float32),
                self._previous_action,
                is_first=self._last_observation_time is None,
            )
            request_ids = {request.vehicle_id for request in context.requests}
            slot_mask = np.asarray(
                [
                    float(vehicle_id is not None and vehicle_id in request_ids)
                    for vehicle_id in slots
                ],
                np.float32,
            )
            continuity_slot_mask = np.asarray(
                [
                    float(
                        slot_mask[index] > 0.5
                        and self._previous_continuity_slot_mask[index] > 0.5
                        and vehicle_id is not None
                        and vehicle_id
                        == self._previous_continuity_slot_vehicle_ids[index]
                    )
                    for index, vehicle_id in enumerate(slots)
                ],
                np.float32,
            )
            continuity_action = self._previous_continuity_action.copy().reshape(-1, 4)
            if self._last_committed_time is not None:
                elapsed = now - self._last_committed_time
                if elapsed <= 0.0:
                    raise ValueError("Joint continuity time did not advance.")
                continuity_action[:, 1] = np.maximum(
                    continuity_action[:, 1]
                    - elapsed / self.config.planning_horizon_seconds,
                    0.0,
                )
            continuity_action *= continuity_slot_mask[:, None]
            guidance = context.vlm_guidance or VLMGuidance()
            unit_action = self.actor_backend.deterministic_action(
                latent=latent,
                slot_mask=slot_mask,
                guidance=guidance,
                continuity_action=continuity_action.reshape(-1),
                continuity_slot_mask=continuity_slot_mask,
            )
            unit_action = np.asarray(unit_action, np.float32).reshape(-1)
            if unit_action.shape != (self.codec.action_dimension,):
                raise ValueError("Joint Actor returned an invalid action shape.")
            if not np.isfinite(unit_action).all():
                raise ValueError("Joint Actor returned NaN or Inf.")
            self._latest_latent = np.asarray(latent, np.float32).reshape(-1)
            self._latest_guidance = joint_guidance_vector(guidance)
            self._latest_slot_mask = slot_mask.copy()
            self._latest_actor_continuity_action = continuity_action.reshape(-1).copy()
            self._latest_actor_continuity_slot_mask = continuity_slot_mask.copy()
            self._cached_unit_action = np.clip(unit_action, 0.0, 1.0)
            self._cached_slot_vehicle_ids = slots
            self._last_observation_time = now
            self.posterior_step_count += 1
            self.actor_call_count += 1
        else:
            if slots != self._cached_slot_vehicle_ids:
                raise ValueError(
                    "Joint ICV slot identity changed during same-time projection."
                )
            self.same_time_cache_hit_count += 1

        if self._cached_unit_action is None:
            raise RuntimeError("Joint Actor cache is unexpectedly empty.")
        action = self.codec.decode(
            self._cached_unit_action,
            slot_vehicle_ids=slots,
            requests={request.vehicle_id: request for request in context.requests},
            simulation_time=now,
            source="dreamerv3_rs_joint_continuous_actor",
        )
        self._latest_model_proposal = action
        return action

    def record_executed(
        self,
        context: JointCoordinationContext,
        action: JointCoordinationAction,
        *,
        continuity_action: JointCoordinationAction | None = None,
    ) -> None:
        now = float(context.simulation_time)
        if (
            self._last_observation_time is None
            or abs(now - self._last_observation_time) > 1.0e-9
        ):
            raise ValueError("Cannot commit a joint action without its posterior step.")
        if self._last_committed_time is not None and now <= (
            self._last_committed_time + 1.0e-9
        ):
            raise ValueError("Joint action was committed twice at one timestamp.")
        encoded, _executed_slot_mask = self.codec.encode(
            action,
            slot_vehicle_ids=context.icv_slot_vehicle_ids,
            requests={request.vehicle_id: request for request in context.requests},
        )
        continuity_encoded, continuity_slot_mask = self.codec.encode(
            continuity_action or action,
            slot_vehicle_ids=context.icv_slot_vehicle_ids,
            requests={request.vehicle_id: request for request in context.requests},
        )
        self._previous_action = encoded
        self._previous_continuity_action = continuity_encoded
        self._previous_continuity_slot_mask = continuity_slot_mask
        self._previous_continuity_slot_vehicle_ids = tuple(context.icv_slot_vehicle_ids)
        self._last_committed_time = now
        self.committed_action_count += 1

    def audit(self) -> dict[str, Any]:
        return {
            "policy": "dreamerv3_rs_joint_continuous_actor",
            "posterior_action_semantics": JOINT_POSTERIOR_ACTION_SEMANTICS,
            "world_model_checkpoint_id": self.latent_updater.checkpoint_id,
            "actor_checkpoint_id": self.actor_backend.checkpoint_id,
            "world_model_approved": self.approval.world_model_approved,
            "actor_approved": self.approval.actor_approved,
            "online_control_allowed": self.approval.online_control_allowed,
            "shadow_checkpoint_allowed": self.allow_shadow_checkpoint,
            "posterior_step_count": self.posterior_step_count,
            "actor_call_count": self.actor_call_count,
            "causal_continuity_input": bool(
                getattr(self.actor_backend, "causal_continuity_input", False)
            ),
            "same_time_cache_hit_count": self.same_time_cache_hit_count,
            "committed_action_count": self.committed_action_count,
        }


@dataclass(frozen=True)
class ProtectedJointCanaryConfig:
    maximum_target_time_difference_seconds: float = 2.0
    maximum_target_delay_vs_teacher_seconds: float = 0.0
    require_no_stop_noninferiority: bool = True
    anchor_target_speed_to_teacher: bool = True

    def __post_init__(self) -> None:
        if (
            min(
                self.maximum_target_time_difference_seconds,
                self.maximum_target_delay_vs_teacher_seconds,
            )
            < 0.0
        ):
            raise ValueError("Joint canary target-time bounds must be non-negative.")
        if not self.anchor_target_speed_to_teacher:
            raise ValueError(
                "Initial Joint canary must keep the teacher speed safety anchor."
            )


class ProtectedJointCanaryIntentProvider:
    """Execute only model timing plans that are teacher-set equivalent and safe.

    This wrapper is the first online activation boundary for an otherwise
    unapproved Actor checkpoint. It compares teacher and model plans under the
    exact controller projector, anchors crossing speed to the teacher, projects
    the hybrid plan again, and falls back for the whole decision step whenever
    any contract check fails.
    """

    def __init__(
        self,
        *,
        model_provider: DreamerJointIntentProvider,
        config: JointCoordinationConfig,
        teacher_provider: TeacherJointIntentProvider | None = None,
        canary_config: ProtectedJointCanaryConfig | None = None,
        decision_log_path: Path | None = None,
    ) -> None:
        if model_provider.approval.online_control_allowed:
            raise ValueError("Protected Joint canary expects an unapproved Actor.")
        if not model_provider.allow_shadow_checkpoint:
            raise ValueError("Protected Joint canary requires reviewed shadow access.")
        self.model_provider = model_provider
        self.teacher_provider = teacher_provider or TeacherJointIntentProvider()
        self.config = config
        self.canary_config = canary_config or ProtectedJointCanaryConfig()
        self.decision_log_path = (
            Path(decision_log_path).resolve() if decision_log_path is not None else None
        )
        self.projector: JointCoordinationProjector | None = None
        self.reset()

    @property
    def latest_latent(self) -> np.ndarray | None:
        return self.model_provider.latest_latent

    def bind_projector(self, projector: JointCoordinationProjector) -> None:
        if not isinstance(projector, JointCoordinationProjector):
            raise TypeError("Joint canary requires a JointCoordinationProjector.")
        if projector.config != self.config:
            raise ValueError("Joint canary and controller projection configs differ.")
        self.projector = projector
        bind_model_projector = getattr(self.model_provider, "bind_projector", None)
        if callable(bind_model_projector):
            bind_model_projector(projector)

    def bind_risk_scene_builder(self, scene_builder: Any) -> None:
        bind_model_builder = getattr(
            self.model_provider, "bind_risk_scene_builder", None
        )
        if callable(bind_model_builder):
            bind_model_builder(scene_builder)

    def reset(self) -> None:
        self.model_provider.reset()
        reset_teacher = getattr(self.teacher_provider, "reset", None)
        if callable(reset_teacher):
            reset_teacher()
        self.selection_count = 0
        self.active_selection_count = 0
        self.model_proposal_count = 0
        self.model_projection_count = 0
        self.model_timing_execution_count = 0
        self.model_material_timing_execution_count = 0
        self.model_material_target_advance_count = 0
        self.model_material_target_delay_count = 0
        self.model_executed_target_advance_seconds = 0.0
        self.model_executed_target_absolute_change_seconds = 0.0
        self.teacher_fallback_count = 0
        self.inactive_teacher_selection_count = 0
        self.model_commit_count = 0
        self.model_inference_error_count = 0
        self.model_projection_error_count = 0
        self.model_commit_error_count = 0
        self.maximum_executed_target_time_difference_seconds = 0.0
        self.maximum_executed_target_delay_vs_teacher_seconds = 0.0
        self.fallback_reason_counts: dict[str, int] = {}
        self.errors: list[dict[str, Any]] = []
        self._pending_model_selected = False
        self._pending_source = "teacher"
        if self.decision_log_path is not None:
            self.decision_log_path.parent.mkdir(parents=True, exist_ok=True)
            self.decision_log_path.write_text("", encoding="utf-8")

    def select(self, context: JointCoordinationContext) -> JointCoordinationAction:
        if self.projector is None:
            raise RuntimeError("Joint canary projector was not bound by controller.")
        # Every controller selection is committed exactly once. Clear the
        # pending flag up front so a failed inference can never reuse state
        # from an earlier decision.
        self._pending_model_selected = False
        self.selection_count += 1
        self.active_selection_count += int(bool(context.requests))
        teacher_action = self.teacher_provider.select(context)
        teacher_plan = self._project(teacher_action, context)
        try:
            model_action = self.model_provider.select(context)
            self.model_proposal_count += 1
            self._pending_model_selected = True
        except Exception as exc:
            self.model_inference_error_count += 1
            self._record_error(context, "model_inference", exc)
            return self._fallback(context, teacher_action, ("model_inference",))

        if not context.requests:
            self.inactive_teacher_selection_count += 1
            self._pending_source = "teacher_inactive"
            self._append_decision(context, "teacher_inactive", ())
            return teacher_action

        try:
            model_plan = self._project(model_action, context)
            self.model_projection_count += 1
        except Exception as exc:
            self.model_projection_error_count += 1
            self._record_error(context, "model_projection", exc)
            return self._fallback(context, teacher_action, ("model_projection",))

        reasons = self._plan_rejection_reasons(model_plan, teacher_plan)
        if reasons:
            return self._fallback(context, teacher_action, reasons)
        hybrid_action = self._teacher_speed_anchored_action(
            model_action=model_action,
            model_plan=model_plan,
            teacher_plan=teacher_plan,
        )
        try:
            hybrid_plan = self._project(hybrid_action, context)
        except Exception as exc:
            self.model_projection_error_count += 1
            self._record_error(context, "hybrid_projection", exc)
            return self._fallback(context, teacher_action, ("hybrid_projection",))
        reasons = self._plan_rejection_reasons(hybrid_plan, teacher_plan)
        if reasons:
            return self._fallback(
                context,
                teacher_action,
                tuple(f"hybrid_{reason}" for reason in reasons),
            )

        target_difference = self._maximum_target_difference(hybrid_plan, teacher_plan)
        target_advance = self._total_target_advance(hybrid_plan, teacher_plan)
        target_delay = self._maximum_target_delay(hybrid_plan, teacher_plan)
        target_absolute_change = self._total_target_absolute_change(
            hybrid_plan, teacher_plan
        )
        self.maximum_executed_target_time_difference_seconds = max(
            self.maximum_executed_target_time_difference_seconds,
            target_difference,
        )
        self.maximum_executed_target_delay_vs_teacher_seconds = max(
            self.maximum_executed_target_delay_vs_teacher_seconds,
            target_delay,
        )
        self.model_timing_execution_count += 1
        material_threshold = self.config.projection_step_seconds * 0.5
        if target_difference > material_threshold:
            self.model_material_timing_execution_count += 1
        if target_advance > material_threshold:
            self.model_material_target_advance_count += 1
        if target_delay > material_threshold:
            self.model_material_target_delay_count += 1
        self.model_executed_target_advance_seconds += target_advance
        self.model_executed_target_absolute_change_seconds += target_absolute_change
        self._pending_source = "model_timing_teacher_speed"
        self._append_decision(
            context,
            self._pending_source,
            (),
            metrics={
                "model_action_source": model_action.source,
                "target_time_difference_seconds": target_difference,
                "total_target_advance_seconds": target_advance,
                "total_target_absolute_change_seconds": target_absolute_change,
                "maximum_target_delay_vs_teacher_seconds": target_delay,
            },
        )
        return projected_joint_action(hybrid_action, hybrid_plan)

    def record_executed(
        self,
        context: JointCoordinationContext,
        action: JointCoordinationAction,
    ) -> None:
        if not self._pending_model_selected:
            return
        try:
            # Both the RSSM posterior and Actor recurrence consume the action
            # that actually changed the physical scene in this online canary.
            self.model_provider.record_executed(context, action)
            self.model_commit_count += 1
        except Exception as exc:
            self.model_commit_error_count += 1
            self._record_error(context, "model_actual_action_commit", exc)
        finally:
            self._pending_model_selected = False

    def audit(self) -> dict[str, Any]:
        hard_error_count = (
            self.model_inference_error_count
            + self.model_projection_error_count
            + self.model_commit_error_count
        )
        return {
            "policy": "joint_dreamerv3_protected_timing_canary_v1",
            "read_only_shadow": False,
            "executed_policy": "protected_dreamerv3_timing_or_teacher_fallback",
            "speed_control_source": "teacher_projected_feasible_speed",
            "model_checkpoint_remains_unapproved": (
                not self.model_provider.approval.online_control_allowed
            ),
            "selection_count": self.selection_count,
            "active_selection_count": self.active_selection_count,
            "model_proposal_count": self.model_proposal_count,
            "model_projection_count": self.model_projection_count,
            "model_timing_execution_count": self.model_timing_execution_count,
            "model_material_timing_execution_count": (
                self.model_material_timing_execution_count
            ),
            "model_material_target_advance_count": (
                self.model_material_target_advance_count
            ),
            "model_material_target_delay_count": (
                self.model_material_target_delay_count
            ),
            "model_executed_target_advance_seconds": (
                self.model_executed_target_advance_seconds
            ),
            "model_executed_target_absolute_change_seconds": (
                self.model_executed_target_absolute_change_seconds
            ),
            "model_control_action_count": self.model_timing_execution_count,
            "teacher_fallback_count": self.teacher_fallback_count,
            "inactive_teacher_selection_count": (self.inactive_teacher_selection_count),
            "model_commit_count": self.model_commit_count,
            "model_inference_error_count": self.model_inference_error_count,
            "model_projection_error_count": self.model_projection_error_count,
            "model_commit_error_count": self.model_commit_error_count,
            "hard_error_count": hard_error_count,
            "fallback_reason_counts": dict(self.fallback_reason_counts),
            "maximum_executed_target_time_difference_seconds": (
                self.maximum_executed_target_time_difference_seconds
            ),
            "maximum_executed_target_delay_vs_teacher_seconds": (
                self.maximum_executed_target_delay_vs_teacher_seconds
            ),
            "maximum_allowed_target_time_difference_seconds": (
                self.canary_config.maximum_target_time_difference_seconds
            ),
            "maximum_allowed_target_delay_vs_teacher_seconds": (
                self.canary_config.maximum_target_delay_vs_teacher_seconds
            ),
            "actual_action_feedback_to_rssm": True,
            "actual_action_feedback_to_actor_continuity": True,
            "sumo_command_count": 0,
            "model_runtime_audit": self.model_provider.audit(),
            "recent_errors": list(self.errors[-20:]),
        }

    def _project(
        self,
        action: JointCoordinationAction,
        context: JointCoordinationContext,
    ) -> JointCoordinationPlan:
        assert self.projector is not None
        return self.projector.project(
            action,
            requests=context.requests,
            fixed_occupancies=context.fixed_occupancies,
        )

    def _plan_rejection_reasons(
        self,
        candidate: JointCoordinationPlan,
        teacher: JointCoordinationPlan,
    ) -> tuple[str, ...]:
        reasons: list[str] = []
        candidate_ids = {item.vehicle_id for item in candidate.passages}
        teacher_ids = {item.vehicle_id for item in teacher.passages}
        if not candidate.all_hard_constraints_satisfied:
            reasons.append("hard_constraint")
        if candidate_ids != teacher_ids:
            reasons.append("passage_set_mismatch")
        if set(candidate.rejected_vehicle_ids) != set(teacher.rejected_vehicle_ids):
            reasons.append("rejection_set_mismatch")
        if candidate.service_order_inversion_count > 0:
            reasons.append("service_order_inversion")
        if (
            self.canary_config.require_no_stop_noninferiority
            and candidate.no_stop_vehicle_count < teacher.no_stop_vehicle_count
        ):
            reasons.append("no_stop_regression")
        if self.canary_config.require_no_stop_noninferiority:
            candidate_by_id = {
                passage.vehicle_id: passage for passage in candidate.passages
            }
            if any(
                not passage.requires_stop
                and candidate_by_id.get(passage.vehicle_id) is not None
                and candidate_by_id[passage.vehicle_id].requires_stop
                for passage in teacher.passages
            ):
                reasons.append("per_vehicle_no_stop_regression")
        if (
            candidate_ids == teacher_ids
            and self._maximum_target_difference(candidate, teacher)
            > self.canary_config.maximum_target_time_difference_seconds + 1.0e-9
        ):
            reasons.append("target_time_difference")
        if (
            candidate_ids == teacher_ids
            and self._maximum_target_delay(candidate, teacher)
            > self.canary_config.maximum_target_delay_vs_teacher_seconds + 1.0e-9
        ):
            reasons.append("target_delay_regression")
        return tuple(reasons)

    def _teacher_speed_anchored_action(
        self,
        *,
        model_action: JointCoordinationAction,
        model_plan: JointCoordinationPlan,
        teacher_plan: JointCoordinationPlan,
    ) -> JointCoordinationAction:
        model_intents = {intent.vehicle_id: intent for intent in model_action.intents}
        teacher_passages = {
            passage.vehicle_id: passage for passage in teacher_plan.passages
        }
        intents = []
        for passage in model_plan.passages:
            model_intent = model_intents[passage.vehicle_id]
            intents.append(
                VehiclePassageIntent(
                    vehicle_id=passage.vehicle_id,
                    priority=model_intent.priority,
                    desired_arrival_time=passage.target_stopline_time,
                    target_crossing_speed=teacher_passages[
                        passage.vehicle_id
                    ].target_crossing_speed,
                    flexibility=model_intent.flexibility,
                )
            )
        return JointCoordinationAction(
            simulation_time=model_plan.simulation_time,
            intents=tuple(intents),
            source="dreamerv3_rs_joint_protected_timing_teacher_speed",
        )

    @staticmethod
    def _maximum_target_difference(
        candidate: JointCoordinationPlan,
        teacher: JointCoordinationPlan,
    ) -> float:
        candidate_by_id = {
            passage.vehicle_id: passage for passage in candidate.passages
        }
        teacher_by_id = {passage.vehicle_id: passage for passage in teacher.passages}
        common = set(candidate_by_id) & set(teacher_by_id)
        return max(
            (
                abs(
                    candidate_by_id[vehicle_id].target_stopline_time
                    - teacher_by_id[vehicle_id].target_stopline_time
                )
                for vehicle_id in common
            ),
            default=0.0,
        )

    @staticmethod
    def _maximum_target_delay(
        candidate: JointCoordinationPlan,
        teacher: JointCoordinationPlan,
    ) -> float:
        candidate_by_id = {
            passage.vehicle_id: passage for passage in candidate.passages
        }
        return max(
            (
                candidate_by_id[passage.vehicle_id].target_stopline_time
                - passage.target_stopline_time
                for passage in teacher.passages
                if passage.vehicle_id in candidate_by_id
            ),
            default=0.0,
        )

    @staticmethod
    def _total_target_advance(
        candidate: JointCoordinationPlan,
        teacher: JointCoordinationPlan,
    ) -> float:
        candidate_by_id = {
            passage.vehicle_id: passage for passage in candidate.passages
        }
        return sum(
            max(
                0.0,
                passage.target_stopline_time
                - candidate_by_id[passage.vehicle_id].target_stopline_time,
            )
            for passage in teacher.passages
            if passage.vehicle_id in candidate_by_id
        )

    @staticmethod
    def _total_target_absolute_change(
        candidate: JointCoordinationPlan,
        teacher: JointCoordinationPlan,
    ) -> float:
        candidate_by_id = {
            passage.vehicle_id: passage for passage in candidate.passages
        }
        return sum(
            abs(
                passage.target_stopline_time
                - candidate_by_id[passage.vehicle_id].target_stopline_time
            )
            for passage in teacher.passages
            if passage.vehicle_id in candidate_by_id
        )

    def _fallback(
        self,
        context: JointCoordinationContext,
        teacher_action: JointCoordinationAction,
        reasons: tuple[str, ...],
    ) -> JointCoordinationAction:
        discard = getattr(self.model_provider, "discard_pending_selection", None)
        if callable(discard):
            discard(release_active_commitment=True)
        self.teacher_fallback_count += 1
        for reason in reasons:
            self.fallback_reason_counts[reason] = (
                self.fallback_reason_counts.get(reason, 0) + 1
            )
        self._pending_source = "teacher_fallback"
        self._append_decision(context, self._pending_source, reasons)
        return teacher_action

    def _record_error(
        self,
        context: JointCoordinationContext,
        stage: str,
        error: Exception,
    ) -> None:
        self.errors.append(
            {
                "simulation_time": float(context.simulation_time),
                "stage": stage,
                "error": f"{type(error).__name__}: {error}",
            }
        )

    def _append_decision(
        self,
        context: JointCoordinationContext,
        source: str,
        reasons: tuple[str, ...],
        *,
        metrics: Mapping[str, Any] | None = None,
    ) -> None:
        if self.decision_log_path is None:
            return
        row = {
            "simulation_time": float(context.simulation_time),
            "active_request_count": len(context.requests),
            "selected_source": source,
            "fallback_reasons": list(reasons),
        }
        if metrics is not None:
            row.update(dict(metrics))
        with self.decision_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


class ReadOnlyJointShadowIntentProvider:
    """Evaluate a learned joint policy while the teacher remains authoritative.

    Both proposals are projected through the controller's exact hard-constraint
    projector. Only the teacher proposal is returned to the controller, and the
    model RSSM receives the action that the controller actually committed after
    projection. The learned policy therefore has no SUMO actuation path during
    shadow evaluation.
    """

    _FIELD_NAMES = ("priority", "arrival_offset", "target_speed", "flexibility")

    def __init__(
        self,
        *,
        model_provider: DreamerJointIntentProvider,
        config: JointCoordinationConfig,
        teacher_provider: TeacherJointIntentProvider | None = None,
        decision_log_path: Path | None = None,
        self_recurrent_actor_continuity: bool = False,
    ) -> None:
        self.model_provider = model_provider
        self.teacher_provider = teacher_provider or TeacherJointIntentProvider()
        self.config = config
        self.codec = JointIntentCodec(config)
        self.decision_log_path = (
            Path(decision_log_path).resolve() if decision_log_path is not None else None
        )
        self.self_recurrent_actor_continuity = bool(self_recurrent_actor_continuity)
        self.projector: JointCoordinationProjector | None = None
        self.reset()

    @property
    def latest_latent(self) -> np.ndarray | None:
        return self.model_provider.latest_latent

    @property
    def latest_model_proposal(self) -> JointCoordinationAction | None:
        return self._latest_model_proposal

    @property
    def latest_model_actor_inputs(self) -> dict[str, np.ndarray] | None:
        if self._latest_model_actor_inputs is None:
            return None
        return {
            key: value.copy() for key, value in self._latest_model_actor_inputs.items()
        }

    def bind_projector(self, projector: JointCoordinationProjector) -> None:
        if not isinstance(projector, JointCoordinationProjector):
            raise TypeError("Joint shadow requires a JointCoordinationProjector.")
        if projector.config != self.config:
            raise ValueError("Joint shadow and controller projection configs differ.")
        self.projector = projector
        bind_model_projector = getattr(self.model_provider, "bind_projector", None)
        if callable(bind_model_projector):
            bind_model_projector(projector)

    def bind_risk_scene_builder(self, scene_builder: Any) -> None:
        bind_model_builder = getattr(
            self.model_provider, "bind_risk_scene_builder", None
        )
        if callable(bind_model_builder):
            bind_model_builder(scene_builder)

    def reset(self) -> None:
        self.model_provider.reset()
        reset_teacher = getattr(self.teacher_provider, "reset", None)
        if callable(reset_teacher):
            reset_teacher()
        self.selection_count = 0
        self.active_selection_count = 0
        self.model_proposal_count = 0
        self.model_projection_count = 0
        self.model_projection_error_count = 0
        self.model_inference_error_count = 0
        self.model_commit_error_count = 0
        self.model_continuity_commit_count = 0
        self.model_continuity_fallback_count = 0
        self.teacher_projection_error_count = 0
        self.executed_teacher_action_count = 0
        self.model_control_action_count = 0
        self.sumo_command_count = 0
        self.active_slot_steps = 0
        self.model_passage_steps = 0
        self.teacher_passage_steps = 0
        self.model_rejected_vehicle_steps = 0
        self.teacher_rejected_vehicle_steps = 0
        self.model_no_stop_vehicle_steps = 0
        self.teacher_no_stop_vehicle_steps = 0
        self.model_required_stop_vehicle_steps = 0
        self.teacher_required_stop_vehicle_steps = 0
        self.model_missing_teacher_passage_steps = 0
        self.model_extra_passage_steps = 0
        self.model_additional_rejected_vehicle_steps = 0
        self.model_avoided_teacher_rejected_vehicle_steps = 0
        self.model_hard_constraint_violation_count = 0
        self._action_absolute_error = np.zeros(4, np.float64)
        self._action_error_vehicle_count = 0
        self._target_time_absolute_error = 0.0
        self._target_speed_absolute_error = 0.0
        self._common_passage_count = 0
        self._model_projection_delay_sum = 0.0
        self._teacher_projection_delay_sum = 0.0
        self._pending_model_action: JointCoordinationAction | None = None
        self._pending_model_plan: JointCoordinationPlan | None = None
        self._pending_simulation_time: float | None = None
        self._latest_model_proposal_time: float | None = None
        self._latest_model_proposal: JointCoordinationAction | None = None
        self._latest_model_actor_inputs: dict[str, np.ndarray] | None = None
        self.errors: list[dict[str, Any]] = []
        if self.decision_log_path is not None:
            self.decision_log_path.parent.mkdir(parents=True, exist_ok=True)
            self.decision_log_path.write_text("", encoding="utf-8")

    def select(self, context: JointCoordinationContext) -> JointCoordinationAction:
        if self.projector is None:
            raise RuntimeError(
                "Joint shadow projector was not bound by the controller."
            )
        self.selection_count += 1
        if context.requests:
            self.active_selection_count += 1

        teacher_action = self.teacher_provider.select(context)
        try:
            teacher_plan = self._project(teacher_action, context)
        except Exception as exc:
            self.teacher_projection_error_count += 1
            self._record_error(context, "teacher_projection", exc)
            raise

        model_action: JointCoordinationAction | None = None
        model_plan: JointCoordinationPlan | None = None
        try:
            model_action = self.model_provider.select(context)
            self.model_proposal_count += 1
            now = float(context.simulation_time)
            if (
                self._latest_model_proposal_time is None
                or now > self._latest_model_proposal_time + 1.0e-9
            ):
                self._latest_model_proposal_time = now
                self._latest_model_proposal = model_action
                actor_inputs = getattr(self.model_provider, "latest_actor_inputs", None)
                self._latest_model_actor_inputs = (
                    None
                    if actor_inputs is None
                    else {
                        key: np.asarray(value, np.float32).copy()
                        for key, value in actor_inputs.items()
                    }
                )
        except Exception as exc:
            self.model_inference_error_count += 1
            self._record_error(context, "model_inference", exc)
        if model_action is not None:
            try:
                model_plan = self._project(model_action, context)
                self.model_projection_count += 1
            except Exception as exc:
                self.model_projection_error_count += 1
                self._record_error(context, "model_projection", exc)

        row = self._record_comparison(
            context=context,
            model_action=model_action,
            model_plan=model_plan,
            teacher_plan=teacher_plan,
        )
        self._pending_model_action = model_action
        self._pending_model_plan = model_plan
        self._pending_simulation_time = float(context.simulation_time)
        self._append_decision(row)
        # This return value is the sole actuation input seen by the controller.
        return teacher_action

    def record_executed(
        self,
        context: JointCoordinationContext,
        action: JointCoordinationAction,
    ) -> None:
        self.executed_teacher_action_count += 1
        model_continuity_action: JointCoordinationAction | None = None
        if self.self_recurrent_actor_continuity:
            if (
                self._pending_model_action is not None
                and self._pending_model_plan is not None
            ):
                model_continuity_action = projected_joint_action(
                    self._pending_model_action,
                    self._pending_model_plan,
                )
                self.model_continuity_commit_count += 1
            else:
                self.model_continuity_fallback_count += 1
        alignment = self._record_executed_action_alignment(context, action)
        self._append_decision(alignment)
        try:
            self.model_provider.record_executed(
                context,
                action,
                continuity_action=model_continuity_action,
            )
        except Exception as exc:
            self.model_commit_error_count += 1
            self._record_error(context, "model_actual_action_commit", exc)

    def audit(self) -> dict[str, Any]:
        model_planned = max(self.model_passage_steps, 1)
        teacher_planned = max(self.teacher_passage_steps, 1)
        action_count = max(self._action_error_vehicle_count, 1)
        common = max(self._common_passage_count, 1)
        model_audit = self.model_provider.audit()
        hard_error_count = (
            self.model_inference_error_count
            + self.model_projection_error_count
            + self.model_commit_error_count
            + self.teacher_projection_error_count
            + self.model_hard_constraint_violation_count
        )
        return {
            "policy": "joint_dreamerv3_read_only_shadow_v1",
            "read_only_shadow": True,
            "executed_policy": "eta_fairness_joint_teacher",
            "model_policy": model_audit.get(
                "policy", "dreamerv3_rs_joint_continuous_actor"
            ),
            "model_control_action_count": self.model_control_action_count,
            "sumo_command_count": self.sumo_command_count,
            "selection_count": self.selection_count,
            "active_selection_count": self.active_selection_count,
            "model_proposal_count": self.model_proposal_count,
            "model_projection_count": self.model_projection_count,
            "executed_teacher_action_count": self.executed_teacher_action_count,
            "model_inference_error_count": self.model_inference_error_count,
            "model_projection_error_count": self.model_projection_error_count,
            "model_commit_error_count": self.model_commit_error_count,
            "actor_continuity_feedback_source": (
                "self_recurrent_model_hard_projection"
                if self.self_recurrent_actor_continuity
                else "actual_teacher_hard_projection"
            ),
            "model_continuity_commit_count": self.model_continuity_commit_count,
            "model_continuity_fallback_count": self.model_continuity_fallback_count,
            "teacher_projection_error_count": self.teacher_projection_error_count,
            "model_hard_constraint_violation_count": (
                self.model_hard_constraint_violation_count
            ),
            "hard_error_count": hard_error_count,
            "active_slot_steps": self.active_slot_steps,
            "active_unit_action_mae": float(
                self._action_absolute_error.sum() / (4.0 * action_count)
            ),
            **{
                f"{name}_unit_mae": float(
                    self._action_absolute_error[index] / action_count
                )
                for index, name in enumerate(self._FIELD_NAMES)
            },
            "model_passage_steps": self.model_passage_steps,
            "teacher_passage_steps": self.teacher_passage_steps,
            "model_teacher_passage_coverage": float(
                1.0 - self.model_missing_teacher_passage_steps / teacher_planned
            ),
            "model_missing_teacher_passage_steps": (
                self.model_missing_teacher_passage_steps
            ),
            "model_extra_passage_steps": self.model_extra_passage_steps,
            "model_additional_rejected_vehicle_steps": (
                self.model_additional_rejected_vehicle_steps
            ),
            "model_avoided_teacher_rejected_vehicle_steps": (
                self.model_avoided_teacher_rejected_vehicle_steps
            ),
            "model_rejected_vehicle_steps": self.model_rejected_vehicle_steps,
            "teacher_rejected_vehicle_steps": self.teacher_rejected_vehicle_steps,
            "model_rejection_rate": (
                self.model_rejected_vehicle_steps
                / max(
                    self.model_rejected_vehicle_steps + self.model_passage_steps,
                    1,
                )
            ),
            "teacher_rejection_rate": (
                self.teacher_rejected_vehicle_steps
                / max(
                    self.teacher_rejected_vehicle_steps + self.teacher_passage_steps,
                    1,
                )
            ),
            "model_additional_rejection_rate": (
                self.model_additional_rejected_vehicle_steps
                / max(
                    self.teacher_rejected_vehicle_steps + self.teacher_passage_steps, 1
                )
            ),
            "model_no_stop_plan_rate": self.model_no_stop_vehicle_steps / model_planned,
            "teacher_no_stop_plan_rate": (
                self.teacher_no_stop_vehicle_steps / teacher_planned
            ),
            "model_required_stop_plan_rate": (
                self.model_required_stop_vehicle_steps / model_planned
            ),
            "teacher_required_stop_plan_rate": (
                self.teacher_required_stop_vehicle_steps / teacher_planned
            ),
            "mean_projected_target_time_absolute_error_seconds": (
                self._target_time_absolute_error / common
            ),
            "mean_projected_target_speed_absolute_error_mps": (
                self._target_speed_absolute_error / common
            ),
            "model_mean_projection_delay_seconds": (
                self._model_projection_delay_sum / model_planned
            ),
            "teacher_mean_projection_delay_seconds": (
                self._teacher_projection_delay_sum / teacher_planned
            ),
            "actual_action_feedback_to_model": True,
            "actual_action_feedback_to_rssm": True,
            "posterior_action_semantics": JOINT_POSTERIOR_ACTION_SEMANTICS,
            "model_runtime_audit": model_audit,
            "recent_errors": list(self.errors[-20:]),
        }

    def _project(
        self,
        action: JointCoordinationAction,
        context: JointCoordinationContext,
    ) -> JointCoordinationPlan:
        assert self.projector is not None
        return self.projector.project(
            action,
            requests=context.requests,
            fixed_occupancies=context.fixed_occupancies,
        )

    def _record_comparison(
        self,
        *,
        context: JointCoordinationContext,
        model_action: JointCoordinationAction | None,
        model_plan: JointCoordinationPlan | None,
        teacher_plan: JointCoordinationPlan,
    ) -> dict[str, Any]:
        self._accumulate_plan(teacher_plan, model=False)
        row: dict[str, Any] = {
            "simulation_time": float(context.simulation_time),
            "active_request_count": len(context.requests),
            "model_available": model_action is not None,
            "model_projection_available": model_plan is not None,
            "teacher_passage_count": len(teacher_plan.passages),
            "teacher_rejected_count": len(teacher_plan.rejected_vehicle_ids),
            "teacher_no_stop_count": teacher_plan.no_stop_vehicle_count,
            "executed_policy": "teacher",
            "model_control_action_count": 0,
        }
        if model_action is None or model_plan is None:
            return row

        self._accumulate_plan(model_plan, model=True)
        if not model_plan.all_hard_constraints_satisfied:
            self.model_hard_constraint_violation_count += 1

        model_by_id = {item.vehicle_id: item for item in model_plan.passages}
        teacher_by_id = {item.vehicle_id: item for item in teacher_plan.passages}
        model_ids = set(model_by_id)
        teacher_ids = set(teacher_by_id)
        model_rejected = set(model_plan.rejected_vehicle_ids)
        teacher_rejected = set(teacher_plan.rejected_vehicle_ids)
        common_ids = model_ids & teacher_ids
        self.model_missing_teacher_passage_steps += len(teacher_ids - model_ids)
        self.model_extra_passage_steps += len(model_ids - teacher_ids)
        self.model_additional_rejected_vehicle_steps += len(
            model_rejected - teacher_rejected
        )
        self.model_avoided_teacher_rejected_vehicle_steps += len(
            teacher_rejected - model_rejected
        )
        row.update(
            {
                "model_passage_count": len(model_plan.passages),
                "model_rejected_count": len(model_plan.rejected_vehicle_ids),
                "model_no_stop_count": model_plan.no_stop_vehicle_count,
                "common_passage_count": len(common_ids),
                "missing_teacher_passage_count": len(teacher_ids - model_ids),
                "extra_model_passage_count": len(model_ids - teacher_ids),
                "additional_model_rejected_count": len(
                    model_rejected - teacher_rejected
                ),
                "avoided_teacher_rejected_count": len(
                    teacher_rejected - model_rejected
                ),
                "model_all_hard_constraints_satisfied": (
                    model_plan.all_hard_constraints_satisfied
                ),
            }
        )
        return row

    def _record_executed_action_alignment(
        self,
        context: JointCoordinationContext,
        executed_action: JointCoordinationAction,
    ) -> dict[str, Any]:
        row: dict[str, Any] = {
            "kind": "executed_action_alignment",
            "simulation_time": float(context.simulation_time),
            "model_available": self._pending_model_action is not None,
            "model_projection_available": self._pending_model_plan is not None,
            "executed_policy": "teacher",
            "model_control_action_count": 0,
        }
        if (
            self._pending_simulation_time is None
            or abs(self._pending_simulation_time - context.simulation_time) > 1.0e-9
        ):
            error = RuntimeError(
                "Joint shadow action alignment has no matching model timestamp."
            )
            self.model_commit_error_count += 1
            self._record_error(context, "model_action_alignment", error)
            row["alignment_error"] = str(error)
            return row
        model_action = self._pending_model_action
        model_plan = self._pending_model_plan
        self._pending_model_action = None
        self._pending_model_plan = None
        self._pending_simulation_time = None
        if model_action is None:
            return row

        slotted_ids = {
            vehicle_id
            for vehicle_id in context.icv_slot_vehicle_ids
            if vehicle_id is not None
        }
        request_by_id = {request.vehicle_id: request for request in context.requests}

        def filtered(value: JointCoordinationAction) -> JointCoordinationAction:
            return JointCoordinationAction(
                simulation_time=value.simulation_time,
                intents=tuple(
                    intent
                    for intent in value.intents
                    if intent.vehicle_id in slotted_ids
                    and intent.vehicle_id in request_by_id
                ),
                source=value.source,
            )

        model_values, model_mask = self.codec.encode(
            filtered(model_action),
            slot_vehicle_ids=context.icv_slot_vehicle_ids,
            requests=request_by_id,
        )
        executed_values, executed_mask = self.codec.encode(
            filtered(executed_action),
            slot_vehicle_ids=context.icv_slot_vehicle_ids,
            requests=request_by_id,
        )
        # The offline Actor loss is masked by the executed hard-projection
        # action. Reproduce that exact target semantics in online shadow.
        active = (executed_mask > 0.5) & (model_mask > 0.5)
        active_count = int(np.count_nonzero(active))
        row["executed_active_slot_count"] = int(np.count_nonzero(executed_mask))
        row["common_active_slot_count"] = active_count
        if active_count:
            differences = np.abs(
                model_values.reshape(-1, 4)[active]
                - executed_values.reshape(-1, 4)[active]
            )
            self._action_absolute_error += differences.sum(axis=0)
            self._action_error_vehicle_count += active_count
            self.active_slot_steps += active_count
            row["active_unit_action_mae"] = float(differences.mean())

        if model_plan is not None:
            model_by_id = {
                passage.vehicle_id: passage for passage in model_plan.passages
            }
            executed_by_id = {
                intent.vehicle_id: intent for intent in executed_action.intents
            }
            common_ids = set(model_by_id) & set(executed_by_id)
            for vehicle_id in common_ids:
                model_passage = model_by_id[vehicle_id]
                executed_intent = executed_by_id[vehicle_id]
                self._target_time_absolute_error += abs(
                    model_passage.target_stopline_time
                    - executed_intent.desired_arrival_time
                )
                self._target_speed_absolute_error += abs(
                    model_passage.target_crossing_speed
                    - executed_intent.target_crossing_speed
                )
            self._common_passage_count += len(common_ids)
            row["model_executed_common_passage_count"] = len(common_ids)
        return row

    def _accumulate_plan(self, plan: JointCoordinationPlan, *, model: bool) -> None:
        prefix = "model" if model else "teacher"
        setattr(
            self,
            f"{prefix}_passage_steps",
            getattr(self, f"{prefix}_passage_steps") + len(plan.passages),
        )
        setattr(
            self,
            f"{prefix}_rejected_vehicle_steps",
            getattr(self, f"{prefix}_rejected_vehicle_steps")
            + len(plan.rejected_vehicle_ids),
        )
        setattr(
            self,
            f"{prefix}_no_stop_vehicle_steps",
            getattr(self, f"{prefix}_no_stop_vehicle_steps")
            + plan.no_stop_vehicle_count,
        )
        required_stop = sum(item.requires_stop for item in plan.passages)
        setattr(
            self,
            f"{prefix}_required_stop_vehicle_steps",
            getattr(self, f"{prefix}_required_stop_vehicle_steps") + required_stop,
        )
        delay = sum(item.projection_delay_seconds for item in plan.passages)
        if model:
            self._model_projection_delay_sum += delay
        else:
            self._teacher_projection_delay_sum += delay

    def _record_error(
        self,
        context: JointCoordinationContext,
        stage: str,
        error: Exception,
    ) -> None:
        self.errors.append(
            {
                "simulation_time": float(context.simulation_time),
                "stage": stage,
                "error": f"{type(error).__name__}: {error}",
            }
        )

    def _append_decision(self, row: dict[str, Any]) -> None:
        if self.decision_log_path is None:
            return
        with self.decision_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
