from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src.agents.roadside.v26_imagined_actor_critic import (
    V26ImaginedActorCriticConfig,
    load_v26_actor_checkpoint,
    neutralize_singleton_service_priority,
    v26_actor_mean,
)
from src.agents.roadside.v26_observation import encode_v26_scene
from src.control.efss_residual import EFSSResult, V26_CONTROL_SEMANTICS
from src.control.joint_coordination import JointCoordinationContext
from src.control.runtime_backends import _OfficialRSSMUpdater
from src.models.vlm_planner import VLMGuidance


class V26DreamerResidualBackend:
    """Causal online RSSM posterior plus the imagined residual Actor."""

    def __init__(
        self,
        *,
        world_model_checkpoint: Path,
        actor_checkpoint: Path,
        planning_horizon_seconds: float,
        allow_unapproved_development_checkpoint: bool = False,
    ) -> None:
        import jax
        import jax.numpy as jnp

        actor_checkpoint = Path(actor_checkpoint)
        actor_manifest = json.loads(
            (actor_checkpoint / "manifest.json").read_text(encoding="utf-8")
        )
        if (
            actor_manifest.get("control_semantics") != V26_CONTROL_SEMANTICS
            or actor_manifest.get("behavior_cloning_loss_enabled") is not False
            or actor_manifest.get("projected_action_nll_enabled") is not False
            or actor_manifest.get("critic_gradient_isolated_from_actor") is not True
        ):
            raise ValueError("v26 runtime Actor checkpoint contract is invalid.")
        if not bool(actor_manifest.get("approved_for_online_control", False)) and not (
            allow_unapproved_development_checkpoint
        ):
            raise ValueError("v26 Actor is not approved for online control.")
        if (
            not bool(actor_manifest.get("approved_for_online_control", False))
            and allow_unapproved_development_checkpoint
            and not bool(actor_manifest.get("eligible_for_online_evaluation", False))
        ):
            raise ValueError("v26 Actor is not eligible for online evaluation.")
        payload = load_v26_actor_checkpoint(actor_checkpoint)
        self.config = V26ImaginedActorCriticConfig(**payload["config"])
        self.updater = _OfficialRSSMUpdater(
            kind="roadside",
            checkpoint_dir=Path(world_model_checkpoint),
            allow_unapproved_development_checkpoint=(
                allow_unapproved_development_checkpoint
            ),
        )
        if payload.get("world_model_checkpoint_sha256") != self.updater.checkpoint_id:
            raise ValueError("v26 Actor and runtime World Model hashes differ.")
        if (
            self.updater.action_dimension != self.config.action_dimension
            or self.updater.latent_dimension != self.config.latent_dimension
        ):
            raise ValueError("v26 Actor and RSSM dimensions differ.")
        if planning_horizon_seconds <= 0.0:
            raise ValueError("v26 runtime planning horizon must be positive.")
        self.jax, self.jnp = jax, jnp
        self.actor_params = jax.tree.map(jnp.asarray, payload["actor_params"])
        self.planning_horizon_seconds = float(planning_horizon_seconds)
        self.actor_checkpoint = str(actor_checkpoint.resolve())
        self.world_model_checkpoint = str(Path(world_model_checkpoint).resolve())
        self.development_checkpoint = not bool(
            actor_manifest.get("approved_for_online_control", False)
        )
        self.reset()

    def reset(self) -> None:
        self.updater.reset()
        self.previous_raw_action = np.zeros(
            self.config.action_dimension, np.float32
        )
        self.last_time: float | None = None
        self.cached_action: np.ndarray | None = None
        self.posterior_step_count = 0
        self.actor_call_count = 0
        self.same_time_cache_hit_count = 0
        self.singleton_priority_neutralization_count = 0

    def __call__(
        self,
        context: JointCoordinationContext,
        efss_result: EFSSResult,
        action_dimension: int,
    ) -> np.ndarray:
        if action_dimension != self.config.action_dimension:
            raise ValueError("v26 runtime action dimension differs from its Actor.")
        now = float(context.simulation_time)
        if self.last_time is not None and now < self.last_time - 1.0e-9:
            raise ValueError("v26 runtime time moved backwards.")
        if (
            self.last_time is not None
            and abs(now - self.last_time) <= 1.0e-9
            and self.cached_action is not None
        ):
            self.same_time_cache_hit_count += 1
            return self.cached_action.copy()
        scene = context.scene_encoding
        if scene is None:
            raise ValueError("v26 runtime requires a base joint scene.")
        encoded = encode_v26_scene(
            scene,
            efss_result=efss_result,
            guidance=(
                context.vlm_guidance
                if isinstance(context.vlm_guidance, VLMGuidance)
                else VLMGuidance()
            ),
            diffusion_risk=context.diffusion_risk,
            planning_horizon_seconds=self.planning_horizon_seconds,
        )
        latent = self.updater.step(
            encoded.value,
            encoded.valid_mask,
            self.previous_raw_action,
            is_first=self.last_time is None,
        )
        latent_device = self.jnp.asarray(latent[None], self.jnp.float32)
        action = v26_actor_mean(
            self.actor_params,
            latent_device,
            self.config,
            jax=self.jax,
            jnp=self.jnp,
        )[0]
        action = np.array(self.jax.device_get(action), np.float32, copy=True)
        efss_ids = set(efss_result.by_vehicle_id())
        slot_mask = np.asarray(
            [
                float(vehicle_id is not None and vehicle_id in efss_ids)
                for vehicle_id in context.icv_slot_vehicle_ids
            ],
            np.float32,
        )
        action = neutralize_singleton_service_priority(
            action,
            slot_mask,
            maximum_icvs=self.config.maximum_icvs,
            action_fields_per_icv=self.config.action_fields_per_icv,
            jnp=np,
        )
        if int(slot_mask.sum()) == 1:
            self.singleton_priority_neutralization_count += 1
        field_mask = np.repeat(slot_mask, self.config.action_fields_per_icv)
        action *= field_mask
        if action.shape != (action_dimension,) or not np.isfinite(action).all():
            raise RuntimeError("v26 runtime Actor produced an invalid action.")
        self.previous_raw_action = action.copy()
        self.cached_action = action.copy()
        self.last_time = now
        self.posterior_step_count += 1
        self.actor_call_count += 1
        return action

    def audit(self) -> Mapping[str, Any]:
        return {
            "control_semantics": V26_CONTROL_SEMANTICS,
            "world_model_checkpoint": self.world_model_checkpoint,
            "actor_checkpoint": self.actor_checkpoint,
            "development_checkpoint": self.development_checkpoint,
            "posterior_step_count": self.posterior_step_count,
            "actor_call_count": self.actor_call_count,
            "same_time_cache_hit_count": self.same_time_cache_hit_count,
            "singleton_priority_neutralization_count": (
                self.singleton_priority_neutralization_count
            ),
            "action_dimension": self.config.action_dimension,
            "imagination_horizon": self.config.imagination_horizon,
            "action_lower_bound_by_field": list(
                self.config.action_lower_bound_by_field
            ),
            "action_upper_bound_by_field": list(
                self.config.action_upper_bound_by_field
            ),
        }
