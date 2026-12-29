from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src.agents.roadside.v39_imagined_actor_critic import (
    V39ImaginedActorCriticConfig,
    V39_IMAGINED_ACTOR_SCHEMA,
    load_v39_actor_checkpoint,
    v39_actor_mean,
)
from src.agents.roadside.v39_observation import V39SceneEncoding
from src.control.runtime_backends import _OfficialRSSMUpdater
from src.control.v39_contract import (
    V39_CONTROL_SEMANTICS,
    V39_PARAMETER_COMPATIBLE_PREDECESSOR_SEMANTICS,
)


def v39_checkpoint_control_transfer_allowed(
    checkpoint_semantics: Any,
    *,
    allow_compatible_transfer: bool,
) -> bool:
    return bool(
        checkpoint_semantics == V39_CONTROL_SEMANTICS
        or (
            allow_compatible_transfer
            and checkpoint_semantics in V39_PARAMETER_COMPATIBLE_PREDECESSOR_SEMANTICS
        )
    )


class V39DreamerPolicyBackend:
    """Causal online RSSM posterior and v39 residual Actor inference."""

    def __init__(
        self,
        *,
        world_model_checkpoint: Path,
        actor_checkpoint: Path,
        exploration_standard_deviation: float = 0.0,
        residual_exploration_standard_deviation: float | None = None,
        seed: int = 7,
        allow_development_checkpoints: bool = True,
        allow_compatible_control_transfer: bool = False,
    ) -> None:
        if not 0.0 <= exploration_standard_deviation <= 0.5:
            raise ValueError("v39 runtime exploration scale must be in [0, 0.5].")
        residual_exploration = (
            exploration_standard_deviation
            if residual_exploration_standard_deviation is None
            else float(residual_exploration_standard_deviation)
        )
        if not 0.0 <= residual_exploration <= 0.5:
            raise ValueError(
                "v39 runtime residual exploration scale must be in [0, 0.5]."
            )
        if seed < 0:
            raise ValueError("v39 runtime seed must be non-negative.")
        world_dir = Path(world_model_checkpoint).resolve()
        actor_dir = Path(actor_checkpoint).resolve()
        actor_manifest = json.loads(
            (actor_dir / "manifest.json").read_text(encoding="utf-8")
        )
        checkpoint_control_semantics = actor_manifest.get("control_semantics")
        if (
            actor_manifest.get("schema_version") != V39_IMAGINED_ACTOR_SCHEMA
            or not v39_checkpoint_control_transfer_allowed(
                checkpoint_control_semantics,
                allow_compatible_transfer=allow_compatible_control_transfer,
            )
            or actor_manifest.get("imagined_rollout_optimization") is not True
            or actor_manifest.get("behavior_cloning_loss_enabled") is not False
            or actor_manifest.get("projected_action_nll_enabled") is not False
        ):
            raise ValueError("v39 runtime Actor contract is invalid.")
        checkpoint_hash = _sha256(actor_dir / "checkpoint.pkl")
        expected_actor_hash = actor_manifest.get("checkpoint_sha256")
        if expected_actor_hash and checkpoint_hash != expected_actor_hash:
            raise ValueError("v39 Actor checkpoint hash mismatch.")
        payload = load_v39_actor_checkpoint(actor_dir)
        if payload.get("control_semantics") != checkpoint_control_semantics:
            raise ValueError("v39 Actor manifest/payload semantics mismatch.")
        self.config = V39ImaginedActorCriticConfig(**payload["config"])
        world_hash = _sha256(world_dir / "checkpoint.pkl")
        if payload.get("world_model_checkpoint_sha256") != world_hash:
            raise ValueError("v39 Actor and World Model checkpoints are mismatched.")

        import jax
        import jax.numpy as jnp

        # libsumo may load GPU-adjacent libraries while episodes are being
        # collected. Pin the runtime to the validated CUDA PJRT before the
        # first array conversion; otherwise JAX can probe the unavailable
        # ROCm backend when a later policy instance is created.
        try:
            jax.config.update("jax_platforms", os.environ.get("JAX_PLATFORMS") or "cuda")
        except Exception:
            # If JAX has already initialized, the existing backend is kept and
            # the normal device validation below reports a real mismatch.
            pass
        self.jax = jax
        self.jnp = jnp
        self.params = jax.tree.map(jnp.asarray, payload["actor_params"])
        self.updater = _OfficialRSSMUpdater(
            kind="roadside",
            checkpoint_dir=world_dir,
            allow_unapproved_development_checkpoint=allow_development_checkpoints,
        )
        if (
            self.updater.action_key != "joint_action"
            or self.updater.action_dimension != self.config.action_dimension
            or self.updater.latent_dimension != self.config.latent_dimension
        ):
            raise ValueError("v39 runtime model dimensions are inconsistent.")
        self.exploration_standard_deviation = float(exploration_standard_deviation)
        self.residual_exploration_standard_deviation = residual_exploration
        self.seed = int(seed)
        self.world_model_checkpoint_id = world_hash
        self.actor_checkpoint_id = checkpoint_hash
        self.checkpoint_control_semantics = str(checkpoint_control_semantics)
        self.compatible_control_transfer = bool(
            checkpoint_control_semantics != V39_CONTROL_SEMANTICS
        )

        @jax.jit
        def apply_actor(params: Any, latent: Any) -> Any:
            return v39_actor_mean(
                params,
                latent,
                self.config,
                jax=jax,
                jnp=jnp,
            )

        self._apply_actor = apply_actor
        self.reset()

    def reset(self) -> None:
        self.updater.reset()
        self.rng = np.random.default_rng(self.seed)
        self.previous_action = np.zeros(self.config.action_dimension, np.float32)
        self.last_time: float | None = None
        self.last_action: np.ndarray | None = None
        self.latest_latent: np.ndarray | None = None
        self.posterior_step_count = 0
        self.actor_call_count = 0

    def select(
        self,
        encoding: V39SceneEncoding,
        *,
        active_slot_mask: np.ndarray,
        simulation_time: float,
    ) -> np.ndarray:
        now = float(simulation_time)
        if self.last_time is not None and now <= self.last_time + 1.0e-9:
            raise ValueError("v39 runtime decision time must strictly increase.")
        active = np.asarray(active_slot_mask, np.float32).reshape(-1)
        if active.shape != (self.config.maximum_icvs,) or np.any(
            (active < 0.0) | (active > 1.0)
        ):
            raise ValueError("v39 runtime active-slot mask is invalid.")
        latent = self.updater.step(
            np.asarray(encoding.value, np.float32),
            np.asarray(encoding.valid_mask, np.float32),
            self.previous_action,
            is_first=self.last_time is None,
        )
        self.latest_latent = np.asarray(latent, np.float32).copy()
        mean = np.asarray(
            self.jax.device_get(
                self._apply_actor(
                    self.params,
                    self.jnp.asarray(latent[None], self.jnp.float32),
                )
            )[0],
            np.float32,
        )
        if (
            max(
                self.exploration_standard_deviation,
                self.residual_exploration_standard_deviation,
            )
            > 0.0
        ):
            scales = v39_action_exploration_scales(
                maximum_icvs=self.config.maximum_icvs,
                fields_per_icv=self.config.action_fields_per_icv,
                decision_standard_deviation=(self.exploration_standard_deviation),
                residual_standard_deviation=(
                    self.residual_exploration_standard_deviation
                ),
            )
            mean = mean + self.rng.normal(0.0, scales).astype(np.float32)
        action = np.clip(mean, 0.0, 1.0)
        action *= np.repeat(active, self.config.action_fields_per_icv)
        if (
            action.shape != (self.config.action_dimension,)
            or not np.isfinite(action).all()
        ):
            raise RuntimeError("v39 runtime Actor emitted an invalid action.")
        self.previous_action = action.copy()
        self.last_action = action.copy()
        self.last_time = now
        self.posterior_step_count += 1
        self.actor_call_count += 1
        return action

    def audit(self) -> Mapping[str, Any]:
        return {
            "policy": "v39_dreamerv3_h40_constrained_option_actor",
            "control_semantics": V39_CONTROL_SEMANTICS,
            "checkpoint_control_semantics": self.checkpoint_control_semantics,
            "compatible_control_transfer": self.compatible_control_transfer,
            "world_model_checkpoint_id": self.world_model_checkpoint_id,
            "actor_checkpoint_id": self.actor_checkpoint_id,
            "posterior_action_semantics": "raw_actor_action_t_minus_1",
            "exploration_standard_deviation": (self.exploration_standard_deviation),
            "residual_exploration_standard_deviation": (
                self.residual_exploration_standard_deviation
            ),
            "posterior_step_count": self.posterior_step_count,
            "actor_call_count": self.actor_call_count,
            "teacher_action_count": 0,
            "projected_action_regression_count": 0,
        }


def v39_action_exploration_scales(
    *,
    maximum_icvs: int,
    fields_per_icv: int,
    decision_standard_deviation: float,
    residual_standard_deviation: float,
) -> np.ndarray:
    """Use broad residual exploration without randomly denying service."""

    if maximum_icvs <= 0 or fields_per_icv != 4:
        raise ValueError("v39 exploration action dimensions are invalid.")
    if not all(
        0.0 <= value <= 0.5
        for value in (
            decision_standard_deviation,
            residual_standard_deviation,
        )
    ):
        raise ValueError("v39 exploration scales must be in [0, 0.5].")
    return np.tile(
        np.asarray(
            (
                decision_standard_deviation,
                decision_standard_deviation,
                residual_standard_deviation,
                residual_standard_deviation,
            ),
            np.float32,
        ),
        maximum_icvs,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
