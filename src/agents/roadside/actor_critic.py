from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import pickle
from pathlib import Path
import sys
from typing import Any, Mapping, NamedTuple, Sequence

import numpy as np

from src.models.vlm_planner import VLMGuidance
from src.traffic.joint_seed_contract import JOINT_RISK_V2_GRADIENT_SEEDS


CHECKPOINT_SCHEMA = "roadside_actor_value_stack_v1"
GUIDANCE_DIMENSION = 8


@dataclass(frozen=True)
class RoadsideValueSupport:
    symlog_min: float
    symlog_max: float
    bins: int = 255
    source: str = "train_seeds_7_13_21_lambda_return_audit"
    source_seeds: tuple[int, ...] = (7, 13, 21)
    train_clipping_ratio: float = 0.0
    validation_clipping_ratio: float = 0.0

    def __post_init__(self) -> None:
        if not self.symlog_min < self.symlog_max or self.bins < 3:
            raise ValueError("Roadside value support is invalid.")
        source_seeds = tuple(int(seed) for seed in self.source_seeds)
        registered_seed_sets = {
            (7, 13, 21),
            tuple(JOINT_RISK_V2_GRADIENT_SEEDS),
        }
        if source_seeds not in registered_seed_sets:
            raise ValueError(
                "Roadside value support source seeds do not match a registered "
                "training contract."
            )
        if self.train_clipping_ratio != 0.0:
            raise ValueError("Roadside train value support must not clip audited targets.")
        if not 0.0 <= self.validation_clipping_ratio <= 1.0:
            raise ValueError("Roadside validation clipping ratio is invalid.")

    def raw_bins(self) -> np.ndarray:
        transformed = np.linspace(self.symlog_min, self.symlog_max, self.bins, dtype=np.float32)
        return np.sign(transformed) * np.expm1(np.abs(transformed))


@dataclass(frozen=True)
class RoadsideActorCriticConfig:
    latent_dimension: int = 1536
    action_dimension: int = 112
    guidance_dimension: int = GUIDANCE_DIMENSION
    hidden_dimensions: tuple[int, ...] = (256, 256)
    actor_learning_rate: float = 3.0e-5
    value_learning_rate: float = 3.0e-5
    entropy_scale: float = 3.0e-4
    slow_value_tau: float = 0.01
    gradient_clip: float = 100.0

    def __post_init__(self) -> None:
        dimensions = (
            self.latent_dimension,
            self.action_dimension,
            self.guidance_dimension,
            *self.hidden_dimensions,
        )
        if min(dimensions) <= 0:
            raise ValueError("Roadside Actor-Critic dimensions must be positive.")
        if min(self.actor_learning_rate, self.value_learning_rate, self.gradient_clip) <= 0.0:
            raise ValueError("Roadside optimizer values must be positive.")
        if not 0.0 <= self.entropy_scale or not 0.0 < self.slow_value_tau <= 1.0:
            raise ValueError("Roadside entropy or slow-value configuration is invalid.")


class RoadsideActorCriticBatch(NamedTuple):
    latent: Any
    guidance: Any
    action_mask: Any
    selected_action: Any
    raw_value_target: Any
    normalized_advantage: Any


def guidance_vector(guidance: VLMGuidance) -> np.ndarray:
    rewards = guidance.reward_multipliers
    return np.asarray(
        [
            guidance.minimum_ttc_delta,
            guidance.minimum_pet_delta,
            guidance.collision_threshold_multiplier,
            guidance.confidence,
            float(rewards.get("throughput", 1.0)),
            float(rewards.get("delay", 1.0)),
            float(rewards.get("safety", 1.0)),
            float(rewards.get("smooth_phase", 1.0)),
        ],
        dtype=np.float32,
    )


def init_actor_critic_params(
    key: Any, config: RoadsideActorCriticConfig, *, jax: Any, jnp: Any
) -> dict[str, Any]:
    actor_key, value_key = jax.random.split(key)
    input_dimension = config.latent_dimension + config.guidance_dimension
    return {
        "actor": _init_mlp(
            actor_key,
            (input_dimension, *config.hidden_dimensions, config.action_dimension),
            final_scale=0.01,
            jax=jax,
            jnp=jnp,
        ),
        "value": _init_mlp(
            value_key,
            (input_dimension, *config.hidden_dimensions, 255),
            final_scale=0.0,
            jax=jax,
            jnp=jnp,
        ),
    }


def actor_critic_outputs(
    params: Mapping[str, Any],
    batch: RoadsideActorCriticBatch,
    support: RoadsideValueSupport,
    *,
    jax: Any,
    jnp: Any,
) -> dict[str, Any]:
    features = jnp.concatenate([batch.latent, batch.guidance], axis=-1)
    actor_logits = _mlp(params["actor"], features, jnp)
    action_mask = jnp.asarray(batch.action_mask, dtype=bool)
    legal_count = action_mask.sum(-1)
    masked_logits = jnp.where(action_mask, actor_logits, -1.0e30)
    probabilities = jax.nn.softmax(masked_logits, axis=-1)
    probabilities = jnp.where(action_mask, probabilities, 0.0)
    probabilities = probabilities / jnp.maximum(probabilities.sum(-1, keepdims=True), 1.0e-8)
    value_logits = _mlp(params["value"], features, jnp)
    value_distribution = _official_twohot(value_logits, support, jnp)
    return {
        "actor_logits": actor_logits,
        "masked_actor_logits": masked_logits,
        "action_probability": probabilities,
        "value_logits": value_logits,
        "raw_value_prediction": value_distribution.pred(),
        "legal_action_count": legal_count,
    }


class RoadsideActorCriticTrainer:
    def __init__(
        self,
        config: RoadsideActorCriticConfig,
        support: RoadsideValueSupport,
        *,
        phase_ids: Sequence[str],
        seed: int = 0,
    ) -> None:
        import jax
        import jax.numpy as jnp
        import optax

        if len(phase_ids) != config.action_dimension or len(set(phase_ids)) != len(phase_ids):
            raise ValueError("Roadside phase IDs do not match Actor action dimension.")
        if support.bins != 255:
            raise ValueError("Roadside official-compatible Value head requires 255 bins.")
        self.jax, self.jnp, self.optax = jax, jnp, optax
        self.config, self.support = config, support
        self.phase_ids = tuple(phase_ids)
        self.phase_ids_sha256 = hashlib.sha256("\n".join(self.phase_ids).encode("utf-8")).hexdigest()
        self.rng = jax.random.PRNGKey(seed)
        self.rng, init_key = jax.random.split(self.rng)
        params = init_actor_critic_params(init_key, config, jax=jax, jnp=jnp)
        self.actor_params = params["actor"]
        self.value_params = params["value"]
        self.slow_value_params = jax.tree.map(lambda value: value.copy(), self.value_params)
        self.actor_optimizer = optax.chain(
            optax.clip_by_global_norm(config.gradient_clip), optax.adam(config.actor_learning_rate)
        )
        self.value_optimizer = optax.chain(
            optax.clip_by_global_norm(config.gradient_clip), optax.adam(config.value_learning_rate)
        )
        self.actor_optimizer_state = self.actor_optimizer.init(self.actor_params)
        self.value_optimizer_state = self.value_optimizer.init(self.value_params)
        self.global_step = 0
        self._update = jax.jit(self._build_update())

    def _build_update(self):
        jax, jnp, optax = self.jax, self.jnp, self.optax
        config, support = self.config, self.support
        actor_optimizer, value_optimizer = self.actor_optimizer, self.value_optimizer

        def actor_loss(actor_params: Any, value_params: Any, batch: RoadsideActorCriticBatch):
            outputs = actor_critic_outputs(
                {"actor": actor_params, "value": value_params}, batch, support, jax=jax, jnp=jnp
            )
            selected = jnp.asarray(batch.selected_action, dtype=jnp.float32)
            log_probability = (jax.nn.log_softmax(outputs["masked_actor_logits"], -1) * selected).sum(-1)
            entropy = -(outputs["action_probability"] * jnp.log(jnp.maximum(outputs["action_probability"], 1e-8))).sum(-1)
            advantage = jax.lax.stop_gradient(jnp.asarray(batch.normalized_advantage, jnp.float32))
            loss = -(log_probability * advantage + config.entropy_scale * entropy).mean()
            return loss, (outputs, entropy.mean())

        def value_loss(value_params: Any, actor_params: Any, batch: RoadsideActorCriticBatch):
            outputs = actor_critic_outputs(
                {"actor": actor_params, "value": value_params}, batch, support, jax=jax, jnp=jnp
            )
            distribution = _official_twohot(outputs["value_logits"], support, jnp)
            target = jax.lax.stop_gradient(jnp.asarray(batch.raw_value_target, jnp.float32))
            loss = distribution.loss(target).mean()
            return loss, outputs

        def update(
            actor_params: Any,
            value_params: Any,
            slow_value_params: Any,
            actor_optimizer_state: Any,
            value_optimizer_state: Any,
            batch: RoadsideActorCriticBatch,
        ):
            (actor_loss_value, (actor_outputs, entropy)), actor_gradients = jax.value_and_grad(
                actor_loss, has_aux=True
            )(actor_params, value_params, batch)
            (value_loss_value, value_outputs), value_gradients = jax.value_and_grad(
                value_loss, has_aux=True
            )(value_params, actor_params, batch)
            actor_updates, actor_optimizer_state = actor_optimizer.update(
                actor_gradients, actor_optimizer_state, actor_params
            )
            value_updates, value_optimizer_state = value_optimizer.update(
                value_gradients, value_optimizer_state, value_params
            )
            actor_params = optax.apply_updates(actor_params, actor_updates)
            value_params = optax.apply_updates(value_params, value_updates)
            slow_value_params = jax.tree.map(
                lambda slow, online: (1.0 - config.slow_value_tau) * slow
                + config.slow_value_tau * online,
                slow_value_params,
                value_params,
            )
            illegal_probability = (
                actor_outputs["action_probability"] * (1.0 - batch.action_mask)
            ).sum()
            metrics = {
                "actor_loss": actor_loss_value,
                "value_distribution_loss": value_loss_value,
                "actor_entropy": entropy,
                "actor_gradient_norm": optax.tree.norm(actor_gradients),
                "value_gradient_norm": optax.tree.norm(value_gradients),
                "actor_update_norm": optax.tree.norm(actor_updates),
                "value_update_norm": optax.tree.norm(value_updates),
                "raw_value_mae": jnp.abs(
                    value_outputs["raw_value_prediction"] - batch.raw_value_target
                ).mean(),
                "illegal_action_probability": illegal_probability,
                "no_legal_action_count": (actor_outputs["legal_action_count"] == 0).sum(),
            }
            return (
                actor_params,
                value_params,
                slow_value_params,
                actor_optimizer_state,
                value_optimizer_state,
                metrics,
            )

        return update

    def update(self, batch: RoadsideActorCriticBatch) -> dict[str, float]:
        device_batch = self._device_batch(batch)
        if np.any(np.asarray(batch.action_mask).sum(-1) == 0):
            raise ValueError("Every Roadside Actor state requires at least one legal phase.")
        if np.any(np.asarray(batch.selected_action) * (1.0 - np.asarray(batch.action_mask))):
            raise ValueError("Roadside behavior action is illegal under its action mask.")
        (
            self.actor_params,
            self.value_params,
            self.slow_value_params,
            self.actor_optimizer_state,
            self.value_optimizer_state,
            metrics,
        ) = self._update(
            self.actor_params,
            self.value_params,
            self.slow_value_params,
            self.actor_optimizer_state,
            self.value_optimizer_state,
            device_batch,
        )
        self.global_step += 1
        host = self.jax.device_get(metrics)
        result = {key: float(np.asarray(value)) for key, value in host.items()}
        if not all(math.isfinite(value) for value in result.values()):
            raise RuntimeError("Roadside Actor-Critic update produced NaN or Inf.")
        return result

    def outputs(self, batch: RoadsideActorCriticBatch) -> dict[str, np.ndarray]:
        output = actor_critic_outputs(
            {"actor": self.actor_params, "value": self.value_params},
            self._device_batch(batch),
            self.support,
            jax=self.jax,
            jnp=self.jnp,
        )
        return {key: np.asarray(self.jax.device_get(value)) for key, value in output.items()}

    def evaluate(self, batch: RoadsideActorCriticBatch) -> dict[str, float]:
        device_batch = self._device_batch(batch)
        output = actor_critic_outputs(
            {"actor": self.actor_params, "value": self.value_params},
            device_batch,
            self.support,
            jax=self.jax,
            jnp=self.jnp,
        )
        distribution = _official_twohot(output["value_logits"], self.support, self.jnp)
        target = device_batch.raw_value_target
        probability = output["action_probability"]
        entropy = -(probability * self.jnp.log(self.jnp.maximum(probability, 1e-8))).sum(-1)
        metrics = {
            "value_distribution_loss": distribution.loss(target).mean(),
            "raw_value_mae": self.jnp.abs(output["raw_value_prediction"] - target).mean(),
            "raw_value_prediction_mean": output["raw_value_prediction"].mean(),
            "actor_entropy": entropy.mean(),
            "illegal_action_probability": (probability * (1.0 - device_batch.action_mask)).sum(),
        }
        return {
            key: float(np.asarray(value))
            for key, value in self.jax.device_get(metrics).items()
        }

    def parameter_count(self) -> dict[str, int]:
        def count(tree: Any) -> int:
            return int(
                sum(np.asarray(value).size for value in self.jax.tree.leaves(tree))
            )

        return {
            "actor": count(self.actor_params),
            "online_value": count(self.value_params),
            "slow_value": count(self.slow_value_params),
            "total_trainable": count(self.actor_params) + count(self.value_params),
        }

    def save_checkpoint(self, directory: Path, *, dependencies: Mapping[str, str]) -> dict[str, Any]:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": CHECKPOINT_SCHEMA,
            "config": asdict(self.config),
            "support": asdict(self.support),
            "phase_ids": self.phase_ids,
            "phase_ids_sha256": self.phase_ids_sha256,
            "actor_params": self.jax.device_get(self.actor_params),
            "value_params": self.jax.device_get(self.value_params),
            "slow_value_params": self.jax.device_get(self.slow_value_params),
            "actor_optimizer_state": self.jax.device_get(self.actor_optimizer_state),
            "value_optimizer_state": self.jax.device_get(self.value_optimizer_state),
            "rng": self.jax.device_get(self.rng),
            "global_step": self.global_step,
            "dependencies": dict(dependencies),
        }
        checkpoint = directory / "checkpoint.pkl"
        with checkpoint.open("wb") as handle:
            pickle.dump(payload, handle)
        manifest = {
            "schema_version": CHECKPOINT_SCHEMA,
            "checkpoint_sha256": _sha256(checkpoint),
            "global_step": self.global_step,
            "support": asdict(self.support),
            "phase_ids_sha256": self.phase_ids_sha256,
            "dependencies": dict(dependencies),
            "contains_actor_optimizer": True,
            "contains_value_optimizer": True,
            "contains_slow_value": True,
            "contains_rng": True,
            "approved_for_control": False,
        }
        (directory / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        return manifest

    @classmethod
    def restore(
        cls,
        directory: Path,
        *,
        expected_support: RoadsideValueSupport,
        expected_phase_ids: Sequence[str],
    ) -> "RoadsideActorCriticTrainer":
        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        checkpoint = directory / "checkpoint.pkl"
        if manifest.get("schema_version") != CHECKPOINT_SCHEMA or _sha256(checkpoint) != manifest.get("checkpoint_sha256"):
            raise ValueError("Roadside Actor-Critic checkpoint schema or hash mismatch.")
        with checkpoint.open("rb") as handle:
            payload = pickle.load(handle)
        if payload.get("support") != asdict(expected_support):
            raise ValueError("Roadside value support metadata mismatch.")
        if tuple(payload.get("phase_ids", ())) != tuple(expected_phase_ids):
            raise ValueError("Roadside phase action semantics mismatch.")
        config_data = dict(payload["config"])
        config_data["hidden_dimensions"] = tuple(config_data["hidden_dimensions"])
        trainer = cls(
            RoadsideActorCriticConfig(**config_data),
            expected_support,
            phase_ids=expected_phase_ids,
        )
        for name in (
            "actor_params",
            "value_params",
            "slow_value_params",
            "actor_optimizer_state",
            "value_optimizer_state",
            "rng",
        ):
            setattr(trainer, name, trainer.jax.tree.map(trainer.jnp.asarray, payload[name]))
        trainer.global_step = int(payload["global_step"])
        return trainer

    def _device_batch(self, batch: RoadsideActorCriticBatch) -> RoadsideActorCriticBatch:
        return RoadsideActorCriticBatch(
            *(self.jnp.asarray(value, dtype=self.jnp.float32) for value in batch)
        )


class JAXRoadsidePhasePolicy:
    def __init__(self, trainer: RoadsideActorCriticTrainer, checkpoint_dir: Path) -> None:
        self.trainer = trainer
        self.checkpoint_id = _sha256(Path(checkpoint_dir) / "checkpoint.pkl")
        manifest = json.loads((Path(checkpoint_dir) / "manifest.json").read_text(encoding="utf-8"))
        self.control_approved = bool(manifest.get("approved_for_control", False))
        self.phase_index = {phase_id: index for index, phase_id in enumerate(trainer.phase_ids)}

    def phase_scores(
        self,
        *,
        rssm_latent: np.ndarray,
        candidates: Sequence[Any],
        guidance: VLMGuidance,
    ) -> Mapping[str, float]:
        mask = np.zeros((1, self.trainer.config.action_dimension), dtype=np.float32)
        for candidate in candidates:
            if candidate.phase_id not in self.phase_index:
                raise ValueError(f"Unknown Roadside phase ID: {candidate.phase_id}")
            mask[0, self.phase_index[candidate.phase_id]] = 1.0
        placeholder = np.zeros_like(mask)
        placeholder[0, int(np.argmax(mask[0]))] = 1.0
        batch = RoadsideActorCriticBatch(
            np.asarray(rssm_latent, np.float32).reshape(1, -1),
            guidance_vector(guidance).reshape(1, -1),
            mask,
            placeholder,
            np.zeros((1,), np.float32),
            np.zeros((1,), np.float32),
        )
        logits = self.trainer.outputs(batch)["actor_logits"][0]
        return {candidate.phase_id: float(logits[self.phase_index[candidate.phase_id]]) for candidate in candidates}


def _init_mlp(
    key: Any,
    dimensions: Sequence[int],
    *,
    final_scale: float,
    jax: Any,
    jnp: Any,
) -> tuple[dict[str, Any], ...]:
    keys = jax.random.split(key, len(dimensions) - 1)
    layers = []
    for index, (layer_key, input_dimension, output_dimension) in enumerate(
        zip(keys, dimensions[:-1], dimensions[1:])
    ):
        scale = final_scale if index == len(dimensions) - 2 else math.sqrt(2.0 / input_dimension)
        layers.append(
            {
                "weight": jax.random.normal(
                    layer_key, (input_dimension, output_dimension), dtype=jnp.float32
                ) * scale,
                "bias": jnp.zeros((output_dimension,), dtype=jnp.float32),
            }
        )
    return tuple(layers)


def _mlp(params: Sequence[Mapping[str, Any]], features: Any, jnp: Any) -> Any:
    output = features
    for index, layer in enumerate(params):
        output = output @ layer["weight"] + layer["bias"]
        if index < len(params) - 1:
            output = output * jax_nn_sigmoid(output, jnp)
    return output


def jax_nn_sigmoid(value: Any, jnp: Any) -> Any:
    return jnp.reciprocal(1.0 + jnp.exp(-value))


def _official_twohot(logits: Any, support: RoadsideValueSupport, jnp: Any) -> Any:
    project_root = Path(__file__).resolve().parents[3]
    dreamer_root = project_root / "third_party" / "dreamerv3"
    if str(dreamer_root) not in sys.path:
        sys.path.insert(0, str(dreamer_root))
    from embodied.jax.outs import TwoHot

    bins = jnp.asarray(support.raw_bins(), dtype=jnp.float32)
    return TwoHot(logits, bins)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
