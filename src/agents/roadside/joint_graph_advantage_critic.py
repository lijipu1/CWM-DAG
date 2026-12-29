from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import pickle
from typing import Any, Mapping, NamedTuple

import numpy as np

from src.agents.roadside.actor_critic import _init_mlp, _mlp
from src.control.joint_graph_schedule_features import (
    JOINT_GRAPH_SCHEDULE_CONTEXT_DIMENSION,
    JOINT_GRAPH_SCHEDULE_NODE_DIMENSION,
)


JOINT_GRAPH_ADVANTAGE_CRITIC_SCHEMA = "roadside_joint_graph_advantage_twin_q_v4"
JOINT_GRAPH_EDGE_SUMMARY_DIMENSION = 8


@dataclass(frozen=True)
class JointGraphAdvantageCriticConfig:
    node_input_dimension: int
    latent_dimension: int
    global_dimension: int = 80
    guidance_dimension: int = 8
    node_hidden_dimension: int = 64
    message_passing_layers: int = 2
    head_hidden_dimensions: tuple[int, ...] = (64, 32)
    learning_rate: float = 1.0e-4
    gradient_clip: float = 20.0
    utility_huber_delta: float = 1.0
    regression_loss_weight: float = 1.0
    ranking_loss_weight: float = 1.0
    ranking_temperature: float = 0.5
    l2_regularization: float = 1.0e-4

    def __post_init__(self) -> None:
        dimensions = (
            self.node_input_dimension,
            self.guidance_dimension,
            self.global_dimension,
            self.node_hidden_dimension,
            self.message_passing_layers,
            *self.head_hidden_dimensions,
        )
        if min(dimensions) <= 0 or self.latent_dimension < 0:
            raise ValueError("Graph advantage Critic dimensions are invalid.")
        positive = (
            self.learning_rate,
            self.gradient_clip,
            self.utility_huber_delta,
            self.regression_loss_weight,
            self.ranking_loss_weight,
            self.ranking_temperature,
        )
        if min(positive) <= 0.0 or self.l2_regularization < 0.0:
            raise ValueError("Graph advantage Critic optimizer values are invalid.")


class JointGraphAdvantageInputs(NamedTuple):
    base_node: Any
    candidate_node: Any
    agent_mask: Any
    collision_pair_mask: Any
    request_mask: Any
    global_context: Any
    latent: Any
    guidance: Any


class JointGraphAdvantageBatch(NamedTuple):
    base_node: Any
    candidate_node: Any
    agent_mask: Any
    collision_pair_mask: Any
    request_mask: Any
    global_context: Any
    latent: Any
    guidance: Any
    normalized_advantage: Any
    sample_weight: Any
    bootstrap_weight: Any
    pair_left_index: Any
    pair_right_index: Any
    pair_preference: Any
    pair_weight: Any


def build_joint_graph_advantage_inputs(
    *,
    base_agent_observation: np.ndarray,
    base_agent_condition: np.ndarray,
    candidate_agent_condition: np.ndarray,
    agent_mask: np.ndarray,
    collision_pair_mask: np.ndarray,
    request_mask: np.ndarray,
    candidate_schedule_node: np.ndarray,
    candidate_schedule_context: np.ndarray,
    global_context: np.ndarray,
    latent: np.ndarray,
    guidance: np.ndarray,
    preprocessing: Mapping[str, Any],
    base_trajectory_rollout_node: np.ndarray | None = None,
    candidate_trajectory_rollout_node: np.ndarray | None = None,
) -> JointGraphAdvantageInputs:
    """Build the identical Actor-anchored graph inputs offline and online."""

    candidate = np.asarray(candidate_agent_condition, np.float32)
    if candidate.ndim != 3 or candidate.shape[1:] != (64, 27):
        raise ValueError("Candidate graph condition must have shape [batch, 64, 27].")
    batch_size = len(candidate)

    def repeated(value: np.ndarray, shape: tuple[int, ...], name: str) -> np.ndarray:
        array = np.asarray(value, np.float32)
        if array.shape == shape:
            array = np.broadcast_to(array[None], (batch_size, *shape))
        if array.shape != (batch_size, *shape):
            raise ValueError(
                f"Graph {name} has shape {array.shape}, expected "
                f"{(batch_size, *shape)}."
            )
        return array

    observation = repeated(base_agent_observation, (64, 22), "observation")
    base_condition = repeated(base_agent_condition, (64, 27), "base condition")
    mask = repeated(agent_mask, (64,), "agent mask")
    pair_mask = repeated(collision_pair_mask, (64, 64), "collision mask")
    requests = repeated(request_mask, (32,), "request mask")
    schedule_node = repeated(
        candidate_schedule_node,
        (64, JOINT_GRAPH_SCHEDULE_NODE_DIMENSION),
        "schedule node condition",
    )
    schedule_context = repeated(
        candidate_schedule_context,
        (JOINT_GRAPH_SCHEDULE_CONTEXT_DIMENSION,),
        "schedule context condition",
    )
    schedule_context_by_node = np.repeat(schedule_context[:, None, :], 64, axis=1)
    global_dimension = len(np.asarray(preprocessing["global_mean"]))
    global_array = repeated(global_context, (global_dimension,), "global context")
    latent_array = np.asarray(latent, np.float32)
    guidance_array = np.asarray(guidance, np.float32)
    if latent_array.ndim != 2 or len(latent_array) != batch_size:
        raise ValueError("Graph latent must have shape [batch, latent_dimension].")
    if guidance_array.shape != (batch_size, 8):
        raise ValueError("Graph guidance must have shape [batch, 8].")

    delta = candidate - base_condition
    base_schedule_node = np.zeros_like(schedule_node)
    base_edge = joint_graph_edge_summary_features(
        agent_observation=observation,
        agent_condition=base_condition,
        agent_mask=mask,
        collision_pair_mask=pair_mask,
        schedule_node=base_schedule_node,
    )
    candidate_edge = joint_graph_edge_summary_features(
        agent_observation=observation,
        agent_condition=candidate,
        agent_mask=mask,
        collision_pair_mask=pair_mask,
        schedule_node=schedule_node,
    )
    base_parts = [
        observation,
        base_condition,
        np.zeros_like(delta),
        np.zeros_like(schedule_node),
        np.zeros_like(schedule_context_by_node),
        base_edge,
    ]
    candidate_parts = [
        observation,
        base_condition,
        delta,
        schedule_node,
        schedule_context_by_node,
        candidate_edge,
    ]
    rollout_dimension = int(preprocessing.get("trajectory_rollout_node_dimension", 0))
    if rollout_dimension:
        if (
            base_trajectory_rollout_node is None
            or candidate_trajectory_rollout_node is None
        ):
            raise ValueError("Graph Critic requires trajectory rollout features.")
        base_rollout = repeated(
            base_trajectory_rollout_node,
            (64, rollout_dimension),
            "base trajectory rollout",
        )
        candidate_rollout = repeated(
            candidate_trajectory_rollout_node,
            (64, rollout_dimension),
            "candidate trajectory rollout",
        )
        base_parts.extend((base_rollout, np.zeros_like(base_rollout)))
        candidate_parts.extend((base_rollout, candidate_rollout - base_rollout))
    elif (
        base_trajectory_rollout_node is not None
        or candidate_trajectory_rollout_node is not None
    ):
        raise ValueError("Graph Critic preprocessing excludes rollout features.")
    base_node = np.concatenate(base_parts, axis=-1)
    candidate_node = np.concatenate(candidate_parts, axis=-1)
    mean = np.asarray(preprocessing["node_mean"], np.float32)
    scale = np.asarray(preprocessing["node_scale"], np.float32)
    clip = float(preprocessing["standardized_feature_clip"])
    base_node = np.clip((base_node - mean) / scale, -clip, clip)
    candidate_node = np.clip((candidate_node - mean) / scale, -clip, clip)
    projected_latent = (
        (latent_array - np.asarray(preprocessing["latent_mean"], np.float32))
        / np.asarray(preprocessing["latent_scale"], np.float32)
    ) @ np.asarray(preprocessing["latent_components"], np.float32).T
    standardized_guidance = (
        guidance_array - np.asarray(preprocessing["guidance_mean"], np.float32)
    ) / np.asarray(preprocessing["guidance_scale"], np.float32)
    standardized_guidance = np.clip(standardized_guidance, -clip, clip)
    standardized_global = (
        global_array - np.asarray(preprocessing["global_mean"], np.float32)
    ) / np.asarray(preprocessing["global_scale"], np.float32)
    standardized_global = np.clip(standardized_global, -clip, clip)
    return JointGraphAdvantageInputs(
        np.asarray(base_node, np.float32),
        np.asarray(candidate_node, np.float32),
        np.asarray(mask, np.float32),
        np.asarray(pair_mask, np.float32),
        np.asarray(requests, np.float32),
        np.asarray(standardized_global, np.float32),
        np.asarray(projected_latent, np.float32),
        np.asarray(standardized_guidance, np.float32),
    )


def joint_graph_edge_summary_features(
    *,
    agent_observation: np.ndarray,
    agent_condition: np.ndarray,
    agent_mask: np.ndarray,
    collision_pair_mask: np.ndarray,
    schedule_node: np.ndarray,
) -> np.ndarray:
    """Summarize candidate time geometry over each node's conflict edges."""

    observation = np.asarray(agent_observation, np.float32)
    condition = np.asarray(agent_condition, np.float32)
    mask = np.asarray(agent_mask, np.float32)
    adjacency = np.asarray(collision_pair_mask, np.float32)
    schedule = np.asarray(schedule_node, np.float32)
    count = len(condition)
    expected = (
        (count, 64, 22),
        (count, 64, 27),
        (count, 64),
        (count, 64, 64),
        (count, 64, JOINT_GRAPH_SCHEDULE_NODE_DIMENSION),
    )
    if any(
        value.shape != shape
        for value, shape in zip(
            (observation, condition, mask, adjacency, schedule),
            expected,
            strict=True,
        )
    ):
        raise ValueError("Graph edge-summary inputs have incompatible shapes.")
    adjacency = adjacency * mask[:, :, None] * mask[:, None, :]
    degree = adjacency.sum(axis=-1)
    denominator = np.maximum(degree, 1.0)
    planned = condition[..., 19] > 0.5
    entry = np.where(planned, condition[..., 20], observation[..., 19])
    exit_time = np.where(
        planned,
        condition[..., 21],
        np.clip(entry + 0.15, 0.0, 1.25),
    )
    entry_gap = np.abs(entry[:, :, None] - entry[:, None, :])
    clearance = np.maximum(entry[:, :, None], entry[:, None, :]) - np.minimum(
        exit_time[:, :, None], exit_time[:, None, :]
    )

    def edge_mean(value: np.ndarray) -> np.ndarray:
        return (value * adjacency).sum(axis=-1) / denominator

    def edge_minimum(value: np.ndarray) -> np.ndarray:
        selected = np.where(adjacency > 0.5, value, np.inf)
        result = selected.min(axis=-1)
        return np.where(degree > 0.0, result, 0.0)

    earlier_neighbor = entry[:, None, :] + 1.0e-6 < entry[:, :, None]
    committed_neighbor = schedule[:, None, :, 1]
    result = np.stack(
        (
            degree / 63.0,
            edge_minimum(entry_gap),
            edge_mean(entry_gap),
            edge_minimum(clearance),
            edge_mean(clearance),
            edge_mean((clearance < 0.0).astype(np.float32)),
            edge_mean(earlier_neighbor.astype(np.float32)),
            edge_mean(committed_neighbor),
        ),
        axis=-1,
    ).astype(np.float32)
    if result.shape != (count, 64, JOINT_GRAPH_EDGE_SUMMARY_DIMENSION) or not (
        np.isfinite(result).all()
    ):
        raise ValueError("Graph edge-summary features are invalid.")
    return result


def init_joint_graph_advantage_params(
    key: Any,
    config: JointGraphAdvantageCriticConfig,
    *,
    jax: Any,
    jnp: Any,
) -> dict[str, Any]:
    first_key, second_key = jax.random.split(key)
    return {
        "q1": _init_graph_head(first_key, config, jax=jax, jnp=jnp),
        "q2": _init_graph_head(second_key, config, jax=jax, jnp=jnp),
    }


def _init_graph_head(
    key: Any,
    config: JointGraphAdvantageCriticConfig,
    *,
    jax: Any,
    jnp: Any,
) -> dict[str, Any]:
    keys = jax.random.split(key, 2 + config.message_passing_layers)
    hidden = config.node_hidden_dimension
    readout_dimension = (
        5 * hidden
        + 4
        + config.global_dimension
        + config.latent_dimension
        + config.guidance_dimension
    )
    return {
        "node_encoder": _init_mlp(
            keys[0],
            (config.node_input_dimension, hidden, hidden),
            final_scale=1.0,
            jax=jax,
            jnp=jnp,
        ),
        "messages": tuple(
            _init_mlp(
                keys[index + 1],
                (3 * hidden, hidden),
                final_scale=1.0,
                jax=jax,
                jnp=jnp,
            )
            for index in range(config.message_passing_layers)
        ),
        "head": _init_mlp(
            keys[-1],
            (readout_dimension, *config.head_hidden_dimensions, 1),
            final_scale=0.01,
            jax=jax,
            jnp=jnp,
        ),
    }


def joint_graph_advantage_outputs(
    params: Mapping[str, Any],
    inputs: JointGraphAdvantageInputs,
    *,
    jnp: Any,
) -> dict[str, Any]:
    first = _graph_advantage(params["q1"], inputs, jnp=jnp)
    second = _graph_advantage(params["q2"], inputs, jnp=jnp)
    return {"normalized_q1": first, "normalized_q2": second}


def _graph_advantage(
    params: Mapping[str, Any],
    inputs: JointGraphAdvantageInputs,
    *,
    jnp: Any,
) -> Any:
    base_score = _graph_score(
        params,
        node=inputs.base_node,
        inputs=inputs,
        jnp=jnp,
    )
    candidate_score = _graph_score(
        params,
        node=inputs.candidate_node,
        inputs=inputs,
        jnp=jnp,
    )
    return candidate_score - base_score


def _graph_score(
    params: Mapping[str, Any],
    *,
    node: Any,
    inputs: JointGraphAdvantageInputs,
    jnp: Any,
) -> Any:
    mask = inputs.agent_mask[..., None]
    hidden = _mlp(params["node_encoder"], node, jnp) * mask
    adjacency = inputs.collision_pair_mask * inputs.agent_mask[:, :, None]
    adjacency = adjacency * inputs.agent_mask[:, None, :]
    degree = jnp.maximum(adjacency.sum(axis=-1, keepdims=True), 1.0)
    for message in params["messages"]:
        neighbor = jnp.einsum("bij,bjh->bih", adjacency, hidden) / degree
        pooled = _masked_mean(hidden, inputs.agent_mask, jnp=jnp)
        pooled = jnp.broadcast_to(pooled[:, None, :], hidden.shape)
        update = _mlp(
            message,
            jnp.concatenate((hidden, neighbor, pooled), axis=-1),
            jnp,
        )
        hidden = (hidden + jnp.tanh(update)) * mask

    is_icv = jnp.concatenate((jnp.ones(32, jnp.float32), jnp.zeros(32, jnp.float32)))[
        None, :
    ]
    icv_mask = inputs.agent_mask * is_icv
    request_padding = jnp.pad(inputs.request_mask, ((0, 0), (0, 32)))
    requested = icv_mask * request_padding
    hdv_mask = inputs.agent_mask * (1.0 - is_icv)
    readout = jnp.concatenate(
        (
            _masked_mean(hidden, requested, jnp=jnp),
            _masked_max(hidden, requested, jnp=jnp),
            _masked_mean(hidden, hdv_mask, jnp=jnp),
            _masked_max(hidden, hdv_mask, jnp=jnp),
            _masked_mean(hidden, inputs.agent_mask, jnp=jnp),
            requested.sum(axis=-1, keepdims=True) / 32.0,
            hdv_mask.sum(axis=-1, keepdims=True) / 32.0,
            adjacency.sum(axis=(1, 2), keepdims=False)[:, None] / (64.0 * 63.0),
            (degree[..., 0] > 1.0).sum(axis=-1, keepdims=True) / 64.0,
            inputs.global_context,
            inputs.latent,
            inputs.guidance,
        ),
        axis=-1,
    )
    return _mlp(params["head"], readout, jnp)[:, 0]


def _masked_mean(value: Any, mask: Any, *, jnp: Any) -> Any:
    weight = mask[..., None]
    return (value * weight).sum(axis=1) / jnp.maximum(weight.sum(axis=1), 1.0)


def _masked_max(value: Any, mask: Any, *, jnp: Any) -> Any:
    selected = jnp.where(mask[..., None] > 0.5, value, -1.0e9)
    maximum = selected.max(axis=1)
    return jnp.where(mask.sum(axis=1, keepdims=True) > 0.0, maximum, 0.0)


class JointGraphAdvantageCriticTrainer:
    def __init__(
        self,
        config: JointGraphAdvantageCriticConfig,
        *,
        seed: int = 0,
    ) -> None:
        import jax
        import jax.numpy as jnp
        import optax

        self.jax, self.jnp, self.optax = jax, jnp, optax
        self.config = config
        self.rng = jax.random.PRNGKey(seed)
        self.rng, init_key = jax.random.split(self.rng)
        self.params = init_joint_graph_advantage_params(
            init_key, config, jax=jax, jnp=jnp
        )
        self.optimizer = optax.chain(
            optax.clip_by_global_norm(config.gradient_clip),
            optax.adam(config.learning_rate),
        )
        self.optimizer_state = self.optimizer.init(self.params)
        self.global_step = 0
        self.preprocessing: dict[str, Any] = {}
        self._update = jax.jit(self._build_update())

    def _build_update(self):
        jax, jnp, optax = self.jax, self.jnp, self.optax
        config, optimizer = self.config, self.optimizer

        def head_loss(head: Any, batch: JointGraphAdvantageBatch, column: int):
            inputs = JointGraphAdvantageInputs(*batch[:8])
            value = _graph_advantage(head, inputs, jnp=jnp)
            bootstrap = batch.bootstrap_weight[:, column]
            weight = batch.sample_weight * bootstrap
            regression = optax.huber_loss(
                value - batch.normalized_advantage,
                delta=config.utility_huber_delta,
            )
            regression_loss = (regression * weight).sum() / jnp.maximum(
                weight.sum(), 1.0
            )
            signed = batch.pair_preference * (
                value[batch.pair_left_index] - value[batch.pair_right_index]
            )
            ranking = jax.nn.softplus(-signed / config.ranking_temperature)
            ranking_loss = (ranking * batch.pair_weight).sum() / jnp.maximum(
                batch.pair_weight.sum(), 1.0
            )
            l2 = sum(
                (jnp.square(item).sum() for item in jax.tree.leaves(head)),
                start=jnp.asarray(0.0, jnp.float32),
            )
            loss = (
                config.regression_loss_weight * regression_loss
                + config.ranking_loss_weight * ranking_loss
                + config.l2_regularization * l2
            )
            return loss, (value, regression_loss, ranking_loss)

        def loss_fn(params: Mapping[str, Any], batch: JointGraphAdvantageBatch):
            first_loss, first = head_loss(params["q1"], batch, 0)
            second_loss, second = head_loss(params["q2"], batch, 1)
            loss = 0.5 * (first_loss + second_loss)
            minimum = jnp.minimum(first[0], second[0])
            pair_margin = batch.pair_preference * (
                minimum[batch.pair_left_index] - minimum[batch.pair_right_index]
            )
            return loss, {
                "loss": loss,
                "q1_regression_loss": first[1],
                "q2_regression_loss": second[1],
                "q1_ranking_loss": first[2],
                "q2_ranking_loss": second[2],
                "normalized_q_mae": jnp.abs(
                    minimum - batch.normalized_advantage
                ).mean(),
                "pairwise_accuracy": jnp.mean(pair_margin > 0.0),
                "mean_twin_disagreement": jnp.abs(first[0] - second[0]).mean(),
            }

        def update(params: Any, optimizer_state: Any, batch: Any):
            (_, metrics), gradients = jax.value_and_grad(loss_fn, has_aux=True)(
                params, batch
            )
            updates, optimizer_state = optimizer.update(
                gradients, optimizer_state, params
            )
            params = optax.apply_updates(params, updates)
            metrics = dict(metrics)
            metrics["gradient_norm"] = optax.tree.norm(gradients)
            metrics["update_norm"] = optax.tree.norm(updates)
            return params, optimizer_state, metrics

        return update

    def update(self, batch: JointGraphAdvantageBatch) -> dict[str, float]:
        self._validate_batch(batch)
        device = JointGraphAdvantageBatch(
            *(
                self.jnp.asarray(value, self.jnp.int32)
                if index in (11, 12)
                else self.jnp.asarray(value, self.jnp.float32)
                for index, value in enumerate(batch)
            )
        )
        self.params, self.optimizer_state, metrics = self._update(
            self.params, self.optimizer_state, device
        )
        self.global_step += 1
        result = {
            key: float(np.asarray(value))
            for key, value in self.jax.device_get(metrics).items()
        }
        if not all(math.isfinite(value) for value in result.values()):
            raise RuntimeError("Graph advantage Critic produced NaN or Inf.")
        return result

    def outputs(self, inputs: JointGraphAdvantageInputs) -> dict[str, np.ndarray]:
        self._validate_inputs(inputs)
        device = JointGraphAdvantageInputs(
            *(self.jnp.asarray(value, self.jnp.float32) for value in inputs)
        )
        output = joint_graph_advantage_outputs(self.params, device, jnp=self.jnp)
        return {
            key: np.asarray(self.jax.device_get(value)) for key, value in output.items()
        }

    def save_checkpoint(
        self,
        directory: Path,
        *,
        dependencies: Mapping[str, str],
        preprocessing: Mapping[str, Any],
    ) -> dict[str, Any]:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.preprocessing = {
            key: np.asarray(value) if isinstance(value, np.ndarray) else value
            for key, value in preprocessing.items()
        }
        checkpoint = directory / "checkpoint.pkl"
        with checkpoint.open("wb") as handle:
            pickle.dump(
                {
                    "schema_version": JOINT_GRAPH_ADVANTAGE_CRITIC_SCHEMA,
                    "config": asdict(self.config),
                    "params": self.jax.device_get(self.params),
                    "optimizer_state": self.jax.device_get(self.optimizer_state),
                    "rng": self.jax.device_get(self.rng),
                    "global_step": self.global_step,
                    "dependencies": dict(dependencies),
                    "preprocessing": self.preprocessing,
                },
                handle,
            )
        manifest = {
            "schema_version": JOINT_GRAPH_ADVANTAGE_CRITIC_SCHEMA,
            "checkpoint_sha256": _sha256(checkpoint),
            "global_step": self.global_step,
            "config": asdict(self.config),
            "dependencies": dict(dependencies),
            "approved_for_actor_improvement": False,
            "approved_for_control": False,
        }
        (directory / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        return manifest

    @classmethod
    def restore(cls, directory: Path) -> "JointGraphAdvantageCriticTrainer":
        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        checkpoint = directory / "checkpoint.pkl"
        if manifest.get(
            "schema_version"
        ) != JOINT_GRAPH_ADVANTAGE_CRITIC_SCHEMA or _sha256(checkpoint) != manifest.get(
            "checkpoint_sha256"
        ):
            raise ValueError("Graph advantage Critic schema or hash mismatch.")
        with checkpoint.open("rb") as handle:
            payload = pickle.load(handle)
        config = dict(payload["config"])
        config["head_hidden_dimensions"] = tuple(config["head_hidden_dimensions"])
        trainer = cls(JointGraphAdvantageCriticConfig(**config))
        for name in ("params", "optimizer_state", "rng"):
            setattr(
                trainer,
                name,
                trainer.jax.tree.map(trainer.jnp.asarray, payload[name]),
            )
        trainer.global_step = int(payload["global_step"])
        trainer.preprocessing = payload["preprocessing"]
        return trainer

    def _validate_inputs(self, inputs: JointGraphAdvantageInputs) -> None:
        count = len(np.asarray(inputs.base_node))
        expected = (
            (count, 64, self.config.node_input_dimension),
            (count, 64, self.config.node_input_dimension),
            (count, 64),
            (count, 64, 64),
            (count, 32),
            (count, self.config.global_dimension),
            (count, self.config.latent_dimension),
            (count, self.config.guidance_dimension),
        )
        if count == 0 or any(
            np.asarray(value).shape != shape
            for value, shape in zip(inputs, expected, strict=True)
        ):
            raise ValueError("Graph advantage Critic input shape is invalid.")
        if not all(np.isfinite(np.asarray(value)).all() for value in inputs):
            raise ValueError("Graph advantage Critic input contains NaN or Inf.")

    def _validate_batch(self, batch: JointGraphAdvantageBatch) -> None:
        self._validate_inputs(JointGraphAdvantageInputs(*batch[:8]))
        count = len(np.asarray(batch.base_node))
        for value in batch[8:11]:
            if np.asarray(value).shape not in ((count,), (count, 2)):
                raise ValueError("Graph advantage Critic target shape is invalid.")
        pair_count = len(np.asarray(batch.pair_left_index))
        if pair_count == 0 or any(
            np.asarray(value).shape != (pair_count,) for value in batch[11:]
        ):
            raise ValueError("Graph advantage Critic pair shape is invalid.")
        if not all(np.isfinite(np.asarray(value)).all() for value in batch):
            raise ValueError("Graph advantage Critic batch contains NaN or Inf.")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
