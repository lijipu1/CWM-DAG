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


JOINT_COUNTERFACTUAL_CRITIC_SCHEMA = (
    "roadside_joint_counterfactual_twin_q_v2_separate_safety"
)
JOINT_COUNTERFACTUAL_GRAPH_FEATURE_SCHEMA_V1 = (
    "roadside_joint_counterfactual_conflict_graph_summary_v1"
)
JOINT_COUNTERFACTUAL_GRAPH_FEATURE_SCHEMA = (
    "roadside_joint_counterfactual_service_plan_graph_summary_v2"
)
JOINT_COUNTERFACTUAL_ACTOR_ANCHORED_GRAPH_FEATURE_SCHEMA = (
    "roadside_joint_counterfactual_actor_anchored_graph_v3"
)
_GRAPH_ICV_COLUMNS = (2, 3, 17, 18, 19, 20, 21, 22, 23, 24, 25)
_GRAPH_HDV_COLUMNS = (2, 3, 17, 18, 19, 20, 21, 22, 26)
_GRAPH_OBSERVATION_COLUMNS = (12, 13, 14, 15, 16, 19, 20, 21)
_SERVICE_PLAN_INTERACTION_DIMENSION = 44
JOINT_COUNTERFACTUAL_GRAPH_SUMMARY_DIMENSION_V1 = (
    2
    + 4 * len(_GRAPH_OBSERVATION_COLUMNS)
    + 3 * len(_GRAPH_OBSERVATION_COLUMNS)
    + 4 * len(_GRAPH_ICV_COLUMNS)
    + 12
    + 3 * len(_GRAPH_HDV_COLUMNS)
    + 12
    + 7
    + 7
    + 4
    + 8
    + 8
)
JOINT_COUNTERFACTUAL_GRAPH_SUMMARY_DIMENSION = (
    JOINT_COUNTERFACTUAL_GRAPH_SUMMARY_DIMENSION_V1
    + _SERVICE_PLAN_INTERACTION_DIMENSION
)


@dataclass(frozen=True)
class JointCounterfactualCriticConfig:
    feature_dimension: int
    hidden_dimensions: tuple[int, ...] = (256, 128)
    safety_hidden_dimensions: tuple[int, ...] = (64,)
    learning_rate: float = 3.0e-4
    gradient_clip: float = 20.0
    utility_huber_delta: float = 1.0
    regression_loss_weight: float = 1.0
    ranking_loss_weight: float = 1.0
    safety_loss_weight: float = 0.5
    l2_regularization: float = 1.0e-6
    ranking_temperature: float = 0.5

    def __post_init__(self) -> None:
        if (
            min(
                self.feature_dimension,
                *self.hidden_dimensions,
                *self.safety_hidden_dimensions,
            )
            <= 0
        ):
            raise ValueError("Counterfactual Critic dimensions must be positive.")
        positive = (
            self.learning_rate,
            self.gradient_clip,
            self.utility_huber_delta,
            self.regression_loss_weight,
            self.ranking_loss_weight,
            self.safety_loss_weight,
            self.ranking_temperature,
        )
        if min(positive) <= 0.0 or self.l2_regularization < 0.0:
            raise ValueError("Counterfactual Critic optimizer values are invalid.")


class JointCounterfactualCriticBatch(NamedTuple):
    feature: Any
    normalized_utility: Any
    unsafe_target: Any
    sample_weight: Any
    safety_weight: Any
    bootstrap_weight: Any
    pair_left_index: Any
    pair_right_index: Any
    pair_preference: Any
    pair_weight: Any


def init_joint_counterfactual_critic_params(
    key: Any,
    config: JointCounterfactualCriticConfig,
    *,
    jax: Any,
    jnp: Any,
) -> dict[str, Any]:
    first_key, second_key, safety_first_key, safety_second_key = jax.random.split(
        key, 4
    )
    q_dimensions = (
        config.feature_dimension,
        *config.hidden_dimensions,
        1,
    )
    safety_dimensions = (
        config.feature_dimension,
        *config.safety_hidden_dimensions,
        1,
    )
    return {
        "q1": _init_mlp(
            first_key,
            q_dimensions,
            final_scale=0.01,
            jax=jax,
            jnp=jnp,
        ),
        "q2": _init_mlp(
            second_key,
            q_dimensions,
            final_scale=0.01,
            jax=jax,
            jnp=jnp,
        ),
        "safety1": _init_mlp(
            safety_first_key,
            safety_dimensions,
            final_scale=0.01,
            jax=jax,
            jnp=jnp,
        ),
        "safety2": _init_mlp(
            safety_second_key,
            safety_dimensions,
            final_scale=0.01,
            jax=jax,
            jnp=jnp,
        ),
    }


def joint_counterfactual_critic_outputs(
    params: Mapping[str, Any],
    feature: Any,
    *,
    jnp: Any,
) -> dict[str, Any]:
    first = _mlp(params["q1"], feature, jnp)[..., 0]
    second = _mlp(params["q2"], feature, jnp)[..., 0]
    safety_first = _mlp(params["safety1"], feature, jnp)[..., 0]
    safety_second = _mlp(params["safety2"], feature, jnp)[..., 0]
    return {
        "normalized_q1": first,
        "normalized_q2": second,
        "unsafe_logit1": safety_first,
        "unsafe_logit2": safety_second,
    }


class JointCounterfactualCriticTrainer:
    """Twin action-conditioned critics trained on same-state SUMO branches."""

    def __init__(
        self,
        config: JointCounterfactualCriticConfig,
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
        self.params = init_joint_counterfactual_critic_params(
            init_key,
            config,
            jax=jax,
            jnp=jnp,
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

        def q_head_loss(
            head_params: Any,
            *,
            batch: JointCounterfactualCriticBatch,
            bootstrap_column: int,
        ) -> tuple[Any, dict[str, Any]]:
            q_value = _mlp(head_params, batch.feature, jnp)[:, 0]
            bootstrap = batch.bootstrap_weight[:, bootstrap_column]
            regression_weight = batch.sample_weight * bootstrap
            regression = optax.huber_loss(
                q_value - batch.normalized_utility,
                delta=config.utility_huber_delta,
            )
            regression_loss = (regression * regression_weight).sum() / jnp.maximum(
                regression_weight.sum(), 1.0
            )
            left = q_value[batch.pair_left_index]
            right = q_value[batch.pair_right_index]
            signed_margin = batch.pair_preference * (left - right)
            ranking = jax.nn.softplus(-signed_margin / config.ranking_temperature)
            ranking_loss = (ranking * batch.pair_weight).sum() / jnp.maximum(
                batch.pair_weight.sum(), 1.0
            )
            l2 = sum(
                (jnp.square(value).sum() for value in jax.tree.leaves(head_params)),
                start=jnp.asarray(0.0, jnp.float32),
            )
            loss = (
                config.regression_loss_weight * regression_loss
                + config.ranking_loss_weight * ranking_loss
                + config.l2_regularization * l2
            )
            return loss, {
                "regression_loss": regression_loss,
                "ranking_loss": ranking_loss,
                "l2": l2,
                "q_value": q_value,
            }

        def safety_head_loss(
            head_params: Any,
            *,
            batch: JointCounterfactualCriticBatch,
        ) -> tuple[Any, dict[str, Any]]:
            unsafe_logit = _mlp(head_params, batch.feature, jnp)[:, 0]
            safety = optax.sigmoid_binary_cross_entropy(
                unsafe_logit,
                batch.unsafe_target,
            )
            safety_loss = (safety * batch.safety_weight).sum() / jnp.maximum(
                batch.safety_weight.sum(), 1.0
            )
            l2 = sum(
                (jnp.square(value).sum() for value in jax.tree.leaves(head_params)),
                start=jnp.asarray(0.0, jnp.float32),
            )
            return (
                config.safety_loss_weight * safety_loss + config.l2_regularization * l2
            ), {
                "safety_loss": safety_loss,
                "unsafe_logit": unsafe_logit,
            }

        def loss_fn(
            params: Mapping[str, Any],
            batch: JointCounterfactualCriticBatch,
        ):
            first_q_loss, first = q_head_loss(
                params["q1"], batch=batch, bootstrap_column=0
            )
            second_q_loss, second = q_head_loss(
                params["q2"], batch=batch, bootstrap_column=1
            )
            first_safety_loss, first_safety = safety_head_loss(
                params["safety1"], batch=batch
            )
            second_safety_loss, second_safety = safety_head_loss(
                params["safety2"], batch=batch
            )
            q_loss = 0.5 * (first_q_loss + second_q_loss)
            safety_loss = 0.5 * (first_safety_loss + second_safety_loss)
            loss = q_loss + safety_loss
            minimum_q = jnp.minimum(first["q_value"], second["q_value"])
            pair_margin = batch.pair_preference * (
                minimum_q[batch.pair_left_index] - minimum_q[batch.pair_right_index]
            )
            metrics = {
                "loss": loss,
                "q_loss": q_loss,
                "safety_loss": safety_loss,
                "q1_regression_loss": first["regression_loss"],
                "q2_regression_loss": second["regression_loss"],
                "q1_ranking_loss": first["ranking_loss"],
                "q2_ranking_loss": second["ranking_loss"],
                "q1_safety_loss": first_safety["safety_loss"],
                "q2_safety_loss": second_safety["safety_loss"],
                "normalized_q_mae": jnp.abs(
                    minimum_q - batch.normalized_utility
                ).mean(),
                "pairwise_accuracy": jnp.mean(pair_margin > 0.0),
                "mean_twin_disagreement": jnp.abs(
                    first["q_value"] - second["q_value"]
                ).mean(),
            }
            return loss, metrics

        def update(
            params: Mapping[str, Any],
            optimizer_state: Any,
            batch: JointCounterfactualCriticBatch,
        ):
            (_, metrics), gradients = jax.value_and_grad(loss_fn, has_aux=True)(
                params, batch
            )
            updates, optimizer_state = optimizer.update(
                gradients, optimizer_state, params
            )
            params = optax.apply_updates(params, updates)
            metrics = dict(metrics)
            metrics.update(
                {
                    "gradient_norm": optax.tree.norm(gradients),
                    "update_norm": optax.tree.norm(updates),
                }
            )
            return params, optimizer_state, metrics

        return update

    def update(self, batch: JointCounterfactualCriticBatch) -> dict[str, float]:
        self._validate_batch(batch)
        self.params, self.optimizer_state, metrics = self._update(
            self.params,
            self.optimizer_state,
            self._device_batch(batch),
        )
        self.global_step += 1
        result = {
            key: float(np.asarray(value))
            for key, value in self.jax.device_get(metrics).items()
        }
        if not all(math.isfinite(value) for value in result.values()):
            raise RuntimeError("Counterfactual Critic produced NaN or Inf.")
        return result

    def outputs(self, feature: np.ndarray) -> dict[str, np.ndarray]:
        values = np.asarray(feature, np.float32)
        if (
            values.ndim != 2
            or values.shape[-1] != self.config.feature_dimension
            or not np.isfinite(values).all()
        ):
            raise ValueError("Counterfactual Critic feature shape is invalid.")
        output = joint_counterfactual_critic_outputs(
            self.params,
            self.jnp.asarray(values),
            jnp=self.jnp,
        )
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
        payload = {
            "schema_version": JOINT_COUNTERFACTUAL_CRITIC_SCHEMA,
            "config": asdict(self.config),
            "params": self.jax.device_get(self.params),
            "optimizer_state": self.jax.device_get(self.optimizer_state),
            "rng": self.jax.device_get(self.rng),
            "global_step": self.global_step,
            "dependencies": dict(dependencies),
            "preprocessing": self.preprocessing,
        }
        checkpoint = directory / "checkpoint.pkl"
        with checkpoint.open("wb") as handle:
            pickle.dump(payload, handle)
        manifest = {
            "schema_version": JOINT_COUNTERFACTUAL_CRITIC_SCHEMA,
            "checkpoint_sha256": _sha256(checkpoint),
            "global_step": self.global_step,
            "config": asdict(self.config),
            "dependencies": dict(dependencies),
            "preprocessing_semantics": (
                "train_only_latent_pca_then_train_only_feature_standardization"
            ),
            "critic_semantics": (
                "twin_action_conditioned_sumo_utility_ranking_plus_unsafe_head"
            ),
            "approved_for_actor_improvement": False,
            "approved_for_control": False,
        }
        (directory / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        return manifest

    @classmethod
    def restore(cls, directory: Path) -> "JointCounterfactualCriticTrainer":
        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        checkpoint = directory / "checkpoint.pkl"
        if manifest.get(
            "schema_version"
        ) != JOINT_COUNTERFACTUAL_CRITIC_SCHEMA or _sha256(checkpoint) != manifest.get(
            "checkpoint_sha256"
        ):
            raise ValueError("Counterfactual Critic schema or hash mismatch.")
        with checkpoint.open("rb") as handle:
            payload = pickle.load(handle)
        config = dict(payload["config"])
        config["hidden_dimensions"] = tuple(config["hidden_dimensions"])
        trainer = cls(JointCounterfactualCriticConfig(**config))
        for name in ("params", "optimizer_state", "rng"):
            setattr(
                trainer,
                name,
                trainer.jax.tree.map(trainer.jnp.asarray, payload[name]),
            )
        trainer.global_step = int(payload["global_step"])
        trainer.preprocessing = {
            key: np.asarray(value) if isinstance(value, np.ndarray) else value
            for key, value in payload["preprocessing"].items()
        }
        return trainer

    def _validate_batch(self, batch: JointCounterfactualCriticBatch) -> None:
        feature = np.asarray(batch.feature)
        count = len(feature)
        if feature.shape != (count, self.config.feature_dimension) or count < 2:
            raise ValueError("Counterfactual Critic batch feature shape is invalid.")
        vector_fields = (
            batch.normalized_utility,
            batch.unsafe_target,
            batch.sample_weight,
            batch.safety_weight,
        )
        if any(np.asarray(value).shape != (count,) for value in vector_fields):
            raise ValueError("Counterfactual Critic batch vector shape is invalid.")
        bootstrap = np.asarray(batch.bootstrap_weight)
        if bootstrap.shape != (count, 2) or np.any(bootstrap <= 0.0):
            raise ValueError("Counterfactual Critic bootstrap weights are invalid.")
        left = np.asarray(batch.pair_left_index)
        right = np.asarray(batch.pair_right_index)
        preference = np.asarray(batch.pair_preference)
        pair_weight = np.asarray(batch.pair_weight)
        pair_count = len(left)
        if (
            pair_count == 0
            or right.shape != (pair_count,)
            or preference.shape != (pair_count,)
            or pair_weight.shape != (pair_count,)
            or np.any(left < 0)
            or np.any(right < 0)
            or np.any(left >= count)
            or np.any(right >= count)
            or np.any(left == right)
            or np.any((preference != -1.0) & (preference != 1.0))
            or np.any(pair_weight <= 0.0)
        ):
            raise ValueError("Counterfactual Critic pair labels are invalid.")
        if np.any(
            (np.asarray(batch.unsafe_target) != 0.0)
            & (np.asarray(batch.unsafe_target) != 1.0)
        ):
            raise ValueError("Counterfactual Critic unsafe targets must be binary.")
        if np.any(np.asarray(batch.sample_weight) <= 0.0) or np.any(
            np.asarray(batch.safety_weight) <= 0.0
        ):
            raise ValueError("Counterfactual Critic sample weights must be positive.")
        if not all(np.isfinite(np.asarray(value)).all() for value in batch):
            raise ValueError("Counterfactual Critic batch contains NaN or Inf.")

    def _device_batch(
        self, batch: JointCounterfactualCriticBatch
    ) -> JointCounterfactualCriticBatch:
        values = []
        for index, value in enumerate(batch):
            dtype = self.jnp.int32 if index in (6, 7) else self.jnp.float32
            values.append(self.jnp.asarray(value, dtype))
        return JointCounterfactualCriticBatch(*values)


def joint_counterfactual_graph_summary(
    *,
    agent_condition: np.ndarray,
    agent_observation_condition: np.ndarray,
    agent_mask: np.ndarray,
    collision_pair_mask: np.ndarray,
    request_mask: np.ndarray,
    proposed_action: np.ndarray,
    continuity_action: np.ndarray,
    guidance: np.ndarray,
    feature_schema: str = JOINT_COUNTERFACTUAL_GRAPH_FEATURE_SCHEMA,
) -> np.ndarray:
    """Build a slot-permutation-invariant candidate conflict-graph summary."""

    if feature_schema not in (
        JOINT_COUNTERFACTUAL_GRAPH_FEATURE_SCHEMA_V1,
        JOINT_COUNTERFACTUAL_GRAPH_FEATURE_SCHEMA,
    ):
        raise ValueError(f"Unknown Counterfactual graph schema: {feature_schema}")
    include_service_plan_interactions = (
        feature_schema == JOINT_COUNTERFACTUAL_GRAPH_FEATURE_SCHEMA
    )
    output_dimension = (
        JOINT_COUNTERFACTUAL_GRAPH_SUMMARY_DIMENSION
        if include_service_plan_interactions
        else JOINT_COUNTERFACTUAL_GRAPH_SUMMARY_DIMENSION_V1
    )

    condition = np.asarray(agent_condition, np.float32)
    observation_condition = np.asarray(agent_observation_condition, np.float32)
    mask = np.asarray(agent_mask, np.float32)
    collision = np.asarray(collision_pair_mask, np.float32)
    request = np.asarray(request_mask, np.float32)
    proposed = np.asarray(proposed_action, np.float32)
    continuity = np.asarray(continuity_action, np.float32)
    guide = np.asarray(guidance, np.float32)
    count = len(condition)
    expected = {
        "agent_condition": (count, 64, 27),
        "agent_observation_condition": (count, 64, 22),
        "agent_mask": (count, 64),
        "collision_pair_mask": (count, 64, 64),
        "request_mask": (count, 32),
        "proposed_action": (count, 128),
        "continuity_action": (count, 128),
        "guidance": (count, 8),
    }
    actual = {
        "agent_condition": condition.shape,
        "agent_observation_condition": observation_condition.shape,
        "agent_mask": mask.shape,
        "collision_pair_mask": collision.shape,
        "request_mask": request.shape,
        "proposed_action": proposed.shape,
        "continuity_action": continuity.shape,
        "guidance": guide.shape,
    }
    if count == 0 or any(actual[key] != shape for key, shape in expected.items()):
        raise ValueError(f"Counterfactual graph input shape is invalid: {actual}.")
    if not all(
        np.isfinite(value).all()
        for value in (
            condition,
            observation_condition,
            mask,
            collision,
            request,
            proposed,
            continuity,
            guide,
        )
    ):
        raise ValueError("Counterfactual graph input contains NaN or Inf.")

    result = np.empty((count, output_dimension), np.float32)
    for batch_index in range(count):
        requested = (request[batch_index] > 0.5) & (mask[batch_index, :32] > 0.5)
        hdv = mask[batch_index, 32:] > 0.5
        icv_state = condition[batch_index, :32]
        hdv_state = condition[batch_index, 32:]
        icv_observation = observation_condition[batch_index, :32]
        hdv_observation = observation_condition[batch_index, 32:]
        parts = [
            np.asarray((requested.sum() / 32.0, hdv.sum() / 32.0), np.float32),
            _masked_column_statistics(
                icv_observation,
                requested,
                columns=_GRAPH_OBSERVATION_COLUMNS,
                include_standard_deviation=True,
            ),
            _masked_column_statistics(
                hdv_observation,
                hdv,
                columns=_GRAPH_OBSERVATION_COLUMNS,
                include_standard_deviation=False,
            ),
            _masked_column_statistics(
                icv_state,
                requested,
                columns=_GRAPH_ICV_COLUMNS,
                include_standard_deviation=True,
            ),
            _masked_movement_distribution(icv_state, requested),
            _masked_column_statistics(
                hdv_state,
                hdv,
                columns=_GRAPH_HDV_COLUMNS,
                include_standard_deviation=False,
            ),
            _masked_movement_distribution(hdv_state, hdv),
        ]
        if include_service_plan_interactions:
            parts.append(
                _service_plan_interaction_statistics(
                    icv_observation,
                    icv_state,
                    requested,
                )
            )
        icv_conflict_gaps: list[float] = []
        icv_conflict_arrival_deltas: list[float] = []
        icv_nonconflict_arrival_deltas: list[float] = []
        active_icvs = np.flatnonzero(requested)
        for position, left in enumerate(active_icvs):
            for right in active_icvs[position + 1 :]:
                arrival_delta = abs(float(icv_state[left, 20] - icv_state[right, 20]))
                if collision[batch_index, left, right] > 0.5:
                    icv_conflict_gaps.append(
                        _interval_separation(icv_state[left], icv_state[right])
                    )
                    icv_conflict_arrival_deltas.append(arrival_delta)
                else:
                    icv_nonconflict_arrival_deltas.append(arrival_delta)
        icv_hdv_gaps: list[float] = []
        icv_hdv_arrival_deltas: list[float] = []
        for left in active_icvs:
            for hdv_slot in np.flatnonzero(hdv):
                right = 32 + int(hdv_slot)
                if collision[batch_index, left, right] <= 0.5:
                    continue
                icv_hdv_gaps.append(
                    _interval_separation(icv_state[left], hdv_state[hdv_slot])
                )
                icv_hdv_arrival_deltas.append(
                    abs(float(icv_state[left, 20] - hdv_state[hdv_slot, 20]))
                )
        parts.extend(
            (
                _conflict_edge_statistics(
                    icv_conflict_gaps,
                    icv_conflict_arrival_deltas,
                    maximum_edge_count=496,
                ),
                _conflict_edge_statistics(
                    icv_hdv_gaps,
                    icv_hdv_arrival_deltas,
                    maximum_edge_count=1024,
                ),
                _nonconflict_edge_statistics(
                    icv_nonconflict_arrival_deltas,
                    maximum_edge_count=496,
                ),
            )
        )
        action_delta = np.abs(
            proposed[batch_index].reshape(32, 4)
            - continuity[batch_index].reshape(32, 4)
        )[requested]
        parts.append(
            np.concatenate(
                (
                    action_delta.mean(axis=0),
                    action_delta.max(axis=0),
                )
            ).astype(np.float32)
            if len(action_delta)
            else np.zeros(8, np.float32)
        )
        parts.append(guide[batch_index])
        row = np.concatenate(parts).astype(np.float32)
        if row.shape != (output_dimension,):
            raise RuntimeError("Counterfactual graph summary dimension drifted.")
        result[batch_index] = row
    return result


def _service_plan_interaction_statistics(
    observation: np.ndarray,
    plan_state: np.ndarray,
    requested: np.ndarray,
) -> np.ndarray:
    """Preserve which service-age state receives each candidate plan time."""

    active_observation = np.asarray(
        observation[requested][:, _GRAPH_OBSERVATION_COLUMNS], np.float32
    )
    active_plan = np.asarray(plan_state[requested], np.float32)
    if not len(active_plan):
        return np.zeros(_SERVICE_PLAN_INTERACTION_DIMENSION, np.float32)

    planned = active_plan[:, 19] > 0.5
    entry_time = active_plan[:, 20]
    policy_priority = active_plan[:, 23]
    cross_entry = np.mean(active_observation * entry_time[:, None], axis=0)
    cross_priority = np.mean(active_observation * policy_priority[:, None], axis=0)

    unplanned_observation = active_observation[~planned]
    if len(unplanned_observation):
        unplanned = np.concatenate(
            (
                unplanned_observation.mean(axis=0),
                unplanned_observation.max(axis=0),
            )
        )
    else:
        unplanned = np.zeros(2 * len(_GRAPH_OBSERVATION_COLUMNS), np.float32)

    planned_observation = active_observation[planned]
    planned_entry = entry_time[planned]
    ordering = _service_order_inversion_statistics(
        planned_observation,
        planned_entry,
    )
    result = np.concatenate((cross_entry, cross_priority, unplanned, ordering)).astype(
        np.float32
    )
    if result.shape != (_SERVICE_PLAN_INTERACTION_DIMENSION,):
        raise RuntimeError("Counterfactual service-plan feature dimension drifted.")
    return result


def _service_order_inversion_statistics(
    observation: np.ndarray,
    entry_time: np.ndarray,
) -> np.ndarray:
    if len(observation) < 2:
        return np.zeros(12, np.float32)
    # Higher waiting/priority is more urgent; lower arrival time/distance is urgent.
    urgency = np.stack(
        (
            observation[:, 3],
            observation[:, 7],
            -observation[:, 5],
            -observation[:, 0],
        ),
        axis=-1,
    )
    parts: list[float] = []
    for column in range(urgency.shape[-1]):
        comparable = 0
        inversion_severity: list[float] = []
        for left in range(len(observation)):
            for right in range(left + 1, len(observation)):
                urgency_delta = float(urgency[left, column] - urgency[right, column])
                entry_delta = float(entry_time[left] - entry_time[right])
                if abs(urgency_delta) <= 1.0e-6 or abs(entry_delta) <= 1.0e-6:
                    continue
                comparable += 1
                if urgency_delta * entry_delta > 0.0:
                    inversion_severity.append(abs(urgency_delta * entry_delta))
        severity = np.asarray(inversion_severity, np.float32)
        parts.extend(
            (
                len(severity) / max(comparable, 1),
                float(severity.mean()) if len(severity) else 0.0,
                float(severity.max()) if len(severity) else 0.0,
            )
        )
    return np.asarray(parts, np.float32)


def _masked_column_statistics(
    state: np.ndarray,
    selected: np.ndarray,
    *,
    columns: tuple[int, ...],
    include_standard_deviation: bool,
) -> np.ndarray:
    values = np.asarray(state[selected][:, columns], np.float32)
    statistic_count = 4 if include_standard_deviation else 3
    if not len(values):
        return np.zeros(statistic_count * len(columns), np.float32)
    statistics = (values.mean(axis=0), values.min(axis=0), values.max(axis=0))
    if include_standard_deviation:
        statistics = (*statistics, values.std(axis=0))
    return np.concatenate(statistics).astype(np.float32)


def _masked_movement_distribution(
    state: np.ndarray, selected: np.ndarray
) -> np.ndarray:
    values = np.asarray(state[selected, 4:16], np.float32)
    return (
        values.mean(axis=0).astype(np.float32)
        if len(values)
        else np.zeros(12, np.float32)
    )


def _interval_separation(left: np.ndarray, right: np.ndarray) -> float:
    left_start, left_end = float(left[20]), float(left[21])
    right_start, right_end = float(right[20]), float(right[21])
    return (
        right_start - left_end if left_start <= right_start else left_start - right_end
    )


def _conflict_edge_statistics(
    gaps: list[float],
    arrival_deltas: list[float],
    *,
    maximum_edge_count: int,
) -> np.ndarray:
    if not gaps:
        return np.zeros(7, np.float32)
    gap = np.asarray(gaps, np.float32)
    delta = np.asarray(arrival_deltas, np.float32)
    return np.asarray(
        (
            len(gap) / maximum_edge_count,
            gap.min(),
            gap.mean(),
            gap.max(),
            delta.min(),
            delta.mean(),
            np.mean(gap < 0.0),
        ),
        np.float32,
    )


def _nonconflict_edge_statistics(
    arrival_deltas: list[float], *, maximum_edge_count: int
) -> np.ndarray:
    if not arrival_deltas:
        return np.zeros(4, np.float32)
    delta = np.asarray(arrival_deltas, np.float32)
    return np.asarray(
        (
            len(delta) / maximum_edge_count,
            delta.min(),
            delta.mean(),
            np.mean(delta <= 0.10),
        ),
        np.float32,
    )


def joint_counterfactual_critic_features(
    *,
    latent: np.ndarray,
    guidance: np.ndarray,
    request_mask: np.ndarray,
    continuity_action: np.ndarray,
    continuity_slot_mask: np.ndarray,
    proposed_action: np.ndarray,
    preprocessing: Mapping[str, Any],
    agent_condition: np.ndarray | None = None,
    agent_observation_condition: np.ndarray | None = None,
    agent_mask: np.ndarray | None = None,
    collision_pair_mask: np.ndarray | None = None,
    actor_base_index_by_row: np.ndarray | None = None,
) -> np.ndarray:
    """Apply the checkpoint's train-only preprocessing to runtime candidates."""

    values = tuple(
        np.asarray(value, np.float32)
        for value in (
            latent,
            guidance,
            request_mask,
            continuity_action,
            continuity_slot_mask,
            proposed_action,
        )
    )
    if any(value.ndim != 2 for value in values):
        raise ValueError("Counterfactual Critic runtime inputs must be rank two.")
    count = len(values[0])
    if count == 0 or any(len(value) != count for value in values):
        raise ValueError("Counterfactual Critic runtime batch is misaligned.")
    latent_values = values[0]
    latent_mean = np.asarray(preprocessing["latent_mean"], np.float32)
    latent_scale = np.asarray(preprocessing["latent_scale"], np.float32)
    latent_components = np.asarray(preprocessing["latent_components"], np.float32)
    if latent_values.shape[-1] != latent_mean.shape[0] or (
        latent_scale.shape != latent_mean.shape
    ):
        raise ValueError("Counterfactual Critic latent preprocessing is invalid.")
    latent_projection = (
        (latent_values - latent_mean) / latent_scale
    ) @ latent_components.T
    feature_schema = str(preprocessing.get("feature_schema", "flat_v1"))
    if feature_schema in (
        JOINT_COUNTERFACTUAL_GRAPH_FEATURE_SCHEMA_V1,
        JOINT_COUNTERFACTUAL_GRAPH_FEATURE_SCHEMA,
        JOINT_COUNTERFACTUAL_ACTOR_ANCHORED_GRAPH_FEATURE_SCHEMA,
    ):
        if (
            agent_condition is None
            or agent_observation_condition is None
            or agent_mask is None
            or collision_pair_mask is None
        ):
            raise ValueError(
                "Conflict-graph Critic requires candidate graph conditions."
            )
        graph = joint_counterfactual_graph_summary(
            agent_condition=np.asarray(agent_condition, np.float32),
            agent_observation_condition=np.asarray(
                agent_observation_condition, np.float32
            ),
            agent_mask=np.asarray(agent_mask, np.float32),
            collision_pair_mask=np.asarray(collision_pair_mask, np.float32),
            request_mask=values[2],
            proposed_action=values[5],
            continuity_action=values[3],
            guidance=values[1],
            feature_schema=(
                JOINT_COUNTERFACTUAL_GRAPH_FEATURE_SCHEMA
                if feature_schema
                == JOINT_COUNTERFACTUAL_ACTOR_ANCHORED_GRAPH_FEATURE_SCHEMA
                else feature_schema
            ),
        )
        if feature_schema == JOINT_COUNTERFACTUAL_ACTOR_ANCHORED_GRAPH_FEATURE_SCHEMA:
            if actor_base_index_by_row is None:
                base_index = np.zeros(count, np.int64)
            else:
                base_index = np.asarray(actor_base_index_by_row, np.int64)
                if base_index.shape != (count,):
                    raise ValueError("Actor-anchor row indices are misaligned.")
            if np.any(base_index < 0) or np.any(base_index >= count):
                raise ValueError("Actor-anchor row index is outside the batch.")
            base_graph = graph[base_index]
            raw = np.concatenate(
                (latent_projection, base_graph, graph - base_graph), axis=-1
            ).astype(np.float32)
        else:
            raw = np.concatenate((latent_projection, graph), axis=-1).astype(
                np.float32
            )
    elif feature_schema == "flat_v1":
        raw = np.concatenate((latent_projection, *values[1:]), axis=-1).astype(
            np.float32
        )
    else:
        raise ValueError(
            f"Unknown Counterfactual Critic feature schema: {feature_schema}"
        )
    feature_mean = np.asarray(preprocessing["feature_mean"], np.float32)
    feature_scale = np.asarray(preprocessing["feature_scale"], np.float32)
    if raw.shape[-1] != feature_mean.shape[0] or (
        feature_scale.shape != feature_mean.shape
    ):
        raise ValueError("Counterfactual Critic feature preprocessing is invalid.")
    feature = (raw - feature_mean) / feature_scale
    feature_clip = float(preprocessing.get("standardized_feature_clip", 0.0))
    if feature_clip < 0.0 or not math.isfinite(feature_clip):
        raise ValueError("Counterfactual Critic feature clip is invalid.")
    if feature_clip > 0.0:
        feature = np.clip(feature, -feature_clip, feature_clip)
    if not np.isfinite(feature).all():
        raise ValueError("Counterfactual Critic runtime feature contains NaN or Inf.")
    return np.asarray(feature, np.float32)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
