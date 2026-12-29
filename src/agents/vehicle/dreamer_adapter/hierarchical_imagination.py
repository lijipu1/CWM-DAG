from __future__ import annotations

from typing import Any

from .imagined_safety_features import FIELD_INDEX, ImaginedSafetyThresholds
from .value_stack import mlp_apply


def dynamic_safety_from_decoded(
    values: Any,
    validity_mask: Any,
    thresholds: ImaginedSafetyThresholds,
    jnp: Any,
) -> dict[str, Any]:
    grant_known = validity_mask[:, FIELD_INDEX["grant_valid"]] > 0.5
    grant_flag = values[:, FIELD_INDEX["grant_valid"]] > 0.5
    remaining_known = validity_mask[:, 14] > 0.5
    remaining_positive = values[:, 14] > 0.0
    grant = grant_known & grant_flag & ((~remaining_known) | remaining_positive)

    inside_known = validity_mask[:, FIELD_INDEX["inside_conflict_zone"]] > 0.5
    inside = inside_known & (values[:, FIELD_INDEX["inside_conflict_zone"]] > 0.5)
    downstream_known = validity_mask[:, FIELD_INDEX["downstream_available"]] > 0.5
    downstream_space_known = validity_mask[:, FIELD_INDEX["downstream_space"]] > 0.5
    downstream_ok = (
        downstream_known
        & (values[:, FIELD_INDEX["downstream_available"]] > 0.5)
        & downstream_space_known
        & (values[:, FIELD_INDEX["downstream_space"]] >= thresholds.downstream_min_space)
    )
    ttc_known = validity_mask[:, FIELD_INDEX["predicted_ttc"]] > 0.5
    pet_known = validity_mask[:, FIELD_INDEX["predicted_pet"]] > 0.5
    ttc_ok = ttc_known & (values[:, FIELD_INDEX["predicted_ttc"]] >= thresholds.minimum_ttc)
    pet_ok = pet_known & (values[:, FIELD_INDEX["predicted_pet"]] >= thresholds.minimum_pet)
    safety_allowed = grant & downstream_ok & ttc_ok & pet_ok

    tactical_mask = jnp.stack([grant & (~inside), grant], axis=-1).astype(jnp.float32)
    no_actor = tactical_mask.sum(-1) == 0
    fallback_wait = jnp.asarray([1.0, 0.0], dtype=jnp.float32)
    tactical_mask = jnp.where(no_actor[:, None], fallback_wait, tactical_mask)
    return {
        "grant": grant,
        "inside": inside,
        "downstream_ok": downstream_ok,
        "ttc_ok": ttc_ok,
        "pet_ok": pet_ok,
        "safety_allowed": safety_allowed,
        "actor_called": ~no_actor,
        "tactical_mask": tactical_mask,
    }


def hierarchical_actor_action(
    params: dict[str, Any],
    feat: Any,
    decoded_values: Any,
    validity_mask: Any,
    thresholds: ImaginedSafetyThresholds,
    roadside_latent_context: Any | None = None,
    *,
    jax: Any,
    jnp: Any,
) -> dict[str, Any]:
    safety = dynamic_safety_from_decoded(decoded_values, validity_mask, thresholds, jnp)
    if "context_conditioning" in params:
        if roadside_latent_context is None:
            raise ValueError("Roadside-conditioned Vehicle Actor requires Roadside latent context.")
        tactical_logits = conditioned_mlp_apply(
            params["tactical"],
            feat,
            roadside_latent_context,
            params["context_conditioning"],
            params["roadside_context_normalization"],
            actor_name="tactical",
            jax=jax,
            jnp=jnp,
        )
        motion_logits = conditioned_mlp_apply(
            params["motion"],
            feat,
            roadside_latent_context,
            params["context_conditioning"],
            params["roadside_context_normalization"],
            actor_name="motion",
            jax=jax,
            jnp=jnp,
        )
    else:
        tactical_logits = mlp_apply(params["tactical"], feat, jnp)
        motion_logits = mlp_apply(params["motion"], feat, jnp)
    tactical_probs = masked_softmax(tactical_logits, safety["tactical_mask"], jnp)
    tactical_action = straight_through_onehot(tactical_probs, jax=jax, jnp=jnp)

    requested_enter = tactical_action[:, 1]
    requested_wait = tactical_action[:, 0]
    motion_execution_gate = requested_enter * safety["safety_allowed"].astype(jnp.float32)
    motion_probs = masked_softmax(motion_logits, jnp.ones_like(motion_logits), jnp)
    motion_action = straight_through_onehot(motion_probs, jax=jax, jnp=jnp) * motion_execution_gate[:, None]
    motion_mask = jnp.repeat((motion_execution_gate > 0.5)[:, None], 4, axis=1).astype(jnp.float32)

    rule_enter = motion_execution_gate[:, None]
    sumo_wait = 1.0 - rule_enter
    control_mode = jnp.concatenate([sumo_wait, rule_enter], axis=-1)
    safety_flag = safety["safety_allowed"].astype(jnp.float32)[:, None]
    world_model_action = jnp.concatenate(
        [tactical_action, motion_action, motion_mask, control_mode, safety_flag], axis=-1
    )
    return {
        "vehicle_action": world_model_action,
        "policy_tactical_probability": tactical_probs,
        "policy_motion_probability": motion_probs,
        "dynamic_tactical_mask": safety["tactical_mask"],
        "dynamic_motion_mask": motion_mask,
        "dynamic_grant": safety["grant"].astype(jnp.float32),
        "dynamic_inside": safety["inside"].astype(jnp.float32),
        "dynamic_safety_allowed": safety["safety_allowed"].astype(jnp.float32),
        "actor_called": safety["actor_called"].astype(jnp.float32),
        "requested_wait": requested_wait,
        "requested_enter": requested_enter,
    }


def conditioned_mlp_apply(
    actor_params: list[dict[str, Any]],
    vehicle_latent: Any,
    roadside_latent: Any,
    conditioning_params: dict[str, Any],
    normalization: dict[str, Any],
    *,
    actor_name: str,
    jax: Any,
    jnp: Any,
) -> Any:
    """Apply zero-init FiLM after the existing Actor's first hidden activation."""

    if actor_name not in {"tactical", "motion"}:
        raise ValueError(f"Unknown conditioned Actor: {actor_name}")
    if len(actor_params) < 2:
        raise ValueError("FiLM conditioning requires an Actor with a hidden layer.")
    normalized = (roadside_latent - normalization["mean"]) / normalization["std"]
    context = normalized
    for layer in conditioning_params["encoder"]:
        context = jax.nn.silu(context @ layer["w"] + layer["b"])
    first = actor_params[0]
    hidden = jax.nn.silu(vehicle_latent @ first["w"] + first["b"])
    film = conditioning_params[f"{actor_name}_film"]
    gamma = context @ film["gamma_w"] + film["gamma_b"]
    beta = context @ film["beta_w"] + film["beta_b"]
    hidden = hidden * (1.0 + 0.1 * jnp.tanh(gamma)) + 0.1 * jnp.tanh(beta)
    value = hidden
    for index, layer in enumerate(actor_params[1:]):
        value = value @ layer["w"] + layer["b"]
        if index < len(actor_params) - 2:
            value = jax.nn.silu(value)
    return value


def straight_through_onehot(probabilities: Any, *, jax: Any, jnp: Any) -> Any:
    hard = jax.nn.one_hot(jnp.argmax(probabilities, axis=-1), probabilities.shape[-1], dtype=probabilities.dtype)
    return probabilities + jax.lax.stop_gradient(hard - probabilities)


def masked_softmax(logits: Any, mask: Any, jnp: Any) -> Any:
    if logits.shape != mask.shape:
        raise ValueError(f"logits shape {logits.shape} does not match mask shape {mask.shape}")
    safe_mask = jnp.where(mask.sum(-1, keepdims=True) > 0, mask, jnp.ones_like(mask))
    masked = jnp.where(safe_mask > 0, logits, -1.0e9)
    shifted = masked - jnp.max(masked, axis=-1, keepdims=True)
    probabilities = jnp.exp(shifted) * safe_mask
    return probabilities / jnp.maximum(probabilities.sum(-1, keepdims=True), 1e-8)


def imagination_action_audit(action: dict[str, Any], jnp: Any) -> dict[str, Any]:
    vehicle_action = action["vehicle_action"]
    tactical = vehicle_action[..., :2]
    motion = vehicle_action[..., 2:6]
    motion_mask = vehicle_action[..., 6:10]
    tactical_mask = action["dynamic_tactical_mask"]
    wait = action["requested_wait"] > 0.5
    denied = (action["requested_enter"] > 0.5) & (action["dynamic_safety_allowed"] < 0.5)
    return {
        "illegal_tactical_probability": (tactical * (1.0 - tactical_mask)).sum(),
        "illegal_motion_probability": (motion * (1.0 - motion_mask)).sum(),
        "wait_motion_action_norm": jnp.abs(jnp.where(wait[..., None], motion, 0.0)).sum(),
        "safety_denied_motion_action_norm": jnp.abs(jnp.where(denied[..., None], motion, 0.0)).sum(),
        "world_model_action_is_onehot_forward": jnp.all(
            (jnp.abs(tactical.sum(-1) - 1.0) < 1e-6)
            & ((motion.sum(-1) < 1e-6) | (jnp.abs(motion.sum(-1) - 1.0) < 1e-6))
        ),
    }


def hierarchical_imagination_diagnostics(
    action: dict[str, Any],
    reward: Any,
    continuation: Any,
    returns: Any,
    value: Any,
    target_value: Any,
    actor_objective: Any,
    tactical_entropy: Any,
    motion_entropy: Any,
    jnp: Any,
) -> dict[str, Any]:
    audit = imagination_action_audit(action, jnp)
    tactical_probs = action["policy_tactical_probability"]
    motion_probs = action["policy_motion_probability"]
    actor_called = action["actor_called"] > 0.5
    motion_eligible = action["dynamic_motion_mask"][..., 0] > 0.5
    actor_denominator = jnp.maximum(actor_called.sum(), 1)
    motion_denominator = jnp.maximum(motion_eligible.sum(), 1)
    tactical_total = (tactical_probs * actor_called[..., None]).sum(axis=(0, 1)) / actor_denominator
    motion_total = (motion_probs * motion_eligible[..., None]).sum(axis=(0, 1)) / motion_denominator
    safety_denied = (action["requested_enter"] > 0.5) & (action["dynamic_safety_allowed"] < 0.5)
    wait_states = (action["requested_wait"] > 0.5) & actor_called
    inside_wait = wait_states & (action["dynamic_inside"] > 0.5)
    return {
        "actor_allowed_count": actor_called.sum(),
        "unauthorized_count": (~actor_called).sum(),
        "inside_conflict_zone_count": (action["dynamic_inside"] > 0.5).sum(),
        "safety_denied_count": safety_denied.sum(),
        "motion_eligible_count": motion_eligible.sum(),
        "wait_state_count": wait_states.sum(),
        "illegal_tactical_probability": audit["illegal_tactical_probability"],
        "illegal_motion_probability": audit["illegal_motion_probability"],
        "inside_wait_probability": inside_wait.astype(jnp.float32).sum(),
        "wait_probability": tactical_total[0],
        "enter_probability": tactical_total[1],
        "motion_accelerate_probability": motion_total[0],
        "motion_keep_probability": motion_total[1],
        "motion_decelerate_probability": motion_total[2],
        "motion_stop_probability": motion_total[3],
        "imagined_reward_mean": reward.mean(),
        "imagined_reward_std": reward.std(),
        "imagined_continuation_mean": continuation.mean(),
        "lambda_return_min": returns.min(),
        "lambda_return_max": returns.max(),
        "critic_prediction_mean": value.mean(),
        "critic_prediction_std": value.std(),
        "target_value_mean": target_value.mean(),
        "target_value_std": target_value.std(),
        "actor_objective": actor_objective,
        "tactical_entropy_metric": tactical_entropy,
        "motion_entropy_metric": motion_entropy,
        "wait_motion_action_leakage_norm": audit["wait_motion_action_norm"],
        "safety_denied_motion_action_leakage_norm": audit["safety_denied_motion_action_norm"],
        "world_model_action_is_onehot_forward": audit["world_model_action_is_onehot_forward"],
    }
