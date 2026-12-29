from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from src.agents.vehicle.dreamer_adapter.hierarchical_imagination import (
    conditioned_mlp_apply,
    dynamic_safety_from_decoded,
    hierarchical_actor_action,
    imagination_action_audit,
)
from src.agents.vehicle.dreamer_adapter.imagined_safety_features import ImaginedSafetyThresholds
from src.agents.vehicle.dreamer_adapter.value_stack import mlp_apply


def _params(*, enter: bool) -> dict:
    return {
        "tactical": [
            {
                "w": jnp.zeros((2, 2), dtype=jnp.float32),
                "b": jnp.asarray([0.0, 3.0] if enter else [3.0, 0.0], dtype=jnp.float32),
            }
        ],
        "motion": [
            {
                "w": jnp.zeros((2, 4), dtype=jnp.float32),
                "b": jnp.asarray([0.1, 0.2, 0.3, 0.4], dtype=jnp.float32),
            }
        ],
    }


def _state(*, safe: bool = True, grant_remaining: float = 5.0) -> tuple[jnp.ndarray, jnp.ndarray]:
    values = np.zeros((1, 30), dtype=np.float32)
    values[:, 13] = 1.0
    values[:, 14] = grant_remaining
    values[:, 21] = 3.0 if safe else 0.5
    values[:, 22] = 2.0 if safe else 0.5
    values[:, 23] = 1.0
    values[:, 24] = 10.0
    return jnp.asarray(values), jnp.ones_like(jnp.asarray(values))


def _motion_gradient_norm(params: dict, *, safe: bool) -> float:
    values, masks = _state(safe=safe)
    feat = jnp.ones((1, 2), dtype=jnp.float32)

    def objective(motion):
        output = hierarchical_actor_action(
            {**params, "motion": motion},
            feat,
            values,
            masks,
            ImaginedSafetyThresholds(),
            jax=jax,
            jnp=jnp,
        )
        return (output["vehicle_action"][:, 2:6] * jnp.arange(1.0, 5.0)).sum()

    gradient = jax.grad(objective)(params["motion"])
    return float(jnp.sqrt(sum(jnp.square(value).sum() for value in jax.tree.leaves(gradient))))


def test_wait_motion_gradient_is_measured_zero() -> None:
    assert _motion_gradient_norm(_params(enter=False), safe=True) == 0.0


def test_safety_denied_motion_gradient_is_measured_zero() -> None:
    assert _motion_gradient_norm(_params(enter=True), safe=False) == 0.0


def test_eligible_enter_motion_gradient_is_nonzero() -> None:
    assert _motion_gradient_norm(_params(enter=True), safe=True) > 0.0


def test_world_model_action_is_onehot_and_masks_follow_current_tactical() -> None:
    values, masks = _state(safe=True)
    output = hierarchical_actor_action(
        _params(enter=True),
        jnp.ones((1, 2)),
        values,
        masks,
        ImaginedSafetyThresholds(),
        jax=jax,
        jnp=jnp,
    )
    audit = imagination_action_audit(output, jnp)
    assert bool(audit["world_model_action_is_onehot_forward"])
    assert float(audit["illegal_tactical_probability"]) == 0.0
    assert float(audit["illegal_motion_probability"]) == 0.0
    assert output["vehicle_action"].shape == (1, 13)


def test_expired_imagined_grant_disables_actor() -> None:
    values, masks = _state(safe=True, grant_remaining=-0.1)
    safety = dynamic_safety_from_decoded(values, masks, ImaginedSafetyThresholds(), jnp)
    assert not bool(safety["grant"][0])
    assert not bool(safety["actor_called"][0])


def test_zero_initialized_film_preserves_existing_actor_logits() -> None:
    actor = [
        {"w": jnp.arange(12, dtype=jnp.float32).reshape(3, 4) / 20.0, "b": jnp.zeros(4)},
        {"w": jnp.arange(8, dtype=jnp.float32).reshape(4, 2) / 20.0, "b": jnp.zeros(2)},
    ]
    conditioning = {
        "encoder": [
            {"w": jnp.ones((5, 3), dtype=jnp.float32), "b": jnp.zeros(3)},
        ],
        "tactical_film": {
            "gamma_w": jnp.zeros((3, 4)),
            "gamma_b": jnp.zeros(4),
            "beta_w": jnp.zeros((3, 4)),
            "beta_b": jnp.zeros(4),
        },
    }
    vehicle = jnp.asarray([[0.1, 0.2, 0.3]], dtype=jnp.float32)
    roadside = jnp.ones((1, 5), dtype=jnp.float32)

    conditioned = conditioned_mlp_apply(
        actor,
        vehicle,
        roadside,
        conditioning,
        {"mean": jnp.zeros(5), "std": jnp.ones(5)},
        actor_name="tactical",
        jax=jax,
        jnp=jnp,
    )

    assert np.allclose(conditioned, mlp_apply(actor, vehicle, jnp), atol=1e-7)
