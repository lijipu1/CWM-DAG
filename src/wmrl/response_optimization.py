"""Explicit gradient-scale balancing for full intervention-model fitting.

The two objectives retain every original supervised term. Normalize their
trainable gradients before combining, then restore the original combined norm.
This changes the optimizer direction, never the forward model or scored loss.
It guarantees a common descent direction before Adam when the gradients are
not opposed exactly; Adam and nonlinear rollouts still require held validation.
"""
import jax.numpy as jnp
import optax


def balance_gradients(jacobian, frozen):
    """Combine a two-objective parameter Jacobian, excluding frozen parameters.

    ``jacobian[name]`` has shape (2, *parameter.shape). A zero-gradient task
    contributes zero, and exact cancellation remains a finite zero update.
    """
    active = {k: v for k, v in jacobian.items() if not frozen(k)}
    if not active or any(v.shape[0] != 2 for v in jacobian.values()):
        raise ValueError('Two objectives and at least one trainable parameter are required')
    task_norms = jnp.sqrt(sum(jnp.sum(v*v, axis=tuple(range(1, v.ndim))) for v in active.values()))
    combined = {k: (v/jnp.maximum(task_norms, 1e-12).reshape((2,)+(1,)*(v.ndim-1))).sum(0)
                if k in active else jnp.zeros_like(v[0]) for k, v in jacobian.items()}
    balanced_norm = optax.global_norm(combined)
    original_norm = optax.global_norm({k: v.sum(0) for k, v in active.items()})
    factor = original_norm/jnp.maximum(balanced_norm, 1e-12)
    dot = sum(jnp.sum(v[0]*v[1]) for v in active.values())
    metrics = dict(control_gradient_norm=task_norms[0], remaining_gradient_norm=task_norms[1],
                   response_gradient_cosine=dot/jnp.maximum(task_norms.prod(), 1e-12))
    return {k: v*factor for k, v in combined.items()}, metrics
