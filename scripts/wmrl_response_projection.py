"""Diagnostic two-task conflict projection; not enabled in a training run."""
import jax.numpy as jnp


def project_conflicts(jacobian,frozen):
    active={k:v for k,v in jacobian.items() if not frozen(k)}
    if not active or any(v.shape[0]!=2 for v in jacobian.values()):
        raise ValueError('Two tasks and trainable parameters required')
    norms2=sum(jnp.sum(v*v,axis=tuple(range(1,v.ndim))) for v in active.values())
    dot=sum(jnp.sum(v[0]*v[1]) for v in active.values())
    negative=jnp.minimum(dot,0.)
    # Preserve the original summed direction when tasks agree. In conflict,
    # remove each task's component opposing the other, using original scales.
    return {k:v.sum(0)-negative*(v[0]/jnp.maximum(norms2[0],1e-24)+
                                v[1]/jnp.maximum(norms2[1],1e-24))
            if k in active else jnp.zeros_like(v[0]) for k,v in jacobian.items()}
