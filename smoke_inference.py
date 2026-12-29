#!/usr/bin/env python3
"""Load both original checkpoints and execute one posterior/Actor inference."""
import argparse
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = p.parse_args()
    os.environ['JAX_PLATFORMS'] = args.device
    os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
    import numpy as np
    from src.control.v39_dreamer_runtime import V39DreamerPolicyBackend
    root = Path(__file__).resolve().parent
    backend = V39DreamerPolicyBackend(
        world_model_checkpoint=root / 'weights/world_model', actor_checkpoint=root / 'weights/actor',
        allow_development_checkpoints=True, allow_compatible_control_transfer=True)
    updater = backend.updater
    latent = updater.step(np.zeros(updater.observation_dimension, np.float32),
                          np.ones(updater.observation_dimension, np.float32),
                          np.zeros(updater.action_dimension, np.float32), is_first=True)
    action = np.asarray(backend.jax.device_get(backend._apply_actor(
        backend.params, backend.jnp.asarray(latent[None], backend.jnp.float32))))
    assert action.shape == (1, updater.action_dimension) and np.isfinite(action).all()
    print(f'PASS：{backend.jax.devices()}，latent={latent.shape}，Actor={action.shape}，全部有限。')


if __name__ == '__main__':
    main()
