#!/usr/bin/env python3
"""Read-only migration/GPU checks; does not train or modify historical inputs."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    frozen = json.loads((ROOT / 'environment/runtime-inputs-20261020.json').read_text(encoding='utf-8'))
    errors = []
    for relative, expected in frozen['files'].items():
        path = ROOT / relative
        if not path.is_file():
            errors.append(relative + ': missing')
        else:
            with path.open('rb') as stream:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            if actual != expected:
                errors.append(relative + ': SHA256 differs')
    if errors:
        raise SystemExit('Historical inputs changed: ' + json.dumps(errors, ensure_ascii=False))
    versions = {}
    for name, expected in [('jax', '0.10.2'), ('jaxlib', '0.10.2'), ('libsumo', '1.27.1'), ('traci', '1.27.1'), ('sumolib', '1.27.1'), ('sumo-data', '1.27.1')]:
        versions[name] = importlib.metadata.version(name)
        if versions[name] != expected:
            raise SystemExit(f'{name}: expected {expected}, installed {versions[name]}')
    os.environ['JAX_PLATFORMS'] = args.device
    os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
    import jax
    import jax.numpy as jnp
    import libsumo
    devices = jax.devices()
    if args.device == 'cuda' and not any(device.platform in ('gpu', 'cuda') for device in devices):
        raise SystemExit('CUDA requested but no GPU device available')
    result = float((jnp.ones((8, 8)) @ jnp.ones((8, 8))).sum().block_until_ready())
    if result != 512.0:
        raise SystemExit(f'Device arithmetic failed: {result}')
    print(json.dumps({'passed': True, 'python': sys.version, 'platform': platform.platform(),
                      'frozen_inputs_verified': len(frozen['files']), 'versions': versions,
                      'devices': [str(device) for device in devices], 'training_executed': False},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
