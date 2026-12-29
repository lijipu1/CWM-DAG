#!/usr/bin/env python3
"""Run the reconstructed historical v348 controller and matching checkpoints."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description='复现 v348/v142 历史基线（60+600+180秒）')
    p.add_argument('--penetrations', nargs='+', type=float, default=[0.1, 0.2, 0.4, 0.6, 0.8, 1.0])
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 73])
    p.add_argument('--output', type=Path, default=Path('outputs/evaluation'))
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    a = p.parse_args()
    output = (ROOT / a.output).resolve()
    if not output.is_relative_to(ROOT):
        p.error('输出目录应位于解压目录内。')
    if output.exists() and any(output.iterdir()):
        p.error('输出目录已有内容，请使用新的目录。')
    env = dict(os.environ, JAX_PLATFORMS=a.device, XLA_PYTHON_CLIENT_PREALLOCATE='false',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    cmd = [sys.executable, str(ROOT/'scripts/163_run_v39_fixed_penetration_paired_matrix.py'),
           '--output', str(output), '--curriculum-config', str(ROOT/'configs/historical_v348.yaml'),
           '--world-model', str(ROOT/'weights/world_model'), '--actor', str(ROOT/'weights/actor'),
           '--penetrations', *map(str, a.penetrations), '--seeds', *map(str, a.seeds)]
    result = subprocess.run(cmd, cwd=ROOT, env=env)
    if result.returncode:
        return result.returncode
    return subprocess.run([sys.executable, str(ROOT/'summarize_results.py'), str(output)], cwd=ROOT).returncode


if __name__ == '__main__':
    raise SystemExit(main())
