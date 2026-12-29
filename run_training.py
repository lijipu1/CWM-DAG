#!/usr/bin/env python3
"""Start fresh teacher-free training from the matching historical pair."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description='以 v348 权重初始化一轮新的 Dreamer 交互训练')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--max-iterations', type=int, default=1)
    p.add_argument('--device', choices=['cuda'], default='cuda')
    a = p.parse_args()
    output = (ROOT/a.output).resolve()
    if not output.is_relative_to(ROOT) or output.exists():
        p.error('请在解压目录内使用尚不存在的输出路径。')
    env = dict(os.environ, JAX_PLATFORMS=a.device, XLA_PYTHON_CLIENT_PREALLOCATE='false',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    cmd = [sys.executable, str(ROOT/'scripts/162_train_v39_online.py'),
           '--config', str(ROOT/'configs/historical_v348.yaml'), '--output', str(output),
           '--max-iterations', str(a.max_iterations),
           '--bootstrap-world-model-checkpoint', str(ROOT/'weights/world_model'),
           '--bootstrap-actor-checkpoint', str(ROOT/'weights/actor')]
    return subprocess.run(cmd, cwd=ROOT, env=env).returncode


if __name__ == '__main__':
    raise SystemExit(main())
