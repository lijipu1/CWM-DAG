"""Mandatory resource limits shared by Stage 11 and future experiment workers."""
from contextlib import contextmanager
from pathlib import Path
import gc
import os
import shutil
import time

GPU_IDS = (1, 2, 3)
CPU_WORKERS = 6
METRIC_WORKERS = 4
MIN_AVAILABLE_KB = 48_000_000
GPU_MEMORY_FRACTION = '0.22'


def protect_worker():
    try:
        Path('/proc/self/oom_score_adj').write_text('800')
    except OSError:
        pass


def available_memory_kb():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1])
    raise RuntimeError('MemAvailable is unavailable; refusing worker admission')


def wait_for_memory():
    while available_memory_kb() < MIN_AVAILABLE_KB:
        time.sleep(5)


def worker_environment(gpu=None):
    if gpu is not None and gpu not in GPU_IDS:
        raise ValueError('Stage 11 permits only physical GPUs 1, 2 and 3')
    return dict(CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),
                XLA_PYTHON_CLIENT_PREALLOCATE='false',
                XLA_PYTHON_CLIENT_MEM_FRACTION=GPU_MEMORY_FRACTION,
                OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                PYTHONDONTWRITEBYTECODE='1')


@contextmanager
def episode_scratch(directory):
    directory=Path(directory)
    assert directory.parent == Path('/tmp/stage11_work')
    try:
        yield directory
    finally:
        shutil.rmtree(directory,ignore_errors=True)
        gc.collect()


def metric_worker_init():
    protect_worker()
    os.environ.update(worker_environment())
