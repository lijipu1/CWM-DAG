"""Admission, process accounting and verified scratch archival for Stage 12."""
from contextlib import contextmanager
from pathlib import Path
import gc
import fcntl
import json
import os
import shutil
import subprocess
import threading
import time

from scripts.stage11_resources import protect_worker, wait_for_memory, available_memory_kb


@contextmanager
def worker_admission(device=None,training=False):
    """Serialize cross-dispatcher admission; never exceed two eval workers/device."""
    root=Path(__file__).resolve().parents[1]/'stage12_evidence'
    if device is not None and device not in (1,2,3):
        raise ValueError('Device is reserved or outside the permitted set')
    with (root/'worker_admission.lock').open('a') as lock:
        while True:
            fcntl.flock(lock,fcntl.LOCK_EX)
            counts={1:0,2:0,3:0}
            trainers={1:0,2:0,3:0}
            for proc in Path('/proc').iterdir():
                if not proc.name.isdigit():continue
                try:
                    args=[a.decode() for a in (proc/'cmdline').read_bytes().split(b'\0') if a]
                    if not args or not Path(args[0]).name.startswith('python'):continue
                    # Recognize future Stage 12 workers too; dispatchers inherit
                    # the multi-device mask and are excluded below.
                    if not any(Path(a).name.startswith('stage12_') and a.endswith('.py') for a in args):continue
                    env=dict(x.decode().split('=',1) for x in (proc/'environ').read_bytes().split(b'\0') if b'=' in x)
                    value=env.get('CUDA_VISIBLE_DEVICES','')
                    if value in ('1','2','3'):
                        counts[int(value)]+=1
                        trainers[int(value)]+=int('--train' in args)
                except (OSError,ValueError,UnicodeError):continue
            if available_memory_kb()>=48_000_000 and (device is None or
                    (counts[device]<(1 if training else 2) and not trainers[device]
                     and sum(counts.values())<6)):
                break
            fcntl.flock(lock,fcntl.LOCK_UN)
            time.sleep(1)
        try:
            wait_for_memory()
            yield
        finally:
            fcntl.flock(lock,fcntl.LOCK_UN)


@contextmanager
def episode_scratch(directory):
    directory = Path(directory)
    assert directory.parent == Path('/tmp/stage12_work')
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)
        gc.collect()


def archive_failure(directory, target, exception):
    from scripts.stage11_benchmark import sha, write, remove_transient_outputs
    if directory.exists():
        # An interrupted runner may not have emitted its vehicle summary yet.
        # Preserve unfinished trip records and raw evidence on failure.
        for name in ('candidate_phases.csv','tactical_decisions.csv','hdv_rule_decisions.csv'):
            (directory/'pair/controlled'/name).unlink(missing_ok=True)
        hashes = {str(p.relative_to(directory)): sha(p) for p in directory.rglob('*') if p.is_file()}
        shutil.copytree(directory, target, dirs_exist_ok=True)
        assert all(sha(target / name) == digest for name, digest in hashes.items())
        write(target / 'failed.json', dict(error=repr(exception), sha256=hashes, copied=True))


class ResourceMonitor:
    def __init__(self, path):
        self.path = Path(path)
        self.stop = threading.Event()

    def sample(self):
        workers = []
        for p in Path('/proc').iterdir():
            if not p.name.isdigit():
                continue
            try:
                args = [a.decode() for a in (p / 'cmdline').read_bytes().split(b'\0') if a]
                if not args or not Path(args[0]).name.startswith('python'):
                    continue
                scripts = [Path(a).name for a in args if Path(a).name.startswith('stage12_')
                           and (a.endswith('.py') or a=='stage12_tuning_io_guard_inline')]
                if not scripts:
                    continue
                env = dict(x.decode().split('=', 1) for x in (p / 'environ').read_bytes().split(b'\0') if b'=' in x)
                rss = next((int(x.split()[1]) for x in (p / 'status').read_text().splitlines() if x.startswith('VmRSS:')), 0)
                workers.append(dict(pid=int(p.name), process_name=Path(args[0]).name, scripts=scripts,
                    training='--train' in args,
                    devices=env.get('CUDA_VISIBLE_DEVICES'),
                    fraction=env.get('XLA_PYTHON_CLIENT_MEM_FRACTION'),
                    preallocate=env.get('XLA_PYTHON_CLIENT_PREALLOCATE'),
                    rss_kb=rss, oom=int((p / 'oom_score_adj').read_text())))
            except (OSError, ValueError, UnicodeError):
                continue
        # Query only the three permitted physical devices.
        result = subprocess.run(['nvidia-smi', '-i', '1,2,3',
            '--query-gpu=index,memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=10)
        row = dict(time=time.time(), available_kb=available_memory_kb(), workers=workers,
                   device_memory=result.stdout.strip(), monitor_returncode=result.returncode)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('a') as f:
            f.write(json.dumps(row) + '\n')

    def loop(self):
        while not self.stop.is_set():
            self.sample()
            self.stop.wait(5)

    def __enter__(self):
        self.sample()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()
        self.sample()
