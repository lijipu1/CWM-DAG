"""Check memory before each metric process is spawned, and record its protection."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,multiprocessing,os,time
from scripts.stage11_resources import metric_worker_init,wait_for_memory,available_memory_kb
from scripts.stage12_resources import worker_admission
ROOT=Path(__file__).resolve().parents[1]


def protected_metric_init():
    metric_worker_init();wait_for_memory();os.environ['JAX_PLATFORMS']='cpu'
    score=int(Path('/proc/self/oom_score_adj').read_text());assert score==800
    directory=ROOT/'stage12_evidence/metric_worker_admission';directory.mkdir(exist_ok=True)
    now=time.time_ns()
    (directory/f'worker_{os.getpid()}_{now}.json').write_text(json.dumps(dict(
        pid=os.getpid(),parent=os.getppid(),time_ns=now,oom_score_adj=score,
        available_kb_at_initialization=available_memory_kb(),role='CPU-only offline metrics'),indent=2)+'\n')


class MemoryGuardedPool(ProcessPoolExecutor):
    def __init__(self,max_workers):
        super().__init__(max_workers=max_workers,mp_context=multiprocessing.get_context('spawn'),
            initializer=protected_metric_init)

    def _spawn_process(self):
        # This narrow hook matches the installed, frozen Python implementation.
        # Spawn starts one process per call; every launch has its own check.
        with worker_admission():
            available=available_memory_kb();assert available>=48_000_000
            before=set(self._processes);super()._spawn_process()
            added=set(self._processes)-before;assert len(added)==1
            directory=ROOT/'stage12_evidence/metric_worker_admission';directory.mkdir(exist_ok=True)
            now=time.time_ns();pid=added.pop()
            (directory/f'launch_{pid}_{now}.json').write_text(json.dumps(dict(
                pid=pid,parent=os.getpid(),time_ns=now,available_kb_before_spawn=available),indent=2)+'\n')
