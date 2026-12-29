"""Measured resource evidence for Stage 11 child processes."""
from pathlib import Path
import json,os,threading,time
from scripts.stage11_resources import available_memory_kb


class ResourceMonitor:
    def __init__(self,path):
        self.path=Path(path);self.stop=threading.Event()
    def sample(self):
        workers=[]
        names={'stage11_benchmark.py','stage11_m2_benchmark.py','stage11_metrics.py',
               'stage11_m2_metrics.py','stage11_conformal.py','stage11_latency.py'}
        for p in Path('/proc').iterdir():
            if not p.name.isdigit():continue
            try:
                args=[v.decode() for v in (p/'cmdline').read_bytes().split(b'\0') if v]
                if not any(Path(v).name in names for v in args):continue
                env=dict(v.decode().split('=',1) for v in (p/'environ').read_bytes().split(b'\0') if b'=' in v)
                status=dict(l.split(':',1) for l in (p/'status').read_text().splitlines() if ':' in l)
                workers.append(dict(pid=int(p.name),args=args,gpu=env.get('CUDA_VISIBLE_DEVICES',''),
                    fraction=env.get('XLA_PYTHON_CLIENT_MEM_FRACTION'),preallocate=env.get('XLA_PYTHON_CLIENT_PREALLOCATE'),
                    rss_kb=int(status.get('VmRSS','0 kB').split()[0]),oom=int((p/'oom_score_adj').read_text())))
            except (OSError,ValueError,UnicodeError):continue
        row=dict(time=time.time(),available_kb=available_memory_kb(),workers=workers)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.path.open('a') as f:f.write(json.dumps(row)+'\n')
    def loop(self):
        while not self.stop.is_set():
            self.sample();self.stop.wait(10)
    def __enter__(self):
        self.thread=threading.Thread(target=self.loop,daemon=True);self.thread.start();return self
    def __exit__(self,*args):
        self.stop.set();self.thread.join();self.sample()
