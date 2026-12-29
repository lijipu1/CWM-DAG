"""Resume tuning shards while adopting already running native workers."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import os
import signal
import subprocess
import sys
import threading
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage12_signal_tuning import CASES,summarize
from scripts.stage12_benchmark import EVIDENCE,write,case_name,sha
from scripts.stage11_resources import protect_worker,wait_for_memory,worker_environment
from scripts.stage11_native_ssm import launch_environment
from scripts.stage12_resources import ResourceMonitor
LOCK=threading.Lock()


def main():
    protect_worker();wait_for_memory()
    running={};parents=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            args=[a.decode() for a in (p/'cmdline').read_bytes().split(b'\0') if a]
            names=[Path(a).name for a in args]
            if 'stage12_signal_tuning.py' in names:parents.append(int(p.name))
            if 'stage12_native.py' in names and '--tune' in args:
                i=args.index('--case');case=(int(args[i+1]),float(args[i+2]),int(args[i+3]))
                running[case]=int(p.name)
        except (OSError,ValueError,UnicodeError):continue
    write(EVIDENCE/'tuning_scheduler_handoff.json',dict(time=time.time(),
        parents=parents,adopted=[dict(case=k,pid=v) for k,v in running.items()],
        concurrency=24,reason='Native workers measured far below memory limits; no episode interrupted, no trial definition changed.',
        source_sha256=sha(Path(__file__))))
    with ResourceMonitor(EVIDENCE/'resource_samples.jsonl'):
        for pid in parents:os.kill(pid,signal.SIGTERM)
        env=dict(os.environ,**worker_environment(),**launch_environment())
        def launch(case):
            if case in running:
                pid=running[case]
                while True:
                    try:
                        state=Path(f'/proc/{pid}/stat').read_text().split()[2]
                        if state=='Z':break
                    except FileNotFoundError:break
                    time.sleep(5)
            path=EVIDENCE/'logs'/('tune_resume_'+case_name(case)+'.log')
            with path.open('a') as log,LOCK:
                wait_for_memory()
                child=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts/stage12_native.py'),
                    '--case',*map(str,case),'--method','Signal-Control','--group','signal_tuning','--tune'],
                    stdout=log,stderr=subprocess.STDOUT,env=env)
            code=child.wait();print(json.dumps(dict(case=case,returncode=code)),flush=True)
            return dict(case=case,returncode=code)
        with ThreadPoolExecutor(max_workers=24) as pool:results=list(pool.map(launch,CASES))
    write(EVIDENCE/'signal_tuning_processes_resumed.json',results)
    summarize()


if __name__=='__main__':main()
