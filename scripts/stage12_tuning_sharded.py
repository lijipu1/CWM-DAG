"""Bounded native parallelism with exact episode-function preservation."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import ast
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage12_signal_tuning import CASES,summarize
from scripts.stage12_benchmark import EVIDENCE,OUT,write,case_name,sha
from scripts.stage11_resources import protect_worker,wait_for_memory,worker_environment
from scripts.stage11_native_ssm import launch_environment
from scripts.stage12_resources import ResourceMonitor
LOCK=threading.Lock()


def alive(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().split()[2]!='Z'
    except FileNotFoundError:return False


def main():
    protect_worker();wait_for_memory()
    native_path=ROOT/'scripts/stage12_native.py'
    before=json.loads((EVIDENCE/'native_function_contract.json').read_text())
    after={n.name:hashlib.sha256(ast.dump(n,include_attributes=False).encode()).hexdigest()
           for n in ast.parse(native_path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in before}
    assert before==after, 'Episode generation and execution must remain identical'
    parents=[];children=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            args=[x.decode() for x in (p/'cmdline').read_bytes().split(b'\0') if x]
            names={Path(a).name for a in args}
            if names & {'stage12_signal_tuning.py','stage12_signal_tuning_resume.py'}:parents.append(int(p.name))
            if 'stage12_native.py' in names and '--tune' in args:children.append(int(p.name))
        except (OSError,UnicodeError):continue
    write(EVIDENCE/'tuning_shard_amendment.json',dict(time=time.time(),parents=parents,workers=children,
        worker_limit=64,shards_per_case=8,episode_function_ast_sha256=after,episode_functions_identical=True,
        native_source_sha256=sha(native_path),reason='Partition the unchanged complete grid; preserve completed trials and interrupted attempts.'))
    with ResourceMonitor(EVIDENCE/'resource_samples.jsonl'):
        for pid in parents:os.kill(pid,signal.SIGTERM)
        for pid in children:
            if alive(pid):os.kill(pid,signal.SIGINT)
        while any(alive(pid) for pid in children):time.sleep(1)
        attempts=[]
        for case in CASES:
            parent=OUT/'signal_tuning'/case_name(case)/'Signal-Control'
            for path in parent.glob('*'):
                if path.is_dir() and not (path/'complete.json').exists():
                    dest=OUT/'signal_tuning_interrupted'/case_name(case)/path.name
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    assert not dest.exists()
                    path.rename(dest);attempts.append(str(dest.relative_to(ROOT)))
        write(EVIDENCE/'tuning_interrupted_attempts.json',dict(paths=attempts,excluded_from_selection=True))
        env=dict(os.environ,**worker_environment(),**launch_environment())
        def launch(job):
            case,shard=job
            log=EVIDENCE/'logs'/f'tune_shard_{case_name(case)}_{shard}.log'
            with log.open('x') as f,LOCK:
                wait_for_memory()
                child=subprocess.Popen([sys.executable,'-u',str(native_path),'--case',*map(str,case),
                    '--method','Signal-Control','--group','signal_tuning','--tune','--shards','8','--shard',str(shard)],
                    env=env,stdout=f,stderr=subprocess.STDOUT)
            code=child.wait();result=dict(case=case,shard=shard,returncode=code)
            print(json.dumps(result),flush=True);return result
        jobs=[(case,shard) for case in sorted(CASES,reverse=True) for shard in range(8)]
        with ThreadPoolExecutor(max_workers=64) as pool:results=list(pool.map(launch,jobs))
    write(EVIDENCE/'signal_tuning_sharded_processes.json',results)
    summarize()


if __name__=='__main__':main()
