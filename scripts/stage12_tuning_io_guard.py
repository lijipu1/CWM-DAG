"""Limit active native tuning processes without changing any trial code."""
from pathlib import Path
import json
import os
import signal
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker,wait_for_memory


def main():
    protect_worker();wait_for_memory()
    stopped=set();active=set()
    path=ROOT/'stage12_evidence/tuning_io_throttle.jsonl'
    try:
        while True:
            workers=set();parent=False
            for p in Path('/proc').iterdir():
                if not p.name.isdigit():continue
                try:
                    args=[a.decode() for a in (p/'cmdline').read_bytes().split(b'\0') if a]
                    names={Path(a).name for a in args}
                    parent |= 'stage12_tuning_sharded.py' in names
                    if 'stage12_native.py' in names and '--tune' in args:workers.add(int(p.name))
                except (OSError,UnicodeError):continue
            if not workers and not parent:break
            active &= workers
            active.update(sorted(workers-active)[:max(0,16-len(active))])
            changes=[]
            for pid in sorted(workers-active-stopped):
                try:os.kill(pid,signal.SIGSTOP);stopped.add(pid);changes.append([pid,'pause'])
                except ProcessLookupError:pass
            for pid in sorted(active & stopped):
                try:os.kill(pid,signal.SIGCONT);changes.append([pid,'resume'])
                except ProcessLookupError:pass
                stopped.discard(pid)
            stopped &= workers
            if changes:
                with path.open('a') as f:f.write(json.dumps(dict(time=time.time(),limit=16,changes=changes,
                    note='Trial code unchanged; paused elapsed times are not isolated latency measurements.'))+'\n')
            time.sleep(2)
    finally:
        for pid in stopped:
            try:os.kill(pid,signal.SIGCONT)
            except ProcessLookupError:pass


if __name__=='__main__':main()
