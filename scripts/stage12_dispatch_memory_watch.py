"""Pause only the owned evaluation dispatcher to reserve RAM for live episodes.

Children keep running. No simulation source, parameter or archived result changes.
This helper must exit before isolated latency measurement begins.
"""
from pathlib import Path
import argparse,json,os,signal,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker,wait_for_memory


def available():
    for row in Path('/proc/meminfo').read_text().splitlines():
        if row.startswith('MemAvailable:'):return int(row.split()[1])
    raise RuntimeError('MemAvailable is unavailable')


def main():
    protect_worker();wait_for_memory()
    parser=argparse.ArgumentParser();parser.add_argument('pid',type=int)
    parser.add_argument('--group',choices=('scan','m2_sota','m2_calibration'),default='scan')
    parser.add_argument('--pause-below-kb',type=int,default=54_000_000)
    parser.add_argument('--resume-at-kb',type=int,default=62_000_000);args=parser.parse_args()
    assert 48_000_000<args.pause_below_kb<args.resume_at_kb
    command=Path(f'/proc/{args.pid}/cmdline')
    def owned():
        try:parts=[p.decode() for p in command.read_bytes().split(b'\0') if p]
        except (FileNotFoundError,ProcessLookupError):return False
        return (str(ROOT/'scripts/stage12_batch.py') in parts and '--group' in parts
                and parts[parts.index('--group')+1]==args.group)
    assert owned(),'The target must be the requested active Stage 12 evaluation dispatcher'
    log=ROOT/'stage12_evidence/dispatch_memory_pauses.jsonl';paused=False
    def record(event,memory):
        with log.open('a') as stream:
            stream.write(json.dumps(dict(time=time.time(),pid=args.pid,group=args.group,event=event,available_kb=memory,
                pause_below_kb=args.pause_below_kb,resume_at_kb=args.resume_at_kb,
                scope='Dispatcher only; live episodes continue unchanged.'))+'\n')
        print(event,memory,flush=True)
    def stop(signum,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    try:
        while owned():
            memory=available()
            if not paused and memory<args.pause_below_kb:
                os.kill(args.pid,signal.SIGSTOP);paused=True;record('pause',memory)
            elif paused and memory>=args.resume_at_kb:
                os.kill(args.pid,signal.SIGCONT);paused=False;record('resume',memory)
            time.sleep(5)
    finally:
        if paused and owned():os.kill(args.pid,signal.SIGCONT);record('resume_on_watch_exit',available())
        record('watch_finished',available())


if __name__=='__main__':main()
