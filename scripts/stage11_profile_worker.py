"""Low-duty diagnostic profiling; simulation decisions use no wall clock."""
from pathlib import Path
import cProfile,os,runpy,signal,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker
protect_worker()
profile=cProfile.Profile();enabled=False;last_dump=time.monotonic()
directory=ROOT/'stage11_evidence/cpu_profiles';directory.mkdir(exist_ok=True)
target=directory/f'worker_{os.getpid()}.pstats'


def toggle(signum,frame):
    global enabled,last_dump
    if enabled:
        profile.disable();enabled=False
        if time.monotonic()-last_dump>=60:
            profile.dump_stats(str(target));last_dump=time.monotonic()
        signal.setitimer(signal.ITIMER_REAL,.95)
    else:
        profile.enable();enabled=True
        signal.setitimer(signal.ITIMER_REAL,.05)


signal.signal(signal.SIGALRM,toggle)
signal.setitimer(signal.ITIMER_REAL,.95)
script=sys.argv[1];sys.argv=sys.argv[1:]
try:runpy.run_path(script,run_name='__main__')
finally:
    signal.setitimer(signal.ITIMER_REAL,0);profile.disable();profile.dump_stats(str(target))
