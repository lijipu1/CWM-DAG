"""Move a worker's queue only after its current episode is safely published."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.stage13_common import *
from scripts.stage13_dispatch import start
import argparse,signal

def alive(pid):
    p=Path(f'/proc/{pid}/stat')
    return p.exists() and p.read_text().split(') ',1)[1][0]!='Z'

def register(pid):
    lock=OUT/'handoff.lock'
    with lock.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        p=OUT/'additional_worker_pids.json';ids=json.loads(p.read_text()) if p.exists() else []
        if pid not in ids:write(p,ids+[pid])

def main():
    p=argparse.ArgumentParser();p.add_argument('--pid',type=int,required=True);p.add_argument('--jobs',required=True)
    p.add_argument('--name',required=True);p.add_argument('--device',type=int);p.add_argument('--stress',action='store_true')
    p.add_argument('--require-proof');p.add_argument('--prepare-script');a=p.parse_args();environment()
    if a.device is None:register(os.getpid())
    if a.require_proof:
        while not Path(a.require_proof).exists():time.sleep(5)
        assert json.loads(Path(a.require_proof).read_text())['passed']
    current=None;latest=0.
    for path in OUT.glob('*/*/*/started.json'):
        if path.with_name('complete.json').exists():continue
        record=json.loads(path.read_text())
        if record['worker_pid']==a.pid and record['time']>latest:current=path.parent;latest=record['time']
    if current:
        write(OUT/(a.name+'_waiting.json'),dict(pid=a.pid,boundary=str(current),time=time.time()))
        while alive(a.pid) and not any((current/name).exists() for name in ('complete.json','failed.json','worker_error.json')):time.sleep(.5)
    # Detached workers may inherit SIGINT=SIG_IGN from the launcher. SIGTERM
    # is reliable; the boundary episode is already fully published. A next
    # episode racing this signal remains incomplete and is resumed from scratch.
    if alive(a.pid):os.kill(a.pid,signal.SIGTERM)
    while alive(a.pid):time.sleep(.5)
    for scratch in SCRATCH.glob('*_'+str(a.pid)):
        if not scratch.is_dir():continue
        archive=OUT/'interrupted_scratch'/scratch.name;archive.parent.mkdir(exist_ok=True)
        checks={str(p.relative_to(scratch)):sha(p) for p in scratch.rglob('*') if p.is_file()}
        shutil.copytree(scratch,archive,dirs_exist_ok=True)
        assert all(sha(archive/n)==h for n,h in checks.items())
        shutil.rmtree(scratch)
    if a.prepare_script:
        import subprocess
        env=dict(os.environ,**worker_environment());env.update(LD_PRELOAD='/proc/self/cwd/outputs/stage13_trc/compact_ssm.so',STAGE11_COMPACT_NATIVE_SSM='1')
        subprocess.run([PYTHON,'-u','-B',a.prepare_script],cwd=ROOT,env=env,check=True)
    child=start(json.loads(Path(a.jobs).read_text()),a.name,a.device,a.stress)
    if a.device is None:register(child.pid)
    write(OUT/(a.name+'_handoff.json'),dict(previous_pid=a.pid,pid=child.pid,completed_boundary=str(current),time=time.time()))

if __name__=='__main__':main()
