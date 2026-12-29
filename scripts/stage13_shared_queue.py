"""Two-device work sharing without simultaneous episodes on one device."""
from scripts.stage13_common import *

def alive(pid):
    p=Path(f'/proc/{pid}/stat')
    return p.exists() and p.read_text().split(') ',1)[1][0]!='Z'

def shared_jobs(path):
    path=Path(path);jobs=json.loads(path.read_text())
    prefix='shared_cpu' if path.name.startswith('shared_cpu') else 'shared_inference'
    state_path=OUT/(prefix+'_state.json');lock_path=OUT/(prefix+'_queue.lock')
    while True:
        selected=None;waiting=False
        with lock_path.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            state=json.loads(state_path.read_text()) if state_path.exists() else dict(claims={},failures={})
            for job in jobs:
                key=job['id'];d=OUT/job['group']/case_name(job['case'])/job['method']
                if (d/'complete.json').exists():continue
                if key in state['failures']:continue
                started=d/'started.json'
                if started.exists() and not any((d/n).exists() for n in ('failed.json','worker_error.json')):
                    previous=json.loads(started.read_text())
                    if alive(previous['worker_pid']):waiting=True;continue
                if job['method'] in ('V6','V6-noOcc','V6-noNCF') and not (EVIDENCE/'exact_crn_dev_selection.json').exists():waiting=True;continue
                owner=state['claims'].get(key)
                if owner and alive(owner['pid']):waiting=True;continue
                selected=job;state['claims'][key]=dict(pid=os.getpid(),time=time.time());break
            write(state_path,state)
        if selected is None:
            if waiting:time.sleep(5);continue
            return
        yield selected
        with lock_path.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);state=json.loads(state_path.read_text());key=selected['id']
            d=OUT/selected['group']/case_name(selected['case'])/selected['method']
            if not (d/'complete.json').exists():state['failures'][key]=dict(pid=os.getpid(),time=time.time(),path=str(d))
            state['claims'].pop(key,None);write(state_path,state)
