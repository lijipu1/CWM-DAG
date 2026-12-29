"""Resume frozen full-episode latency with external memory backpressure.

Only orchestration changes. Completed measurements are reused; an interrupted
episode is archived by the existing runner and retried without changing inputs.
"""
from pathlib import Path
import json,os,signal,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker,wait_for_memory,available_memory_kb,worker_environment
from scripts.stage12_resources import ResourceMonitor,worker_admission
from scripts.stage12_benchmark import EVIDENCE,OUT,sha,write

START_KB=56_000_000
PAUSE_KB=54_000_000
INTERRUPT_KB=51_000_000
STABLE_SECONDS=30


def event(kind,**fields):
    row=dict(time=time.time(),event=kind,available_kb=available_memory_kb(),**fields)
    with (EVIDENCE/'isolated_resume_events.jsonl').open('a') as stream:
        stream.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)


def simulations(parent_pid=None):
    found=[]
    for folder in Path('/proc').iterdir():
        if not folder.name.isdigit():continue
        try:
            args=[v.decode() for v in (folder/'cmdline').read_bytes().split(b'\0') if v]
            if not args or not Path(args[0]).name.startswith('python'):continue
            if str(ROOT/'scripts/stage12_m2_benchmark.py') not in args:continue
            if '--group' not in args or args[args.index('--group')+1]!='m2_latency':continue
            parent=int(next(v.split()[1] for v in (folder/'status').read_text().splitlines() if v.startswith('PPid:')))
            if parent_pid is None or parent==parent_pid:found.append(int(folder.name))
        except (OSError,ValueError,UnicodeError):continue
    return found


def reserve_memory():
    event('waiting_for_stable_reserve',required_kb=START_KB,stable_seconds=STABLE_SECONDS)
    since=None
    while True:
        memory=available_memory_kb()
        if memory>=START_KB:
            since=time.monotonic() if since is None else since
            if time.monotonic()-since>=STABLE_SECONDS:return
        else:since=None
        time.sleep(2)


def latency_attempt():
    from scripts.stage12_latency import assert_isolated
    assert_isolated();assert not simulations()
    reserve_memory()
    log=EVIDENCE/'logs'/f'isolated_latency_resume_{time.time_ns()}.log'
    paused=False;interrupted=set()
    with log.open('x') as stream,worker_admission():
        child=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts/stage12_latency.py')],
            env=dict(os.environ,**worker_environment()),stdout=stream,stderr=subprocess.STDOUT)
    event('latency_dispatch_started',pid=child.pid,log=str(log.relative_to(ROOT)))
    try:
        while child.poll() is None:
            memory=available_memory_kb();active=simulations(child.pid)
            if memory<PAUSE_KB and not paused:
                os.kill(child.pid,signal.SIGSTOP);paused=True
                event('pause_dispatch',pid=child.pid,active=active)
            if memory<INTERRUPT_KB:
                for pid in active:
                    if pid not in interrupted:
                        try:os.kill(pid,signal.SIGINT)
                        except ProcessLookupError:continue
                        interrupted.add(pid);event('interrupt_for_memory',pid=pid)
            # An interrupted child returns nonzero, so this dispatcher can only
            # finalize the failure; it cannot advance to another episode.
            failed_child_finished=bool(interrupted and not active)
            all_done=len(list((OUT/'m2_latency').glob('*/*/complete.json')))==70 if paused and not active else False
            if paused and (memory>=START_KB or failed_child_finished or (all_done and memory>=48_000_000)):
                os.kill(child.pid,signal.SIGCONT);paused=False;event('resume_dispatch',pid=child.pid)
            time.sleep(2)
        result=child.wait()
        event('latency_dispatch_finished',pid=child.pid,returncode=result,interrupted_workers=sorted(interrupted))
        if result and not interrupted:
            raise RuntimeError(f'Unexpected latency failure; see {log.relative_to(ROOT)}')
        return result==0
    except BaseException:
        for pid in simulations(child.pid):
            try:os.kill(pid,signal.SIGINT)
            except ProcessLookupError:pass
        if child.poll() is None:
            if paused:os.kill(child.pid,signal.SIGCONT)
            os.kill(child.pid,signal.SIGINT)
            child.wait()
        raise


def main():
    protect_worker();wait_for_memory()
    frozen=json.loads((EVIDENCE/'frozen_before_eval.json').read_text())
    assert all(sha(ROOT/p)==h for p,h in frozen['files'].items())
    write(EVIDENCE/'isolated_resume_registration.json',dict(time=time.time(),source_sha256=sha(__file__),
        frozen_before_eval_sha256=sha(EVIDENCE/'frozen_before_eval.json'),
        start_kb=START_KB,pause_kb=PAUSE_KB,interrupt_kb=INTERRUPT_KB,stable_seconds=STABLE_SECONDS,
        scope='External dispatch only; identical full episodes and warm sample definition; no model or runtime changes.'))
    try:
        with ResourceMonitor(EVIDENCE/'resource_samples.jsonl'):
            while not latency_attempt():pass
            assert not simulations()
            reserve_memory()
            from scripts.stage12_continue_pipeline import call
            call('stage12_m2_metrics.py','--workers','4')
            from scripts.stage12_rl_contract_pipeline import augment_master
            augment_master();call('stage12_comparison_tables.py')
            write(EVIDENCE/'pipeline_complete.json',dict(empirical_matrix_completed=True,time=time.time(),
                figures_pending=True,revision='rl_admission_v3',isolated_latency_memory_resume=True))
    except BaseException as error:
        write(EVIDENCE/'isolated_resume_stop.json',dict(time=time.time(),reason=repr(error)));raise


if __name__=='__main__':main()
