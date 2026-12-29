"""Stop a superseded matrix without allowing a draining queue to launch work."""
from pathlib import Path
import json,os,signal,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker,wait_for_memory
from scripts.stage12_resources import ResourceMonitor
from scripts.stage12_benchmark import EVIDENCE,OUT,sha,write


def main():
    protect_worker();wait_for_memory()
    dispatcher=2516373;supervisor=2490884
    assert b'stage12_batch.py' in (Path('/proc')/str(dispatcher)/'cmdline').read_bytes()
    os.kill(dispatcher,signal.SIGSTOP)
    children=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            status=(p/'status').read_text();ppid=int(next(s.split()[1] for s in status.splitlines() if s.startswith('PPid:')))
            if ppid==dispatcher and b'stage12_benchmark.py' in (p/'cmdline').read_bytes():children.append(int(p.name))
        except (OSError,StopIteration):pass
    write(EVIDENCE/'first_grid_retirement_started.json',dict(time=time.time(),dispatcher=dispatcher,
        supervisor=supervisor,children=children,reason='Superseded after documented current-entry authority defect. Queued work is stopped before signalling children; all completed and interrupted evidence is retained.'))
    with ResourceMonitor(EVIDENCE/'resource_samples.jsonl'):
        for pid in children:
            try:os.kill(pid,signal.SIGINT)
            except ProcessLookupError:pass
        started=time.time()
        while True:
            live=[]
            for pid in children:
                p=Path('/proc')/str(pid)/'status'
                if p.exists() and '\nState:\tZ' not in p.read_text():live.append(pid)
            if not live:break
            if time.time()-started>300:raise RuntimeError(f'Workers still archiving; no source edits permitted: {live}')
            time.sleep(2)
        for pid in (dispatcher,supervisor):
            try:os.kill(pid,signal.SIGKILL)
            except ProcessLookupError:pass
    rows=[]
    for p in (OUT/'scan').glob('*/*/complete.json'):
        row=json.loads(p.read_text());rows.append(dict(path=str(p.relative_to(ROOT)),sha256=sha(p),result=row))
    failures=[str(p.relative_to(ROOT)) for p in (OUT/'scan').glob('*/*/failed.json')]
    scratch=[str(p) for p in Path('/tmp/stage12_work').glob('scan_*')]
    assert not scratch,scratch
    write(EVIDENCE/'first_grid_retirement.json',dict(time=time.time(),completed_runs=len(rows),expected_runs=720,
        completed=rows,interrupted=failures,unstarted_or_interrupted_runs=720-len(rows),scratch_cleaned=True,
        frozen_inputs_sha256=sha(EVIDENCE/'frozen_before_eval.json'),reason='Original records are superseded, not deleted or counted as successful final evaluation.'))
    print(json.dumps(dict(completed=len(rows),interrupted=len(failures),scratch_cleaned=True)))


if __name__=='__main__':main()
