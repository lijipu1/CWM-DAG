from pathlib import Path
import json,os,time
from scripts.stage12_metric_pool import MemoryGuardedPool,ROOT


def test_real_spawn_has_parent_admission_and_child_oom_protection():
    start=time.time_ns()
    with MemoryGuardedPool(max_workers=2) as pool:
        assert list(pool.map(abs,[-1,-2,-3,-4]))==[1,2,3,4]
        pid=pool.submit(os.getpid).result()
        assert int(Path(f'/proc/{pid}/oom_score_adj').read_text())==800
    directory=ROOT/'stage12_evidence/metric_worker_admission'
    launches=[json.loads(p.read_text()) for p in directory.glob('launch_*.json')]
    launches=[r for r in launches if r['time_ns']>=start]
    children=[json.loads(p.read_text()) for p in directory.glob('worker_*.json')]
    children=[r for r in children if r['time_ns']>=start]
    assert 1<=len(launches)<=2
    assert {r['pid'] for r in launches}=={r['pid'] for r in children}
    assert all(r['available_kb_before_spawn']>=48_000_000 for r in launches)
    assert all(r['oom_score_adj']==800 for r in children)
