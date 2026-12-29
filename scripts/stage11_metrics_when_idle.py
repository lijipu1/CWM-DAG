"""Cache M1 metrics after all CPU simulations finish, before the last Ours run."""
from pathlib import Path
from collections import Counter
import os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_benchmark import OUT,EVIDENCE
from scripts.stage11_dynamic import running_workers
from scripts.stage11_resources import protect_worker,wait_for_memory,worker_environment


def main():
    protect_worker()
    while True:
        counts=Counter(p.parent.name for p in (OUT/'scan').glob('*/*/complete.json'))
        if sum(counts.values())>=324 or (EVIDENCE/'m1_frozen_final.json').exists():return
        ready=counts=={'Ours':89,'VTL-Phase':78,'Signal-Control':78,'NonCoop-Rule':78}
        if ready and not any(not w['gpu'] for w in running_workers()):break
        time.sleep(5)
    wait_for_memory()
    with (EVIDENCE/'metrics_pre_final.log').open('w') as log:
        code=subprocess.call([sys.executable,'-u',str(ROOT/'scripts/stage11_metrics.py'),'--workers','4'],
            stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,**worker_environment()),cwd=ROOT)
    if code:raise RuntimeError(f'Incremental metrics failed: {code}')


if __name__=='__main__':main()
