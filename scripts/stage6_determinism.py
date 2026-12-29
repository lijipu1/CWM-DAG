"""Two independent CUDA SUMO runs per WM arm, on a registered training case."""
from pathlib import Path
import json
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage6_ablation_benchmark import ARMS,EVIDENCE,CHECKPOINT,case_dir,digest,write
GPU=ROOT/'outputs/stage6_gpu_dreamer'
frozen=json.loads((EVIDENCE/'frozen_before_heldout.json').read_text())
operator=Path(frozen['operators'][ARMS[4]]['path']);case=(1200,1.,1003);records=[]
for arm,checkpoint in ((ARMS[5],CHECKPOINT),(ARMS[6],Path(frozen['checkpoint']['path']))):
    roots=[]
    for repeat in (1,2):
        out=GPU/'determinism'/f'repeat_{repeat}';out.mkdir(exist_ok=True,parents=True);roots.append(case_dir(out,case)/arm/'pair/controlled')
        if (case_dir(out,case)/arm/'metrics.json').exists():continue
        with (out/(arm+'.log')).open('x') as f:
            subprocess.run([sys.executable,str(ROOT/'scripts/stage6_ablation_benchmark.py'),'--wm-worker',
                '--output',str(out),'--arm',arm,'--operator',str(operator),'--checkpoint',str(checkpoint),
                '--case',*map(str,case)],stdout=f,stderr=subprocess.STDOUT,check=True)
    hashes={name:[digest(p/name) for p in roots] for name in ('vehicle_summary.csv','vehicle_trajectory.csv','runtime/plan_log.jsonl')}
    assert all(h[0]==h[1] for h in hashes.values())
    records.append(dict(arm=arm,case=case,checkpoint_sha256=digest(checkpoint),backend='cuda',gpu=2,byte_identical=True,sha256=hashes))
write(GPU/'trajectory_determinism.json',records)
