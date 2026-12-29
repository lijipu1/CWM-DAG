"""Finish the authorized training experiment, without launching any evaluation seeds."""
from pathlib import Path
import json
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
E=ROOT/'stage7_evidence'
selection=ROOT/'outputs/stage7_evolution_v1/selection.json'

def main():
    while not selection.exists():time.sleep(5)
    status=E/'training_pipeline_status.json'
    def state(phase,**extra):status.write_text(json.dumps(dict(phase=phase,time=time.time(),**extra),indent=2)+'\n')
    state('gpu_collection_and_training')
    try:
        with (E/'gpu_training_pipeline.log').open('x') as f:
            subprocess.run([sys.executable,str(ROOT/'scripts/stage7_gpu_finetune.py')],cwd=ROOT,
                           stdout=f,stderr=subprocess.STDOUT,check=True)
        state('training_experiment_complete',dev_started=False,official_started=False)
    except Exception as exc:
        state('failed',error=repr(exc),dev_started=False,official_started=False)
        raise

if __name__=='__main__':main()
