"""Sequential Stage8 execution; never retries the official claim."""
from pathlib import Path
import json
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
E=ROOT/'stage8_evidence'

def main():
    def state(phase,**kw):
        (E/'training_pipeline_status.json').write_text(json.dumps(dict(phase=phase,time=time.time(),**kw),indent=2))
    def child(script,log):
        state(script)
        with (E/log).open('x') as f:
            subprocess.run([sys.executable,str(ROOT/'scripts'/script)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    while not (ROOT/'outputs/stage8_evolution_v1/selection.json').exists():time.sleep(5)
    try:
        child('stage8_gpu_finetune.py','gpu_training.log')
        child('stage8_qualify_flagship.py','qualification.log')
        q=json.loads((ROOT/'outputs/stage8_gpu_dreamer/flagship_training_qualification.json').read_text())
        if not q['qualified_for_frozen_dev']:
            state('training_not_safe_for_evaluation');return
        child('stage8_freeze.py','freeze.log')
        child('stage8_frozen_eval.py','frozen_dev.log')
        child('stage8_official_validation.py','official_validation.log')
        state('complete')
    except Exception as e:
        state('failed',error=repr(e));raise
if __name__=='__main__':main()
