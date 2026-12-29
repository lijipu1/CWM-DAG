"""Resume-safe ordered Stage 6 execution after the fixed-budget evolution."""
from pathlib import Path
import json
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage6_ablation_benchmark import OUT,EVIDENCE,CHECKPOINT,write
GPU=ROOT/'outputs/stage6_gpu_dreamer';GPU.mkdir(exist_ok=True)
while True:
    status=OUT/'status.json'
    if status.exists() and json.loads(status.read_text()).get('stage')=='operators_frozen':break
    time.sleep(5)
def child(script,args,log):
    if log.exists():
        i=1
        while log.with_name(log.stem+f'_resume{i}'+log.suffix).exists():i+=1
        log=log.with_name(log.stem+f'_resume{i}'+log.suffix)
    with log.open('x') as f:subprocess.run([sys.executable,str(ROOT/'scripts'/script),*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
if (GPU/'monitor_stop').exists():
    (GPU/'monitor_stop').rename(GPU/f'monitor_stop_{time.time_ns()}')
monitor=subprocess.Popen([sys.executable,str(ROOT/'scripts/stage6_gpu_monitor.py')],cwd=ROOT)
try:
    child('stage6_gpu_finetune.py',[],EVIDENCE/'gpu_pipeline.log')
    checkpoint=json.loads((GPU/'checkpoint_selection.json').read_text())['path']
    for kind,cp in [('pretrain',str(CHECKPOINT)),('finetuned',checkpoint)]:
        child('stage6_real_inference_check.py',[cp,str(GPU/(kind+'_real_smoke.json'))],GPU/(kind+'_real_smoke.log'))
    child('stage6_determinism.py',[],EVIDENCE/'determinism.log')
    child('stage6_ablation_benchmark.py',['--phase','heldout'],EVIDENCE/'heldout.log')
    write(EVIDENCE/'execution_status.json',dict(stage='ready_for_report',time=time.time()))
except Exception as e:
    write(EVIDENCE/'execution_status.json',dict(stage='failed',error=repr(e),time=time.time()));raise
finally:
    (GPU/'monitor_stop').touch();monitor.wait(timeout=30)
