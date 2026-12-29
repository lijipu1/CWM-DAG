import time,sys,subprocess
from pathlib import Path
r=Path(__file__).resolve().parents[1]
while any(len(list((r/'outputs/stage9_trc_benchmark').glob('f*/'+m+'/complete.json')))<36 for m in ['PPO','MAPPO','SAC','DreamerV3-Actor']):time.sleep(10)
subprocess.run([sys.executable,str(r/'scripts/stage9_latency.py')],check=True)
