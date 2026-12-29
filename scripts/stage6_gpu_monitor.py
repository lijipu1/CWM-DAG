"""Read-only GPU/process samples; no process management or device mutations."""
from pathlib import Path
import subprocess,json,time
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'outputs/stage6_gpu_dreamer';out.mkdir(exist_ok=True)
while not (out/'monitor_stop').exists():
    sample=dict(time=time.time())
    for key,args in [('gpus',['--query-gpu=index,uuid,name,memory.used,memory.free,utilization.gpu','--format=csv,noheader']),('processes',['--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv,noheader'])]:
        p=subprocess.run(['nvidia-smi',*args],capture_output=True,text=True)
        sample[key]=p.stdout.splitlines();sample[key+'_returncode']=p.returncode
    sample['stage6_pids']=[]
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args=p.read_bytes().split(b'\0')
            if any(b'/scripts/stage6' in arg or arg.startswith(b'scripts/stage6') for arg in args):sample['stage6_pids'].append(int(p.parent.name))
        except (FileNotFoundError,PermissionError,ProcessLookupError):pass
    with (out/'gpu_samples.jsonl').open('a') as f:f.write(json.dumps(sample)+'\n')
    time.sleep(10)
