"""Read-only GPU observation of this experiment; never signals any process."""
from pathlib import Path
import json
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/stage8_gpu_dreamer'

def main():
    expected=subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    while True:
        rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
                                      '--format=csv,noheader,nounits'],text=True).splitlines()
        owned=[];other=0
        for row in rows:
            uuid,pid,memory=(x.strip() for x in row.split(','))
            proc=Path('/proc')/pid
            try:
                cmd=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode()
                if str(ROOT/'scripts/stage8_') not in cmd:
                    other+=1;continue
                fields=(proc/'environ').read_bytes().split(b'\0')
                environment={k.decode():v.decode() for k,v in (x.split(b'=',1) for x in fields if b'=' in x)
                             if k in (b'CUDA_VISIBLE_DEVICES',b'JAX_PLATFORMS')}
            except (FileNotFoundError,PermissionError):continue
            assert uuid==expected, 'Owned training process appeared on an unauthorized GPU'
            owned.append(dict(pid=int(pid),gpu_uuid=uuid,memory_mib=int(memory),environment=environment))
        with (OUT/'gpu_samples_stage8.jsonl').open('a') as f:
            f.write(json.dumps(dict(time=time.time(),owned=owned,other_gpu_processes=other,processes_signaled=False))+'\n')
        state=OUT/'status.json'
        pipeline=ROOT/'stage8_evidence/training_pipeline_status.json'
        try:
            if (state.exists() and json.loads(state.read_text()).get('stage')=='complete') or (
                    pipeline.exists() and json.loads(pipeline.read_text()).get('phase')=='failed'):break
        except json.JSONDecodeError:pass
        time.sleep(2)

if __name__=='__main__':main()
