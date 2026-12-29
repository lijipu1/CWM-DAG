"""Read-only process resource audit for the active Stage 13 workers."""
from pathlib import Path
import sys,time,os,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage13_common import OUT,EVIDENCE,write,environment,available_memory_kb,sha

def sample():
    workers=[];errors=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:
            args=(proc/'cmdline').read_bytes().decode().split('\0')
            if not any(x in ('scripts/stage13_benchmark.py','scripts/stage13_stress_benchmark.py') for x in args):continue
            env=dict(x.split('=',1) for x in (proc/'environ').read_bytes().decode().split('\0') if '=' in x)
            device=env.get('CUDA_VISIBLE_DEVICES');oom=int((proc/'oom_score_adj').read_text())
            active=any('outputs/stage13_trc/resource_locks/' in os.readlink(fd) for fd in (proc/'fd').iterdir())
            row=dict(pid=int(proc.name),device=device,oom_score_adj=oom,has_admission_handle=active,
                preallocation=env.get('XLA_PYTHON_CLIENT_PREALLOCATE'),memory_fraction=env.get('XLA_PYTHON_CLIENT_MEM_FRACTION'),
                omp=env.get('OMP_NUM_THREADS'),openblas=env.get('OPENBLAS_NUM_THREADS'))
            if device not in ('','1','2') or oom!=800 or row['preallocation']!='false' or row['memory_fraction']!='0.22' or row['omp']!='1' or row['openblas']!='1':errors.append(row)
            workers.append(row)
        except (OSError,ProcessLookupError,PermissionError):continue
    active=[w for w in workers if w['has_admission_handle']]
    cpu=sum(w['device']=='' for w in active);devices=[w['device'] for w in active if w['device']!='']
    if cpu>8 or len(devices)>2 or len(devices)!=len(set(devices)):errors.append(dict(cpu=cpu,devices=devices))
    return dict(time=time.time(),available_memory_gib=available_memory_kb()/1024**2,cpu_workers=cpu,accelerator_workers=len(devices),workers=workers,errors=errors)

def main():
    environment();path=OUT/'resource_samples.jsonl';summary_path=EVIDENCE/'resource_runtime_verification.json'
    summary=dict(samples=0,errors=[],max_cpu_workers=0,max_accelerator_workers=0,min_available_memory_gib=None,
        observation_scope='Periodic live snapshots beginning after initial batches; admission gates are enforced by the worker code, not inferred from these snapshots.',source_sha256=sha(__file__))
    while True:
        row=sample()
        with path.open('a') as f:f.write(json.dumps(row)+'\n')
        summary['samples']+=1;summary['errors']+=row['errors']
        summary['max_cpu_workers']=max(summary['max_cpu_workers'],row['cpu_workers'])
        summary['max_accelerator_workers']=max(summary['max_accelerator_workers'],row['accelerator_workers'])
        summary['min_available_memory_gib']=min(summary['min_available_memory_gib'] or float('inf'),row['available_memory_gib'])
        summary['passed']=not summary['errors'];summary['updated_time']=time.time();write(summary_path,summary)
        if (EVIDENCE/'stage13_master_summary.json').exists() and json.loads((EVIDENCE/'stage13_master_summary.json').read_text()).get('complete'):break
        time.sleep(10)

if __name__=='__main__':main()
