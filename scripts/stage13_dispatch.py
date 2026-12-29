"""Resume-safe bounded continuation; development selection precedes every V6 test."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage13_common import *
import subprocess,collections,argparse

def done(job):return (OUT/job['group']/case_name(job['case'])/job['method']/'complete.json').exists()
def alive(pid):
 try:os.kill(pid,0);return True
 except ProcessLookupError:return False

def start(jobs,name,device=None,stress=False):
 path=OUT/(name+'_jobs.json');write(path,jobs)
 env=os.environ.copy();env.update(worker_environment(device));env.update(
    LD_PRELOAD='/proc/self/cwd/outputs/stage13_trc/compact_ssm.so',STAGE11_COMPACT_NATIVE_SSM='1')
 log=(OUT/(name+'.log')).open('a')
 cmd=[PYTHON,'-u','-B','scripts/stage13_stress_benchmark.py' if stress else 'scripts/stage13_benchmark.py','--jobs',str(path)]
 if device is not None:cmd+=['--device',str(device)]
 child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 write(OUT/(name+'_process.json'),dict(pid=child.pid,jobs=len(jobs),device=device,command=cmd));return child

def progress(jobs):
 counts=collections.Counter();expected=collections.Counter(j['group'] for j in jobs);mismatches=[];byte_differences=[];incomplete=0;observations=set()
 for j in jobs:
  if not done(j):continue
  counts[j['group']]+=1
  m=json.loads((OUT/j['group']/case_name(j['case'])/j['method']/'metrics.json').read_text())
  checks=m.get('stage12_equivalence')
  if checks:
   if not all(checks[k] for k in ('vehicle_outcomes_exact','total_collisions_exact','icv_collisions_exact','any3_exact')):mismatches.append(j['id'])
   if not checks['trajectory_bytes_exact']:byte_differences.append(j['id'])
  observations.add(m.get('reused_from') or str((OUT/j['group']/case_name(j['case'])/j['method']).relative_to(ROOT)))
  incomplete+=m['completed']<m['generated_population']
 state=dict(complete=False,branch='codex/trc-stage13-robustness-ablation-20261203',base_commit='c6cec7e',
     registered_episode_count=len(jobs),completed_episode_count=sum(counts.values()),expected_by_group=dict(expected),
     completed_by_group=dict(counts),canonical_equivalence_failures=mismatches,
     canonical_trajectory_byte_differences=byte_differences,unique_registered_simulation_observations=len(observations),
     episodes_with_unfinished_vehicles=incomplete,unfinished_vehicles_excluded=False,
     memory_available_gib=available_memory_kb()/1024**2,updated_unix_time=time.time(),
     status='Experiments running; final acceptance and commit remain pending')
 write(EVIDENCE/'stage13_master_summary.json',state)
 return state

def main():
 p=argparse.ArgumentParser();p.add_argument('--initial-cpu-pids',nargs='*',type=int,default=[])
 p.add_argument('--initial-device1',type=int);p.add_argument('--initial-device2',type=int);a=p.parse_args()
 environment();jobs=json.loads((EVIDENCE/'protocol.json').read_text())['jobs'];phase2=False;phase2_device1=False;cpu2=False;children=[]
 saved=OUT/'dispatcher_state.json'
 if saved.exists():
  previous=json.loads(saved.read_text());phase2=previous['phase2'];cpu2=previous['cpu2']
 while True:
  state=progress(jobs)
  if not phase2 and all(done(j) for j in jobs if j['group'].startswith('dev_')) and not alive(a.initial_device2):
   from scripts.stage13_aggregate import select_dev
   if not (EVIDENCE/'exact_crn_dev_selection.json').exists():select_dev()
   children.append(start(dict(shared_queue=str(OUT/'shared_inference_jobs.json')),'shared_device2',2,True));phase2=True
  extra=OUT/'additional_worker_pids.json';pids=json.loads(extra.read_text()) if extra.exists() else []
  if not cpu2 and not any(alive(pid) for pid in a.initial_cpu_pids+pids):
   pending=[j for j in jobs if (j.get('topology') or j['method'] not in ('CWM-DAG','V6','V6-noOcc','V6-noNCF','PPO','MAPPO','SAC','DreamerV3-Actor')) and not done(j)]
   for i in range(8):
    if pending[i::8]:children.append(start(pending[i::8],f'phase2_cpu_{i}',None,True))
   cpu2=True
  if state['completed_episode_count']==len(jobs):break
  write(OUT/'dispatcher_state.json',dict(phase2=phase2,cpu2=cpu2,child_pids=[p.pid for p in children],time=time.time()))
  time.sleep(30)
 print('All registered episodes have completion records; statistical and figure acceptance still required',flush=True)

if __name__=='__main__':main()
