#!/usr/bin/env python3
"""Read-only instrumentation of frozen official prefixes; writes evidence and outputs.
No route regeneration, controller edits, safety-gate changes, or result rewrites.
The replay ends after the requested prefix, not a completed evaluation episode.
"""
import os,sys,json,csv,hashlib,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from scripts import stage10_benchmark as b
DEST=ROOT/'stage10_evidence/replay_traces'
def main():
 p=argparse.ArgumentParser();p.add_argument('--method',choices=['NonCoop-Rule','VTL-Phase','Ours'],required=True)
 p.add_argument('--flow',type=int,default=1200);p.add_argument('--penetration',type=float,default=.8);p.add_argument('--seed',type=int,default=42)
 p.add_argument('--begin',type=float,default=266.);p.add_argument('--end',type=float,default=280.)
 p.add_argument('--dest',type=Path,default=DEST);a=p.parse_args()
 dest=a.dest.resolve();assert dest.is_relative_to(ROOT/'stage10_evidence'),dest
 b.environment(a.method=='Ours')
 import yaml,libsumo
 case=(a.flow,a.penetration,a.seed);begin,end=a.begin,a.end;dest.mkdir(parents=True,exist_ok=True)
 runtime=ROOT/'outputs/stage10_replay_prefixes'/dest.name;runtime.mkdir(parents=True,exist_ok=True)
 from scripts.stage10_metrics import folder
 source=folder(case,a.method)
 assert (source/'episode_summary.json').exists(), 'Official case must finish before replay'
 frozen=json.loads((ROOT/'stage10_evidence/frozen_before_eval.json').read_text())
 # Verify all frozen evaluation inputs before adding read-only observation hooks.
 mismatches=[s for s,h in frozen['files'].items() if b.sha(ROOT/s)!=h]
 assert not mismatches,mismatches
 expected={}
 for r in csv.DictReader((source/'vehicle_trajectory.csv').open()):
  t=round(float(r['simulation_time']),1)
  if begin<=t<=end:expected[(t,r['vehicle_id'])]=r
 path=dest/(a.method+'.jsonl');assert not path.exists(),'Keep prior evidence; choose a new output if replaying.'
 n=0;seen=set();maxerr=0.;original=libsumo.simulationStep
 class PrefixComplete(Exception):pass
 with path.open('x') as out:
  def step(*args,**kw):
   nonlocal n,maxerr
   if libsumo.simulation.getTime()>=end-1e-6:raise PrefixComplete()
   ret=original(*args,**kw);t=round(libsumo.simulation.getTime(),1)
   if t>=begin:
    vs=[]
    for vid in libsumo.vehicle.getIDList():
     x,y=libsumo.vehicle.getPosition(vid);v=libsumo.vehicle.getSpeed(vid)
     rec=dict(veh_id=vid,x=x,y=y,angle=libsumo.vehicle.getAngle(vid),speed=v,is_icv=libsumo.vehicle.getTypeID(vid)=='ICV',lane=libsumo.vehicle.getLaneID(vid),length=libsumo.vehicle.getLength(vid),width=libsumo.vehicle.getWidth(vid))
     key=(t,vid);ref=expected[key];seen.add(key)
     err=max(abs(x-float(ref['x'])),abs(y-float(ref['y'])),abs(v-float(ref['speed'])))
     assert err<=.000501,(a.method,key,err)
     assert rec['is_icv']==(ref['vehicle_type']=='ICV')
     maxerr=max(maxerr,err);n+=1
     rec['inside']=ref['inside_target_junction']=='True'
     rec['distance_to_stop_line']=float(ref['distance_to_stop_line']) if ref['distance_to_stop_line'] else None
     vs.append(rec)
    out.write(json.dumps(dict(time=t,vehicles=vs),separators=(',',':'))+'\n');out.flush()
   return ret
  libsumo.simulationStep=step
  try:
   if a.method=='NonCoop-Rule':
    from src.env.sumo_env import SumoEnv
    raw=yaml.safe_load((source.parent/'native_baseline_config.yaml').read_text());raw['paths']['output_dir']=str(runtime/'native_runtime')
    config=dest/'native_config.yaml';config.write_text(yaml.safe_dump(raw))
    cmd=SumoEnv._libsumo_command
    SumoEnv._libsumo_command=lambda self,*args,**kw:cmd(self,*args,**kw)+['--collision.check-junctions','true']
    env=SumoEnv(ROOT,prefer_libsumo=True);env.reset(config)
    while not env.done:env.step()
   else:
    b.OUT=runtime/'instrumented_runs';ranker=None
    if a.method=='Ours':
     from src.wmrl.counterfactual_passby_scorer import LiveDreamerRanker
     cp=Path(frozen['checkpoint']['path']);ranker=LiveDreamerRanker(cp,ROOT,platform='cuda',expected_sha256=b.sha(cp))
    b.run(case,a.method,ranker=ranker)
  except PrefixComplete:pass
  finally:
   libsumo.simulationStep=original
   try:libsumo.close()
   except Exception:pass
 assert seen==set(expected),(len(seen),len(expected))
 b.write(dest/(a.method+'_audit.json'),dict(case=case,source=str(source),trajectory_sha256=b.sha(source/'vehicle_trajectory.csv'),replay_sha256=b.sha(path),frozen_manifest_sha256=b.sha(ROOT/'stage10_evidence/frozen_before_eval.json'),checkpoint=frozen['checkpoint'],logged_window=[begin,end],step_s=.2,matched_vehicle_frames=n,max_xyz_speed_rounding_error=maxerr,all_logged_frames_match_official=True,status='prefix_only_not_full_episode',safety_settings='unchanged from corresponding official/diagnostic run',python=sys.version))
 print('Verified replay',a.method,n,maxerr,flush=True)
if __name__=='__main__':main()
