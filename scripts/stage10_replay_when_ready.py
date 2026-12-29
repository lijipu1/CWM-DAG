"""Reuse byte-verified unchanged traces; independently replay frozen Stage 10 Ours."""
from pathlib import Path
import sys,time,json,shutil,subprocess,os
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage10_benchmark import OUT,EVIDENCE,sha,write
trace=EVIDENCE/'replay_traces';trace.mkdir(exist_ok=True)
for m in ['NonCoop-Rule','VTL-Phase']:
 old=ROOT/'.runtime_tmp/showcase_traces_v4';audit=json.loads((old/(m+'_audit.json')).read_text())
 assert audit['all_logged_frames_match_official'] and sha(old/(m+'.jsonl'))==audit['replay_sha256']
 assert sha(Path(audit['source'])/'vehicle_trajectory.csv')==audit['trajectory_sha256']
 record=json.loads((EVIDENCE/'metrics/f1400_p0.6_s73'/(m+'.json')).read_text())
 assert Path(audit['source'])==Path(record['source'])
 shutil.copyfile(old/(m+'.jsonl'),trace/(m+'.jsonl'))
 audit.update(stage10_reuse='Unchanged method; trajectory and replay SHA256 rechecked; no new simulation claimed.',stage10_frozen_manifest_sha256=sha(EVIDENCE/'frozen_before_eval.json'))
 write(trace/(m+'_audit.json'),audit)
case=OUT/'f1400_p0.6_s73/Ours/complete.json'
while not case.exists():time.sleep(10)
if not (trace/'Ours_audit.json').exists():
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='0')
 with (EVIDENCE/'replay_Ours.log').open('x') as log:
  subprocess.run([sys.executable,str(ROOT/'scripts/stage10_extract_showcase.py'),'--method','Ours','--flow','1400','--penetration','.6','--seed','73','--begin','540.6','--end','554.4','--dest',str(trace)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
subprocess.run([sys.executable,str(ROOT/'scripts/stage10_showcase_facts.py')],check=True)
