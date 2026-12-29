#!/usr/bin/env python3
"""Read-only screening of all 36 frozen scenarios; writes only runtime QA files."""
import sys,time
import json, pathlib, pandas as pd, numpy as np, hashlib, xml.etree.ElementTree as ET
R=pathlib.Path(__file__).resolve().parents[1];D=R/'stage10_evidence/showcase_selection';D.mkdir(exist_ok=True)
sys.path.insert(0,str(R))
from scripts.stage10_benchmark import CASES,OUT,case_name
from scripts.stage10_metrics import folder
while not all((OUT/case_name(c)/'Ours/complete.json').exists() for c in CASES):time.sleep(10)
m={'scenarios':{method:[{'case':list(c),'source':str(folder(c,method))} for c in CASES] for method in ['NonCoop-Rule','VTL-Phase','Ours']}};out=[];inventory=[]
cases=[r['case'] for r in m['scenarios']['Ours']];cases.sort(key=lambda c:(not(c[0]>=1200 and c[1] in [.6,.8]),-c[0],-c[1],c[2]))
for case in cases:
 metrics={};evs={}
 for method in ['NonCoop-Rule','VTL-Phase','Ours']:
  p=pathlib.Path(next(r for r in m['scenarios'][method] if r['case']==case)['source'])/'vehicle_trajectory.csv'
  df=pd.read_csv(p);df['t']=np.rint(df.simulation_time*5).astype(int);df['radius']=np.hypot(df.x-607.16,df.y-313.89)
  local=df[df.radius<=45].copy();local['q']=((local.speed<.5)&(~local.inside_target_junction)&(local.distance_to_stop_line>=0)).astype(int)
  local['hdv']=(local.vehicle_type=='HDV').astype(int)
  local['iv']=local.inside_target_junction.astype(int)
  g=local.groupby('t').agg(q=('q','sum'),speed=('speed','mean'),hdv=('hdv','sum'),iv=('iv','sum'),v=('speed','count'),brake=('acceleration','min'))
  g=g.reindex(range(300,3301));g[['q','iv','hdv','v']]=g[['q','iv','hdv','v']].fillna(0)
  metrics[method]=g
  inventory.append({'case':case,'method':method,'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'rows':len(df)})
 for duration in [6,8,10,12,14.4,15.6]:
  size=round(duration*5)+1
  a,b,c=[metrics[x] for x in ['NonCoop-Rule','VTL-Phase','Ours']]
  q=[x.q.rolling(size).max() for x in [a,b,c]];s=[x.speed.rolling(size,min_periods=int(size*.8)).mean() for x in [a,b,c]]
  for end in range(300+size-1,3301,3):
   if not all(np.isfinite(x[end]) for x in s):continue
   if q[0][end]<3 or q[2][end]>0 or s[2][end]<2*s[0][end] or q[1][end]<8:continue
   start=end-size+1;window=c.loc[start:end]
   out.append(dict(case=case,start=start/5,end=end/5,nq=q[0][end],vq=q[1][end],oq=q[2][end],ns=s[0][end],vs=s[1][end],os=s[2][end],hdv=int(window.hdv.sum()),inside=int(window.iv.sum()),multi=int((window.iv>=2).sum()),brake=float(a.loc[start:end].brake.min()),score=float(2*(s[2][end]-s[0][end])+q[0][end]+min(q[1][end],16)/4+(window.iv>=2).sum()/20)))
 print(case,'candidates',len(out),flush=True)
out.sort(key=lambda x:x['score'],reverse=True)
(D/'scan_candidates.json').write_text(json.dumps(out,indent=2));(D/'scan_inventory.json').write_text(json.dumps(inventory,indent=2));print(json.dumps(out[:25],indent=2))
