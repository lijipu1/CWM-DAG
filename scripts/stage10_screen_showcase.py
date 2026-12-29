#!/usr/bin/env python3
"""Lane-tangent TTC screening, never used as the final reported replay TTC."""
import sys
import json,pathlib,pandas as pd,numpy as np,xml.etree.ElementTree as ET
R=pathlib.Path(__file__).resolve().parents[1];D=R/'stage10_evidence/showcase_selection'
sys.path.insert(0,str(R))
from scripts.stage10_benchmark import CASES
from scripts.stage10_metrics import folder
master={'scenarios':{method:[{'case':list(c),'source':str(folder(c,method))} for c in CASES] for method in ['NonCoop-Rule','VTL-Phase','Ours']}}
cs=json.load(open(D/'scan_candidates.json'));candidates=[c for c in cs if c['case'][0]>=1200 and c['case'][1] in [.6,.8] and c['hdv']>0]
# Exhaustively screen every efficiency-qualified mixed window; headings estimated only for selection.
lanes={l.get('id'):np.array([list(map(float,q.split(','))) for q in l.get('shape').split()]) for l in ET.parse(R/'data/sumo/chongqing_full.net.xml').iter('lane')}
def ttc(g):
 xy=g[['x','y']].to_numpy();f=g[['fx','fy']].to_numpy();s=np.stack([f[:,1],-f[:,0]],axis=1);pos=xy-f*2.5;vel=f*g.speed.to_numpy()[:,None];i,j=np.triu_indices(len(g),1)
 if not len(i):return 10.
 delta=pos[j]-pos[i];dv=vel[j]-vel[i];lo=np.zeros(len(i));hi=np.full(len(i),10.)
 for axis in [f[i],s[i],f[j],s[j]]:
  dot=lambda a,b:np.sum(a*b,axis=1)
  r=2.5*(abs(dot(f[i],axis))+abs(dot(f[j],axis)))+.925*(abs(dot(s[i],axis))+abs(dot(s[j],axis)))
  d=dot(delta,axis);v=dot(dv,axis);moving=abs(v)>1e-9;vv=np.where(moving,v,1)
  a=(-r-d)/vv;b=(r-d)/vv
  lo=np.maximum(lo,np.where(moving,np.minimum(a,b),0));hi=np.minimum(hi,np.where(moving,np.maximum(a,b),np.where(abs(d)<=r,10,-1)))
 good=(lo<=hi)&(hi>=0);return float(lo[good].min()) if good.any() else 10.
for case in sorted(set(tuple(c['case']) for c in candidates)):
 cc=[c for c in candidates if tuple(c['case'])==case];needed=set(t for c in cc for t in range(round(c['start']*5),round(c['end']*5)+1));series={};events={}
 for method in ['NonCoop-Rule','Ours']:
  src=pathlib.Path(next(r for r in master['scenarios'][method] if r['case']==list(case))['source']);df=pd.read_csv(src/'vehicle_trajectory.csv');df['t']=np.rint(df.simulation_time*5).astype(int)
  df=df[df.t.isin(needed)&(np.hypot(df.x-607.16,df.y-313.89)<=48)].copy()
  # Heading follows exact lane tangent at recorded lane position (selection approximation).
  directions=[]
  for row in df.itertuples():
   pts=lanes[row.lane_id];d=np.diff(pts,axis=0);length=np.linalg.norm(d,axis=1);k=min(np.searchsorted(np.cumsum(length),row.lane_position),len(d)-1);directions.append(d[k]/length[k])
  df[['fx','fy']]=directions
  series[method]={t:ttc(g) for t,g in df.groupby('t')}
  events[method]=[dict(time=float(e.get('time')),value=float(e.get('value'))) for e in ET.parse(src/'ssm.xml').iter('minTTC') if e.get('value')!='NA']
 for c in cc:
  for method,short in [('Ours','o'),('NonCoop-Rule','n')]:
   vals=[series[method].get(t,10.) for t in range(round(c['start']*5),round(c['end']*5)+1)];c[short+'ttc_est']=min(vals);c[short+'critical_est']=sum(v<1.5 for v in vals);c[short+'ssm']=[e for e in events[method] if c['start']<=e['time']<=c['end'] and e['value']<1.5]
 print(case,'safe approx',sum(c['ottc_est']>=1.5 for c in cc),flush=True)
(D/'ttc_screen.json').write_text(json.dumps(candidates,indent=2));safe=[c for c in candidates if c['ottc_est']>=1.5];safe.sort(key=lambda c:(bool(c['nssm']) or c['nttc_est']<1.5,c['score']),reverse=True);print(json.dumps(safe[:30],indent=2))

qualified=[c for c in safe if c['nssm']]
if not qualified:raise RuntimeError('No zero-queue, twice-speed, approximate-TTC-safe window with native SSM event')
chosen=qualified[0]
(D/'selected_window.json').write_text(json.dumps(dict(candidate=chosen,rule='All 36 scenarios screened; mixed p=.6/.8, Ours zero queue and >=2x native speed, no approximate projected critical TTC, native SSM TTC event; rank by pre-existing screen score. Illustration only, not model selection or overall inference.',exact_replay_pending=True),indent=2))
