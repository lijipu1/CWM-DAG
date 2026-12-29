"""Recompute showcase telemetry from exact-heading, trajectory-verified replay."""
from pathlib import Path
import json,hashlib,xml.etree.ElementTree as ET
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
SELECTION=json.loads((ROOT/'stage10_evidence/selected_replay_config.json').read_text())
SHOWTRACE=ROOT/SELECTION['trace_directory']
START,END=SELECTION['window']
CASE=SELECTION['case']
METHODS=['NonCoop-Rule','VTL-Phase','Ours']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def body(v):
 # SUMO x,y denotes front-bumper center. Angle is clockwise from geographic north.
 theta=np.deg2rad(v['angle']);forward=np.array([np.sin(theta),np.cos(theta)])
 side=np.array([forward[1],-forward[0]]);front=np.array([v['x'],v['y']]);center=front-forward*v['length']/2
 pts=np.array([center+forward*a*v['length']/2+side*b*v['width']/2 for a,b in [(1,1),(1,-1),(-1,-1),(-1,1)]])
 return center,pts,forward,side

def projected_ttc(vehicles,horizon=10.):
 """First oriented-body contact under straight constant velocity, by swept SAT.
 This is a local diagnostic, not SUMO SSM TTC or a future-safety guarantee.
 None means no projected contact within horizon; it is never converted to a
 measured finite TTC. All pairs in the displayed window are considered.
 """
 best=None;pair=None
 for i,a in enumerate(vehicles):
  ca,pa,fa,sa=body(a)
  for b in vehicles[i+1:]:
   cb,pb,fb,sb=body(b);dv=fb*b['speed']-fa*a['speed'];lo=0.;hi=horizon
   for axis in [fa,sa,fb,sb]:
    aa=pa@axis;bb=pb@axis;velocity=float(dv@axis)
    lower=float(aa.min()-bb.max());upper=float(aa.max()-bb.min())
    if abs(velocity)<1e-10:
     if lower>0 or upper<0:hi=-1.;break
    else:
     x,y=lower/velocity,upper/velocity
     lo=max(lo,min(x,y));hi=min(hi,max(x,y))
     if lo>hi:break
   if 0<=lo<=hi and (best is None or lo<best):best=lo;pair=[a['veh_id'],b['veh_id']]
 return best,pair

def showcase_data():
 junction=next(j for j in ET.parse(ROOT/'data/sumo/chongqing_full.net.xml').iter('junction') if j.get('id')=='82');center=np.array([float(junction.get('x')),float(junction.get('y'))]);half=np.array([44.,36.]);data={};snapshots=SELECTION['snapshot_times'];summaries={};full={}
 for m in METHODS:
  audit=json.loads((SHOWTRACE/(m+'_audit.json')).read_text());assert audit['all_logged_frames_match_official'];assert sha(SHOWTRACE/(m+'.jsonl'))==audit['replay_sha256']
  frames=[json.loads(l) for l in (SHOWTRACE/(m+'.jsonl')).read_text().splitlines()];full[m]=frames;series=[]
  for f in frames:
   if f['time']<START-1e-6:continue
   local=[v for v in f['vehicles'] if np.all(np.abs(body(v)[0]-center)<=half)]
   # Metrics use identical 45 m radial scope, using recorded SUMO front position.
   near=[v for v in f['vehicles'] if np.linalg.norm(np.array([v['x'],v['y']])-center)<=45]
   inside=[v for v in near if v['inside']]
   queue=[v for v in near if not v['inside'] and v['distance_to_stop_line'] is not None and v['distance_to_stop_line']>=0 and v['speed']<.5]
   ttc,pair=projected_ttc(near)
   series.append(dict(time=f['time'],vehicle_count=len(near),visible_vehicle_count=len(local),icv_count=sum(v['is_icv'] for v in local),hdv_count=sum(not v['is_icv'] for v in local),queue_count=len(queue),visible_queue_count=sum(v in local for v in queue),queue_vehicle_ids=[v['veh_id'] for v in queue],junction_vehicle_count=len(inside),junction_mean_speed_mps=float(np.mean([v['speed'] for v in inside])) if inside else None,approach_junction_mean_speed_mps=float(np.mean([v['speed'] for v in near])) if near else None,min_projected_body_ttc_s=ttc,ttc_pair=pair,vehicles=local,metric_vehicles=near))
  data[m]=series;ttcs=[f['min_projected_body_ttc_s'] for f in series if f['min_projected_body_ttc_s'] is not None]
  pooled=[v['speed'] for f in series for v in f['metric_vehicles'] if v['inside']]
  events=[]
  for conflict in ET.parse(Path(audit['source'])/'ssm.xml').iter('conflict'):
   for metric,threshold in [('minTTC',1.5),('minPET',1.)]:
    e=conflict.find(metric)
    if e is not None and e.get('value')!='NA' and START<=float(e.get('time'))<=END and float(e.get('value'))<threshold:events.append(dict(metric=metric,**e.attrib,ego=conflict.get('ego'),foe=conflict.get('foe')))
  transitions=[];previous={}
  for f in frames:
   if not START<=f['time']<=END:continue
   for v in f['vehicles']:
    if previous.get(v['veh_id']) and not v['inside']:transitions.append(dict(time=f['time'],vehicle_id=v['veh_id']))
    previous[v['veh_id']]=v['inside']
  clean=lambda f:{k:v for k,v in f.items() if k not in ['vehicles','metric_vehicles']}
  summaries[m]=dict(snapshots=[clean(f) for f in series if any(abs(f['time']-t)<.01 for t in snapshots)],window_mean_queue_count=float(np.mean([f['queue_count'] for f in series])),window_peak_queue_count=max(f['queue_count'] for f in series),window_mean_approach_junction_speed_mps=float(np.nanmean([f['approach_junction_mean_speed_mps'] if f['approach_junction_mean_speed_mps'] is not None else np.nan for f in series])),junction_vehicle_frame_weighted_speed_mps=float(np.mean(pooled)) if pooled else None,minimum_finite_projected_body_ttc_s=min(ttcs) if ttcs else None,ttc_below_1p5_frame_count=sum(t<1.5 for t in ttcs),no_projected_contact_frame_count=sum(f['min_projected_body_ttc_s'] is None for f in series),empty_junction_frame_count=sum(f['junction_vehicle_count']==0 for f in series),multi_vehicle_junction_frame_count=sum(f['junction_vehicle_count']>=2 for f in series),official_ssm_critical_records=events,junction_exit_count=len(transitions),junction_exit_events=transitions,multi_approach_junction_frames=sum(len({v['veh_id'].split('_')[-2] for v in f['metric_vehicles'] if v['inside']})>=2 for f in series),replay_audit=audit)
 facts=dict(scenario=dict(junction_id='82',flow_veh_h=CASE[0],icv_penetration=CASE[1],seed=CASE[2],step_seconds=.2),window_seconds=[START,END],snapshot_times_seconds=snapshots,selection='Outcome-selected illustrative window. All 36 scenarios screened, durations 6/8/10/12/14.4/15.6 s on a 0.6 s grid, prioritize p=.6/.8 at 1200/1400 veh/h. Require zero Ours queue, at least twice native mean speed, no approximate critical TTC, and a native SSM event; rank by archived screen score. Exact live replay replaces screening approximations. No operator/model selection or overall inference uses this window.',geometry=dict(network_path=str(ROOT/'data/sumo/chongqing_full.net.xml'),network_sha256=sha(ROOT/'data/sumo/chongqing_full.net.xml'),center_xy_m=center.tolist(),half_extents_xy_m=half.tolist(),metric_radius_m=45,display_sprite_dimensions_m=[5.0,1.85],recorded_body_dimensions_m=[5.0,1.8],dimension_note='Sprites use the requested 1.85 m display width; TTC and body-center coordinates use the actual recorded 1.80 m width and 5.0 m length.',position_convention='SUMO front bumper center; body center shifted back by length/2; angle clockwise from north',cartography='Road pavement, lane headings and junction polygon from SUMO. Sidewalks, plantings, crosswalks, medians and directional paint are illustrative cartographic overlays, not asserted surveyed features.'),limitations=['Selected local window is illustrative, not evidence of overall superiority.', 'Projected TTC uses straight-motion bodies; it is not a crossing safety certificate.'],definitions=dict(queue='All approaching HDVs and ICVs within radial 45 m (SUMO front position), speed <0.5 m/s, outside junction and nonnegative distance to stop line; radial telemetry can include cars outside the +/-44 x +/-36 m crop. No cars filtered by identity.',mean_speed='Framewise arithmetic mean of ALL vehicles within radial 45 m. Empty frames are null/gaps, never fabricated zeros. Window mean gives equal weight to occupied frames.',junction_speed='Vehicle-frame-weighted mean over the original inside_target_junction flag within radial 45 m.',ttc='Earliest rectangular-body contact with current replay headings and constant velocities, continuous separating-axis intervals, all pairs within radial 45 m; 10 s horizon. Null = no projected contact, displayed at 10+. Offline straight-motion surrogate, NOT SUMO SSM TTC and not a curved-path safety certificate.',trails='Observed preceding 1.8 s, sampled every 0.2 s, tapered in width and opacity.',color='Stopped red takes precedence for all types; stopped HDV has an amber roof badge. Moving HDV amber; moving ICV cobalt-to-teal.',scope='Selected local illustration only; no overall acceptance claim. VTL retains the registered full-horizon diagnostic configuration and all physical guards.'),methods=summaries,telemetry={m:[{k:v for k,v in f.items() if k not in ['vehicles','metric_vehicles']} for f in fs] for m,fs in data.items()})
 return data,full,facts

if __name__=='__main__':
 _,_,facts=showcase_data()
 for dest in [ROOT/'stage10_evidence',ROOT/'paper_trc/figures']:
  (dest/'fig7_showcase_facts.json').write_text(json.dumps(facts,indent=2,allow_nan=False)+'\n')
 print(json.dumps({m:{k:v for k,v in f.items() if k.startswith('window_') or k=='ttc_below_1p5_frame_count'} for m,f in facts['methods'].items()},indent=2))
