"""Offline projected-body TTC, using official samples and local lane tangents.
No simulation or controller access. No-contact within 10s remains None.
"""
import numpy as np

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

def heading(row,lane_map):
    xy=np.array([float(row['x']),float(row['y'])]);points=lane_map.get(row['lane_id'])
    if points is None:return None
    segments=points[1:]-points[:-1];norm=(segments*segments).sum(1)
    fraction=np.clip(((xy-points[:-1])*segments).sum(1)/np.maximum(norm,1e-12),0,1)
    projected=points[:-1]+fraction[:,None]*segments
    direction=segments[np.argmin(np.linalg.norm(projected-xy,axis=1))]
    return float(np.degrees(np.arctan2(direction[0],direction[1])))


def red_stopped(row,light,link_index,movement_lanes):
    """Map an upstream vehicle to its intended signal connection.

    The final incoming edges are short split segments, so their lane IDs alone
    do not identify the full approach queue. Use the recorded route movement
    and nearest eligible lane index, as the state reader does for distance.
    """
    distance=row.get('distance_to_stop_line')
    if (not light or row['inside_target_junction']=='True' or
        distance in (None,'') or float(distance)<0 or float(row['speed'])>=.5):return False
    candidates=movement_lanes.get(row.get('movement_id'),())
    if candidates:
        index=int(row['lane_id'].rsplit('_',1)[1])
        lane=min(candidates,key=lambda lane:abs(int(lane.rsplit('_',1)[1])-index))
    else:lane=row['lane_id']
    signal=link_index.get(lane)
    return signal is not None and light['state'][signal].lower()=='r'


def telemetry(rows,times,lane_map,lights,link_index,movement_lanes):
    result=[]
    for t in times:
        frame=[r for r in rows if abs(float(r['simulation_time'])-t)<.01]
        near=[r for r in frame if r['inside_target_junction']=='True' or
              (r['distance_to_stop_line'] not in (None,'') and 0<=float(r['distance_to_stop_line'])<=100)]
        light=max((r for r in lights if r['time']<=t+1e-6),key=lambda r:r['time']) if lights else None
        vehicles=[]
        for r in near:
            angle=heading(r,lane_map)
            assert angle is not None, f"Missing lane geometry for telemetry: {r['lane_id']}"
            vehicles.append(dict(veh_id=r['vehicle_id'],x=float(r['x']),y=float(r['y']),
                angle=angle,length=5.,width=1.8,speed=float(r['speed'])))
        ttc,pair=projected_ttc(vehicles)
        result.append(dict(time=t,stopped=sum(float(r['speed'])<.5 for r in near),
            red_stopped=sum(red_stopped(r,light,link_index,movement_lanes) for r in near),
            mean_speed=float(np.mean([float(r['speed']) for r in near])) if near else None,
            min_projected_body_ttc_s=ttc,ttc_pair=pair,vehicle_count=len(near),ttc_vehicle_count=len(vehicles)))
    return result
