"""Evaluation-only sampled swept-zone rolling passage ledger.

Identities join measurements, never select controls. An opportunity is recorded
before entry when two ICVs have free-flow arrival gap <= the registered window.
Every opportunity remains in the denominator, including incomplete passages.
Use the G0 opportunity list for G1/G2/G3 paired rates to avoid outcome selection.
"""
from __future__ import annotations
from itertools import combinations


class PassbyLedger:
    def __init__(self):
        self.opportunities=set()
        self.passages={}
        self.previous={}

    def observe(self, controller, now):
        from src.control.conflict_gap_controller import _travel_time
        cfg=controller.gap_config; geometry=controller.geometry
        live=[v for v in controller.gap_vehicles.values() if v.vehicle_type=='ICV']
        for u,v in combinations(live,2):
            if u.inside or v.inside or controller._committed(u) or controller._committed(v): continue
            a,b=u.connection.from_lane,v.connection.from_lane
            points=geometry.conflicts.get((a,b),())
            for i,(su,sv,merge,bu,bv) in enumerate(points):
                tu=controller._free_flow_time(u,now)+_travel_time(max(0.,su-bu-u.planning_hold),
                    controller._inside_limit(u),cfg.icv_plan_acceleration_mps2,controller._inside_limit(u))
                tv=controller._free_flow_time(v,now)+_travel_time(max(0.,sv-bv-v.planning_hold),
                    controller._inside_limit(v),cfg.icv_plan_acceleration_mps2,controller._inside_limit(v))
                if abs(tu-tv)>cfg.reciprocal_window_s: continue
                # Canonical pair key by physical lanes, not vehicle-ID ordering.
                if a<b: self.opportunities.add((u.vehicle_id,v.vehicle_id,a,b,i))
                else: self.opportunities.add((v.vehicle_id,u.vehicle_id,b,a,i))
        for v in live:
            a=v.connection.from_lane
            previous=self.previous.get(v.vehicle_id)
            for (lane,other),points in geometry.conflicts.items():
                if lane!=a: continue
                for i,(sv,_,merge,bv,_) in enumerate(points):
                    lo,hi=sv-bv,sv+bv+cfg.vehicle_length_m
                    key=(v.vehicle_id,a,other,i)
                    rec=self.passages.setdefault(key,{'minimum_speed_mps':None,'entered':False,'cleared':False,'samples':0})
                    crosses=previous is not None and previous[0]<=hi and v.s>=lo and v.s>=previous[0]
                    if lo<=v.s<=hi or crosses:
                        speed=min(v.speed,previous[1]) if crosses else v.speed
                        rec['minimum_speed_mps']=speed if rec['minimum_speed_mps'] is None else min(rec['minimum_speed_mps'],speed)
                        rec['entered']=True;rec['samples']+=1
                    if rec['entered'] and v.s>hi: rec['cleared']=True
            self.previous[v.vehicle_id]=(v.s,v.speed)

    def dump(self):
        return {'schema':'sampled_swept_cp_passby_v1','opportunities':[list(x) for x in sorted(self.opportunities)],
                'passages':[dict(key=list(k),**v) for k,v in sorted(self.passages.items())],
                'sampling_s':.2,'criterion':'both vehicles minimum sampled swept-zone speed strictly > 3 m/s',
                'continuous_time_proof':False}


def paired_rolling_rate(reference, candidate):
    passages={tuple(r['key']):r for r in candidate['passages']}
    successes=missing=0
    for u,v,a,b,i in reference['opportunities']:
        pair=[passages.get((u,a,b,i)),passages.get((v,b,a,i))]
        complete=all(p and p['entered'] and p['cleared'] and p['minimum_speed_mps'] is not None for p in pair)
        if not complete: missing+=1
        else: successes+=all(p['minimum_speed_mps']>3. for p in pair)
    n=len(reference['opportunities'])
    return {'denominator':n,'rolling_count':successes,'incomplete_or_unobserved_count':missing,
            'rate':successes/n if n else None,'threshold_mps':3.,'sample_interval_s':.2,
            'reference_opportunities':'G0','continuous_time_proof':False}
