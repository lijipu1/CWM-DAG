"""Freeze an evaluation-only native geometric opportunity denominator."""
from pathlib import Path
from itertools import combinations,groupby
import csv,json,sys
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage12_benchmark import OUT,EVIDENCE,sha,write,case_name,gap_config
from scripts.stage11_resources import protect_worker,wait_for_memory


def freeze(case):
    from scripts.stage10_metrics import geometry
    from src.control.conflict_gap_controller import ConflictGapController,ConflictGapConfig,_Vehicle,_travel_time
    path=OUT/'scan'/case_name(case)/'NonCoop-Rule/pair/controlled/vehicle_trajectory.csv'
    destination=EVIDENCE/'opportunities'/f'{case_name(case)}.json'
    if destination.exists():
        record=json.loads(destination.read_text());assert record['trajectory_sha256']==sha(path)
        return record
    c=object.__new__(ConflictGapController)
    c.geometry=geometry();c.gap_config=ConflictGapConfig.from_mapping(gap_config('CGC-Statutory'))
    cfg=c.gap_config;opportunities=set()
    with path.open() as f:
        for now,frame in groupby(csv.DictReader(f),lambda r:float(r['simulation_time'])):
            live=[]
            for r in frame:
                if r['vehicle_type']!='ICV' or r['inside_target_junction']=='True':continue
                if not r['distance_to_stop_line']:continue
                distance=float(r['distance_to_stop_line'])
                if distance<0 or distance>cfg.prediction_zone_m:continue
                state=SimpleNamespace(lane_id=r['lane_id'],movement_id=r['movement_id'])
                conn=(c.geometry.topology_connection_for(state) if cfg.connection_mapping=='topology_v1'
                      else c.geometry.connection_for(state))
                if conn is None or r['edge_id']==conn.outgoing_edge:continue
                v=_Vehicle(r['vehicle_id'],'ICV',conn,-distance,float(r['speed']),float(r['acceleration']),
                           False,distance,r['lane_id'],speed_factor=1.,
                           approach_hold=c.geometry.approach_holds.get(conn.from_lane)
                           if cfg.preconflict_hold_guard and distance<=cfg.control_zone_m else None)
                if not c._committed(v):live.append(v)
            for u,v in combinations(live,2):
                a,b=u.connection.from_lane,v.connection.from_lane
                for i,(su,sv,merge,bu,bv) in enumerate(c.geometry.conflicts.get((a,b),())):
                    tu=c._free_flow_time(u,now)+_travel_time(max(0.,su-bu-u.planning_hold),c._inside_limit(u),cfg.icv_plan_acceleration_mps2,c._inside_limit(u))
                    tv=c._free_flow_time(v,now)+_travel_time(max(0.,sv-bv-v.planning_hold),c._inside_limit(v),cfg.icv_plan_acceleration_mps2,c._inside_limit(v))
                    if abs(tu-tv)<=cfg.reciprocal_window_s:
                        opportunities.add((u.vehicle_id,v.vehicle_id,a,b,i) if a<b else (v.vehicle_id,u.vehicle_id,b,a,i))
    result=dict(case=case,trajectory_sha256=sha(path),opportunities=sorted(opportunities),
                schema='stage12_native_geometric_opportunities_v1',window_s=cfg.reciprocal_window_s,
                reference='M1 NonCoop-Rule, frozen before M2 evaluation',
                speed_convention='Observed instantaneous speed; configured lane and controller limits with nominal speed factor 1. No unlogged random speed factors are inferred.',
                definition='Two uncommitted incoming ICVs with swept conflict geometry and free-flow arrival difference within the registered window. Full frozen pair set is retained for every method.')
    write(destination,result);return result


def main():
    protect_worker();wait_for_memory()
    plan=json.loads((EVIDENCE/'m2_plan.json').read_text())
    for case in plan['evaluation']:freeze(tuple(case))


if __name__=='__main__':main()
