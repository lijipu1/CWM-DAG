"""Freeze an evaluation-only native geometric opportunity denominator."""
from pathlib import Path
from itertools import combinations,groupby
import csv,json,sys,gzip
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage13_common import OUT,EVIDENCE,SOURCE,sha,write,case_name,memory_gate
from scripts.stage12_config import calibrated_gap_config as gap_config
from scripts.stage11_resources import protect_worker,wait_for_memory


def freeze(case):
    from scripts.stage10_metrics import geometry
    from src.control.conflict_gap_controller import ConflictGapController,ConflictGapConfig,_Vehicle,_travel_time
    path=OUT/'representative'/case_name(case)/'NonCoop-Rule/pair/controlled/vehicle_trajectory.csv'
    complete=json.loads((path.parents[2]/'complete.json').read_text())
    if complete.get('reused_from'):path=ROOT/complete['reused_from']/'pair/controlled/vehicle_trajectory.csv'
    if not path.exists():path=Path(str(path)+'.gz')
    destination=EVIDENCE/'opportunities'/f'{case_name(case)}.json'
    if destination.exists():
        record=json.loads(destination.read_text());assert record['trajectory_sha256']==sha(path)
        return record
    c=object.__new__(ConflictGapController)
    c.geometry=geometry();c.gap_config=ConflictGapConfig.from_mapping(gap_config('CGC-Statutory'))
    cfg=c.gap_config;opportunities=set()
    with (gzip.open(path,'rt') if path.suffix=='.gz' else path.open()) as f:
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
                schema='stage13_offline_native_geometric_opportunities_v1',window_s=cfg.reciprocal_window_s,
                reference='NonCoop-Rule reference; offline measurement only, never provided to an online controller',
                speed_convention='Observed instantaneous speed; configured lane and controller limits with nominal speed factor 1. No unlogged random speed factors are inferred.',
                definition='Two uncommitted incoming ICVs with swept conflict geometry and free-flow arrival difference within the registered window. Full frozen pair set is retained for every method.')
    write(destination,result);return result

def enrich(jobs):
    from scripts.stage13_measurements import read_rows
    from scripts.stage10_metrics import passages
    import hashlib
    output={};cache=EVIDENCE/'rolling_interweaving_episodes';cache.mkdir(exist_ok=True)
    for case in sorted({tuple(j['case']) for j in jobs if j['group']=='representative'}):
        ledger=freeze(case);opportunities=ledger['opportunities']
        for job in jobs:
            if tuple(job['case'])!=case or job['group'] not in ('representative','ablation'):continue
            base=OUT/job['group']/case_name(case)/job['method']
            result=json.loads((base/'complete.json').read_text())
            source=ROOT/result['reused_from'] if result.get('reused_from') else base
            path=source/'pair/controlled/vehicle_trajectory.csv'
            trajectory_sha=json.loads((source/'metrics.json').read_text())['source_sha256']['vehicle_trajectory.csv']
            ledger_sha=sha(EVIDENCE/'opportunities'/f'{case_name(case)}.json')
            cache_path=cache/(hashlib.sha256(job['id'].encode()).hexdigest()+'.json')
            if cache_path.exists():
                record=json.loads(cache_path.read_text())
                assert record['source_trajectory_sha256']==trajectory_sha and record['ledger_sha256']==ledger_sha
                output[job['id']]=record;continue
            memory_gate()
            records=read_rows(path);passage=passages(records,opportunities)
            rolling=sum(all(p['entered'] and p['cleared'] and p['minimum_speed_mps'] is not None and p['minimum_speed_mps']>=3
                for p in (passage[(u,a,b,i)],passage[(v,b,a,i)])) for u,v,a,b,i in opportunities)
            output[job['id']]=dict(count=rolling,denominator=len(opportunities),rate_pct=100*rolling/len(opportunities) if opportunities else None,
                source_trajectory_sha256=trajectory_sha,ledger_sha256=ledger_sha)
            write(cache_path,output[job['id']])
    expected=sum(j['group'] in ('representative','ablation') for j in jobs);assert len(output)==expected
    write(EVIDENCE/'rolling_interweaving.json',dict(complete=True,expected_episodes=expected,episodes=output))

if __name__=='__main__':
    from scripts.stage13_common import environment,memory_gate
    environment();memory_gate();enrich(json.loads((EVIDENCE/'protocol.json').read_text())['jobs'])
