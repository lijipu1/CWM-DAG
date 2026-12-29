"""Independent full-population route, configuration, collision and source audit."""
from pathlib import Path
import json,csv,sys,xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage10_benchmark import EVIDENCE,OUT,CASES,case_name,source_pair,sha,write
from src.evaluation.paired_penetration import _vehicle_manifest
from src.control.conflict_gap_controller import ConflictGapConfig

def main():
 f=json.loads((EVIDENCE/'frozen_before_eval.json').read_text());master=json.loads((EVIDENCE/'trc_master_results.json').read_text())
 assert master['complete'] and not master['missing']
 for path,h in f['files'].items():assert sha(ROOT/path)==h,('Frozen input changed',path)
 for c in CASES:
  expected=f['routes'][case_name(c)]
  assert sha(source_pair(c)/'demand/traffic.rou.xml')==expected['route_sha256']
  assert sha(source_pair(c)/'demand/traffic_generation_summary.json')==expected['generation_summary_sha256']
 def check(item):
  m,r=item;c=tuple(r['case']);d=Path(r['source']);expected=f['routes'][case_name(c)]
  assert sha(d.parent/'demand/traffic.rou.xml')==r['route_sha256']==expected['route_sha256']
  assert sha(d.parent/'demand/traffic_generation_summary.json')==expected['generation_summary_sha256']
  with (d/'vehicle_summary.csv').open() as stream:rows=list(csv.DictReader(stream))
  with (source_pair(c)/'native_baseline/vehicle_summary.csv').open() as stream:native=list(csv.DictReader(stream))
  assert _vehicle_manifest(rows)==_vehicle_manifest(native)
  assert len(rows)==r['groups']['All']['n']
  assert sum(x['completed']!='True' for x in rows)==(r['groups']['All']['n']-r['groups']['All']['completed'])
  ep=json.loads((d/'episode_summary.json').read_text());assert ep.get('hdv_control_command_count',0)==r['hdv_control_commands']==0
  assert '<collision.check-junctions value="true"/>' in (d/'collisions.xml').read_text()
  types={x['vehicle_id']:x['vehicle_type'] for x in rows};cols=list(ET.parse(d/'collisions.xml').iter('collision'))
  assert len(cols)==r['collisions']
  assert sum(any(types.get(e.get(k))=='ICV' for k in ('collider','victim')) for e in cols)==r['icv_collisions']
  if d.is_relative_to(OUT):
   method=d.parent.parent.name;cfg=json.loads((d.parent.parent/'gap_config.json').read_text())
   effective=asdict(ConflictGapConfig.from_mapping(cfg));want=dict(f['effective_gap_configs'][method],reciprocal_explore_seed=c[2])
   assert effective==want,(m,c,'configuration drift')
   assert all(cfg.get(k) for k in ['observed_occupancy_guard','swept_footprint_guard','preconflict_hold_guard','native_hold_handback_guard','replan_committed_crossing_pair','handback_dependency_lock'])
  return dict(method=m,case=c,route_sha256=expected['route_sha256'],vehicle_manifest_identity=True,full_population=len(rows),unfinished=(r['groups']['All']['n']-r['groups']['All']['completed']),icv_collisions=r['icv_collisions'],hdv_control_commands=0,collision_check_junctions=True)
 jobs=[(m,r) for m,rs in master['scenarios'].items() for r in rs]
 with ThreadPoolExecutor(max_workers=24) as pool:records=list(pool.map(check,jobs))
 write(EVIDENCE/'integrity_verification.json',dict(passed=True,frozen_inputs=len(f['files']),official_routes=36,method_scenario_records=len(records),records=records,source_invariant='HDV and physical guard AST identity separately recorded. Native summaries are read only for post-run comparison.'))
 print('Integrity passed:',len(records),'method/scenario records')
if __name__=='__main__':main()
