"""Isolated candidate: a physical stop must revoke current entry authority.

This diagnostic overlays one method in its own process. Frozen source files,
supervisor thresholds and original official evidence are never changed.
"""
from pathlib import Path
import argparse,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker,wait_for_memory


def enforce_guard_authority(controller,api):
    """Revoke immediate crossing authority when a live physical guard holds.

    A future temporal reservation remains a planning object. Actual execution
    switches back to native right of way while its physical stop stays active.
    """
    from src.control.conflict_gap_controller import SPEED_MODE_NATIVE
    changed=[]
    for row in controller._current_control_rows:
        cap=row.get('in_junction_hdv_cap');command=row.get('commanded_speed')
        if (row.get('inside_conflict_zone') or cap is None or cap>.1
                or command is None or not 0<=command<=.1):continue
        vid=row['vehicle_id']
        row['planned_certificate']=row.get('certificate',False)
        row['certificate']=False;row['crossing_authorized']=False
        row['control_mode']='HDV_CONFLICT_GUARD'
        row['immediate_entry_safe']=False
        row['immediate_entry_failed_checks']=['physical_hdv_conflict']
        row['physical_guard_revoked_entry']=True
        controller.crossing_authorized_vehicle_ids.discard(vid)
        controller.execution_right_vehicle_ids.discard(vid)
        controller._set_speed_mode(api,vid,SPEED_MODE_NATIVE)
        row['speed_mode_bits']=controller.speed_modes.get(vid)
        changed.append(vid)
    return changed


def main():
    protect_worker();wait_for_memory()
    p=argparse.ArgumentParser();p.add_argument('--case',nargs=3,type=float,required=True);args=p.parse_args()
    from scripts import stage12_benchmark as b
    from scripts.stage12_resources import ResourceMonitor
    from src.control.conflict_gap_controller import ConflictGapController
    original=ConflictGapController.execute
    def execute(self,api,now):
        result=original(self,api,now);enforce_guard_authority(self,api);return result
    ConflictGapController.execute=execute
    source=ROOT/'src/control/conflict_gap_controller.py';patch=Path(__file__)
    base_hash=b.sha(source);patch_hash=b.sha(patch)
    effective=hashlib.sha256((base_hash+'\n'+patch_hash).encode()).hexdigest()
    original_sha=b.sha
    b.sha=lambda path:effective if Path(path).resolve()==source.resolve() else original_sha(path)
    case=(int(args.case[0]),args.case[1],int(args.case[2]));group='guard_authority_diagnostic_v1'
    b.write(b.EVIDENCE/(group+'_'+b.case_name(case)+'_inputs.json'),dict(time=time.time(),case=case,
        base_controller_sha256=base_hash,overlay_sha256=patch_hash,effective_controller_sha256=effective,
        supervisor_unchanged=True,physical_speed_cap_unchanged=True,official_evaluation=False))
    with ResourceMonitor(b.EVIDENCE/'resource_samples.jsonl'):b.run(case,'CWM-DAG',group=group)


if __name__=='__main__':main()
