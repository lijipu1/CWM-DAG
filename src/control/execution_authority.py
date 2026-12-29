"""Current entry authority must agree with the live physical stopping guard."""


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
