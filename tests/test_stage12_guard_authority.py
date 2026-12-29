from types import SimpleNamespace as NS
from src.control.execution_authority import enforce_guard_authority
from src.training.supervisor import TrainingSupervisor,SupervisorConfig


def controller(row):
    c=NS(_current_control_rows=[row],crossing_authorized_vehicle_ids={'arbitrary'},
         execution_right_vehicle_ids={'arbitrary'},speed_modes={})
    c._set_speed_mode=lambda api,vid,mode:c.speed_modes.update({vid:mode})
    return c


def stopped_row():
    return dict(vehicle_id='arbitrary',vehicle_type='ICV',inside_conflict_zone=False,
        in_junction_hdv_cap=0.,commanded_speed=0.,certificate=True,
        crossing_authorized=True,speed=0.,distance_to_stop_line=.5)


def test_physical_stop_revokes_actual_authority_without_relaxing_speed():
    row=stopped_row();c=controller(row)
    assert enforce_guard_authority(c,None)==['arbitrary']
    assert row['commanded_speed']==row['in_junction_hdv_cap']==0.
    assert not row['crossing_authorized'] and not row['certificate']
    assert not c.execution_right_vehicle_ids and not c.crossing_authorized_vehicle_ids
    assert row['speed_mode_bits']==31
    assert row['immediate_entry_failed_checks']==['physical_hdv_conflict']


def test_inside_vehicle_and_nonbinding_guard_keep_existing_authority():
    for changes in (dict(inside_conflict_zone=True),dict(in_junction_hdv_cap=2.,commanded_speed=1.)):
        row={**stopped_row(),**changes};before=dict(row)
        assert not enforce_guard_authority(controller(row),None)
        assert row==before


def test_original_prolonged_authorized_stop_check_still_triggers(tmp_path):
    config=SupervisorConfig(authorized_stop_consecutive_steps=1)
    original=stopped_row();supervisor=TrainingSupervisor(tmp_path/'original',config)
    event=supervisor.observe_icv_efficiency(step=1,control_rows=[original],safety_rows=[],snapshot={})
    assert event.code=='authorized_icv_prolonged_stop'
    corrected=stopped_row();enforce_guard_authority(controller(corrected),None)
    supervisor=TrainingSupervisor(tmp_path/'physical_stop',config)
    assert supervisor.observe_icv_efficiency(step=1,control_rows=[corrected],safety_rows=[],snapshot={}) is None
