from types import SimpleNamespace

import pytest

from src.control.conflict_gap_controller import ConflictGapConfig, ConflictGapController, SPEED_MODE_NATIVE


class VehicleCommands:
    def __init__(self):
        self.speeds = []
        self.fail = False

    def setSpeedMode(self, vehicle_id, mode):
        if self.fail:
            raise RuntimeError("mode rejected")

    def setSpeed(self, vehicle_id, speed):
        if self.fail:
            raise RuntimeError("speed rejected")
        self.speeds.append((vehicle_id, speed))


def controller(free_slot, cap):
    c = object.__new__(ConflictGapController)
    c.gap_config = ConflictGapConfig(
        staging_enabled=True, staging_distance_m=10.0, staging_deceleration_mps2=1.0, plan_log=True,
    )
    c.gap_vehicles = {}
    c.commanded = set()
    c.certified = set()
    c.committed_certified = set()
    c.standstill_release = set()
    c.speed_modes = {}
    c.speed_release_rows = []
    c._internal_junction_cap = lambda _vid: cap
    c.plans = {"test_icv": SimpleNamespace(
        free_flow_entry_time=105., entry_time=105. if free_slot else 110., entry_speed=12., next_speed=4.,
    )}
    c._current_control_rows = [dict(vehicle_id="test_icv", distance_to_stop_line=60.,
                                    planned_next_speed=4., commanded_speed=None, certificate=False)]
    return c


@pytest.mark.parametrize(("free_slot", "cap", "expected"), [
    (False, None, 10.), (False, 3., 3.), (True, None, -1.), (True, 3., 3.),
])
def test_trace_matches_setspeed_after_staging_and_cap_and_on_handback(free_slot, cap, expected):
    c = controller(free_slot, cap)
    api = SimpleNamespace(vehicle=VehicleCommands())
    c.execute(api, 100.)
    row, = c._current_control_rows
    assert row["planned_next_speed"] == 4.
    assert row["speed_command_status"] == "accepted"
    assert row["speed_mode_bits"] == SPEED_MODE_NATIVE
    assert api.vehicle.speeds == [("test_icv", expected)]
    assert row["commanded_speed"] == expected
    c._current_control_rows = []
    c.execute(api, 100.2)
    assert c.speed_release_rows == [dict(simulation_time=100.2, vehicle_id="test_icv",
                                        commanded_speed=-1., speed_command_status="accepted",
                                        speed_mode_bits=SPEED_MODE_NATIVE)]
    assert api.vehicle.speeds[-1] == ("test_icv", -1.)


def test_rejected_speed_and_release_never_report_an_accepted_command():
    c = controller(False, None)
    api = SimpleNamespace(vehicle=VehicleCommands())
    api.vehicle.fail = True
    c.commanded.add("departing_icv")
    c.execute(api, 100.)
    assert not api.vehicle.speeds
    for row in [*c._current_control_rows, *c.speed_release_rows]:
        assert row["speed_command_status"] == "failed"
        assert row["commanded_speed"] is None
        assert row["speed_mode_bits"] is None


def test_live_and_csv_safety_attribution_start_at_first_accepted_speed():
    from src.baselines.rule_episode_runner import _actual_icv_control_start_times
    from src.evaluation.paired_penetration import _paired_icv_control_start_times

    base = dict(vehicle_id="test_icv", vehicle_type="ICV", control_mode="SUMO_NATIVE")
    rows = [
        dict(base, simulation_time=1., commanded_speed=8.),  # Historical planner value.
        dict(base, simulation_time=2., commanded_speed=None, speed_command_status="failed"),
        dict(base, simulation_time=3., commanded_speed=-1., speed_command_status="accepted"),
        dict(base, simulation_time=4., commanded_speed=0., speed_command_status="accepted"),
        dict(base, simulation_time=5., control_mode="RULE_ENTER"),
        dict(base, simulation_time=1., vehicle_id="hdv", vehicle_type="HDV", commanded_speed=7.,
             speed_command_status="accepted"),
    ]
    assert _actual_icv_control_start_times(rows) == {"test_icv": 4.}
    csv_rows = [{k: str(v) if v is not None else "" for k, v in row.items()} for row in rows]
    assert _paired_icv_control_start_times(csv_rows) == {"test_icv": 4.}
