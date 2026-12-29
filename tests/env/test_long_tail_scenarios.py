from __future__ import annotations

from types import SimpleNamespace

from src.env.long_tail_scenarios import LongTailScenarioConfig, LongTailScenarioHook


class _VehicleAPI:
    def __init__(self) -> None:
        self.calls = []

    def __getattr__(self, name):
        def call(*args):
            self.calls.append((name, args))

        return call


def _state(vehicle_id="hdv_1", *, inside=False):
    return SimpleNamespace(
        vehicle_id=vehicle_id,
        vehicle_type="HDV",
        inside_target_junction=inside,
        edge_id=":82_0" if inside else "edge_N",
        time_loss=1.0,
    )


def test_low_friction_changes_reviewed_vehicle_dynamics_once() -> None:
    hook = LongTailScenarioHook(LongTailScenarioConfig("low_friction"))
    libsumo = SimpleNamespace(vehicle=_VehicleAPI())
    controller = SimpleNamespace(emergency_vehicle_ids=set())
    hook.on_start(libsumo=libsumo, controller=controller, config=None)

    hook.before_observe(
        libsumo=libsumo,
        simulation_time=5.0,
        states=[_state()],
        controller=controller,
    )
    hook.before_observe(
        libsumo=libsumo,
        simulation_time=6.0,
        states=[_state()],
        controller=controller,
    )

    assert [name for name, _args in libsumo.vehicle.calls] == [
        "setAccel",
        "setDecel",
        "setEmergencyDecel",
    ]
    assert hook.audit()["event_activated"] is True


def test_obstacle_is_released_and_emergency_is_registered() -> None:
    libsumo = SimpleNamespace(vehicle=_VehicleAPI())
    controller = SimpleNamespace(emergency_vehicle_ids=set())
    obstacle = LongTailScenarioHook(
        LongTailScenarioConfig("conflict_obstacle", obstacle_duration_seconds=2.0)
    )
    obstacle.on_start(libsumo=libsumo, controller=controller, config=None)
    obstacle.before_observe(
        libsumo=libsumo,
        simulation_time=5.0,
        states=[_state(inside=True)],
        controller=controller,
    )
    obstacle.before_observe(
        libsumo=libsumo,
        simulation_time=7.0,
        states=[_state(inside=True)],
        controller=controller,
    )
    assert obstacle.audit()["obstacle_released"] is True

    emergency = LongTailScenarioHook(LongTailScenarioConfig("emergency_vehicle"))
    emergency.on_start(libsumo=libsumo, controller=controller, config=None)
    emergency.before_observe(
        libsumo=libsumo,
        simulation_time=5.0,
        states=[_state("ambulance")],
        controller=controller,
    )
    assert controller.emergency_vehicle_ids == {"ambulance"}
    assert emergency.audit()["emergency_vehicle_id"] == "ambulance"


def test_structured_observations_do_not_leak_expected_hazard_code() -> None:
    hook = LongTailScenarioHook(LongTailScenarioConfig("emergency_vehicle"))
    hook.started = True
    hook.emergency_vehicle_id = "ambulance"

    observations = hook.structured_observations()

    assert observations["event_trigger_codes"] == ("UNCLASSIFIED_SCENE_CHANGE",)
    assert "EMERGENCY_VEHICLE_PRIORITY" not in str(observations)
