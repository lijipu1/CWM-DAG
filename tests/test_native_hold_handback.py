from types import SimpleNamespace

import pytest

from src.control.conflict_gap_controller import ConflictGapConfig, ConflictGapController, _native_hold_crossings


def test_wait_footprint_and_peer_clearance_use_their_own_lane_coordinates():
    links={lane:SimpleNamespace(hold_point=point) for lane,point in (("a",8.92),("b",0),("c",15))}
    pairs=[dict(lane_a="a",lane_b="b",front_bounds=[6.6,14.,18.,25.]),
           dict(lane_a="b",lane_b="a",front_bounds=[14.,27.,7.,12.]),
           dict(lane_a="a",lane_b="c",front_bounds=[16.,19.,10.,12.])]
    assert _native_hold_crossings(links,pairs)=={"a":{"b":27.}}


@pytest.mark.parametrize("kind",["ICV","NATIVE_ICV","HDV"])
def test_handoff_waits_for_inside_peer_even_after_controller_released_that_peer(kind):
    controller=object.__new__(ConflictGapController)
    controller.gap_config=ConflictGapConfig(native_hold_handback_guard=True)
    controller.geometry=SimpleNamespace(native_hold_crossings={"a":{"b":27.}})
    controller.gap_audit=SimpleNamespace(native_hold_handback_blocked=0)
    host=SimpleNamespace(vehicle_id="x",vehicle_type="ICV",inside=False,connection=SimpleNamespace(from_lane="a"))
    peer=SimpleNamespace(vehicle_id="y",vehicle_type=kind,inside=True,s=5.15,connection=SimpleNamespace(from_lane="b"))
    cars={"x":host,"y":peer}
    assert not controller._handback_allowed(host,cars,17.0)
    assert controller.gap_audit.native_hold_handback_blocked==1
    peer.s=27.001
    assert controller._handback_allowed(host,cars,19.0)
    peer.s=5.15
    peer.inside=False
    assert controller._handback_allowed(host,cars,20.0)
    peer.inside=True
    host.vehicle_type="HDV"
    assert controller._handback_allowed(host,cars,21.0)


def test_native_hold_protection_is_optional_and_requires_the_physical_geometry():
    assert not ConflictGapConfig.from_mapping({}).native_hold_handback_guard
    with pytest.raises(ValueError,match="preconflict"):
        ConflictGapConfig.from_mapping({"native_hold_handback_guard":True})


def test_native_service_delay_configuration_keeps_existing_handback_margin():
    assert ConflictGapConfig.from_mapping({}).native_service_delay_s == 0.0
    cfg = ConflictGapConfig.from_mapping({'native_service_delay_s': 2.1, 'native_deferral_threshold_s': 2.0})
    assert cfg.native_service_delay_s == 2.1 and cfg.native_deferral_threshold_s == 2.0
    for bad in (-0.1, float('nan'), float('inf')):
        with pytest.raises(ValueError, match='Native service delay'):
            ConflictGapConfig.from_mapping({'native_service_delay_s': bad})
