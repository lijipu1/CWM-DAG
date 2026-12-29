from test_stage11_zero_collision_and_signal import scene
from types import SimpleNamespace as NS


def test_stationary_nonoccupying_bay_does_not_block_priority_entry():
    c,a,b=scene()
    a.inside=False;a.s=-10.
    b.s=4.;b.speed=0.
    c.geometry.yields=lambda low,high: low is b.connection
    assert c._in_junction_hdv_cap(a.vehicle_id,0.) is None


def test_yield_priority_never_exempts_actual_occupancy():
    c,a,b=scene()
    a.inside=False;a.s=-10.;b.speed=0.
    c.geometry.yields=lambda low,high: low is b.connection
    assert c._in_junction_hdv_cap(a.vehicle_id,0.) is not None


def test_advancing_bay_retains_preentry_protection():
    c,a,b=scene()
    a.inside=False;a.s=-10.;b.s=6.9;b.speed=.5
    c.geometry.yields=lambda low,high: low is b.connection
    assert c._in_junction_hdv_cap(a.vehicle_id,0.) is not None


def test_advancing_to_bay_checked_before_braking_distance():
    c,a,b=scene()
    a.inside=False;a.s=-10.;b.s=5.;b.speed=.5
    c.geometry.yields=lambda low,high: False
    assert c._in_junction_hdv_cap(a.vehicle_id,0.) is not None


def test_only_geometrically_disjoint_yielding_bodies_are_exempt():
    c,a,b=scene();a.inside=False;a.s=-10.;b.speed=0.
    c.geometry.yields=lambda low,high: low is b.connection
    c.geometry.live_swept_corridor=NS(intrudes=lambda *args:False)
    assert c._in_junction_hdv_cap(a.vehicle_id,0.) is None
    c.geometry.live_swept_corridor=NS(intrudes=lambda *args:True)
    assert c._in_junction_hdv_cap(a.vehicle_id,0.) is not None
