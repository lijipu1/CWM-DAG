import numpy as np
try:
    from scripts.stage12_figure_geometry import lane_tangent,heading,footprint,telemetry
except ModuleNotFoundError as error:
    if error.name!='shapely':raise
    import unittest
    raise unittest.SkipTest('Geometry checks require the separate plotting environment with Shapely')


def test_scaled_polyline_position_and_stopped_heading():
    lane=dict(points=np.array([[0.,0.],[10.,0.],[10.,10.]]),cumulative=np.array([0.,10.,20.]),length=10.)
    assert np.allclose(lane_tangent(lane,7.5),[0.,1.])
    row=dict(simulation_time=1.,speed=0.,lane_id='turn',lane_position=7.5,x=10.,y=5.)
    direction,source=heading(row,[row],dict(lanes={'turn':lane}))
    assert source=='lane_tangent' and np.allclose(direction,[0.,1.])


def test_front_bumper_anchor_and_shared_spatial_count():
    rectangle,center=footprint(np.array([10.,0.]),np.array([1.,0.]),5.,1.8)
    assert np.allclose(center,[7.5,0.]) and rectangle.bounds==(5.,-.9,10.,.9)
    frame=[dict(x=36.,y=30.,speed=0.),dict(x=36.001,y=0.,speed=2.),dict(x=0.,y=0.,speed=.1)]
    assert telemetry(frame,np.zeros(2))==dict(moving=1,stopped=1,total=2)
