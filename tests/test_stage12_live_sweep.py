from types import SimpleNamespace as NS
import numpy as np
from src.control.swept_footprint import Path,footprint_boxes
from src.control.live_swept_guard import LiveSweptCorridor


def test_full_body_corridor_not_centerline_point():
    g=object.__new__(LiveSweptCorridor)
    a=Path(np.array([-5.,20.]),np.array([[-5.,0.],[20.,0.]]),15.)
    b=Path(np.array([-5.,20.]),np.array([[10.,-5.],[10.,20.]]),15.)
    g.boxes={'a':footprint_boxes(a),'b':footprint_boxes(b)}
    own=NS(s=0.,connection=NS(from_lane='a'))
    hdv=NS(s=7.,speed=0.,connection=NS(from_lane='b'))
    assert not g.intrudes(own,hdv)
    hdv.s=4.
    assert g.intrudes(own,hdv)
    own.s=19.
    assert not g.intrudes(own,hdv)


def test_unknown_or_unrepresented_position_fails_closed():
    g=object.__new__(LiveSweptCorridor);g.boxes={}
    a=NS(s=0.,connection=NS(from_lane='missing'))
    b=NS(s=0.,speed=0.,connection=NS(from_lane='missing'))
    assert g.intrudes(a,b)
