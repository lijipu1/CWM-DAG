import json
from pathlib import Path as FSPath
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import numpy as np
from src.control.swept_footprint import Path, connection_path, footprint_boxes, overlapping_intervals, expand_conflicts


def network():
    root = FSPath(__file__).resolve().parents[1]
    lanes = {x.get('id'):x for x in ET.parse(root/'data/sumo/chongqing_full.net.xml').iter('lane')}
    lib = SimpleNamespace(lane=SimpleNamespace(
        getLength=lambda n:float(lanes[n].get('length')),
        getShape=lambda n:[tuple(map(float,p.split(','))) for p in lanes[n].get('shape').split()]))
    return lib, json.loads((root/'data/metadata/movement_map.json').read_text())


def test_curved_split_path_covers_observed_stopped_body_before_old_boundary():
    lib, movements = network(); conflicts = {}
    expand_conflicts(lib, movements, conflicts)
    pa,pb,merge,ea,eb = conflicts['-23_3','-54_3'][0]
    assert pa-ea <= 8.47 <= pa+ea+5.
    assert pa-ea < 8.5287078  # Prior tangent approximation missed this body.
    assert conflicts['-54_3','-23_3'][0] == (pb,pa,merge,eb,ea)
    # A rear clear of both conservative and former bounds releases the conflict.
    assert pa+ea+5. < 21.


def test_continuous_padding_contains_unsampled_rectangles_on_every_real_path():
    lib, movements = network()
    for movement in movements['movements']:
        for lane in movement['connection_lanes']:
            path = connection_path(lib,lane,5.)
            boxes = footprint_boxes(path)
            for alpha in (0., .137, .5, .863, 1.):
                s = boxes['lo']*(1-alpha) + boxes['hi']*alpha
                front, rear = path.position(s), path.position(s-5.)
                chord = front-rear; normal = np.stack([-chord[:,1],chord[:,0]],1)
                normal /= np.linalg.norm(normal,axis=1)[:,None]
                for end in (front,rear):
                    for sign in (-1,1):
                        delta = end + sign*.9*normal - boxes['center']
                        assert np.all(abs(np.sum(delta*boxes['u'],1)) <= boxes['along']+1e-8)
                        assert np.all(abs(np.sum(delta*boxes['v'],1)) <= boxes['across']+1e-8)


def test_separated_lanes_do_not_become_conflicts_and_crossings_are_symmetric():
    a = Path(np.array([-5.,25.]),np.array([[-5.,0.],[25.,0.]]),20.)
    b = Path(a.s,a.xy+np.array([0.,4.]),20.)
    c = Path(a.s,np.array([[10.,-15.],[10.,15.]]),20.)
    aa,bb,cc = [footprint_boxes(p) for p in (a,b,c)]
    assert overlapping_intervals(aa,bb) is None
    ab=overlapping_intervals(aa,cc);ba=overlapping_intervals(cc,aa)
    assert ab == (*ba[2:],*ba[:2])
    assert ab[0] < 10 < ab[1] and ab[2] < 10 < ab[3]


def test_legacy_constraints_remain_unchanged():
    lib,movements=network(); old=(1.,2.,False,3.,4.)
    conflicts={('-23_3','-54_3'):[old]}
    expand_conflicts(lib,movements,conflicts)
    assert conflicts['-23_3','-54_3'][0] == old
