"""Necessary causal reachability support for the learned departure event.

Retain the complete event/cost heads. A known vehicle cannot leave before its
front can reach the observation exit within the next0.4s. Unknown origins keep
the original prediction. Geometry uses the shortest compatible outgoing lane,
never a future lane choice. This cannot ensure accurate predicted motion.
"""
from functools import lru_cache
import xml.etree.ElementTree as ET
import numpy as np
from src.wmrl import graph as G

SCHEMA='causal_path_reachable_exit_v1'
CLEARANCE_M=6.5
SLACK_M=.03


@lru_cache(maxsize=1)
def boundaries():
    # Same connection identities and internal lengths as the controller.
    import json
    rows=json.loads((G.ROOT/'data/metadata/movement_map.json').read_text())['movements']
    net=ET.parse(G.ROOT/'data/sumo/chongqing_full.net.xml').getroot()
    edges={e.get('id'):e for e in net.findall('edge')}
    lanes={l.get('id'):l for e in edges.values() for l in e.findall('lane')}
    values={}
    for movement in rows:
        for connection in movement['connection_lanes']:
            name=connection['from_lane']
            length=sum(float(lanes[k].get('length')) for k in connection['internal_lanes'])
            # The terminal internal lane connects to the selected outgoing edge.
            links=[c for c in net.findall('connection') if c.get('from')==connection['internal_lanes'][-1].rsplit('_',1)[0]]
            destinations={c.get('to') for c in links if c.get('to') in edges and not c.get('to').startswith(':')}
            if len(destinations)!=1:raise ValueError('Ambiguous terminal outgoing edge')
            outgoing=min(float(l.get('length')) for l in edges[next(iter(destinations))].findall('lane'))
            value=length+min(CLEARANCE_M,outgoing)
            if name in values and values[name]!=value:raise ValueError('Ambiguous physical exit length')
            values[name]=value
    return np.asarray([values[name] for name in G.geometry_contract()['lane_names']],np.float32)


def possible(raw,mask,lane,progress,xp):
    if progress is None or progress.shape!=mask.shape+(2,) or lane is None or lane.shape!=mask.shape:
        raise ValueError('Exit support requires complete causal path memory and physical lanes')
    limits=xp.asarray(boundaries());valid=(lane>=0)&(lane<len(limits))
    known=(progress[...,1]>.5)&valid&(mask>0)
    remaining=limits[xp.clip(lane,0,len(limits)-1)]-progress[...,0]*100
    travel=.4*xp.minimum(raw[...,16]*14+3*.4,16.8)
    return (~known)|(remaining<=travel+SLACK_M)


def apply(outputs,raw,mask,lane,progress,xp):
    allowed=possible(raw,mask,lane,progress,xp)
    reward,survival,*conditional=outputs
    # Finite logit avoids 0*inf in BCE. In float32 its sigmoid is exactly1;
    # outgoing reward is exactly0. Retain conditional amplitude supervision.
    return (xp.where(allowed[...,None],reward,0),xp.where(allowed,survival,30.),*conditional)


def validate_config(config):
    clearance=float(config.get('vehicle_length_m',5.))+float(config.get('conflict_buffer_m',1.5))
    if not np.isclose(clearance,CLEARANCE_M,rtol=0,atol=1e-6):
        raise ValueError('Exit support requires its validated6.5m observation clearance')
