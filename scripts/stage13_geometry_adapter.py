"""Conservative shared-lane geometry for new topologies, never old episodes.

Several movements may use the same incoming lane. Keep physical lane identities
and native lane FIFO, select the observed movement's actual connection, and
certify against the union of every path sharing that lane. This can add false
positive constraints; it cannot remove any original swept-body constraint.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.stage13_common import *
import numpy as np
from src.control import conflict_gap_controller as cgc
BASE=cgc._JunctionGeometry

class SharedLaneGeometry(BASE):
    def __init__(self,**kw):
        super().__init__(**kw)
        from src.control.swept_footprint import connection_path,footprint_boxes,overlapping_intervals
        assert all(c.hold_point==0 for cs in self.by_movement.values() for c in cs)
        if not kw.get('swept_footprint_guard'):return
        api=kw['libsumo'];length=kw.get('vehicle_length_m',5.);paths=[];union={}
        for movement in kw['movement_map']['movements']:
            for lane in movement['connection_lanes']:
                boxes=footprint_boxes(connection_path(api,lane,length),length,1.8)
                paths.append((lane,boxes));union.setdefault(lane['from_lane'],[]).append(boxes)
        self.live_swept_corridor.boxes={lane:{key:np.concatenate([b[key] for b in choices]) for key in choices[0]} for lane,choices in union.items()}
        evidence=[]
        for i,(a,ba) in enumerate(paths):
            for b,bb in paths[i+1:]:
                if a['from_lane']==b['from_lane']:continue
                bounds=overlapping_intervals(ba,bb)
                if bounds is None:continue
                a0,a1,b0,b1=bounds;ea=max(0.,(a1-a0-length)/2);eb=max(0.,(b1-b0-length)/2)
                pa,pb=a0+ea,b0+eb;merge=a['to_lane']==b['to_lane'];ka,kb=a['from_lane'],b['from_lane']
                self.conflicts.setdefault((ka,kb),[]).append((pa,pb,merge,ea,eb))
                self.conflicts.setdefault((kb,ka),[]).append((pb,pa,merge,eb,ea))
                evidence.append(dict(lane_a=ka,lane_b=kb,internal_a=a['internal_lanes'],internal_b=b['internal_lanes'],front_bounds=bounds,merge=merge))
        self.swept_footprint_evidence['pairs'].extend(evidence)
        clearance=kw.get('preconflict_clearance')
        if clearance is not None:
            self.approach_holds=cgc._approach_holds(self.connections,self.swept_footprint_evidence['pairs'],clearance)
            self.native_hold_crossings=cgc._native_hold_crossings(self.connections,self.swept_footprint_evidence['pairs'])
        self.stage13_shared_lane_audit=dict(path_count=len(paths),physical_incoming_lanes=len(union),
            hold_points_all_zero=True,additional_swept_constraints=evidence,
            original_constraints_removed=0,guard='Union of all movement paths on each shared incoming lane')
    def connection_for(self,state):
        if str(state.lane_id) in self.by_internal:return self.by_internal[str(state.lane_id)]
        choices=self.by_movement.get(str(state.movement_id),[])
        if not choices:return None
        same=[c for c in choices if c.from_lane==str(state.lane_id)]
        if same:return same[0]
        return min(choices,key=lambda c:abs(cgc._lane_index(c.from_lane)-cgc._lane_index(str(state.lane_id))))
    topology_connection_for=connection_for

def install():cgc._JunctionGeometry=SharedLaneGeometry
def restore():cgc._JunctionGeometry=BASE

def verify(name):
    import xml.etree.ElementTree as ET
    from types import SimpleNamespace as NS
    from scripts.stage13_topology import topology_root
    d=topology_root(name);net=d/(name+'.net.xml');nodes={n.get('id'):n.attrib for n in ET.parse(net).iter('lane')}
    api=NS(lane=NS(getLength=lambda n:float(nodes[n]['length']),getMaxSpeed=lambda n:float(nodes[n]['speed']),getWidth=lambda n:float(nodes[n].get('width',3.2)),
        getShape=lambda n:[tuple(map(float,v.split(','))) for v in nodes[n]['shape'].split()]),vehicletype=NS(getLength=lambda _:5.,getWidth=lambda _:1.8))
    mmap=json.loads((d/'data/metadata/movement_map.json').read_text())
    incoming={lane for lane in nodes if lane.split('_')[0] in 'ESWN' and '_in_' in lane}
    connected={c['from_lane'] for m in mmap['movements'] for c in m['connection_lanes']}
    assert incoming==connected,'Declared incoming lanes must all have a usable movement'
    approach_lengths={lane:float(nodes[lane]['length']) for lane in sorted(incoming)}
    assert min(approach_lengths.values())>=150
    geometry=SharedLaneGeometry(project_root=d,movement_map=mmap,libsumo=api,junction_id='82',swept_footprint_guard=True,preconflict_clearance=.5)
    checks=[]
    for m in mmap['movements']:
        for link in m['connection_lanes']:
            c=geometry.connection_for(NS(lane_id=link['from_lane'],movement_id=m['movement']))
            assert c.movement==m['movement'] and list(c.internal)==link['internal_lanes'] and c.hold_point==0
            checks.append(dict(movement=c.movement,lane=c.from_lane,hold_point=c.hold_point,internal=list(c.internal)))
    builds={kind:json.loads((d/(kind+'_build.json')).read_text()) for kind in ('priority','signal')}
    assert all(not b['stderr'].strip() and '--check-lane-foes.all' in b['command'] for b in builds.values())
    result=dict(passed=True,topology=name,connection_checks=checks,geometry=geometry.stage13_shared_lane_audit,
        geometry_warning_count=0,source_sha256=sha(__file__),network_sha256={p.name:sha(p) for p in (net,d/(name+'_signal.net.xml'))},
        all_incoming_lanes_connected=True,drivable_approach_lengths_m=approach_lengths,arm_node_distance_from_center_m=260.,
        build_record_sha256={kind:sha(d/(kind+'_build.json')) for kind in builds},
        learned_transfer=dict(occupancy='Frozen zero-shot margins, no coverage guarantee on new geometry',
            tail_predictor='Frozen zero-shot weights, no coverage guarantee on new geometry',
            symbolic_operator='Frozen CT-Eureka operator, unchanged features',
            exact_crn='Disabled: frozen checkpoint requires original physical-lane geometry; no false full-ranker zero-shot claim'))
    write(EVIDENCE/(name+'_geometry_adapter.json'),result);return result

if __name__=='__main__':
    environment();memory_gate()
    for name in ('Topo-A','Topo-B'):verify(name)
