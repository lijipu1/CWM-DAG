"""Protected, lane-queue max-pressure control for Junction 82.

Unit service weights and deterministic receiving lanes specialize Varaiya's
movement pressure to sum(q_in - q_out). Vehicle state is read-only. Switching
uses explicit yellow and all-red intervals, outside the pressure optimization.
Reference: https://doi.org/10.1016/j.trc.2013.08.014
"""
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

PHASES = ((0,1,2,8,9,10), (0,3,8,11), (4,5,6,12,13,14), (4,7,12,15))
PHASE_NAMES = ('NS_TR','NS_L','EW_TR','EW_L')


def detector_network(path):
    """Read physical lane continuations, including short artificial split edges."""
    root=ET.parse(path).getroot();lanes={};links={}
    for edge in root.findall('edge'):
        for lane in edge.findall('lane'):
            lanes[lane.get('id')]=dict(edge=edge.get('id'),index=int(lane.get('index')),
                length=float(lane.get('length')))
    for c in root.findall('connection'):
        source=c.get('from')+'_'+c.get('fromLane');destination=c.get('to')+'_'+c.get('toLane')
        links.setdefault(source,[]).append((c.get('via') or destination,destination))
    return dict(lanes=lanes,links=links)


def receiving_corridor(origin,network,distance):
    """Union of receiving-lane continuations up to the detector boundary.

    Lane widening/merging within one road is retained. A genuine junction with
    multiple outgoing roads ends the receiving link. No vehicle is counted twice
    within one receiving corridor, even where a split rejoins downstream.
    """
    lanes=network['lanes'];links=network['links'];offsets={};pending=[(origin,0.)]
    while pending:
        lane,offset=pending.pop()
        if offset>=distance or offsets.get(lane,float('inf'))<=offset:continue
        offsets[lane]=offset
        following=links.get(lane,())
        if len({lanes[target]['edge'] for _,target in following})>1:continue
        end=offset+lanes[lane]['length']
        pending.extend((target,end) for target,_ in following)
    return offsets


@dataclass(frozen=True)
class SignalTiming:
    min_green: float = 4.0
    max_green: float = 35.0
    yellow: float = 3.0
    all_red: float = 1.0
    detection_m: float = 150.0

    def __post_init__(self):
        if not (0 < self.min_green <= self.max_green and self.yellow >= 3
                and self.all_red >= 1 and self.detection_m > 0):
            raise ValueError('Invalid protected signal timing')


class MaxPressureSignal:
    def __init__(self, api, timing=SignalTiming(), junction='82', network=None):
        self.api, self.timing, self.junction = api, timing, junction
        self.links = api.trafficlight.getControlledLinks(junction)
        if len(self.links) != 16 or any(len(x) != 1 for x in self.links):
            raise ValueError('Expected sixteen one-to-one protected lane links')
        self.lanes = [(links[0][0], links[0][1]) for links in self.links]
        self.lengths = {a:api.lane.getLength(a) for a,b in self.lanes}
        self.network=network if network is not None else detector_network(
            Path(__file__).resolve().parents[2]/'data/sumo/chongqing_full_signal82.net.xml')
        metadata=self.network['lanes'];self.movements={}
        for incoming,outgoing in self.lanes:
            a,b=metadata[incoming],metadata[outgoing]
            self.movements.setdefault(a['edge'],{}).setdefault(b['edge'],[]).append(incoming)
        self.receiving={lane:receiving_corridor(lane,self.network,timing.detection_m)
                        for lane in {b for a,b in self.lanes}}
        self.phase = 0
        self.pending = 0
        self.stage = 'green'
        self.since = api.simulation.getTime()
        self.transitions = []
        self._set(self.since)

    def _set(self, now):
        active = PHASES[self.phase]
        state = ''.join(('G' if self.stage == 'green' else 'y')
                        if i in active and self.stage != 'all_red' else 'r' for i in range(16))
        self.api.trafficlight.setRedYellowGreenState(self.junction, state)
        self.transitions.append(dict(time=now, stage=self.stage, phase=PHASE_NAMES[self.phase], state=state))

    def pressures(self):
        # The final incoming segments are only 5--14 m long. A lane-local count
        # therefore misses most of the specified 150 m detection zone. Read the
        # current remaining route and SUMO driving distance instead; this is live
        # state only, never an offline outcome or a vehicle-identity rule.
        incoming={a:0 for a,b in self.lanes};metadata=self.network['lanes']
        for vehicle in self.api.vehicle.getIDList():
            route=self.api.vehicle.getRoute(vehicle);index=self.api.vehicle.getRouteIndex(vehicle)
            if self.api.vehicle.getLaneID(vehicle).startswith(':'+self.junction+'_'):continue
            for position in range(max(0,index),len(route)-1):
                choices=self.movements.get(route[position],{}).get(route[position+1],())
                if not choices:continue
                lane_index=self.api.vehicle.getLaneIndex(vehicle)
                lane=min(choices,key=lambda candidate:(abs(metadata[candidate]['index']-lane_index),metadata[candidate]['index']))
                remaining=self.api.vehicle.getDrivingDistance(vehicle,route[position],self.lengths[lane],metadata[lane]['index'])
                if 0<=remaining<=self.timing.detection_m:incoming[lane]+=1
                break
        outgoing={}
        for origin,corridor in self.receiving.items():
            seen=set()
            for lane,offset in corridor.items():
                seen.update(v for v in self.api.lane.getLastStepVehicleIDs(lane)
                    if 0<=offset+self.api.vehicle.getLanePosition(v)<=self.timing.detection_m)
            outgoing[origin]=len(seen)
        pressure = [sum(incoming[self.lanes[i][0]] - outgoing[self.lanes[i][1]]
                        for i in phase) for phase in PHASES]
        demand = [sum(incoming[self.lanes[i][0]] for i in phase) for phase in PHASES]
        return pressure, demand

    def step(self, now=None):
        now = self.api.simulation.getTime() if now is None else now
        elapsed = now - self.since
        if self.stage == 'yellow':
            if elapsed + 1e-9 >= self.timing.yellow:
                self.stage, self.since = 'all_red', now
                self._set(now)
            return
        if self.stage == 'all_red':
            if elapsed + 1e-9 >= self.timing.all_red:
                self.phase, self.stage, self.since = self.pending, 'green', now
                self._set(now)
            return
        if elapsed + 1e-9 < self.timing.min_green:
            return
        pressure, demand = self.pressures()
        competing = [i for i in range(4) if i != self.phase and demand[i] > 0]
        if not competing:
            return
        best = max(competing, key=lambda i: (pressure[i], -i))
        if (pressure[best] > pressure[self.phase] or demand[self.phase] == 0
                or elapsed + 1e-9 >= self.timing.max_green):
            self.pending, self.stage, self.since = best, 'yellow', now
            self._set(now)
