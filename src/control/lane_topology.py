"""Resolve junction paths from SUMO lane links, without vehicle identities.

Lane numbers are local to an edge: e.g. incoming lane 2 may continue into
outgoing lane 1. Upstream splits can have multiple reachable junction lanes;
those remain explicitly ambiguous rather than being labelled a known path.
"""
from collections import defaultdict
import heapq
from pathlib import Path
import xml.etree.ElementTree as ET


LEGACY_MAPPING = 'legacy_index_v1'
TOPOLOGY_MAPPING = 'topology_v1'


class LaneTopology:
    def __init__(self, net_file: Path, movement_map, max_distance_m=520.0):
        net = ET.parse(net_file).getroot()
        lengths = {lane.get('id'): float(lane.get('length'))
                   for edge in net.findall('edge') for lane in edge.findall('lane')}
        incoming = defaultdict(set)
        for link in net.findall('connection'):
            source = link.get('from') + '_' + link.get('fromLane')
            target = link.get('to') + '_' + link.get('toLane')
            # A via lane is a real node. Internal continuation links in the
            # network supply the remaining segments, including two-stage turns.
            incoming[link.get('via') or target].add(source)
        self.reachable = defaultdict(set)
        self.outgoing = defaultdict(set)
        target_lanes = {lane['from_lane'] for movement in movement_map['movements']
                        for lane in movement['connection_lanes']}
        for movement in movement_map['movements']:
            move = movement['movement']
            for link in movement['connection_lanes']:
                target = link['from_lane']
                self.outgoing[(move, link['to_lane'])].add(target)
                pending = [(0.0, target)]; best = {}
                while pending:
                    distance, lane = heapq.heappop(pending)
                    if lane in best or distance > max_distance_m:
                        continue
                    best[lane] = distance
                    self.reachable[(move, lane)].add(target)
                    for predecessor in incoming[lane]:
                        # Do not infer a future trip around the target junction.
                        if predecessor in target_lanes:
                            continue
                        heapq.heappush(pending, (distance + lengths[lane], predecessor))

    def candidates(self, movement, lane):
        """All lane-continuous reachable paths, or exact outgoing matches."""
        key = (str(movement), str(lane))
        return tuple(sorted(self.outgoing.get(key) or self.reachable.get(key, ())))

    def resolve(self, movement, lane, legacy):
        """Use proven unique connectivity; retain the legacy ambiguous choice.

        Returning the candidate set makes residual uncertainty auditable. A
        missing/ambiguous path is not evidence of a unique future lane choice.
        """
        choices = self.candidates(movement, lane)
        return (choices[0] if len(choices) == 1 else legacy), choices
