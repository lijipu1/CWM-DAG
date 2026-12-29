"""Conservative narrow-phase check for native vehicles at internal yielding bays."""
from src.control.swept_footprint import connection_path, footprint_boxes, overlapping_intervals


class LiveSweptCorridor:
    def __init__(self, api, movement_map, length=5., width=1.8):
        lanes={lane['from_lane']:lane for movement in movement_map['movements']
               for lane in movement['connection_lanes']}
        self.boxes={name:footprint_boxes(connection_path(api,lane,length),length,width)
                    for name,lane in lanes.items()}

    def intrudes(self, vehicle, other, step=.2, acceleration=2.6):
        """False certifies disjoint bodies for the next reaction step.

        Test the HDV's full swept body up to its fastest next-step front
        position against the ICV's entire remaining swept corridor. Continuous
        cell padding, curved front/rear chords and rear clearance are retained.
        Unknown geometry fails closed. No right-of-way assumption enters SAT.
        """
        a=self.boxes.get(vehicle.connection.from_lane)
        b=self.boxes.get(other.connection.from_lane)
        if a is None or b is None or other.s<0:
            return True
        a_mask=a['hi']>=max(0.,vehicle.s)
        end=other.s+max(0.,other.speed)*step+.5*acceleration*step*step
        b_mask=(b['hi']>=other.s)&(b['lo']<=end)
        if not b_mask.any():
            return True
        if not a_mask.any():
            return False
        subset=lambda boxes,mask:{key:value[mask] for key,value in boxes.items()}
        return overlapping_intervals(subset(a,a_mask),subset(b,b_mask)) is not None
