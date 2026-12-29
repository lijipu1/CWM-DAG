"""Conservative front-coordinate conflict intervals on piecewise linear SUMO lanes.

SUMO places the front bumper at lane position s and the rear at s-length,
including preceding internal lanes. Its collision box follows that chord, not
the tangent at a centreline crossing. We bound the complete moving rectangle
over small *intervals*, rather than testing unpadded discrete snapshots.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class Path:
    s: np.ndarray
    xy: np.ndarray
    end: float

    def position(self, positions):
        q = np.asarray(positions)
        if q.min() < self.s[0] - 1e-8 or q.max() > self.s[-1] + 1e-8:
            raise ValueError('Footprint outside known lane geometry')
        return np.stack([np.interp(q, self.s, self.xy[:, i]) for i in range(2)], -1)


def connection_path(libsumo, lane, length):
    """Respect each lane's SUMO-length / shape-length conversion separately."""
    internal = lane['internal_lanes']
    incoming = lane['from_lane']
    names = [incoming, *internal, lane['to_lane']]
    offset = -float(libsumo.lane.getLength(incoming))
    if offset > -length:
        raise ValueError('Incoming lane too short for the declared footprint contract')
    positions, points = [], []
    end = sum(float(libsumo.lane.getLength(n)) for n in internal)
    for name in names:
        shape = np.asarray(libsumo.lane.getShape(name), np.float64)[:, :2]
        distances = np.r_[0., np.cumsum(np.linalg.norm(np.diff(shape, axis=0), axis=1))]
        keep = np.r_[True, np.diff(distances) > 1e-10]
        shape, distances = shape[keep], distances[keep]
        size = float(libsumo.lane.getLength(name))
        if len(shape) < 2 or size <= 0:
            raise ValueError('Degenerate lane geometry')
        scaled = offset + distances * (size / distances[-1])
        if points:
            if np.linalg.norm(points[-1] - shape[0]) > 1e-6:
                raise ValueError('Disconnected internal lane geometry')
            shape, scaled = shape[1:], scaled[1:]
        points.extend(shape); positions.extend(scaled); offset += size
    return Path(np.asarray(positions), np.asarray(points), end)


def footprint_boxes(path, length=5., width=1.8, resolution=.1, outgoing_buffer=1.5):
    """Return boxes enclosing every physical footprint within each s interval.

    Front and rear positions are affine within a cell: split at both sets of
    polyline vertices. With endpoint displacement <= e and chord displacement
    <= d, normal rotation is bounded by 2*d/(chord_length-d). Inflating the
    centre rectangle by e + half_width*that_bound contains the continuous cell.
    The rectangle also contains SUMO's passenger polygon with cut-off corners.
    """
    if min(length, width, resolution) <= 0:
        raise ValueError('Positive physical dimensions and resolution required')
    end = min(path.s[-1], path.end + length + outgoing_buffer)
    edges = np.unique(np.r_[np.arange(0., end, resolution), end,
                            path.s[(path.s > 0) & (path.s < end)],
                            (path.s + length)[(path.s + length > 0) & (path.s + length < end)]])
    lo, hi = edges[:-1], edges[1:]
    mid = (lo + hi) / 2
    front, rear = path.position(mid), path.position(mid - length)
    fl, fh = path.position(lo), path.position(hi)
    rl, rh = path.position(lo - length), path.position(hi - length)
    chord = front - rear
    norm = np.linalg.norm(chord, axis=1)
    df = np.linalg.norm(fh - fl, axis=1) / 2
    dr = np.linalg.norm(rh - rl, axis=1) / 2
    d = np.linalg.norm((fh - rh) - (fl - rl), axis=1) / 2
    if np.any(norm <= d + 1e-8):
        raise ValueError('Degenerate front/rear chord; cannot certify geometry')
    pad = np.maximum(df, dr) + width * d / (norm - d) + 1e-8
    u = chord / norm[:, None]
    v = np.stack([-u[:, 1], u[:, 0]], axis=1)
    return dict(lo=lo, hi=hi, center=(front + rear) / 2, u=u, v=v,
                along=norm / 2 + pad, across=width / 2 + pad, pad=pad)


def overlapping_intervals(a, b):
    """Separating-axis test; union projection covers all colliding front poses."""
    hit_a = np.zeros(len(a['lo']), bool); hit_b = np.zeros(len(b['lo']), bool)
    for start in range(0, len(hit_a), 32):
        sl = slice(start, start + 32)
        delta = b['center'][None] - a['center'][sl, None]
        au, av = a['u'][sl], a['v'][sl]
        bu, bv = b['u'], b['v']
        uu, uv, vu, vv = (np.abs(x @ y.T) for x, y in ((au, bu),(au,bv),(av,bu),(av,bv)))
        aa, ac = a['along'][sl, None], a['across'][sl, None]
        ba, bc = b['along'][None], b['across'][None]
        hit = ((np.abs(np.einsum('ijk,ik->ij', delta, au)) <= aa + ba*uu + bc*uv) &
               (np.abs(np.einsum('ijk,ik->ij', delta, av)) <= ac + ba*vu + bc*vv) &
               (np.abs(np.einsum('ijk,jk->ij', delta, bu)) <= ba + aa*uu + ac*vu) &
               (np.abs(np.einsum('ijk,jk->ij', delta, bv)) <= bc + aa*uv + ac*vv))
        hit_a[sl] = hit.any(axis=1); hit_b |= hit.any(axis=0)
    if not hit_a.any():
        return None
    return (float(a['lo'][hit_a].min()), float(a['hi'][hit_a].max()),
            float(b['lo'][hit_b].min()), float(b['hi'][hit_b].max()))


def expand_conflicts(libsumo, movement_map, conflicts, length=5., width=1.8):
    """Add complete swept-body constraints; never remove legacy constraints."""
    lanes = {l['from_lane']: l for m in movement_map['movements'] for l in m['connection_lanes']}
    boxes = {name: footprint_boxes(connection_path(libsumo, lane, length), length, width)
             for name, lane in lanes.items()}
    names = sorted(lanes)
    evidence = []
    for i, a in enumerate(names):
        for b in names[i+1:]:
            bounds = overlapping_intervals(boxes[a], boxes[b])
            if bounds is None:
                continue
            a0, a1, b0, b1 = bounds
            # Existing planner consumes (point, half_extent) with an additional
            # rear-clearance length. These parameters enclose the front ranges.
            ea = max(0., (a1 - a0 - length) / 2)
            eb = max(0., (b1 - b0 - length) / 2)
            pa, pb = a0 + ea, b0 + eb
            merge = lanes[a]['to_lane'] == lanes[b]['to_lane']
            conflicts.setdefault((a,b), []).append((pa,pb,merge,ea,eb))
            conflicts.setdefault((b,a), []).append((pb,pa,merge,eb,ea))
            evidence.append(dict(lane_a=a,lane_b=b,front_bounds=bounds,merge=merge))
    return dict(contract='continuous_swept_box_v1', length=length, width=width,
                resolution=.1, maximum_cell_padding=max(float(x['pad'].max()) for x in boxes.values()),
                pairs=evidence)
