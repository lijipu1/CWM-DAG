"""Physical graph contract shared by replay, imagination, and NumPy deployment.

Graph topology comes from the project's actual conflict geometry and SUMO
response bits, never from a guessed major/minor-road diagram. Inputs called
``raw`` use obs.py's documented units, BEFORE dataset standardization.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from src.wmrl.obs import MOVES, N_FEATURES

ROOT = Path(__file__).resolve().parents[2]
COND_DIM = 4
DEFAULT_MODULATOR = dict(kinetic_asymmetry_gain=1.25, hdv_cascade_gain=1.4,
                         ncf_urgency_gain=1.6, cliff_sensitivity_gain=1.3,
                         graze_window_target_s=2.35, graze_speed_floor=0.55)
MOD_BOUNDS = dict(kinetic_asymmetry_gain=(0.5, 2.5), hdv_cascade_gain=(0.5, 2.5),
                  ncf_urgency_gain=(0.5, 2.5), cliff_sensitivity_gain=(0.5, 2.5),
                  graze_window_target_s=(2.1, 2.8), graze_speed_floor=(0.4, 0.75))


def validate_modulator(value=None):
    result = dict(DEFAULT_MODULATOR)
    if value is not None:
        if not isinstance(value, dict) or set(value) != set(MOD_BOUNDS):
            raise ValueError('The modulator must contain exactly the six documented fields')
        for k, (lo, hi) in MOD_BOUNDS.items():
            v = value[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or not lo <= v <= hi:
                raise ValueError(f'Invalid modulator field: {k}')
            result[k] = float(v)
    return result


@lru_cache(maxsize=1)
def geometry_contract():
    """Reproduce movement_relations(_JunctionGeometry) without starting SUMO."""
    paths = [ROOT/'data/metadata/movement_map.json',
             ROOT/'data/metadata/junction_82_conflict_zones.json',
             ROOT/'data/sumo/chongqing_full.net.xml']
    movements = json.loads(paths[0].read_text())['movements']
    zones = json.loads(paths[1].read_text())['zones']
    net=ET.parse(paths[2]).getroot()
    lanes={l.get('id'):l for e in net.findall('edge') for l in e.findall('lane')}
    from types import SimpleNamespace
    from src.control.conflict_gap_controller import _conflict_extents
    lane_api=SimpleNamespace(
        getShape=lambda k:[tuple(map(float,p.split(','))) for p in lanes[k].get('shape').split()],
        getWidth=lambda k:float(lanes[k].get('width','3.2')))
    lib=SimpleNamespace(lane=lane_api)
    junction = next(n for n in net.findall('junction') if n.get('id') == '82')
    response = {int(n.get('index')): n.get('response', '') for n in junction.findall('request')}
    by_internal, connections, path_lengths = {}, {}, {}
    for movement in movements:
        mi = MOVES.index(movement['movement'])
        for lane in movement['connection_lanes']:
            row = (mi, lane['from_lane'], int(lane['link_index']))
            connections.setdefault(mi, []).append(row)
            path_lengths[row[1]]=sum(float(lanes[k].get('length')) for k in lane['internal_lanes'])
            for name in lane['internal_lanes']:
                by_internal[name] = row
    lane_names=tuple(sorted(path_lengths))
    lane_index={name:i for i,name in enumerate(lane_names)}
    lane_conflict=np.zeros((len(lane_names),len(lane_names)),np.float32)
    lane_yields=np.zeros_like(lane_conflict)
    lane_points=[]
    conflict = np.zeros((12, 12), np.float32)
    yields = np.zeros_like(conflict)
    points = []
    for zone in zones:
        for point in zone['geometry_evidence']['crossing_points']:
            a, b = by_internal.get(point['lane_a']), by_internal.get(point['lane_b'])
            if a is None or b is None:
                continue
            di,dj=float(point['distance_from_stop_line_a_m']),float(point['distance_from_stop_line_b_m'])
            merge=abs(di-path_lengths[a[1]])<1 and abs(dj-path_lengths[b[1]])<1
            ei,ej=_conflict_extents(lib,point['lane_a'],point['lane_b'],point['x'],point['y'],merge)
            la,lb=lane_index[a[1]],lane_index[b[1]]
            if la!=lb:
                lane_conflict[la,lb]=lane_conflict[lb,la]=1
                lane_points.append((la,lb,di,dj,ei,ej))
            if a[0] == b[0]:continue
            conflict[a[0], b[0]] = conflict[b[0], a[0]] = 1
            points.append((a[0],b[0],di,dj,ei,ej))
    def must_yield(a, b):
        bits = response.get(a[2], '')
        index = len(bits)-1-b[2]
        return 0 <= index < len(bits) and bits[index] == '1'
    for i in range(12):
        for j in range(12):
            if i != j:
                yields[i, j] = any(must_yield(a,b) and not must_yield(b,a)
                                   for a in connections.get(i, []) for b in connections.get(j, []))
    by_lane={row[1]:row for rows in connections.values() for row in rows}
    for i,a in enumerate(lane_names):
        for j,b in enumerate(lane_names):
            if i!=j:lane_yields[i,j]=must_yield(by_lane[a],by_lane[b]) and not must_yield(by_lane[b],by_lane[a])
    return dict(conflict=conflict, yields=yields, points=np.asarray(points, np.float32),
                lane_names=lane_names,lane_conflict=lane_conflict,lane_yields=lane_yields,
                lane_points=np.asarray(lane_points,np.float32),
                lane_movements=np.array([by_lane[name][0] for name in lane_names],np.int32),
                sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})


def denormalized(xn, mean, scale, mask, xp):
    """Invert the actual saved normalization, without invented physical constants."""
    return (xn * xp.asarray(scale) + xp.asarray(mean)) * mask[..., None]


def validate_canonical_lanes(raw,mask,lane):
    """Host-side check for v8 replay/runtime inputs, never a vehicle-ID feature."""
    if lane is None:raise ValueError('Physical-lane graph requires canonical lanes')
    graph=geometry_contract();lane=np.asarray(lane);live=np.asarray(mask)>0
    if np.any(live&((lane<0)|(lane>=len(graph['lane_names'])))):
        raise ValueError('Live entity has no canonical physical lane')
    index=np.clip(lane,0,len(graph['lane_names'])-1)
    movement=np.asarray(raw)[...,:12].argmax(-1)
    if np.any(live&(movement!=graph['lane_movements'][index])):
        raise ValueError('Physical lane and observed movement disagree')


def relations(raw, mask, ctrl, xp, lane=None, *, lane_geometry=False,noncooperative_obstacles=False):
    """Return cooperative, statutory, following and geometric pair weights."""
    graph = geometry_contract()
    mv = xp.clip(raw[..., :12], 0, 1)
    mv = mv / xp.maximum(mv.sum(-1, keepdims=True), 1e-6)
    valid = mask[..., :, None] * mask[..., None, :]
    valid = valid * (1-xp.eye(raw.shape[-2], dtype=raw.dtype))
    if lane_geometry:
        if lane is None:raise ValueError('Physical-lane graph requires canonical lanes')
        if xp is np:validate_canonical_lanes(raw,mask,lane)
        index=xp.clip(lane,0,len(graph['lane_names'])-1)
        live=(lane>=0)&(lane<len(graph['lane_names']))
        valid=valid*live[..., :,None]*live[...,None,:]
        conflict=xp.asarray(graph['lane_conflict'])[index[..., :,None],index[...,None,:]]*valid
        yielding=xp.asarray(graph['lane_yields'])[index[..., :,None],index[...,None,:]]*valid
    else:
        conflict = (mv @ xp.asarray(graph['conflict']) @ xp.swapaxes(mv, -1, -2)) * valid
        yielding = (mv @ xp.asarray(graph['yields']) @ xp.swapaxes(mv, -1, -2)) * valid
    controlled_pair = ctrl[..., :, None] * ctrl[..., None, :]
    coop = conflict * controlled_pair
    # Right of way does not make a vehicle physically independent of a managed
    # conflicting obstacle. The explicit v12 graph exposes both directions when
    # either endpoint is uncontrolled. Keep every legal-yield edge and the full
    # cooperative/following streams. This changes information, never authority
    # to control the uncontrolled endpoint or the real CGC right-of-way rules.
    if noncooperative_obstacles and not lane_geometry:
        raise ValueError('Noncooperative obstacles require canonical physical lanes')
    noncooperative=1-controlled_pair if noncooperative_obstacles else 1-ctrl[..., None, :]
    stat = xp.maximum(yielding, conflict * noncooperative)
    if lane is None:
        follow = xp.zeros_like(conflict)
    else:
        same = (lane[..., :, None] == lane[..., None, :]) & (lane[..., :, None] >= 0)
        ahead = raw[..., None, :, 15] < raw[..., :, None, 15]
        follow = same.astype(raw.dtype) * ahead.astype(raw.dtype) * valid
    return coop, stat, follow, conflict, yielding


def conditioning(raw, mask, ctrl, xp, modulator=None, lane=None, *, lane_geometry=False):
    """Four nonblocking semantic channels from online physical observations."""
    w = DEFAULT_MODULATOR if modulator is None else modulator
    coop, stat, follow, conflict, yielding = relations(raw, mask, ctrl, xp, lane,lane_geometry=lane_geometry)
    speed = xp.maximum(raw[..., 16]*14, 0)
    distance = xp.maximum(raw[..., 15]*100, 0)
    degree = coop.sum(-1)
    foe_speed = (coop @ speed[..., None])[..., 0] / xp.maximum(degree, 1)
    foe_distance = (coop @ distance[..., None])[..., 0] / xp.maximum(degree, 1)
    kinetic = xp.tanh(w['kinetic_asymmetry_gain']*((speed-foe_speed)/14-(distance-foe_distance)/200))
    kinetic = kinetic * (degree > 0)
    hdv = xp.clip(raw[..., 14], 0, 1)  # native ICV is not an HDV
    trailing = xp.swapaxes(follow, -1, -2) * hdv[..., None, :]
    gap = xp.maximum(distance[..., None, :] - distance[..., :, None], 0)
    pressure = xp.tanh(w['hdv_cascade_gain']*(trailing*xp.exp(-gap/25)).sum(-1))
    urgency = xp.tanh(w['ncf_urgency_gain']*(0.6*raw[...,25]*xp.clip(raw[...,26],0,1)+0.4*raw[...,20]))
    eta = distance/xp.maximum(speed, 1)
    proximity = xp.exp(-xp.abs(eta[..., :, None]-eta[..., None, :])/3)
    cliff = xp.tanh(w['cliff_sensitivity_gain']*((conflict+yielding)*hdv[...,None,:]*proximity).sum(-1))
    return xp.stack([kinetic, pressure, urgency, cliff], -1)*mask[...,None]


def grazing_potential(raw, ctrl, mask, xp, modulator=None, *, lane=None,lane_geometry=False):
    """Per-vehicle potential using actual conflict-point offsets and rear clearance.

    This is reward shaping, not a replacement for the controller's safety certificate.
    Occupancy overlap gets no grazing bonus. It is evaluated only on approaches,
    because obs.py clips inside-vehicle distance and cannot recover inside position.
    """
    w = DEFAULT_MODULATOR if modulator is None else modulator
    speed = xp.clip(raw[...,16]*14, 0.1, 14)
    distance = xp.maximum(raw[...,15]*100, 0)
    valid = mask*ctrl*(1-xp.clip(raw[...,18],0,1))
    mv = xp.clip(raw[...,:12],0,1)
    total = xp.zeros_like(mask, dtype=raw.dtype)
    count = xp.zeros_like(total)
    if lane_geometry:
        if lane is None:raise ValueError('Physical-lane shaping requires canonical lanes')
        if xp is np:validate_canonical_lanes(raw,mask,lane)
    points=geometry_contract()['lane_points' if lane_geometry else 'points']
    for mi,mj,di,dj,ei,ej in points:
        if lane_geometry:
            pair=(lane==int(mi))[..., :,None]*(lane==int(mj))[...,None,:]*valid[..., :,None]*valid[...,None,:]
        else:
            pair = mv[...,int(mi)][..., :,None]*mv[...,int(mj)][...,None,:]*valid[..., :,None]*valid[...,None,:]
        ta = (distance+di)/speed
        tb = (distance+dj)/speed
        # If i arrives first, j's front follows i's rear; and conversely.
        sep = xp.where(ta[..., :,None] < tb[...,None,:],
                       tb[...,None,:]-ej/speed[...,None,:]-ta[..., :,None]-(5+ei)/speed[..., :,None],
                       ta[..., :,None]-ei/speed[..., :,None]-tb[...,None,:]-(5+ej)/speed[...,None,:])
        kernel = xp.exp(-0.5*((sep-w['graze_window_target_s'])/.55)**2)*(sep>=2.1)
        value = pair*kernel*(speed[..., :,None]*speed[...,None,:]/13.89**2)
        total = total+value.sum(-1)+value.sum(-2)
        count = count+pair.sum(-1)+pair.sum(-2)
    crawl = xp.maximum(w['graze_speed_floor']-speed/13.89,0)**2
    return (total/xp.maximum(count,1)-.35*crawl)*valid


def potential(raw, mask, ctrl, xp, modulator=None, *, lane=None,lane_geometry=False):
    """Bounded state-only potential; used as gamma*Phi(next)-Phi(current)."""
    graze = grazing_potential(raw,ctrl,mask,xp,modulator,lane=lane,lane_geometry=lane_geometry)
    overdue = xp.tanh(xp.maximum(raw[...,25],0))*xp.clip(raw[...,26],0,1)
    return (.15*graze-.08*overdue)*mask*ctrl
