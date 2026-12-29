"""Native counterfactual entry-time model (NCF): features and runtime model.

Shared by training (``scripts/ncf_train.py``), offline evaluation
(``scripts/ncf_eval.py``) and the controller, so the features are computed by
one implementation.  Inputs are boundary records only: the first time each
vehicle is within ``D_M`` of its stop line (time, movement, type, speed, lane).
They are identical in native and controlled runs (step B0), so the model has
no covariate shift online and never reads a native result.
"""
from __future__ import annotations

import bisect
import json
import os
from pathlib import Path

import numpy as np

D_M = 150.0
APPROACHES = "NSEW"
TURNS = "LSR"
MOVES = [a + "_" + t for a in APPROACHES for t in TURNS]
EDGES = (-60.0, -30.0, -15.0, -8.0, -4.0, 0.0, 4.0, 8.0, 15.0, 30.0)  # 9 bins relative to own t_b
QUANTILES = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9)
TAU_MAX = 60.0
TAU_STEP = 2.0


GAP_LEVELS = (3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0)
VNS_NAMES = ["vns_rel", "vns_wait", "vns_queue", "vns_conf", "vns2_rel", "vns2_wait", "mv_ahead_10", "mv_ahead_30"]
VNS_NAMES += [f"gapwait_{int(g)}" for g in GAP_LEVELS]
# Shadow parameters calibrated by grid search on training seeds 1049-1052 (minor-road MAE).
VNS_PARAMS = dict(headway=2.5, ga=1.5, gb=4.0, minor_extra=1.0)
VNS2_PARAMS = dict(headway=3.0, ga=2.5, gb=3.0, minor_extra=1.0)


def feature_names(version: int = 2) -> list[str]:
    names = [f"mv_{m}" for m in MOVES] + ["is_icv", "speed_b", "lane_idx", "tau"]
    names += [f"n_{m}_b{k}" for m in MOVES for k in range(len(EDGES) - 1)]
    names += [f"icv_{a}_b{k}" for a in APPROACHES for k in range(len(EDGES) - 1)]
    names += ["lane_ahead_60", "lane_gap_prev", "lane_prev_speed", "lane_prev_icv"]
    if version >= 2:
        names += VNS_NAMES
    return names


VERSION = int(os.environ.get("NCF_FEATURES", "2"))
FEATURES = feature_names(VERSION)
N_V1 = len(feature_names(1))

# Virtual native shadow (v2 features).  A point-queue / gap-acceptance replay of
# SUMO's right of way driven only by boundary records: per movement FIFO with a
# saturation headway, and a yielding movement departs only outside
# (c - GB, c + GA) of every departure c of the movements it yields to.  It is a
# crude physical prior; the MLP corrects it.  Major road E-W, minor N-S.
OPP = {"E": "W", "W": "E", "N": "S", "S": "N"}
RANK = {**{a + "_" + t: (0 if t in "SR" else 1) for a in "EW" for t in "LSR"},
        **{a + "_" + t: (2 if t in "SR" else 3) for a in "NS" for t in "LSR"}}
LANES = {"N_S": 2, "S_S": 2}
VNS_WINDOW_S = 150.0


def yields_to(mv: str) -> list[str]:
    a, t = mv[0], mv[-1]
    if a in "EW":
        return [OPP[a] + "_S", OPP[a] + "_R"] if t == "L" else []
    major = ["E_S", "W_S", "E_L", "W_L"]
    if t == "L":
        return major + ["E_R", "W_R", OPP[a] + "_S", OPP[a] + "_R"]
    if t == "S":
        return major
    return ["E_S", "W_S"]


def virtual_shadow(rows, headway=2.0, ga=1.5, gb=2.0):
    """rows: (vid, t_b, mv, v_b).  Returns vid -> (a, d)."""

    return virtual_shadow_x(rows, headway=headway, ga=ga, gb=gb)


def virtual_shadow_x(rows, headway=2.0, ga=1.5, gb=2.0, minor_extra=0.0):
    """As virtual_shadow; ``minor_extra`` delays every yielding arrival (slow-down to yield)."""

    out = {}
    deps = {m: [] for m in MOVES}
    last = {}
    for rank in range(4):
        for vid, t_b, mv, v_b in sorted((r for r in rows if RANK.get(r[2], 3) == rank), key=lambda r: r[1] + D_M / max(r[3], 5.0)):
            a = t_b + D_M / max(v_b, 5.0)
            if yields_to(mv):
                a += minor_extra
            t = max(a, last.get(mv, -1e9) + headway / LANES.get(mv, 1))
            conf = sorted(c for m in yields_to(mv) if m in deps for c in deps[m])
            for _ in range(200):
                j = bisect.bisect_right(conf, t - ga)
                if j < len(conf) and conf[j] < t + gb:
                    t = conf[j] + ga
                else:
                    break
            out[vid] = (a, t)
            last[mv] = t
            if mv in deps:
                bisect.insort(deps[mv], t)
    return out


class Context:
    """Boundary records of one run, indexed for causal (t_b <= s) queries."""

    def __init__(self, rec, version: int = VERSION):
        self.rec = rec
        self.version = version
        self.order = sorted(rec, key=lambda v: rec[v][0])
        self.times = [rec[v][0] for v in self.order]
        self._vns: dict[int, tuple[dict, dict]] = {}

    def add(self, vid: str, record: tuple) -> None:
        """Append a boundary record online (records arrive in time order)."""

        if vid in self.rec:
            return
        self.rec[vid] = record
        self.order.append(vid)
        self.times.append(record[0])

    def shadow(self, s: float) -> tuple[dict, dict]:
        """Virtual native shadow over the records visible at time s (cached per prefix)."""

        k = bisect.bisect_right(self.times, s)
        if k not in self._vns:
            j0 = bisect.bisect_left(self.times, (self.times[k - 1] if k else s) - VNS_WINDOW_S)
            rows = [(v, self.rec[v][0], self.rec[v][1], self.rec[v][3]) for v in self.order[j0:k]]
            v1, v2 = virtual_shadow_x(rows, **VNS_PARAMS), virtual_shadow_x(rows, **VNS2_PARAMS)
            major = {m: sorted(d for w, (_a, d) in v1.items() if self.rec[w][1] == m) for m in ("E_S", "W_S", "E_L", "W_L", "E_R", "W_R")}
            self._vns[k] = (v1, v2, major)
        return self._vns[k]

    def features(self, vid: str, s: float) -> np.ndarray:
        t_b, mv, icv, v_b, idx, lane = self.rec[vid]
        f = np.zeros(len(feature_names(self.version)), np.float32)
        if mv in MOVES:
            f[MOVES.index(mv)] = 1.0
        base = len(MOVES)
        f[base] = float(icv)
        f[base + 1] = v_b
        f[base + 2] = idx
        f[base + 3] = s - t_b
        nb = len(EDGES) - 1
        off_n = base + 4
        off_i = off_n + len(MOVES) * nb
        off_l = off_i + len(APPROACHES) * nb
        lo = bisect.bisect_left(self.times, t_b + EDGES[0])
        hi = bisect.bisect_right(self.times, min(s, t_b + EDGES[-1]))
        prev = None
        ahead = 0
        for j in range(lo, hi):
            other = self.order[j]
            if other == vid:
                continue
            t2, mv2, icv2, v2, _idx2, lane2 = self.rec[other]
            k = bisect.bisect_right(EDGES, t2 - t_b) - 1
            if 0 <= k < nb and mv2 in MOVES:
                f[off_n + MOVES.index(mv2) * nb + k] += 1.0
                if icv2:
                    f[off_i + APPROACHES.index(mv2[0]) * nb + k] += 1.0
            if lane2 == lane and t2 < t_b:
                ahead += 1
                if prev is None or t2 > prev[0]:
                    prev = (t2, v2, icv2)
        f[off_l] = ahead
        f[off_l + 1] = 60.0 if prev is None else t_b - prev[0]
        f[off_l + 2] = 0.0 if prev is None else prev[1]
        f[off_l + 3] = 0.0 if prev is None else float(prev[2])
        if self.version >= 2:
            v1, v2, major = self.shadow(s)
            o = N_V1
            if vid in v1:
                a, d = v1[vid]
                f[o], f[o + 1] = d - t_b, d - a
                f[o + 2] = sum(1 for w, (a2, d2) in v1.items() if w != vid and self.rec[w][1] == mv and a2 < a < d2)
                f[o + 3] = sum(1 for w, (_a2, d2) in v1.items() if self.rec[w][1] in yields_to(mv) and a <= d2 <= d)
                a2, d2 = v2[vid]
                f[o + 4], f[o + 5] = d2 - t_b, d2 - a2
            f[o + 6] = sum(1 for j in range(bisect.bisect_left(self.times, t_b - 10.0), bisect.bisect_left(self.times, t_b))
                           if self.rec[self.order[j]][1] == mv)
            f[o + 7] = sum(1 for j in range(bisect.bisect_left(self.times, t_b - 30.0), bisect.bisect_left(self.times, t_b))
                           if self.rec[self.order[j]][1] == mv)
            foes = yields_to(mv)
            if foes and vid in v1:
                conf = sorted(c for m in foes if m in major for c in major[m])
                a0 = v1[vid][0]
                for i, g in enumerate(GAP_LEVELS):
                    t = a0
                    for _ in range(300):  # earliest t with no foe departure in (t - 1.5, t + g)
                        j = bisect.bisect_right(conf, t - 1.5)
                        if j < len(conf) and conf[j] < t + g:
                            t = conf[j] + 1.5
                        else:
                            break
                    f[o + 8 + i] = t - a0
        return f


GROUP_EDGES = (12.0, 14.0, 17.0, 22.0, 30.0)  # raw median in-zone time (s)


def group_of(median: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.asarray(GROUP_EDGES), median, side="right")


def bounds(model: NCFModel, x: np.ndarray, q: float, table: dict) -> np.ndarray:
    pred = model.predict(x)
    g = group_of(pred[:, QUANTILES.index(0.5)])
    off = np.array([table.get(str(k), {}).get(str(q), model.offsets.get(q, 0.0)) for k in g])
    return pred[:, QUANTILES.index(q)] + off


class NCFModel:
    """Numpy forward pass; ``bound(features, q)`` = conformal lower bound on e - t_b."""

    def __init__(self, path: Path):
        path = Path(path)
        data = np.load(path)
        self.meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        versions = [v for v in (1, 2) if self.meta["features"] == feature_names(v)]
        if not versions:
            raise ValueError("NCF feature contract mismatch")
        self.version = versions[0]
        self.mean, self.scale = data["mean"], data["scale"]
        self.layers = [(data[f"w{i}"], data[f"b{i}"]) for i in range(int(self.meta["layers"]))]
        self.offsets = {float(k): float(v) for k, v in self.meta.get("conformal", {}).items()}

    def predict(self, x: np.ndarray) -> np.ndarray:
        h = (np.atleast_2d(x) - self.mean) / self.scale
        for i, (w, b) in enumerate(self.layers):
            h = h @ w + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0.0) + 0.01 * np.minimum(h, 0.0)
        inc = np.log1p(np.exp(-np.abs(h[:, 1:]))) + np.maximum(h[:, 1:], 0.0)
        return np.concatenate((h[:, :1], h[:, :1] + np.cumsum(inc, axis=1)), axis=1)

    def deadline_bound(self, x: np.ndarray, q: float) -> np.ndarray:
        """Mondrian conformal lower bound on e - t_b (falls back to the global offset)."""

        return bounds(self, x, q, self.meta.get("conformal_groups", {}))

    def bound(self, x: np.ndarray, q: float) -> np.ndarray:
        k = QUANTILES.index(q)
        return self.predict(x)[:, k] + self.offsets.get(q, 0.0)


