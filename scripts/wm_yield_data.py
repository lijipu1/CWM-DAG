#!/usr/bin/env python3
"""Label (yielding HDV, priority ICV) pairs: did the HDV enter first?"""
from __future__ import annotations

import bisect
import csv
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.control.hdv_yield_model import YIELD_FEATURE_NAMES  # noqa: E402


def _tracks(path: Path):
    tracks = defaultdict(lambda: ([], []))
    if path.exists():
        for r in csv.DictReader(path.open()):
            tracks[r["vehicle_id"]][0].append(float(r["t"]))
            tracks[r["vehicle_id"]][1].append(float(r["s"]))
    return tracks


def _reach(track, t0, target):
    ts, ss = track
    i = bisect.bisect_left(ts, t0 - 1e-6)
    for j in range(i, len(ts)):
        if ss[j] >= target:
            return ts[j]
    return None


def load(pairs):
    xs, ys, gs, extra = [], [], [], []
    for g, pair in enumerate(pairs):
        rt = pair / "controlled" / "runtime"
        if not (rt / "yield_pairs.csv").exists():
            continue
        hdv, icv = _tracks(rt / "hdv_tracks.csv"), _tracks(rt / "icv_tracks.csv")
        end = max((v[0][-1] for v in icv.values() if v[0]), default=0.0)
        for r in csv.DictReader((rt / "yield_pairs.csv").open()):
            t = float(r["t"])
            ti = _reach(icv.get(r["icv_id"], ([], [])), t, float(r["icv_target_s"]))
            if ti is None:
                continue
            th = _reach(hdv.get(r["hdv_id"], ([], [])), t, float(r["hdv_target_s"]))
            xs.append([float(r[f"f_{n}"]) for n in YIELD_FEATURE_NAMES])
            ys.append(1.0 if th is not None and th < ti else 0.0)
            gs.append(g)
            extra.append((ti - t, (th - t) if th is not None else np.nan))
    return np.asarray(xs, np.float32), np.asarray(ys, np.float32), np.asarray(gs), np.asarray(extra, np.float32)
