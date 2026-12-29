"""Training data for the WM-RL world model and actor (offline).

Each paired run contributes its macro-step transitions (vehicle tokens,
executed actions) and per-vehicle labels from paired_vehicle_deltas.csv,
i.e. each vehicle's final time-loss / waiting difference against its own
native run.  Labels are an offline training signal with the same definition
as the acceptance gates; they never reach the controller at run time.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from src.wmrl.obs import RL_FEATURES
from src.wmrl.policy_runtime import ACTION_DIM

DYN_FEATURES = ("distance", "speed", "plan_delay", "certified", "committed", "inside")
DYN_IDX = [RL_FEATURES.index(n) for n in DYN_FEATURES]
LABEL_CLIP = 60.0


def load_pair(pair: Path, step_stride: int = 2) -> dict[str, np.ndarray] | None:
    f = pair / "controlled" / "runtime" / "rl_transitions.npz"
    ids_path = pair / "controlled" / "runtime" / "rl_vehicle_ids.json"
    deltas_path = pair / "paired_vehicle_deltas.csv"
    if not (f.exists() and ids_path.exists() and deltas_path.exists()):
        return None
    d = np.load(f)
    ids = json.loads(ids_path.read_text())
    lab = {}
    for r in csv.DictReader(deltas_path.open()):
        lab[r["vehicle_id"]] = (float(r["time_loss_delta"]), float(r["waiting_time_delta"]), r["vehicle_type"] == "ICV")
    vid = d["vid"]
    T, N = vid.shape
    y = np.zeros((T, N, 2), np.float32)
    has = np.zeros((T, N), bool)
    icv = np.zeros((T, N), bool)
    table = np.zeros((len(ids), 3), np.float32)
    known = np.zeros(len(ids), bool)
    for i, v in enumerate(ids):
        if v in lab:
            table[i] = lab[v]
            known[i] = True
    ok = (vid >= 0)
    safe = np.where(ok, vid, 0)
    y = np.clip(table[safe, :2], -LABEL_CLIP, LABEL_CLIP)
    has = ok & known[safe] & d["mask"]
    icv = table[safe, 2] > 0.5
    # next-step dynamics targets for vehicles present at t and t+1
    x = d["tokens"].astype(np.float32)
    nxt = np.zeros((T, N, len(DYN_IDX)), np.float32)
    nxt_ok = np.zeros((T, N), bool)
    for t in range(T - 1):
        pos = {int(v): k for k, v in enumerate(vid[t + 1]) if v >= 0}
        for k, v in enumerate(vid[t]):
            if v >= 0 and int(v) in pos:
                nxt[t, k] = x[t + 1, pos[int(v)]][DYN_IDX]
                nxt_ok[t, k] = True
    sel = np.arange(0, T, step_stride)
    act = d["action"].astype(np.float32)
    if act.shape[-1] < ACTION_DIM:  # data collected before the gate action: gate = 0 (teacher)
        act = np.concatenate([act, np.zeros(act.shape[:-1] + (ACTION_DIM - act.shape[-1],), np.float32)], -1)
    return {
        "x": x[sel], "mask": d["mask"][sel], "mv": d["movement"][sel], "a": act[sel],
        "ctrl": d["controllable"][sel], "y": y[sel], "has": has[sel], "icv": icv[sel],
        "nxt": nxt[sel], "nxt_ok": nxt_ok[sel],
        "seed": np.full(len(sel), int(pair.name.split("_")[1]), np.int32),
    }


def load_dirs(dirs: list[Path], step_stride: int = 2) -> dict[str, np.ndarray]:
    parts = []
    for d in dirs:
        for pair in sorted(Path(d).glob("**/penetration_*/seed_*")):
            item = load_pair(pair, step_stride)
            if item is not None and len(item["x"]):
                parts.append(item)
    if not parts:
        raise ValueError("no transitions found")
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
