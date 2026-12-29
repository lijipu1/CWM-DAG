#!/usr/bin/env python3
"""Native counterfactual entry-time model (NCF, step B).

Question answered online: "if every vehicle were driven by SUMO from the start,
when would this vehicle enter junction 82?"  The features use only boundary
records, i.e. the moment each vehicle first came within ``D`` m of its stop
line (time, speed, lane, movement, type).  Step B0
(``scripts/native_anchor_feasibility.py``) measured that these records are
identical in the native and controlled worlds, so a model trained on native
runs sees the same inputs when it is queried inside a controlled run: there
is no covariate shift and no offline native result is read online.

A sample is (vehicle v, query time s = t_b(v) + tau); only boundary records
with t_b <= s are visible.  The label is v's native in-zone time e - t_b.
Quantile MLP (pinball loss, monotone quantiles) + split-conformal offsets for
the lower quantiles (lower bounds on the native entry), calibrated on
calibration seeds; coverage and sharpness are reported on test seeds.
"""
from __future__ import annotations

import argparse
import bisect
import csv
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.control.ncf_model import *  # noqa: E402,F401,F403
from src.control.ncf_model import (APPROACHES, D_M, EDGES, FEATURES, MOVES, N_V1, QUANTILES, VERSION,  # noqa: E402
                                   Context, NCFModel, feature_names, virtual_shadow_x, yields_to)

TAU_MAX = 60.0
TAU_STEP = 2.0


def boundary_records(path: Path, D: float = D_M):
    """Per vehicle: (t_b, move, is_icv, v_b, lane_idx, approach_lane) and native entry e."""

    rec, entry = {}, {}
    with path.open() as fh:
        for r in csv.DictReader(fh):
            vid = r["vehicle_id"]
            inside = r["inside_target_junction"] == "True"
            if inside and vid not in entry:
                entry[vid] = float(r["simulation_time"])
            if vid in rec or inside:
                continue
            d = float(r["distance_to_stop_line"] or -1)
            if 0.0 <= d <= D:
                lane = r["lane_id"]
                try:
                    idx = int(lane.rsplit("_", 1)[1])
                except (IndexError, ValueError):
                    idx = 0
                rec[vid] = (float(r["simulation_time"]), r["movement_id"], r["vehicle_type"] == "ICV",
                            float(r["speed"]), idx, r["approach"] + str(idx))
    return rec, entry


def _load_one(args):
    pair, sample_step = args
    traj = pair / "native_baseline" / "vehicle_trajectory.csv"
    xs, ys = [], []
    if not traj.exists():
        return np.zeros((0, len(FEATURES)), np.float32), np.zeros(0, np.float32)
    rec, entry = boundary_records(traj)
    ctx = Context(rec)
    for vid, (t_b, *_rest) in rec.items():
        if vid not in entry:
            continue
        y = entry[vid] - t_b
        for tau in np.arange(0.0, min(TAU_MAX, y + 10.0) + 1e-6, sample_step):
            xs.append(ctx.features(vid, t_b + tau))
            ys.append(y)
    return np.asarray(xs, np.float32).reshape(-1, len(FEATURES)), np.asarray(ys, np.float32)


def load(pairs: list[Path], sample_step: float = TAU_STEP, processes: int = int(os.environ.get("NCF_PROCS", "12"))):
    from multiprocessing import Pool

    with Pool(processes) as pool:
        parts = pool.map(_load_one, [(p, sample_step) for p in pairs], chunksize=2)
    groups = [str(p) for p, (_x, y) in zip(pairs, parts) for _ in range(len(y))]
    return np.concatenate([x for x, _ in parts]), np.concatenate([y for _, y in parts]), groups


def train(x, y, *, hidden, epochs, seed, lr, xv=None, yv=None, weight_decay=1e-5):
    import jax
    import jax.numpy as jnp
    import optax

    mean = x.mean(0)
    scale = x.std(0) + 1e-3
    xn = (x - mean) / scale
    q = jnp.asarray(QUANTILES)
    nq = len(QUANTILES)
    sizes = [x.shape[1], *hidden, nq]
    key = jax.random.PRNGKey(seed)
    params = []
    for i in range(len(sizes) - 1):
        key, sub = jax.random.split(key)
        w = jax.random.normal(sub, (sizes[i], sizes[i + 1])) * np.sqrt(2.0 / sizes[i])
        params.append((w, jnp.zeros(sizes[i + 1])))

    def forward(params, xb):
        h = xb
        for i, (w, b) in enumerate(params):
            h = h @ w + b
            if i < len(params) - 1:
                h = jax.nn.leaky_relu(h, 0.01)
        inc = jax.nn.softplus(h[:, 1:])
        return jnp.concatenate((h[:, :1], h[:, :1] + jnp.cumsum(inc, axis=1)), axis=1)

    def loss_fn(params, xb, yb):
        err = yb[:, None] - forward(params, xb)
        return jnp.mean(jnp.maximum(q * err, (q - 1.0) * err))

    batch = 2048
    opt = optax.adamw(optax.cosine_decay_schedule(lr, epochs * (len(x) // batch + 1)), weight_decay=weight_decay)
    state = opt.init(params)

    @jax.jit
    def step(params, state, xb, yb):
        loss, grads = jax.value_and_grad(loss_fn)(params, xb, yb)
        updates, state = opt.update(grads, state, params)
        return optax.apply_updates(params, updates), state, loss

    rng = np.random.default_rng(seed)
    xj, yj = jnp.asarray(xn), jnp.asarray(y)
    val = None if xv is None else (jnp.asarray((xv - mean) / scale), jnp.asarray(yv))
    val_loss = jax.jit(loss_fn)
    best = (math.inf, params, -1)
    for epoch in range(epochs):
        order = rng.permutation(len(x))
        losses = []
        for i in range(0, len(order), batch):
            idx = order[i: i + batch]
            params, state, loss = step(params, state, xj[idx], yj[idx])
            losses.append(float(loss))
        msg = f"epoch {epoch} pinball {np.mean(losses):.4f}"
        if val is not None:  # early stopping on held-out training seeds
            v = float(np.mean([float(val_loss(params, val[0][i:i + 65536], val[1][i:i + 65536])) for i in range(0, len(yv), 65536)]))
            msg += f" val {v:.4f}"
            if v < best[0]:
                best = (v, params, epoch)
        print(msg, flush=True)
    if val is not None:
        params = best[1]
        print(f"best epoch {best[2]} val {best[0]:.4f}", flush=True)
    return [(np.asarray(w), np.asarray(b)) for w, b in params], np.asarray(mean), np.asarray(scale)


def export(path: Path, params, mean, scale, meta):
    arrays = {"mean": mean, "scale": scale}
    for i, (w, b) in enumerate(params):
        arrays[f"w{i}"], arrays[f"b{i}"] = w, b
    np.savez(path, **arrays)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")


def report(model: NCFModel, x, y, label: str, conformal: bool) -> dict:
    pred = model.predict(x)
    out = {"set": label, "n": int(len(y)), "mae_median": round(float(np.abs(pred[:, QUANTILES.index(0.5)] - y).mean()), 3)}
    tau = x[:, feature_names(1).index("tau")]
    for q in (0.005, 0.01, 0.05, 0.1):
        b = pred[:, QUANTILES.index(q)] + (model.offsets.get(q, 0.0) if conformal else 0.0)
        slack = y - b
        out[f"q{q}"] = {"violation": round(float((slack < 0).mean()), 4),
                        "slack_median_s": round(float(np.median(slack)), 2),
                        "slack_p75_s": round(float(np.quantile(slack, 0.75)), 2),
                        "slack_median_tau_ge_6_s": round(float(np.median(slack[tau >= 6])), 2) if (tau >= 6).any() else None}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, nargs="+", required=True)
    ap.add_argument("--calib", type=Path, nargs="+", required=True)
    ap.add_argument("--test", type=Path, nargs="+", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--calib-seeds", nargs="*", help="ranges like 2001-2022")
    ap.add_argument("--test-seeds", nargs="*", help="ranges like 2023-2026 1073-1084")
    ap.add_argument("--val-seeds", nargs="*", help="training seeds held out for early stopping, e.g. 1061-1072")
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--hidden", type=int, nargs="+", default=[256, 256])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    def pairs(dirs, keep=None):
        out = sorted(p for d in dirs for p in d.glob("penetration_*/seed_*"))
        return [p for p in out if keep is None or int(p.name.split("_")[1]) in keep]

    span = lambda spec: None if not spec else {s for lo, hi in (r.split("-") for r in spec) for s in range(int(lo), int(hi) + 1)}
    tr, ca, te = pairs(a.train), pairs(a.calib, span(a.calib_seeds)), pairs(a.test, span(a.test_seeds))
    seeds = lambda ps: {p.name for p in ps}
    assert not (seeds(tr) & seeds(ca)) and not (seeds(tr) & seeds(te)) and not (seeds(ca) & seeds(te)), "seed overlap"
    vs = span(a.val_seeds)
    trv = [p for p in tr if vs is not None and int(p.name.split("_")[1]) in vs]
    tr = [p for p in tr if p not in trv]
    xt, yt, _ = load(tr, sample_step=float(os.environ.get("NCF_TRAIN_STEP", TAU_STEP)))
    xv, yv = (load(trv, sample_step=4.0)[:2]) if trv else (None, None)
    xc, yc, _ = load(ca, sample_step=4.0)
    xe, ye, _ = load(te, sample_step=4.0)
    print(f"samples train {len(yt)} calib {len(yc)} test {len(ye)}", flush=True)
    params, mean, scale = train(xt, yt, hidden=a.hidden, epochs=a.epochs, seed=a.seed, lr=a.lr, xv=xv, yv=yv,
                                weight_decay=a.weight_decay)
    meta = {"features": FEATURES, "quantiles": list(QUANTILES), "layers": len(params), "distance_m": D_M,
            "val_seeds": sorted(seeds(trv)), "train_seeds": sorted(seeds(tr)), "calib_seeds": sorted(seeds(ca)), "test_seeds": sorted(seeds(te))}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    export(a.output, params, mean, scale, meta)
    model = NCFModel(a.output)
    pred = model.predict(xc)
    conformal = {}
    n = len(yc)
    for q in (0.005, 0.01, 0.025, 0.05, 0.1):
        r = pred[:, QUANTILES.index(q)] - yc  # > 0: the lower bound was violated
        conformal[str(q)] = -float(np.quantile(r, min(1.0, (1 - q) * (n + 1) / n)))
    meta["conformal"] = conformal
    export(a.output, params, mean, scale, meta)
    model = NCFModel(a.output)
    rep = {"conformal": conformal, "calib": report(model, xc, yc, "calib", True),
           "test_raw": report(model, xe, ye, "test", False), "test": report(model, xe, ye, "test", True)}
    meta["report"] = rep
    export(a.output, params, mean, scale, meta)
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
