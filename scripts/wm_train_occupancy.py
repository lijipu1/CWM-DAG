#!/usr/bin/env python3
"""Train the HDV occupancy world model (quantile MLP, JAX) and calibrate it.

Data: pair directories run with ``hdv_interval_log`` (features logged online
by the controller, labels = realised entry/clear times from the HDV tracks).
Training and calibration pairs come from disjoint seeds; the conformal
offsets are computed on the calibration pairs only.  Evaluation seeds
(7/13 dev, 42/73, 101/202, 301/404) are never used here.
"""

from __future__ import annotations

import argparse
import bisect
import csv
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.control.hdv_occupancy_model import FEATURE_NAMES, OccupancyQuantileModel, regime  # noqa: E402

QUANTILES = (0.005, 0.02, 0.05, 0.25, 0.5, 0.75, 0.95, 0.98, 0.995)
LENGTH_M = 5.0


def _first_reach(ts, ss, t0, target, exit_after=None):
    """First logged time at or beyond ``target``.

    Tracking stops shortly after a vehicle leaves the junction, which can be
    before the rear clears a merge point near the junction exit.  When
    ``exit_after`` is given and the track ends downstream of it (and not at
    the end of the log), the next step after the last sample is used.
    """

    i = bisect.bisect_left(ts, t0 - 1e-6)
    for j in range(i, len(ts)):
        if ss[j] >= target:
            return ts[j]
        if j > i and ts[j] - ts[j - 1] > 1.0:
            return None
    if exit_after is not None and len(ts) > i and ss[-1] >= exit_after and ts[-1] < ts_end_of_log[0] - 1.0:
        return ts[-1] + 0.2
    return None


ts_end_of_log = [0.0]


def load_pairs(pairs: list[Path]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ys, groups = [], [], []
    for g, pair in enumerate(pairs):
        rt = pair / "controlled" / "runtime"
        tracks = defaultdict(lambda: ([], []))
        if not (rt / "hdv_tracks.csv").exists():
            continue
        with (rt / "hdv_tracks.csv").open() as fh:
            for r in csv.DictReader(fh):
                ts, ss = tracks[r["vehicle_id"]]
                ts.append(float(r["t"]))
                ss.append(float(r["s"]))
        ts_end_of_log[0] = max((v[0][-1] for v in tracks.values() if v[0]), default=0.0)
        with (rt / "hdv_intervals.csv").open() as fh:
            for r in csv.DictReader(fh):
                f = [float(r[f"f_{name}"]) for name in FEATURE_NAMES]
                if f[1] <= 0.0:  # already cleared the point
                    continue
                ts, ss = tracks.get(r["vehicle_id"], ([], []))
                t = float(r["t"])
                sp, b = float(r["s_point"]), float(r["buffer"])
                clear = _first_reach(ts, ss, t, sp + b + LENGTH_M, exit_after=sp + b)
                if clear is None:
                    continue
                enter = t if f[0] <= 0.0 else _first_reach(ts, ss, t, sp - b)
                if enter is None:
                    continue
                xs.append(f)
                ys.append((enter - t, clear - t))
                groups.append(g)
    return np.asarray(xs, np.float32), np.asarray(ys, np.float32), np.asarray(groups)


def train(x, y, *, hidden, epochs, seed, lr):
    import jax
    import jax.numpy as jnp
    import optax

    mean = x.mean(0)
    scale = x.std(0) + 1e-3
    xn = (x - mean) / scale
    q = jnp.asarray(QUANTILES)
    nq = len(QUANTILES)
    sizes = [x.shape[1], *hidden, 2 * nq]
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
        h = h.reshape(h.shape[0], 2, nq)
        inc = jax.nn.softplus(h[:, :, 1:])
        return jnp.concatenate((h[:, :, :1], h[:, :, :1] + jnp.cumsum(inc, axis=2)), axis=2)

    def loss_fn(params, xb, yb):
        pred = forward(params, xb)
        err = yb[:, :, None] - pred
        return jnp.mean(jnp.maximum(q * err, (q - 1.0) * err))

    opt = optax.adamw(optax.cosine_decay_schedule(lr, epochs * (len(x) // 1024 + 1)), weight_decay=1e-5)
    state = opt.init(params)

    @jax.jit
    def step(params, state, xb, yb):
        loss, grads = jax.value_and_grad(loss_fn)(params, xb, yb)
        updates, state = opt.update(grads, state, params)
        return optax.apply_updates(params, updates), state, loss

    rng = np.random.default_rng(seed)
    xj, yj = jnp.asarray(xn), jnp.asarray(y)
    for epoch in range(epochs):
        order = rng.permutation(len(x))
        losses = []
        for i in range(0, len(order), 1024):
            idx = order[i : i + 1024]
            params, state, loss = step(params, state, xj[idx], yj[idx])
            losses.append(float(loss))
        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"epoch {epoch} pinball {np.mean(losses):.4f}", flush=True)
    return params, mean, scale


def export(path: Path, params, mean, scale, meta):
    arrays = {"mean": np.asarray(mean), "scale": np.asarray(scale)}
    for i, (w, b) in enumerate(params):
        arrays[f"w{i}"] = np.asarray(w)
        arrays[f"b{i}"] = np.asarray(b)
    np.savez(path, **arrays)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")


def coverage_report(model, x, y, analytic_start, analytic_end):
    pred = model.predict(x)
    out = {}
    for k, qv in enumerate(QUANTILES):
        out[f"enter_q{qv}"] = round(float((y[:, 0] <= pred[:, 0, k]).mean()), 4)
        out[f"clear_q{qv}"] = round(float((y[:, 1] <= pred[:, 1, k]).mean()), 4)
    med = QUANTILES.index(0.5)
    out["enter_mae_model"] = round(float(np.abs(pred[:, 0, med] - y[:, 0]).mean()), 3)
    out["clear_mae_model"] = round(float(np.abs(pred[:, 1, med] - y[:, 1]).mean()), 3)
    out["enter_mae_analytic_start"] = round(float(np.abs(analytic_start - y[:, 0]).mean()), 3)
    out["clear_mae_analytic_end"] = round(float(np.abs(analytic_end - y[:, 1]).mean()), 3)
    out["analytic_start_violation"] = round(float((y[:, 0] < analytic_start - 1e-3).mean()), 4)
    out["analytic_end_underprediction"] = round(float((y[:, 1] > analytic_end + 1e-3).mean()), 4)
    return out


def conformal_offsets(model, x, y):
    """Split-conformal shifts so lower enter / upper clear bounds cover."""

    pred = model.predict(x)
    n = len(x)
    offsets = {"enter": {}, "clear": {}}
    for k, qv in enumerate(QUANTILES):
        if qv <= 0.05:  # lower bounds on the entry time
            r = pred[:, 0, k] - y[:, 0]  # > 0 means the bound was violated
            level = min(1.0, (1 - qv) * (n + 1) / n)
            offsets["enter"][str(qv)] = -float(np.quantile(r, level))
        if qv >= 0.95:  # upper bounds on the clearance time
            r = y[:, 1] - pred[:, 1, k]
            level = min(1.0, qv * (n + 1) / n)
            offsets["clear"][str(qv)] = float(np.quantile(r, level))
    return offsets


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, nargs="+", required=True, help="matrix output dirs")
    ap.add_argument("--calib", type=Path, nargs="+", required=True, help="matrix output dirs")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--hidden", type=int, nargs="+", default=[128, 128])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    pairs = lambda dirs: sorted(p for d in dirs for p in d.glob("penetration_*/seed_*"))
    train_pairs, calib_pairs = pairs(a.train), pairs(a.calib)
    seeds = lambda ps: {p.name for p in ps}
    if seeds(train_pairs) & seeds(calib_pairs):
        raise SystemExit("training and calibration seeds overlap")
    x, y, groups = load_pairs(train_pairs)
    xc, yc, _ = load_pairs(calib_pairs)
    print(f"train rows {len(x)} from {len(train_pairs)} pairs; calib rows {len(xc)} from {len(calib_pairs)} pairs")
    # Hold out whole pairs for an honest validation curve.
    val = np.isin(groups, np.arange(0, groups.max() + 1, 8))
    params, mean, scale = train(x[~val], y[~val], hidden=a.hidden, epochs=a.epochs, seed=a.seed, lr=a.lr)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "features": list(FEATURE_NAMES),
        "quantiles": list(QUANTILES),
        "layers": len(params),
        "hidden": a.hidden,
        "train_pairs": [str(p) for p in train_pairs],
        "calib_pairs": [str(p) for p in calib_pairs],
        "train_rows": int((~val).sum()),
        "val_rows": int(val.sum()),
        "calib_rows": int(len(xc)),
    }
    export(a.output, params, mean, scale, meta)
    model = OccupancyQuantileModel(a.output)
    idx_s, idx_e = FEATURE_NAMES.index("analytic_start_s"), FEATURE_NAMES.index("analytic_end_s")
    meta["validation"] = coverage_report(model, x[val], y[val], x[val, idx_s], x[val, idx_e])
    meta["calibration_before_conformal"] = coverage_report(model, xc, yc, xc[:, idx_s], xc[:, idx_e])
    meta["conformal"] = conformal_offsets(model, xc, yc)
    # Training support: one-hot movement combinations with enough rows and
    # the central range of every continuous feature.  Outside it the
    # controller keeps the analytical interval.
    onehot = [i for i, n in enumerate(FEATURE_NAMES) if n.startswith(("approach_", "turn_"))]
    keys, counts = np.unique(x[:, onehot] > 0.5, axis=0, return_counts=True)
    meta["support_movements"] = [
        [FEATURE_NAMES[onehot[j]] for j in np.where(k)[0]] for k, c in zip(keys, counts) if c >= 500
    ]
    meta["support_low"] = np.percentile(x, 0.1, axis=0).tolist()
    meta["support_high"] = np.percentile(x, 99.9, axis=0).tolist()
    groups_c = np.array([regime(f) for f in xc])
    meta["conformal_groups"] = {}
    meta["conformal_group_rows"] = {}
    for group in sorted(set(groups_c)):
        mask = groups_c == group
        meta["conformal_group_rows"][group] = int(mask.sum())
        if mask.sum() >= 200:  # smaller regimes use the marginal offsets
            meta["conformal_groups"][group] = conformal_offsets(model, xc[mask], yc[mask])
    export(a.output, params, mean, scale, meta)
    print(json.dumps({k: meta[k] for k in ("validation", "calibration_before_conformal", "conformal", "conformal_group_rows")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
