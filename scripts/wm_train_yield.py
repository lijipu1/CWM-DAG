#!/usr/bin/env python3
"""Train the action-conditioned HDV gap-acceptance head (JAX), calibrate it.

Label: the yielding HDV reached the shared conflict entry before the priority
ICV.  Calibration (temperature scaling) uses disjoint seeds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.wm_yield_data import load  # noqa: E402
from src.control.hdv_yield_model import YIELD_FEATURE_NAMES, YieldModel  # noqa: E402


def auc(p, y):
    order = np.argsort(p)
    ranks = np.empty(len(p)); ranks[order] = np.arange(1, len(p) + 1)
    pos = y > 0.5
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, nargs="+", required=True)
    ap.add_argument("--calib", type=Path, nargs="+", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=40)
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    import optax

    pairs = lambda dirs: sorted(p for d in dirs for p in d.glob("penetration_*/seed_*"))
    x, y, g, _ = load(pairs(a.train))
    xc, yc, _, _ = load(pairs(a.calib))
    val = np.isin(g, np.arange(0, g.max() + 1, 8))
    mean, scale = x[~val].mean(0), x[~val].std(0) + 1e-3
    sizes = [x.shape[1], 128, 128, 1]
    key = jax.random.PRNGKey(0)
    params = []
    for i in range(3):
        key, sub = jax.random.split(key)
        params.append((jax.random.normal(sub, (sizes[i], sizes[i + 1])) * np.sqrt(2 / sizes[i]), jnp.zeros(sizes[i + 1])))

    def logits(params, xb):
        h = xb
        for i, (w, b) in enumerate(params):
            h = h @ w + b
            if i < len(params) - 1:
                h = jax.nn.leaky_relu(h, 0.01)
        return h[:, 0]

    def loss_fn(params, xb, yb):
        return optax.sigmoid_binary_cross_entropy(logits(params, xb), yb).mean()

    steps = a.epochs * (int((~val).sum()) // 1024 + 1)
    opt = optax.adamw(optax.cosine_decay_schedule(2e-3, steps), weight_decay=1e-5)
    state = opt.init(params)

    @jax.jit
    def step(params, state, xb, yb):
        loss, grads = jax.value_and_grad(loss_fn)(params, xb, yb)
        updates, state = opt.update(grads, state, params)
        return optax.apply_updates(params, updates), state, loss

    xt, yt = jnp.asarray((x[~val] - mean) / scale), jnp.asarray(y[~val])
    rng = np.random.default_rng(0)
    for epoch in range(a.epochs):
        order = rng.permutation(len(xt))
        ls = [float(step_out[2]) for step_out in [None] if False]
        for i in range(0, len(order), 1024):
            params, state, loss = step(params, state, xt[order[i:i + 1024]], yt[order[i:i + 1024]])
            ls.append(float(loss))
        if epoch % 10 == 0 or epoch == a.epochs - 1:
            print(f"epoch {epoch} bce {np.mean(ls):.4f}", flush=True)
    arrays = {"mean": mean, "scale": scale}
    for i, (w, b) in enumerate(params):
        arrays[f"w{i}"], arrays[f"b{i}"] = np.asarray(w), np.asarray(b)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.output, **arrays)
    meta = {"features": list(YIELD_FEATURE_NAMES), "layers": 3, "temperature": 1.0,
            "train_rows": int((~val).sum()), "val_rows": int(val.sum()), "calib_rows": int(len(yc))}
    a.output.with_suffix(".json").write_text(json.dumps(meta) + "\n")
    model = YieldModel(a.output)
    # Temperature scaling on calibration seeds.
    z = np.log(np.clip(model.probability(xc), 1e-6, 1 - 1e-6)); z = z - np.log1p(-np.exp(z))
    best = min(np.linspace(0.5, 3.0, 51), key=lambda T: float(np.mean(np.logaddexp(0, z / T) - yc * z / T)))
    meta["temperature"] = float(best)
    a.output.with_suffix(".json").write_text(json.dumps(meta) + "\n")
    model = YieldModel(a.output)
    report = {}
    for name, (xs, ys) in {"validation": (x[val], y[val]), "calibration": (xc, yc)}.items():
        p = model.probability(xs)
        bins = np.digitize(p, [0.1, 0.3, 0.5, 0.7, 0.9])
        report[name] = {
            "rows": int(len(ys)), "base_rate": round(float(ys.mean()), 4), "auc": round(auc(p, ys), 4),
            "brier": round(float(np.mean((p - ys) ** 2)), 4),
            "reliability": [(round(float(p[bins == k].mean()), 3), round(float(ys[bins == k].mean()), 3), int((bins == k).sum()))
                            for k in range(6) if (bins == k).any()],
        }
    meta["report"] = report
    a.output.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
