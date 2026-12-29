"""Action-conditioned counterfactual outcome world model (JAX, step R2).

Input per macro-step: vehicle tokens x[N,F] (ICV / handed-back ICV / HDV),
the executed residual action a[N,2] on controllable ICVs, and static
movement relations.  Two rounds of message passing over three neighbour
sets (movements in conflict, same movement, all vehicles) give per-vehicle
latents.  Heads:

* outcome: each vehicle's final time-loss and waiting difference against
  its native run (Huber), the probability of exceeding the 2 s gate (BCE),
  and the tail cost max(0, max(dTL, dW) - 1.2) (Huber);
* dynamics: the vehicle's next-macro-step state (distance, speed, plan
  delay, certified, committed, inside) for vehicles still present.

An ensemble (vmapped parameter sets) gives the spread used for pessimism.
Labels come from paired native runs offline; the model only sees online
observables and actions.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from src.wmrl.dataset import DYN_IDX
from src.wmrl.obs import N_FEATURES
from src.wmrl.policy_runtime import ACTION_DIM

HIDDEN = 128
IN_DIM = N_FEATURES + ACTION_DIM + 1  # tokens + action (p, delta, gate) + controllable flag
N_OUT = 4                # mu_tl, mu_w, logit_over2, tail
TAIL_MARGIN_S = 1.2
GATE_S = 2.0


def relations(path: Path) -> np.ndarray:
    return np.load(path)["conflict"].astype(np.float32)


def _dense_init(rng, n_in, n_out, scale=1.0):
    return (rng.standard_normal((n_in, n_out)) * scale * np.sqrt(2.0 / n_in)).astype(np.float32), np.zeros(n_out, np.float32)


def init_params(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    p = {}
    p["enc0"] = _dense_init(rng, IN_DIM, HIDDEN)
    p["enc1"] = _dense_init(rng, HIDDEN, HIDDEN)
    for r in range(2):
        p[f"mp{r}a"] = _dense_init(rng, 4 * HIDDEN, HIDDEN)
        p[f"mp{r}b"] = _dense_init(rng, HIDDEN, HIDDEN, 0.5)
    p["out0"] = _dense_init(rng, HIDDEN, HIDDEN)
    p["out1"] = _dense_init(rng, HIDDEN, N_OUT, 0.1)
    p["dyn0"] = _dense_init(rng, HIDDEN, HIDDEN)
    p["dyn1"] = _dense_init(rng, HIDDEN, len(DYN_IDX), 0.1)
    return p


def make_forward(jnp, jax):
    def dense(params, x):
        w, b = params
        return x @ w + b

    def forward(params, x, a, ctrl, mask, mv, conflict, x_mean, x_scale):
        """x[B,N,F], a[B,N,ACTION_DIM], ctrl/mask[B,N], mv[B,N] -> (out[B,N,4], dyn[B,N,D])."""

        xn = (x - x_mean) / x_scale
        inp = jnp.concatenate([xn, a, ctrl[..., None].astype(xn.dtype)], -1)
        h = jax.nn.leaky_relu(dense(params["enc0"], inp), 0.01)
        h = jax.nn.leaky_relu(dense(params["enc1"], h), 0.01)
        m = mask.astype(h.dtype)[..., None]
        mvc = jnp.clip(mv, 0, conflict.shape[0] - 1)
        valid = (mv >= 0) & mask
        adj_c = conflict[mvc[:, :, None], mvc[:, None, :]] * (valid[:, :, None] & valid[:, None, :])
        adj_s = ((mv[:, :, None] == mv[:, None, :]) & valid[:, :, None] & valid[:, None, :]).astype(h.dtype)
        for r in range(2):
            hc = jnp.einsum("bij,bjd->bid", adj_c, h) / jnp.maximum(adj_c.sum(-1, keepdims=True), 1.0)
            hs = jnp.einsum("bij,bjd->bid", adj_s, h) / jnp.maximum(adj_s.sum(-1, keepdims=True), 1.0)
            hg = (h * m).sum(1, keepdims=True) / jnp.maximum(m.sum(1, keepdims=True), 1.0)
            z = jnp.concatenate([h, hc, hs, jnp.broadcast_to(hg, h.shape)], -1)
            h = h + dense(params[f"mp{r}b"], jax.nn.leaky_relu(dense(params[f"mp{r}a"], z), 0.01))
        out = dense(params["out1"], jax.nn.leaky_relu(dense(params["out0"], h), 0.01))
        dyn = dense(params["dyn1"], jax.nn.leaky_relu(dense(params["dyn0"], h), 0.01))
        return out, dyn

    return forward


def make_loss(jnp, jax, forward):
    def huber(e, d=2.0):
        a = jnp.abs(e)
        return jnp.where(a < d, 0.5 * e * e, d * (a - 0.5 * d))

    def loss(params, batch, conflict, x_mean, x_scale):
        out, dyn = forward(params, batch["x"], batch["a"], batch["ctrl"], batch["mask"], batch["mv"], conflict,
                           x_mean, x_scale)
        has = batch["has"].astype(out.dtype)
        y = batch["y"]
        ymax = jnp.maximum(y[..., 0], y[..., 1])
        over = (ymax > GATE_S).astype(out.dtype)
        tail = jnp.maximum(0.0, ymax - TAIL_MARGIN_S)
        l_tl = huber(out[..., 0] - y[..., 0])
        l_w = huber(out[..., 1] - y[..., 1])
        l_over = jnp.maximum(out[..., 2], 0) - out[..., 2] * over + jnp.log1p(jnp.exp(-jnp.abs(out[..., 2])))
        l_tail = huber(out[..., 3] - tail)
        icvw = 1.0 + 2.0 * batch["icv"].astype(out.dtype)  # ICV outcomes weigh more (they are the gate)
        n = jnp.maximum((has * icvw).sum(), 1.0)
        l_out = ((l_tl + l_w + 3.0 * l_over + l_tail) * has * icvw).sum() / n
        nk = batch["nxt_ok"].astype(out.dtype)
        tgt = (batch["nxt"] - x_mean[jnp.asarray(DYN_IDX)]) / x_scale[jnp.asarray(DYN_IDX)]
        l_dyn = (((dyn - tgt) ** 2).mean(-1) * nk).sum() / jnp.maximum(nk.sum(), 1.0)
        return l_out + 0.5 * l_dyn, (l_out, l_dyn)

    return loss


def train_ensemble(data: dict, val: dict, conflict: np.ndarray, *, members: int = 4, epochs: int = 8,
                   batch: int = 32, lr: float = 1e-3, seed: int = 0, log=print) -> dict:
    import jax
    import jax.numpy as jnp
    import optax

    forward = make_forward(jnp, jax)
    loss = make_loss(jnp, jax, forward)
    x_mean = data["x"][data["mask"]].mean(0).astype(np.float32)
    x_scale = (data["x"][data["mask"]].std(0) + 1e-3).astype(np.float32)
    conf = jnp.asarray(conflict)
    params = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *[init_params(seed + k) for k in range(members)])
    opt = optax.chain(optax.clip_by_global_norm(10.0), optax.adamw(lr, weight_decay=1e-4))
    state = jax.vmap(opt.init)(params)

    def member_loss(p, b):
        return loss(p, b, conf, jnp.asarray(x_mean), jnp.asarray(x_scale))

    @jax.jit
    def step(params, state, b):
        (l, aux), g = jax.vmap(jax.value_and_grad(member_loss, has_aux=True), in_axes=(0, 0))(params, b)
        upd, state = jax.vmap(opt.update)(g, state, params)
        return optax.apply_updates(params, upd), state, l, aux

    @jax.jit
    def evaluate(params, b):
        return jax.vmap(lambda p, bb: member_loss(p, bb)[1], in_axes=(0, 0))(params, b)

    keys = ("x", "a", "ctrl", "mask", "mv", "y", "has", "icv", "nxt", "nxt_ok")
    n = len(data["x"])
    rng = np.random.default_rng(seed)
    best = (math.inf, params, -1)
    for epoch in range(epochs):
        ls = []
        for _ in range(n // batch):
            idx = rng.integers(0, n, size=(members, batch))  # bootstrap per member
            b = {k: jnp.asarray(data[k][idx]) for k in keys}
            params, state, l, _aux = step(params, state, b)
            ls.append(float(l.mean()))
        vl = []
        for i in range(0, len(val["x"]) - batch + 1, batch * 4):
            idx = np.arange(i, i + batch)
            b = {k: jnp.asarray(np.broadcast_to(val[k][idx], (members,) + val[k][idx].shape)) for k in keys}
            out_l, dyn_l = evaluate(params, b)
            vl.append(float(out_l.mean()))
        v = float(np.mean(vl)) if vl else math.inf
        log(f"wm epoch {epoch} train {np.mean(ls):.4f} val_outcome {v:.4f}")
        if v < best[0]:
            best = (v, params, epoch)
    log(f"wm best epoch {best[2]} val_outcome {best[0]:.4f}")
    return {"params": jax.tree_util.tree_map(np.asarray, best[1]), "x_mean": x_mean, "x_scale": x_scale,
            "members": members, "best_epoch": best[2], "val_outcome": best[0]}


def predict(model: dict, conflict: np.ndarray, d: dict, chunk: int = 64) -> np.ndarray:
    """Ensemble outcome predictions [M, T, N, 4] for a dataset dict."""

    import jax
    import jax.numpy as jnp

    forward = make_forward(jnp, jax)
    f = jax.jit(jax.vmap(lambda p, x, a, c, m, mv: forward(p, x, a, c, m, mv, jnp.asarray(conflict),
                                                            jnp.asarray(model["x_mean"]), jnp.asarray(model["x_scale"]))[0],
                         in_axes=(0, None, None, None, None, None)))
    outs = []
    for i in range(0, len(d["x"]), chunk):
        s = slice(i, i + chunk)
        outs.append(np.asarray(f(model["params"], jnp.asarray(d["x"][s]), jnp.asarray(d["a"][s]), jnp.asarray(d["ctrl"][s]),
                                 jnp.asarray(d["mask"][s]), jnp.asarray(d["mv"][s]))))
    return np.concatenate(outs, axis=1)


def save(model: dict, path: Path, meta: dict) -> None:
    import pickle

    path = Path(path)
    with path.open("wb") as fh:
        pickle.dump({k: model[k] for k in ("params", "x_mean", "x_scale", "members")}, fh)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")


def load(path: Path) -> dict:
    import pickle

    with Path(path).open("rb") as fh:
        return pickle.load(fh)
