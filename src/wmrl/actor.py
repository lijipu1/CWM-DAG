"""Residual actor trained inside the world model (JAX, step R3).

The forward pass mirrors ``src/wmrl/policy_runtime.forward`` op for op, so
exported weights run unchanged in the numpy runtime.  Objective on states
sampled from collected data (teacher-like states):

  per ICV token   gain_w * (-mu_tl) - soft_w * sigmoid(logit_over2) - tail_w * tail
  per HDV token   - hdv_w * max(0, mu_tl)

summed over tokens, ensemble mean minus kappa * ensemble std (pessimism,
the model is only trusted near the data), minus beta * |a|^2 (teacher
regulariser: a = 0 is the frozen teacher).  Weights are fixed before
training; they make the objective the per-pair gate-aligned fitness2.
"""
from __future__ import annotations

import numpy as np

from src.wmrl.policy_runtime import COND_DIM, init_params as init_numpy_params
from src.wmrl.world_model import make_forward as make_wm_forward

OBJECTIVE = {"gain_w": 0.01, "soft_w": 1.0, "tail_w": 0.05, "hdv_w": 0.01, "kappa": 1.0, "beta": 0.02}


def make_actor_forward(jnp, jax):
    def lrelu(x):
        return jax.nn.leaky_relu(x, 0.01)

    def forward(p, x, mask, conflict_tokens, cond):
        h = (x - p["x_mean"]) / p["x_scale"]
        h = lrelu(h @ p["enc_w0"] + p["enc_b0"])
        h = lrelu(h @ p["enc_w1"] + p["enc_b1"])
        m = mask.astype(h.dtype)[..., None]
        g = (h * m).sum(-2, keepdims=True) / jnp.maximum(m.sum(-2, keepdims=True), 1.0)
        adj = conflict_tokens * mask[..., None, :].astype(h.dtype)
        mi = jnp.einsum("...ij,...jd->...id", adj, h) / jnp.maximum(adj.sum(-1, keepdims=True), 1.0)
        z = jnp.concatenate([h, mi, jnp.broadcast_to(g, h.shape)], -1)
        z = (1.0 + cond @ p["film_gw"] + p["film_gb"]) * z + (cond @ p["film_bw"] + p["film_bb"])
        z = lrelu(z @ p["head_w0"] + p["head_b0"])
        return z @ p["head_w1"] + p["head_b1"]

    return forward


TRAINABLE = ("enc_w0", "enc_b0", "enc_w1", "enc_b1", "film_gw", "film_gb", "film_bw", "film_bb",
             "head_w0", "head_b0", "head_w1", "head_b1")


def train_actor(wm: dict, conflict: np.ndarray, data: dict, *, steps: int = 3000, batch: int = 32, lr: float = 3e-4,
                seed: int = 0, objective: dict | None = None, log=print) -> tuple[dict, dict]:
    import jax
    import jax.numpy as jnp
    import optax

    obj = dict(OBJECTIVE, **(objective or {}))
    wm_forward = make_wm_forward(jnp, jax)
    actor_forward = make_actor_forward(jnp, jax)
    n_features = data["x"].shape[-1]
    p0 = init_numpy_params(n_features, seed=seed)
    p0["x_mean"], p0["x_scale"] = wm["x_mean"], wm["x_scale"]
    train_p = {k: jnp.asarray(p0[k]) for k in TRAINABLE}
    fixed = {"x_mean": jnp.asarray(wm["x_mean"]), "x_scale": jnp.asarray(wm["x_scale"])}
    conf = jnp.asarray(conflict)
    wm_params = jax.tree_util.tree_map(jnp.asarray, wm["params"])
    xm, xs = jnp.asarray(wm["x_mean"]), jnp.asarray(wm["x_scale"])

    def conflict_tokens(mv, mask):
        mvc = jnp.clip(mv, 0, conf.shape[0] - 1)
        valid = (mv >= 0)
        return conf[mvc[:, :, None], mvc[:, None, :]] * (valid[:, :, None] & valid[:, None, :])

    def score(out, b):
        icv = b["icv_now"].astype(out.dtype)
        mask = b["mask"].astype(out.dtype)
        s_icv = obj["gain_w"] * (-out[..., 0]) - obj["soft_w"] * jax.nn.sigmoid(out[..., 2]) - obj["tail_w"] * jnp.maximum(out[..., 3], 0)
        s_hdv = -obj["hdv_w"] * jnp.maximum(out[..., 0], 0)
        return ((icv * s_icv + (1 - icv) * s_hdv) * mask).sum(-1)  # [M, B]

    def actions(tp, b):
        p = dict(tp, **fixed)
        cond = jnp.zeros(b["mv"].shape + (COND_DIM,), jnp.float32)
        raw = actor_forward(p, b["x"], b["mask"], conflict_tokens(b["mv"], b["mask"]), cond)
        a = jnp.tanh(raw) * b["ctrl"][..., None].astype(raw.dtype)
        return a

    def wm_out(a, b):
        return jax.vmap(lambda wp: wm_forward(wp, b["x"], a, b["ctrl"], b["mask"], b["mv"], conf, xm, xs)[0])(wm_params)

    def loss(tp, b):
        a = actions(tp, b)
        s = score(wm_out(a, b), b)                      # [M, B]
        s0 = score(wm_out(jnp.zeros_like(a), b), b)     # teacher
        gain = s - s0
        spread = jnp.sqrt(((gain - gain.mean(0)) ** 2).mean(0) + 1e-6)  # smooth at zero spread (a = 0)
        pess = gain.mean(0) - obj["kappa"] * spread
        reg = obj["beta"] * ((a ** 2).sum((-1, -2)))
        return -(pess - reg).mean(), (gain.mean(), (a[..., 0] ** 2).sum() / jnp.maximum(b["ctrl"].sum(), 1),
                                       (a[..., 1] > 0.03).sum() / jnp.maximum(b["ctrl"].sum(), 1),
                                       (jnp.abs(a[..., 2]) > 0.5).sum() / jnp.maximum(b["ctrl"].sum(), 1))

    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr))
    state = opt.init(train_p)

    @jax.jit
    def step(tp, st, b):
        (l, aux), g = jax.value_and_grad(loss, has_aux=True)(tp, b)
        upd, st = opt.update(g, st, tp)
        return optax.apply_updates(tp, upd), st, l, aux

    keys = ("x", "mask", "mv", "ctrl", "icv_now")
    rng = np.random.default_rng(seed)
    n = len(data["x"])
    hist = []
    for it in range(steps):
        idx = rng.integers(0, n, size=batch)
        b = {k: jnp.asarray(data[k][idx]) for k in keys}
        train_p, state, l, (gain, p2, dpos, gact) = step(train_p, state, b)
        if it % 250 == 0 or it == steps - 1:
            hist.append((it, float(l), float(gain), float(p2), float(dpos), float(gact)))
            log(f"actor it {it} loss {float(l):.4f} predicted_gain_vs_teacher {float(gain):.4f} "
                f"mean_p2 {float(p2):.3f} delay_active {float(dpos):.3f} gate_active {float(gact):.3f}")
    out = dict(p0)
    out.update({k: np.asarray(v) for k, v in train_p.items()})
    return out, {"objective": obj, "history": hist}
