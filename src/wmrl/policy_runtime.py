"""NumPy deployment for versioned residual policies.

entity_graph_rssm_v2: persistent per-vehicle RSSM, four physical FiLM channels,
continuous priority and signed [-.8,+2.4] s timing, thresholded gate request.
Historical feed-forward and rssm_actor_critic_v1 checkpoints keep their original
2D/discrete interfaces and positive-only timing through separate dispatch.
This module requires no JAX/GPU at runtime. All requests remain shielded by CGC.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

COND_DIM = 2  # Historical feed-forward actor only; entity RSSM defines its own 4D interface.
ACTION_DIM = 3


def _lrelu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0) + 0.01 * np.minimum(x, 0.0)


def forward(params: dict[str, np.ndarray], x: np.ndarray, mask: np.ndarray, conflict_tokens: np.ndarray,
            cond: np.ndarray) -> np.ndarray:
    """x[N,F], mask[N], conflict_tokens[N,N], cond[N,C] -> pre-tanh means [N,ACTION_DIM]."""

    h = (x - params["x_mean"]) / params["x_scale"]
    for i in range(int(params["enc_layers"])):
        h = _lrelu(h @ params[f"enc_w{i}"] + params[f"enc_b{i}"])
    m = mask.astype(np.float32)[:, None]
    g = (h * m).sum(0, keepdims=True) / max(1.0, float(m.sum()))
    adj = conflict_tokens * mask[None, :]
    deg = adj.sum(1, keepdims=True)
    mi = (adj @ h) / np.maximum(deg, 1.0)
    z = np.concatenate([h, mi, np.repeat(g, len(h), 0)], axis=1)
    gamma = 1.0 + cond @ params["film_gw"] + params["film_gb"]
    beta = cond @ params["film_bw"] + params["film_bb"]
    z = gamma * z + beta
    for i in range(int(params["head_layers"])):
        z = z @ params[f"head_w{i}"] + params[f"head_b{i}"]
        if i < int(params["head_layers"]) - 1:
            z = _lrelu(z)
    return z


def init_params(n_features: int, hidden: int = 64, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    p: dict[str, np.ndarray] = {"x_mean": np.zeros(n_features, np.float32), "x_scale": np.ones(n_features, np.float32),
                                "enc_layers": np.array(2), "head_layers": np.array(2)}
    sizes = [n_features, hidden, hidden]
    for i in range(2):
        p[f"enc_w{i}"] = (rng.standard_normal((sizes[i], sizes[i + 1])) * np.sqrt(2.0 / sizes[i])).astype(np.float32)
        p[f"enc_b{i}"] = np.zeros(sizes[i + 1], np.float32)
    zdim = 3 * hidden
    p["film_gw"] = np.zeros((COND_DIM, zdim), np.float32)
    p["film_gb"] = np.zeros(zdim, np.float32)
    p["film_bw"] = np.zeros((COND_DIM, zdim), np.float32)
    p["film_bb"] = np.zeros(zdim, np.float32)
    p["head_w0"] = (rng.standard_normal((zdim, hidden)) * np.sqrt(2.0 / zdim)).astype(np.float32)
    p["head_b0"] = np.zeros(hidden, np.float32)
    p["head_w1"] = np.zeros((hidden, ACTION_DIM), np.float32)  # zero output: residual starts at the teacher
    p["head_b1"] = np.zeros(ACTION_DIM, np.float32)
    return p


class ResidualPolicy:
    """Dispatch historical policies separately from the entity-graph contract."""
    def __init__(self, path: Path | None, n_features: int, delta_max_s: float = 3.0,
                 *, bilateral=False, rush_max_s=.8):
        self.delta_max_s=float(delta_max_s);self.rush_max_s=float(rush_max_s)
        self.recurrent=None;self.bilateral=bool(bilateral)
        if path is None:
            self.params=init_params(n_features)
            self.meta={"source":"zero_residual"}
        else:
            path=Path(path)
            with np.load(path,allow_pickle=False) as data:
                self.params={k:data[k] for k in data.files}
            self.meta=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
            if int(self.meta.get('n_features',n_features))!=n_features:
                raise ValueError('RL policy feature contract mismatch')
            kind=self.meta.get('policy_kind')
            if kind=='rssm_actor_critic_v1':
                if bilateral: raise ValueError('Historical checkpoints require their historical action contract')
                from src.wmrl.rssm_legacy import RecurrentPolicy
                self.recurrent=RecurrentPolicy(self.params,self.meta)
            elif kind in ('entity_graph_rssm_v2','entity_graph_residual_rssm_v3','entity_graph_event_rssm_v4','entity_graph_causal_rssm_v5','entity_graph_network_history_rssm_v6','entity_graph_signed_history_rssm_v7','entity_graph_physical_lane_rssm_v8','entity_graph_kinematic_rssm_v9','entity_graph_bounded_motion_rssm_v10','entity_graph_recorded_clock_rssm_v11','entity_graph_noncooperative_obstacle_rssm_v12','entity_graph_signed_path_progress_rssm_v13','entity_graph_causal_exit_support_rssm_v14'):
                if kind=='entity_graph_rssm_v2':
                    from src.wmrl.rssm_v2 import RecurrentPolicy
                elif kind=='entity_graph_residual_rssm_v3':
                    from src.wmrl.rssm_v3 import RecurrentPolicy
                else:
                    from src.wmrl.rssm import RecurrentPolicy
                self.recurrent=RecurrentPolicy(self.params,self.meta)
                self.bilateral=True
                self.delta_max_s=float(self.meta['delay_max_s'])
                self.rush_max_s=float(self.meta['rush_max_s'])
            elif kind is not None:
                raise ValueError(f'Unsupported policy kind: {kind}')
            elif bilateral:
                raise ValueError('An old feed-forward policy cannot acquire a new action meaning')
        if self.delta_max_s<=0 or self.rush_max_s<=0:
            raise ValueError('Timing bounds must be positive')

    def mean(self,x,mask,conflict_tokens,cond,*,controllable=None,vid=None,lane=None):
        if self.recurrent is not None:
            if controllable is None: raise ValueError('Recurrent actor needs the actual controllable mask')
            if self.bilateral:
                return self.recurrent.act(x,mask,controllable,vid,cond,lane)
            return self.recurrent.act(x,mask,controllable)
        if self.bilateral:  # Explicit full-contract zero teacher used in collection/R0.
            return np.zeros((len(x),ACTION_DIM),np.float32)
        a=np.tanh(forward(self.params,x,mask,conflict_tokens,cond))
        return np.pad(a,((0,0),(0,max(0,ACTION_DIM-a.shape[1]))))

    def executed(self,action):
        a=np.clip(np.asarray(action,np.float32),-1,1).copy()
        if self.bilateral:
            a[...,2]=np.where(a[...,2]>.5,1,np.where(a[...,2]<-.5,-1,0))
        return a

    def record_action(self,action):
        if self.recurrent is not None:
            self.recurrent.previous=self.executed(action)[None].copy()

    def to_actions(self,a):
        a=self.executed(a)
        d=self.delta_max_s*np.maximum(a[:,1],0)
        if self.bilateral: d=d+self.rush_max_s*np.minimum(a[:,1],0)
        return a[:,0],d,a[:,2]

    def from_actions(self,p,delay,gate):
        if delay<0 and not self.bilateral: raise ValueError('Legacy policy has no rush channel')
        norm=delay/(self.rush_max_s if delay<0 else self.delta_max_s)
        if abs(p)>1 or abs(norm)>1+1e-6 or abs(gate)>1:
            raise ValueError('Override exceeds the trained action contract')
        return self.executed(np.array([p,norm,gate],np.float32))


def save_policy(path: Path, params: dict[str, np.ndarray], meta: dict) -> None:
    path = Path(path)
    np.savez(path, **{k: np.asarray(v) for k, v in params.items()})
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
