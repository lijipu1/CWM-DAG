#!/usr/bin/env python3
"""One WM-RL iteration (steps R2 + R3): world model -> checks -> actor -> export.

1. Load collected transitions (``outputs/wmrl_data/<tag>``), split by seed
   into train / validation (validation seeds are training-pool seeds held out
   here, never selection or blind seeds).
2. Train the outcome world-model ensemble; report on validation seeds the AUC
   of the 2 s-gate head for ICV tokens, the time-loss MAE, and the
   action-response check (does the model rank exploratory steps' outcomes
   correctly relative to teacher steps).
3. Stop-loss: AUC < 0.75 -> stop before the actor (plan R2).
4. Train the residual actor in the model and export it for the numpy runtime.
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

from src.wmrl import world_model as WM  # noqa: E402
from src.wmrl.actor import train_actor  # noqa: E402
from src.wmrl.dataset import load_dirs  # noqa: E402
from src.wmrl.policy_runtime import save_policy  # noqa: E402


def auc(score: np.ndarray, label: np.ndarray) -> float:
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def subset(d: dict, sel: np.ndarray) -> dict:
    return {k: v[sel] for k, v in d.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, nargs="+", required=True)
    ap.add_argument("--val-seeds", type=int, nargs="+", default=list(range(1061, 1073)))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--members", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--actor-steps", type=int, default=3000)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--min-auc", type=float, default=0.75)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    logf = (a.output / "train.log").open("a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    data = load_dirs(a.data, step_stride=a.stride)
    data["icv_now"] = data["icv"] & data["has"]
    val_mask = np.isin(data["seed"], a.val_seeds)
    train, val = subset(data, ~val_mask), subset(data, val_mask)
    log(f"steps train {len(train['x'])} val {len(val['x'])}; ICV tokens train {int(train['icv_now'].sum())}; "
        f"losers share {float((np.maximum(train['y'][...,0], train['y'][...,1])[train['icv_now']] > 2).mean()):.4f}")
    conflict = WM.relations(ROOT / "weights/wmrl/relations.npz")
    model = WM.train_ensemble(train, val, conflict, members=a.members, epochs=a.epochs, log=log)
    WM.save(model, a.output / "world_model.pkl", {"best_epoch": model["best_epoch"], "val_outcome": model["val_outcome"]})
    # checks on validation seeds
    pred = WM.predict(model, conflict, val)                       # [M, T, N, 4]
    mean = pred.mean(0)
    sel = val["icv_now"]
    ymax = np.maximum(val["y"][..., 0], val["y"][..., 1])
    report = {
        "auc_over2_icv": auc(mean[..., 2][sel], ymax[sel] > 2.0),
        "mae_tl_icv": float(np.abs(mean[..., 0][sel] - val["y"][..., 0][sel]).mean()),
        "mae_tl_const": float(np.abs(np.median(val["y"][..., 0][sel]) - val["y"][..., 0][sel]).mean()),
        "val_losers": int((ymax[sel] > 2.0).sum()),
    }
    # action response: on controllable tokens, does predicted tl rise with the executed delay?
    ctrl = val["ctrl"] & sel
    if ctrl.any():
        d = np.maximum(0.0, val["a"][..., 1])[ctrl]
        report["corr_delay_pred_tl"] = float(np.corrcoef(d, mean[..., 0][ctrl])[0, 1]) if d.std() > 0 else float("nan")
        report["corr_delay_true_tl"] = float(np.corrcoef(d, val["y"][..., 0][ctrl])[0, 1]) if d.std() > 0 else float("nan")
    log("wm report " + json.dumps(report))
    (a.output / "wm_report.json").write_text(json.dumps(report, indent=1) + "\n")
    if not (report["auc_over2_icv"] >= a.min_auc):
        log(f"STOP: AUC {report['auc_over2_icv']:.3f} < {a.min_auc}; actor not trained (plan R2 stop-loss)")
        print("WMRLTRAINDONE", flush=True)
        return 0
    params, info = train_actor(model, conflict, train, steps=a.actor_steps, log=log)
    meta = {"n_features": int(train["x"].shape[-1]), "source": str(a.output), "wm_report": report, **info}
    save_policy(a.output / "policy.npz", params, meta)
    log(f"policy saved to {a.output / 'policy.npz'}")
    print("WMRLTRAINDONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
