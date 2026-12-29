#!/usr/bin/env python3
"""NCF Mondrian calibration and loser-detection check (step B, offline).

1. Group-conditional split-conformal offsets for the lower quantiles, groups
   by the raw median prediction (free flow vs queued regimes); calibrated on
   the calibration seeds and written into the model's json.
2. Coverage and slack per group on the test seeds.
3. Detection on controlled runs: features are computed from the controlled
   run's own boundary records (identical to native, step B0).  An ICV is
   flagged when, at some query time s at least ``--lead`` s before its
   controlled entry, the controlled entry exceeds the bound t_b + L(s) by more
   than ``--delta``.  Recall on losers (per-vehicle regression > 2 s) and the
   false-flag rate on the others tell whether the deadline is usable as a
   planning constraint.  The native run is read only to label losers.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ncf_train import FEATURES, QUANTILES, Context, NCFModel, boundary_records, load  # noqa: E402

GROUP_EDGES = (12.0, 14.0, 17.0, 22.0, 30.0)  # raw median in-zone time (s)


def group_of(median: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.asarray(GROUP_EDGES), median, side="right")


def mondrian(model: NCFModel, x, y, qs=(0.005, 0.01, 0.05, 0.1)) -> dict:
    pred = model.predict(x)
    g = group_of(pred[:, QUANTILES.index(0.5)])
    table = {}
    for k in range(len(GROUP_EDGES) + 1):
        m = g == k
        n = int(m.sum())
        if n < 200:
            continue
        table[str(k)] = {}
        for q in qs:
            r = pred[m, QUANTILES.index(q)] - y[m]
            table[str(k)][str(q)] = -float(np.quantile(r, min(1.0, (1 - q) * (n + 1) / n)))
    return table


def bounds(model: NCFModel, x: np.ndarray, q: float, table: dict) -> np.ndarray:
    pred = model.predict(x)
    g = group_of(pred[:, QUANTILES.index(0.5)])
    off = np.array([table.get(str(k), {}).get(str(q), model.offsets.get(q, 0.0)) for k in g])
    return pred[:, QUANTILES.index(q)] + off


def entries(path: Path) -> dict[str, float]:
    out = {}
    with path.open() as fh:
        for r in csv.DictReader(fh):
            if r["inside_target_junction"] == "True" and r["vehicle_id"] not in out:
                out[r["vehicle_id"]] = float(r["simulation_time"])
    return out


def detection(model: NCFModel, table: dict, pattern: str, q: float, delta: float, lead: float, step: float = 1.0):
    tp = fn = fp = tn = 0
    for pair in sorted(glob.glob(pattern)):
        P = Path(pair)
        rec, ec = boundary_records(P / "controlled" / "vehicle_trajectory.csv")
        ctx = Context(rec)
        losers = {r["vehicle_id"] for r in csv.DictReader((P / "paired_vehicle_deltas.csv").open())
                  if r["vehicle_type"] == "ICV" and max(float(r["time_loss_delta"]), float(r["waiting_time_delta"])) > 2.0}
        for vid, (t_b, _mv, icv, *_r) in rec.items():
            if not icv or vid not in ec:
                continue
            last = ec[vid] - lead
            if last < t_b:
                flagged = False
            else:
                ss = np.arange(t_b, last + 1e-6, step)
                x = np.stack([ctx.features(vid, s) for s in ss])
                flagged = bool(np.any(ec[vid] > t_b + bounds(model, x, q, table) + delta))
            if vid in losers:
                tp += flagged
                fn += not flagged
            else:
                fp += flagged
                tn += not flagged
    return {"q": q, "delta": delta, "lead": lead, "losers": tp + fn, "recall": round(tp / max(1, tp + fn), 3),
            "others": fp + tn, "false_flag_rate": round(fp / max(1, fp + tn), 4), "flagged_others": fp}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--calib", type=Path, nargs="+")
    ap.add_argument("--calib-seeds", nargs="*")
    ap.add_argument("--test", type=Path, nargs="+")
    ap.add_argument("--test-seeds", nargs="*")
    ap.add_argument("--detect", nargs="*", default=[], help="globs of controlled pair dirs")
    ap.add_argument("--delta", type=float, nargs="+", default=[1.0, 1.5, 2.0])
    ap.add_argument("--lead", type=float, default=2.0)
    a = ap.parse_args()
    model = NCFModel(a.model)
    span = lambda spec: None if not spec else {s for lo, hi in (r.split("-") for r in spec) for s in range(int(lo), int(hi) + 1)}

    def pairs(dirs, keep):
        out = sorted(p for d in dirs for p in d.glob("penetration_*/seed_*"))
        return [p for p in out if keep is None or int(p.name.split("_")[1]) in keep]

    meta = model.meta
    if a.calib:
        xc, yc, _ = load(pairs(a.calib, span(a.calib_seeds)), sample_step=4.0)
        meta["conformal_groups"] = mondrian(model, xc, yc)
        meta["group_edges"] = list(GROUP_EDGES)
        a.model.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    table = meta.get("conformal_groups", {})
    out = {"groups": table}
    if a.test:
        xe, ye, _ = load(pairs(a.test, span(a.test_seeds)), sample_step=4.0)
        g = group_of(model.predict(xe)[:, QUANTILES.index(0.5)])
        rows = {}
        for q in (0.005, 0.05, 0.1):
            b = bounds(model, xe, q, table)
            slack = ye - b
            rows[str(q)] = {"violation": round(float((slack < 0).mean()), 4), "slack_median": round(float(np.median(slack)), 2),
                            "by_group": {str(k): [int((g == k).sum()), round(float((slack[g == k] < 0).mean()), 4),
                                                  round(float(np.median(slack[g == k])), 2)] for k in range(len(GROUP_EDGES) + 1) if (g == k).any()}}
        out["test"] = rows
    det = []
    for pattern in a.detect:
        for q in (0.005, 0.05, 0.1):
            for d in a.delta:
                det.append({"glob": pattern, **detection(model, table, pattern, q, d, a.lead)})
    out["detection"] = det
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
