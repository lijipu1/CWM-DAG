#!/usr/bin/env python3
"""Recompute only the conformal offsets of a trained occupancy model.

The network weights, training support and feature set stay byte-identical; the
split-conformal offsets are re-estimated on pairs collected with the current
policy, so the bounds match the distribution that policy induces.  Calibration
seeds must be disjoint from the pairs the model was trained on.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.wm_train_occupancy import conformal_offsets, coverage_report, load_pairs  # noqa: E402
from src.control.hdv_occupancy_model import FEATURE_NAMES, OccupancyQuantileModel, regime  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True, help="source .npz")
    ap.add_argument("--calib", type=Path, nargs="+", required=True, help="matrix output dirs")
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    meta = json.loads(a.model.with_suffix(".json").read_text(encoding="utf-8"))
    pairs = sorted(p for d in a.calib for p in d.glob("penetration_*/seed_*"))
    trained = {Path(p).name for p in meta["train_pairs"]} | {Path(p).name for p in meta["calib_pairs"]}
    overlap = {p.name for p in pairs} & trained
    if overlap:
        raise SystemExit(f"calibration seeds already used by the model: {sorted(overlap)}")
    x, y, _ = load_pairs(pairs)
    print(f"calibration rows {len(x)} from {len(pairs)} pairs", flush=True)
    model = OccupancyQuantileModel(a.model)
    meta["calib_pairs"] = [str(p) for p in pairs]
    meta["calib_rows"] = int(len(x))
    meta["recalibrated_from"] = a.model.name
    idx_s, idx_e = FEATURE_NAMES.index("analytic_start_s"), FEATURE_NAMES.index("analytic_end_s")
    meta["calibration_before_conformal"] = coverage_report(model, x, y, x[:, idx_s], x[:, idx_e])
    meta["conformal"] = conformal_offsets(model, x, y)
    groups = np.array([regime(f) for f in x])
    meta["conformal_groups"], meta["conformal_group_rows"] = {}, {}
    for group in sorted(set(groups)):
        mask = groups == group
        meta["conformal_group_rows"][group] = int(mask.sum())
        if mask.sum() >= 200:  # smaller regimes use the marginal offsets
            meta["conformal_groups"][group] = conformal_offsets(model, x[mask], y[mask])
    a.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(a.model, a.output)
    a.output.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"conformal": meta["conformal"], "rows": meta["conformal_group_rows"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
