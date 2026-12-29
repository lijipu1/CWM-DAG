#!/usr/bin/env python3
"""Evaluate frozen gap configs on a seed set and keep the runs (phase work).

Each variant is run with ``scripts/run_conflict_gap_matrix.py`` for every
flow, then summarised with ``llm_rule_search.measure`` plus the tail-hinge
fitness used by the operator search.  Runs are kept under
``outputs/<tag>/<variant>/f<flow>`` so failures can be traced afterwards.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import glob
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.llm_rule_search import measure  # noqa: E402

PY = str(Path.home() / ".venvs/v348/bin/python")
MIN_FREE_GB = 50
SLIM = False
HINGE_S = 1.5
HINGE_WEIGHT = 0.02
# Gate-aligned objective (fixed 2026-11-12, before any step-A run): a soft count of
# ICVs whose per-vehicle regression max(dTL, dW) exceeds the 2 s gate.
SOFT_GATE_S = 2.0
SOFT_TAU_S = 0.3
SOFT_WEIGHT = 1.0


def tail_hinge(run_dir: Path) -> dict[str, float]:
    """Smooth tail objectives.

    fitness  (phases 1-3): mean ICV gain minus a squared hinge (rewards shrinking extremes).
    fitness2 (from step A): mean ICV gain minus a soft count of ICVs over the 2 s gate,
              sum sigmoid((max(dTL, dW) - 2.0) / 0.3) per pair; aligned with the per-vehicle gate.

    fitness = mean(native - controlled ICV time loss)
              - HINGE_WEIGHT * sum(max(0, dW-1.5)^2 + max(0, dTL-1.5)^2) / pairs
    """

    pairs = sorted(glob.glob(str(run_dir / "f*/penetration_*/seed_*")))
    gain, n, hinge = 0.0, 0, 0.0
    worst = 0.0
    soft = 0.0
    for pair in pairs:
        for r in csv.DictReader((Path(pair) / "paired_vehicle_deltas.csv").open()):
            if r["vehicle_type"] != "ICV":
                continue
            dtl, dw = float(r["time_loss_delta"]), float(r["waiting_time_delta"])
            gain -= dtl
            n += 1
            hinge += max(0.0, dw - HINGE_S) ** 2 + max(0.0, dtl - HINGE_S) ** 2
            z = (max(dtl, dw) - SOFT_GATE_S) / SOFT_TAU_S
            soft += 1.0 / (1.0 + math.exp(-z)) if z > -50 else 0.0
            worst = max(worst, dtl, dw)
    mean_gain = gain / max(1, n)
    penalty = HINGE_WEIGHT * hinge / max(1, len(pairs))
    soft_per_pair = soft / max(1, len(pairs))
    return {"fitness": round(mean_gain - penalty, 4), "mean_icv_gain_s": round(mean_gain, 4),
            "soft_over2_per_pair": round(soft_per_pair, 4),
            "fitness2": round(mean_gain - SOFT_WEIGHT * soft_per_pair, 4),
            "hinge_per_pair": round(hinge / max(1, len(pairs)), 3), "worst_icv_regression_s": round(worst, 2)}


def run_variant(name: str, config: Path, out: Path, seeds: list[int], flows: list[int], pens: list[float],
                workers: int) -> dict:
    t0 = time.time()
    for flow in flows:
        target = out / f"f{flow}"
        if (target / "paired_matrix_report.json").exists():
            continue
        if shutil.disk_usage(ROOT).free // 2**30 < MIN_FREE_GB:
            raise SystemExit("low disk")
        shutil.rmtree(target, ignore_errors=True)
        cmd = [PY, "scripts/run_conflict_gap_matrix.py", "--output", str(target), "--gap-config", str(config),
               "--workers", str(workers), "--seeds", *map(str, seeds), "--penetrations", *map(str, pens)]
        if flow != 1400:
            cmd += ["--target-flow", str(flow)]
        with (out / f"f{flow}.log").open("w") as log:
            subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        if SLIM:  # fcd.xml is parsed into vehicle_trajectory.csv after each run; nothing reads it later
            for fcd in target.glob("penetration_*/seed_*/*/fcd.xml"):
                fcd.unlink()
    metrics = measure(out)
    metrics.update(tail_hinge(out))
    metrics["seconds"] = round(time.time() - t0)
    if SLIM:  # plan logs are only needed by measure() and for tracing
        for log in out.glob("f*/penetration_*/seed_*/controlled/runtime/plan_log.jsonl"):
            log.unlink()
    metrics.pop("pair_pass", None)
    (out / "metrics.json").write_text(json.dumps({"variant": name, "config": str(config), **metrics}, indent=1) + "\n")
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--variant", action="append", required=True, help="name=configs/...yaml")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--flows", type=int, nargs="+", default=[1400, 1200])
    ap.add_argument("--penetrations", type=float, nargs="+", default=[0.2, 0.4, 0.6, 0.8])
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--slim", action="store_true", help="delete redundant fcd.xml after each flow")
    a = ap.parse_args()
    global SLIM
    SLIM = a.slim
    out_root = ROOT / "outputs" / a.tag
    out_root.mkdir(parents=True, exist_ok=True)
    jobs = [spec.split("=", 1) for spec in a.variant]
    for name, _cfg in jobs:
        (out_root / name).mkdir(parents=True, exist_ok=True)

    def one(job):
        name, cfg = job
        return name, run_variant(name, ROOT / cfg, out_root / name, a.seeds, a.flows, a.penetrations, a.workers)

    with ThreadPoolExecutor(a.parallel) as pool:
        for name, m in pool.map(one, jobs):
            keys = ("pairs", "pass", "safety_fail", "over2", "icv_improve_pct", "hdv_improve_pct", "icv_crit",
                    "fitness", "hinge_per_pair", "worst_icv_regression_s", "seconds")
            print(name, json.dumps({k: m[k] for k in keys}), json.dumps(m["pass_by_flow_pen"]), flush=True)
    print("VARIANTSDONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
