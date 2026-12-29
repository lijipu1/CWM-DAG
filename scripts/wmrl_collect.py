#!/usr/bin/env python3
"""Collect world-model RL data: teacher r6 + sparse exploration (step R1).

For each exploration level (std, fraction, rl_seed) and each flow, runs the
paired matrix (native + controlled) with transition logging, then keeps only
what training needs: paired_vehicle_deltas.csv (per-vehicle labels against
the paired native run, an offline training signal), paired_comparison.json,
controlled/runtime/{rl_transitions.npz, rl_vehicle_ids.json,
conflict_gap_audit.json, ncf_records.json}.  The native result is never fed
to the controller.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
PY = str(Path.home() / ".venvs/v348/bin/python")
MIN_FREE_GB = 50
KEEP_RUNTIME = {"rl_transitions.npz", "rl_vehicle_ids.json", "conflict_gap_audit.json", "ncf_records.json", "rl_contract.json"}
KEEP_PAIR = {"paired_vehicle_deltas.csv", "paired_comparison.json"}


def slim(target: Path) -> None:
    for pair in target.glob("penetration_*/seed_*"):
        for item in pair.iterdir():
            if item.is_file() and item.name not in KEEP_PAIR:
                item.unlink()
            elif item.is_dir() and item.name != "controlled":
                shutil.rmtree(item, ignore_errors=True)
        ctrl = pair / "controlled"
        if ctrl.exists():
            for item in ctrl.iterdir():
                if item.is_dir() and item.name == "runtime":
                    for f in item.iterdir():
                        if f.name not in KEEP_RUNTIME:
                            f.unlink() if f.is_file() else shutil.rmtree(f, ignore_errors=True)
                elif item.is_file():
                    item.unlink()
                else:
                    shutil.rmtree(item, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-config", type=Path, default=ROOT / "configs/wmrl/entity_graph_zero.yaml")
    ap.add_argument("--policy", type=str, default=None, help="residual policy npz (None = teacher)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "wmrl_data")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--flows", type=int, nargs="+", required=True)
    ap.add_argument("--penetrations", type=float, nargs="+", required=True)
    ap.add_argument("--levels", nargs="+", default=["0:1:0", "0.05:0.5:11", "0.1:0.5:12", "0.2:0.3:13"],
                    help="std:fraction:rl_seed[:gate_flip_probability]")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--parallel", type=int, default=4)
    a = ap.parse_args()
    if Path(a.tag).name != a.tag or a.tag in {'.','..'}: ap.error('tag must be a directory name')
    if any(s not in set(range(1001,1025))|set(range(1049,1073)) for s in a.seeds):
        ap.error('Collector accepts only frozen training/validation seeds')
    if any(f not in (800,1000,1200,1400) for f in a.flows): ap.error('Unsupported training flow')
    if any(p not in (.1,.2,.4,.6,.8,1.) for p in a.penetrations): ap.error('Unsupported penetration')
    out_root = a.output_root.resolve() / a.tag
    cfg_dir = out_root / "cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load(a.base_config.read_text(encoding="utf-8"))
    jobs = []
    for level in a.levels:
        parts = level.split(":")
        std, frac, seed = parts[:3]
        gate = float(parts[3]) if len(parts) > 3 else 0.0
        cfg = dict(base, rl_enabled=True, rl_transition_log=True, rl_explore_std=float(std),
                   rl_explore_fraction=float(frac), rl_seed=int(seed), rl_explore_gate=gate,
                   plan_log=False, hdv_interval_log=False)
        if a.policy:
            cfg["rl_policy_path"] = a.policy
        name = f"s{std}_f{frac}_r{seed}" + (f"_g{gate}" if gate > 0 else "")
        path = cfg_dir / f"{name}.yaml"
        content=yaml.safe_dump(cfg,sort_keys=False)
        if path.exists() and path.read_text()!=content: raise FileExistsError('Collection config already frozen')
        path.write_text(content,encoding='utf-8')
        for flow in a.flows:
            jobs.append((name, path, flow))

    def run(job):
        name, path, flow = job
        target = out_root / name / f"f{flow}"
        signature=dict(config_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),seeds=a.seeds,process_isolation='spawn_per_pair',
                       penetrations=a.penetrations,flow=flow)
        marker=target/'collection_complete.json'
        if marker.exists():
            if json.loads(marker.read_text())!=signature: raise ValueError('Cached collection differs from request')
            return f"{name} f{flow} cached"
        if target.exists() and any(target.iterdir()):
            raise FileExistsError(f'Preserving incomplete collection; use a fresh tag: {target}')
        if shutil.disk_usage(out_root).free // 2**30 < MIN_FREE_GB:
            raise RuntimeError("Collection requires 50 GiB free; no incomplete success marker")
        target.parent.mkdir(parents=True, exist_ok=True)
        cmd = [PY, "scripts/run_conflict_gap_matrix.py", "--output", str(target), "--output-root", str(out_root), "--gap-config", str(path),
               "--isolate-episodes", "--workers", str(a.workers), "--seeds", *map(str, a.seeds), "--penetrations", *map(str, a.penetrations)]
        if flow != 1400:
            cmd += ["--target-flow", str(flow)]
        with (out_root / f"{name}_f{flow}.log").open("w") as log:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        if rc: raise RuntimeError(f'Matrix failed rc={rc}; failure outputs preserved in {target}')
        from src.wmrl.sequence_data import episode
        for pen in a.penetrations:
            for seed in a.seeds:
                episode(target/f'penetration_{int(round(pen*100)):03d}'/f'seed_{seed}',base.get('rl_interval_s',1.))
        slim(target)
        marker.write_text(json.dumps(signature,indent=2)+'\n')
        return f"{name} f{flow} verified"

    with ThreadPoolExecutor(a.parallel) as pool:
        for msg in pool.map(run, jobs):
            print(msg, flush=True)
    print("COLLECTDONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
