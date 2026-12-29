#!/usr/bin/env python3
"""Collect signed-action finite-window forks under the configured policy clock.

Each fork uses isolated SUMO restarts, two matching teacher branches, complete
vehicle outcomes, actual action logs, and 16 preceding observation/action frames.
The entity contract tests priority, rush/yield, gate requests and combined actions;
an explicit historical configuration retains its original four-option catalog.
Mixed traffic is permitted only when every episode passes the same restart and
full-tripinfo checks. Branch safety diagnostics do not replace episode acceptance.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zlib
import xml.etree.ElementTree as ET

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PY = str(Path.home() / ".venvs/v348/bin/python")
LEGACY_OPTIONS = {"gate+": (0.0, 0.0, 1.0), "gate-": (0.0, 0.0, -1.0), "delay": (0.0, 1.5, 0.0), "prio": (1.0, 0.0, 0.0)}

ENTITY_OPTIONS={"gate+":(0.,0.,1.),"gate-":(0.,0.,-1.),"delay":(0.,1.2,0.),
                "rush":(0.,-.6,0.),"prio+":(.6,0.,0.),"prio-":(-.6,0.,0.),
                "lead":(.6,-.6,0.),"yield":(-.6,1.2,0.)}


def validate_collection(pair: Path, out: Path, expected_forks: int) -> dict:
    records = [json.loads(line) for line in (out / "forks.jsonl").read_text().splitlines()]
    if expected_forks < 0 or len(records) != expected_forks:
        raise RuntimeError("Missing fork records")
    for record in records:
        observation = record.get("observation")
        if observation is None or abs(observation["time"] - record["fork_time"]) > 1e-6:
            raise RuntimeError("Missing action-aligned policy observation")
        branches = record["branches"]
        teachers = [b for b in branches if b.get("option") == "teacher"]
        if len(teachers) != 2:
            raise RuntimeError("Each fork requires two independent teacher replays")
        a, b = [{k: v for k, v in teacher.items() if k != "name"} for teacher in teachers]
        if a != b:
            raise RuntimeError(f"Teacher replay mismatch at {record['fork_time']}")
        for branch in branches:
            observed = set(branch["initial_time_loss"]) | set(branch["arrived"]) | set(branch["remaining_ids"])
            if observed - set(branch["final_outcomes"]):
                raise RuntimeError("Incomplete vehicle outcomes")
    def trips(path):
        return {row.attrib["id"]: row.attrib for row in ET.parse(path).getroot().findall("tripinfo")}
    teacher = trips(pair / "controlled" / "tripinfo.xml")
    probe = trips(out / "controlled" / "tripinfo.xml")
    if not teacher or teacher != probe:
        raise RuntimeError("Probe main run differs from the original teacher's full tripinfo")
    return {"teacher_replays_equal": bool(expected_forks), "main_tripinfo_equal": True,
            "main_vehicle_count": len(teacher), "complete_vehicle_outcomes": True,
            "action_observation_aligned": bool(expected_forks)}


def cleanup_probe_artifacts(out):
    for heavy in ("state", "controlled"):
        path = out / heavy
        if path.is_dir():
            trip = path / "tripinfo.xml"
            if heavy == "controlled" and trip.exists():
                shutil.copy(trip, out / "probe_tripinfo.xml")
            shutil.rmtree(path)


def probe_one(args: tuple) -> str:
    pair, out, gap_raw, every, horizon, start, stop, hold_s = args
    options=ENTITY_OPTIONS if gap_raw.get('rl_bilateral_enabled',False) else LEGACY_OPTIONS
    from scripts.cf_fork_probe import run_probe
    from src.evaluation.counterfactual_fork import Branch
    from src.wmrl.obs import build_tokens

    out = Path(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(out.parent).free < 50 * 1024**3:
        raise RuntimeError("Fork collection requires at least 50 GiB free disk space")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Use a new output directory; preserve prior evidence: {out}")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(zlib.crc32(str(pair).encode()))
    tokens: dict[float, dict] = {}
    opportunities = []

    def planner(controller, now, _libsumo):
        t = round(now, 1)
        k = (t - start) / every
        if t < start or t > stop or abs(k - round(k)) > 1e-6:
            return []
        opportunities.append(t)
        vehicles = controller.gap_vehicles
        if not vehicles:
            return []
        cands = []
        for vid in controller.managed_ids:
            v = vehicles.get(vid)
            if v is None or v.vehicle_type != "ICV" or v.inside or controller._committed(v):
                continue
            if not (15.0 <= v.distance <= 130.0):
                continue
            plan = controller.last_plans.get(vid)
            delay = 0.0 if plan is None else plan.entry_time - plan.free_flow_entry_time
            cands.append((delay, vid))
        if not cands:
            return []
        cands.sort(reverse=True)
        chosen = [cands[0][1]]
        rest = [vid for _d, vid in cands[1:]]
        if rest:
            chosen.append(rest[int(rng.integers(len(rest)))])
        x, mask, ids, mv = build_tokens(controller, vehicles, now)
        tokens[t] = {"x": x.astype(np.float16), "mask": mask, "ids": ids, "mv": mv, "cands": chosen}
        branches = [Branch("teacher", meta={"cand": None, "option": "teacher"})]
        for vid in chosen:
            for name, act in options.items():
                def prepare(twin, _lib, _now, vid=vid, act=act):
                    twin.rl_override = {vid: act}
                    twin._rl_updated = -1.0e9  # apply at the first branch decision
                def expire(twin, _lib, now, deadline=t+hold_s):
                    if now >= deadline-1e-6:
                        twin.rl_override = {}
                branches.append(Branch(f"{name}:{vid}", prepare=prepare,
                    before_decision=expire, meta={"cand": vid, "option": name, "intervention_s": hold_s}))
        branches.append(Branch("teacher_repeat", meta={"cand": None, "option": "teacher"}))
        return branches

    gap = dict(gap_raw)
    gap.pop("plan_log", None)
    summary, hook = run_probe(Path(pair), out, gap, planner=planner, horizon_s=horizon)  # writes forks.jsonl
    times = sorted(tokens)
    if not opportunities or hook.forks != len(times):
        raise RuntimeError(f"Incomplete fork collection: {hook.forks} forks, {len(times)} token frames")
    validation = validate_collection(Path(pair), out, hook.forks)
    if not times:
        (out / 'no_candidate.json').write_text(json.dumps(dict(pair=str(pair),opportunities=opportunities,
            status='no eligible ICV at the scheduled times',validation=validation,
            forks=0,training_evidence=False),indent=2)+'\n')
        cleanup_probe_artifacts(out)
        return f'{out} no eligible candidate; no training evidence'
    for line in (out / "forks.jsonl").read_text().splitlines():
        record = json.loads(line)
        t = round(record["fork_time"], 1)
        obs = record["observation"]
        tokens[t].update(x=np.asarray(obs["x"], np.float16), mask=np.asarray(obs["mask"], bool),
                         ids=obs["ids"], mv=np.asarray(obs["mv"], np.int32),
                         ctrl=np.asarray(obs["ctrl"], bool))
    np.savez_compressed(out / "fork_tokens.npz", time=np.array(times, np.float32),
                        x=np.stack([tokens[t]["x"] for t in times]), mask=np.stack([tokens[t]["mask"] for t in times]),
                        mv=np.stack([tokens[t]["mv"] for t in times]),
                        ctrl=np.stack([tokens[t]["ctrl"] for t in times]))
    (out / "fork_ids.json").write_text(json.dumps({str(t): {"ids": tokens[t]["ids"], "cands": tokens[t]["cands"]} for t in times}))
    cleanup_probe_artifacts(out)
    (out / "done.json").write_text(json.dumps({**hook.audit(), "pair": str(pair),
        "label_scope": "finite_horizon_not_final_return", "every_s": every,
        "start_s": start, "stop_s": stop, "intervention_s": hold_s, "options": options, "validation": validation,
        "action_contract":dict(execution_schema="cgc_bilateral_v2",bilateral=bool(gap_raw.get('rl_bilateral_enabled',False)),
            interval_s=gap_raw.get('rl_interval_s',1.),delay_max_s=gap_raw.get('rl_delay_max_s',3.),
            rush_max_s=gap_raw.get('rl_rush_max_s',.8)),
        "horizon_s":horizon}))
    return f"{out} forks {hook.forks}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "wmrl_fork")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/wmrl/entity_graph_zero.yaml")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--flows", type=int, nargs="+", required=True)
    ap.add_argument("--penetration", type=float, default=1.0)
    ap.add_argument("--every", type=float, default=20.0)
    ap.add_argument("--horizon", type=float, default=60.0)
    ap.add_argument("--hold", type=float, default=0.4, help="intervention duration, separate from outcome horizon")
    ap.add_argument("--start", type=float, default=90.0)
    ap.add_argument("--stop", type=float, default=690.0)
    ap.add_argument("--workers", type=int, default=48)
    a = ap.parse_args()
    if Path(a.tag).name != a.tag or a.tag in {".", ".."}:
        ap.error("tag must be a single directory name")
    if a.penetration not in (.1,.2,.4,.6,.8,1.): ap.error('Unsupported penetration')
    if any(s not in set(range(1001,1025))|set(range(1049,1073)) for s in a.seeds):
        ap.error('Only the frozen training/validation split may supply fork training evidence')
    gap_raw=yaml.safe_load(a.config.read_text(encoding='utf-8'))
    clock=gap_raw.get('rl_interval_s',1.)
    if a.every <= 0 or a.horizon <= 0 or a.start > a.stop or a.workers < 1:
        ap.error("Require positive interval/horizon/workers and start <= stop")
    if a.hold<clock or a.hold>a.horizon or any(abs(v/clock-round(v/clock))>1e-5 for v in (a.hold,a.every,a.start,a.stop)):
        ap.error('Fork times and hold must span whole configured policy decisions')
    root = a.output_root.resolve() / a.tag
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < 50 * 1024**3:
        ap.error("Collection requires at least 50 GiB free disk space")
    gap_raw = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    pen = f"penetration_{int(round(a.penetration * 100)):03d}"
    for flow in a.flows:  # 1. teacher pairs with paired native (labels)
        target = root / "teacher" / f"f{flow}"
        if not (target / "paired_matrix_report.json").exists():
            if target.exists() and any(target.iterdir()):
                raise FileExistsError(f"Incomplete teacher evidence exists; use a new tag: {target}")
            cmd = [PY, "scripts/run_conflict_gap_matrix.py", "--output", str(target), "--output-root", str(root), "--gap-config", str(a.config),
                   "--workers", str(a.workers), "--isolate-episodes", "--seeds", *map(str, a.seeds), "--penetrations", str(a.penetration)]
            if flow != 1400:
                cmd += ["--target-flow", str(flow)]
            with (root / f"teacher_f{flow}.log").open("w") as log:
                subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            for fcd in target.glob("penetration_*/seed_*/*/fcd.xml"):
                fcd.unlink()
    jobs = [(root / "teacher" / f"f{flow}" / pen / f"seed_{s}", root / "forks" / f"f{flow}" / f"seed_{s}",
             gap_raw, a.every, a.horizon, a.start, a.stop, a.hold) for flow in a.flows for s in a.seeds]
    # libsumo can retain native state across separate episodes in one process.
    # A fresh spawned process per episode is required for exact saved continuations.
    with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context('spawn'),max_tasks_per_child=1) as pool:
        for msg in pool.map(probe_one, jobs):
            print(msg, flush=True)
    print("FORKDONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
