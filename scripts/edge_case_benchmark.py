#!/usr/bin/env python3
"""Fault-injection benchmark for edge cases at the junction (research tool).

Each run replays an existing pair's demand with one controller configuration
and one injected fault family, all faults chosen by state-based rules (never
by vehicle ID) from a seeded RNG:

* ``stall``: three times per episode an HDV inside the junction (or about to
  enter it) stops for ``--stall-s`` seconds (breakdown / hesitation).
* ``comm_loss``: three times per episode an approaching ICV loses V2I for
  ``--loss-s`` seconds: the roadside keeps receiving its last state and its
  commands are not delivered (the vehicle falls back to its own driver).
* ``aggressive``: a share of HDVs ignore right of way at the junction
  (SUMO speed-mode bit 3 off), i.e. priority violations.
* ``none``: no fault (reference).

Outputs per run: collisions, emergency braking warnings, completion and mean
time loss by vehicle type.  The benchmark is separate from the original
paired evaluation and its gates, which remain the acceptance criterion.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import dataclasses
import json
from pathlib import Path
import random
import re
import sys
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FAULT_TIMES = (150.0, 300.0, 450.0)


class FaultInjector:
    def __init__(self, kind: str, seed: int, *, stall_s: float, loss_s: float, aggressive_share: float):
        self.kind = kind
        self.rng = random.Random(seed)
        self.stall_s = stall_s
        self.loss_s = loss_s
        self.aggressive_share = aggressive_share
        self.pending = list(FAULT_TIMES)
        self.stalled: dict[str, float] = {}
        self.lost: dict[str, tuple[float, Any]] = {}
        self.seen: set[str] = set()
        self.events: list[dict[str, Any]] = []

    def on_start(self, *, libsumo: Any, controller: Any, config: Any) -> None:
        if self.kind != "comm_loss":
            return
        original = controller.execute
        injector = self

        def execute(lib: Any, simulation_time: float) -> None:
            original(lib, simulation_time)
            for vid in injector.lost:
                try:  # commands are not delivered: the vehicle drives itself
                    lib.vehicle.setSpeedMode(vid, 31)
                    lib.vehicle.setSpeed(vid, -1.0)
                except Exception:
                    pass

        controller.execute = execute

    def before_observe(self, *, libsumo: Any, simulation_time: float, states: list, controller: Any) -> None:
        now = float(simulation_time)
        if self.kind == "aggressive":
            for s in states:
                if s.vehicle_id in self.seen:
                    continue
                self.seen.add(s.vehicle_id)
                if s.vehicle_type != "ICV" and self.rng.random() < self.aggressive_share:
                    libsumo.vehicle.setSpeedMode(s.vehicle_id, 23)
                    self.events.append({"t": now, "kind": "aggressive"})
            return
        if self.kind == "stall":
            for vid, until in list(self.stalled.items()):
                if now >= until:
                    try:
                        libsumo.vehicle.setSpeed(vid, -1.0)
                    except Exception:
                        pass
                    del self.stalled[vid]
            if self.pending and now >= self.pending[0]:
                candidates = [
                    s for s in states
                    if s.vehicle_type != "ICV" and s.vehicle_id not in self.stalled and (
                        s.inside_target_junction
                        or (s.distance_to_stop_line is not None and s.distance_to_stop_line < 8.0 and s.speed > 2.0)
                    )
                ]
                if candidates:
                    target = self.rng.choice(sorted(candidates, key=lambda s: s.vehicle_id))
                    libsumo.vehicle.setSpeed(target.vehicle_id, 0.0)
                    self.stalled[target.vehicle_id] = now + self.stall_s
                    self.events.append({"t": now, "kind": "stall", "inside": bool(target.inside_target_junction)})
                    self.pending.pop(0)
            return
        if self.kind == "comm_loss":
            for vid, (until, _frozen) in list(self.lost.items()):
                if now >= until:
                    del self.lost[vid]
            if self.pending and now >= self.pending[0]:
                candidates = [
                    s for s in states
                    if s.vehicle_type == "ICV" and s.vehicle_id not in self.lost
                    and s.distance_to_stop_line is not None and 30.0 <= s.distance_to_stop_line <= 90.0
                ]
                if candidates:
                    target = self.rng.choice(sorted(candidates, key=lambda s: s.vehicle_id))
                    self.lost[target.vehicle_id] = (now + self.loss_s, target)
                    self.events.append({"t": now, "kind": "comm_loss"})
                    self.pending.pop(0)
            # The roadside sees the last received state of a lost vehicle.
            for i, s in enumerate(states):
                if s.vehicle_id in self.lost:
                    states[i] = dataclasses.replace(self.lost[s.vehicle_id][1], simulation_time=now)

    def audit(self) -> dict[str, Any]:
        return {"kind": self.kind, "events": self.events}


def _run(job: dict[str, Any]) -> dict[str, Any]:
    from src.baselines.rule_episode_runner import RuleEpisodeRunner
    from src.control.conflict_gap_controller import ConflictGapConfig, ConflictGapController

    pair, out = Path(job["pair"]), Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    raw = yaml.safe_load((pair / "controlled_config.yaml").read_text(encoding="utf-8"))
    raw["paths"]["output_dir"] = str(out / "controlled")
    config_path = out / "config.yaml"
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    gap = yaml.safe_load(Path(job["gap_config"]).read_text(encoding="utf-8")) or {}
    gap.pop("plan_log", None)
    gap.pop("hdv_interval_log", None)
    gap.pop("yield_pair_log", None)
    gap.update(job.get("overrides") or {})
    gap_config = ConflictGapConfig.from_mapping(gap)
    injector = FaultInjector(job["fault"], int(job["seed"]), stall_s=job["stall_s"], loss_s=job["loss_s"],
                             aggressive_share=job["aggressive_share"])
    recovery = None
    if job.get("recovery"):
        from src.control.edge_recovery import build_recovery

        recovery = build_recovery(job["recovery"], log_dir=out / "recovery")

    def factory(**kwargs: Any) -> ConflictGapController:
        return ConflictGapController(project_root=ROOT, gap_config=gap_config, audit_dir=out / "runtime",
                                     edge_hook=recovery, **kwargs)

    RuleEpisodeRunner(ROOT).run(config_path, controller_factory=factory, scenario_hook=injector,
                                reuse_existing_route=True)
    stderr = (out / "controlled" / "sumo_stderr.log").read_text(errors="ignore")
    braking = len(re.findall(r"performs emergency braking", stderr))
    collisions = len(re.findall(r"<collision ", (out / "controlled" / "collisions.xml").read_text(errors="ignore")))
    loss = {"ICV": [], "HDV": []}
    unfinished = 0
    for r in csv.DictReader((out / "controlled" / "vehicle_summary.csv").open()):
        kind = "ICV" if r.get("vehicle_type") == "ICV" else "HDV"
        if r.get("time_loss") not in (None, ""):
            loss[kind].append(float(r["time_loss"]))
        if str(r.get("completed", "True")).lower() in ("false", "0"):
            unfinished += 1
    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None
    result = {
        **{k: job[k] for k in ("controller", "fault", "pair_name")},
        "faults_injected": len(injector.events),
        "collisions": collisions,
        "emergency_braking": braking,
        "unfinished": unfinished,
        "icv_time_loss": mean(loss["ICV"]),
        "hdv_time_loss": mean(loss["HDV"]),
        "vehicles": len(loss["ICV"]) + len(loss["HDV"]),
    }
    if recovery is not None:
        result["recovery"] = recovery.audit()
    (out / "result.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=Path, nargs="+", required=True)
    ap.add_argument("--controller", action="append", required=True,
                    help="name=gap_config.yaml[:recovery.yaml]")
    ap.add_argument("--faults", nargs="+", default=["none", "stall", "comm_loss", "aggressive"])
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--stall-s", type=float, default=20.0)
    ap.add_argument("--loss-s", type=float, default=8.0)
    ap.add_argument("--aggressive-share", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    jobs = []
    for spec in a.controller:
        name, rest = spec.split("=", 1)
        gap_config, _, recovery = rest.partition(":")
        recovery_spec = yaml.safe_load(Path(recovery).read_text()) if recovery else None
        for pair in a.pairs:
            pair_name = f"{pair.parent.name}_{pair.name}"
            seed = int(pair.name.split("_")[-1])
            for fault in a.faults:
                jobs.append({
                    "controller": name, "fault": fault, "pair": str(pair), "pair_name": pair_name,
                    "out": str(a.output / name / fault / pair_name), "gap_config": gap_config,
                    "recovery": recovery_spec, "seed": seed, "stall_s": a.stall_s, "loss_s": a.loss_s,
                    "aggressive_share": a.aggressive_share,
                })
    results = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = {pool.submit(_run, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                results.append({"controller": job["controller"], "fault": job["fault"],
                                "pair_name": job["pair_name"], "error": repr(exc)})
                print("FAILED", job["controller"], job["fault"], job["pair_name"], repr(exc), flush=True)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "results.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    table: dict[tuple[str, str], dict[str, float]] = {}
    for r in results:
        if "error" in r:
            continue
        t = table.setdefault((r["controller"], r["fault"]), {"runs": 0, "faults": 0, "collisions": 0,
                                                             "emergency_braking": 0, "unfinished": 0,
                                                             "icv_tl": 0.0, "hdv_tl": 0.0, "n_hdv": 0})
        t["runs"] += 1
        t["faults"] += r["faults_injected"]
        t["collisions"] += r["collisions"]
        t["emergency_braking"] += r["emergency_braking"]
        t["unfinished"] += r["unfinished"]
        t["icv_tl"] += r["icv_time_loss"] or 0.0
        if r["hdv_time_loss"] is not None:
            t["hdv_tl"] += r["hdv_time_loss"]
            t["n_hdv"] += 1
    summary = []
    for (controller, fault), t in sorted(table.items()):
        summary.append({
            "controller": controller, "fault": fault, "runs": t["runs"], "faults": t["faults"],
            "collisions": t["collisions"], "emergency_braking": t["emergency_braking"],
            "unfinished": t["unfinished"], "icv_time_loss_mean_of_runs": round(t["icv_tl"] / t["runs"], 3),
            "hdv_time_loss_mean_of_runs": round(t["hdv_tl"] / max(1, t["n_hdv"]), 3),
        })
        print(json.dumps(summary[-1]))
    (a.output / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
