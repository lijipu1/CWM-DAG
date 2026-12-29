#!/usr/bin/env python3
"""Noise floor of the paired individual-regression gates (diagnostic).

Runs the unchanged paired evaluator with a controller that never controls:
ICVs drive as in SUMO native, except that ``--nudges`` single ICVs are slowed
by 0.5 m/s for one 0.2 s step (about 0.1 m of displacement).  Without nudges
the pair must be identical to native, which validates the probe.  The >2 s
regressions it then shows are not caused by any planning decision: they are
what the stochastic HDV traffic does after the smallest possible change.
The gates and their thresholds are not modified.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import random
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_conflict_gap_matrix import _matrix_module  # noqa: E402
from src.control.conflict_gap_controller import ConflictGapConfig, ConflictGapController  # noqa: E402
from src.evaluation.paired_penetration import run_paired_penetration_episode  # noqa: E402

NUDGE_TIMES = (120.0, 300.0, 480.0)
SHIFT_START_S, SHIFT_END_S = 60.0, 660.0
SHIFT_FACTOR = 0.5  # delay = hold time x (1 - factor)
JUNCTION_ID = "82"
RAMP_DECELERATION_MPS2 = 2.0


class NullController(ConflictGapController):
    def __init__(self, *args: Any, nudges: int = 0, shifts: int = 0, shift_s: float = 1.0, seed: int = 0, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.pending = list(NUDGE_TIMES[:nudges])
        self.release: list[str] = []
        # Random no-benefit delays of about shift_s, on ICVs approaching the
        # junction, spread over the measurement window.
        step = (SHIFT_END_S - SHIFT_START_S) / max(1, shifts)
        self.shift_times = [SHIFT_START_S + step * (i + 0.5) for i in range(shifts)]
        self.shift_s = shift_s
        self.rng = random.Random(seed)
        self.held: dict[str, float] = {}
        self.shifted: set[str] = set()

    def decide_roadside(self, simulation_time: float, *, libsumo: Any | None = None) -> None:
        return None

    def decide_vehicles(self, simulation_time: float, *, libsumo: Any | None = None) -> None:
        self._current_control_rows = []

    def _shift(self, libsumo: Any, now: float) -> None:
        for vid, until in tuple(self.held.items()):
            if now >= until:
                del self.held[vid]
                try:
                    libsumo.vehicle.setSpeed(vid, -1.0)
                except Exception:
                    pass
        if not self.shift_times or now < self.shift_times[0]:
            return
        x, y = libsumo.junction.getPosition(JUNCTION_ID)
        candidates = []
        for vid in sorted(libsumo.vehicle.getIDList()):
            if vid in self.shifted or not libsumo.vehicle.getTypeID(vid).upper().startswith("ICV"):
                continue
            if libsumo.vehicle.getSpeed(vid) < 10.0 or libsumo.vehicle.getRoadID(vid).startswith(":"):
                continue
            distance = libsumo.vehicle.getDrivingDistance2D(vid, x, y)
            if 30.0 <= distance <= 100.0:
                candidates.append(vid)
        if candidates:
            vid = self.rng.choice(candidates)
            speed = libsumo.vehicle.getSpeed(vid)
            # A comfortable ramp down to half speed, so this tests the timing
            # shift and not a hard-braking artefact.
            ramp = speed * (1.0 - SHIFT_FACTOR) / RAMP_DECELERATION_MPS2
            libsumo.vehicle.slowDown(vid, speed * SHIFT_FACTOR, ramp)
            # Ramp down and back up lose ramp/2 each; the plateau makes up the rest.
            plateau = max(0.0, self.shift_s - ramp * (1.0 - SHIFT_FACTOR)) / (1.0 - SHIFT_FACTOR)
            self.held[vid] = now + ramp + plateau
            self.shifted.add(vid)
            self.shift_times.pop(0)

    def execute(self, libsumo: Any, simulation_time: float) -> None:
        self._shift(libsumo, simulation_time)
        for vid in self.release:
            try:
                libsumo.vehicle.setSpeed(vid, -1.0)
            except Exception:
                pass
        self.release = []
        if not self.pending or simulation_time < self.pending[0]:
            return
        ids = sorted(v for v in libsumo.vehicle.getIDList() if libsumo.vehicle.getTypeID(v).upper().startswith("ICV"))
        moving = [v for v in ids if libsumo.vehicle.getSpeed(v) > 5.0]
        if moving:
            libsumo.vehicle.setSpeed(moving[0], libsumo.vehicle.getSpeed(moving[0]) - 0.5)
            self.release.append(moving[0])
            self.pending.pop(0)


def _run(job: dict[str, Any]) -> dict[str, Any]:
    cfg = ConflictGapConfig.from_mapping({})

    def provider(runtime_dir: Path, _p: float, _s: int, _c: Path):
        def factory(**kwargs: Any) -> NullController:
            return NullController(project_root=ROOT, gap_config=cfg, audit_dir=runtime_dir, nudges=job["nudges"],
                                  shifts=job["shifts"], shift_s=job["shift_s"], seed=job["seed"], **kwargs)

        return factory

    return run_paired_penetration_episode(
        project_root=ROOT, base_config_path=Path(job["base"]), output_dir=Path(job["dir"]),
        seed=job["seed"], controller_factory_provider=provider,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 13])
    ap.add_argument("--penetrations", type=float, nargs="+", default=[0.2, 0.4, 0.6, 0.8])
    ap.add_argument("--nudges", type=int, default=1)
    ap.add_argument("--shifts", type=int, default=0)
    ap.add_argument("--shift-s", type=float, default=1.0)
    ap.add_argument("--target-flow", type=float)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    out = (ROOT / a.output).resolve()
    if out.exists() and any(out.iterdir()):
        ap.error("output directory must be new")
    out.mkdir(parents=True, exist_ok=True)
    matrix = _matrix_module()
    curriculum = matrix._load_curriculum(ROOT / "configs/historical_v348.yaml")
    if a.target_flow is not None:
        curriculum["episode"]["target_vehicles_per_hour"] = float(a.target_flow)
        curriculum["episode"]["traffic_level"] = f"flow{int(a.target_flow)}"
    jobs = []
    for p in a.penetrations:
        base = matrix._write_base(curriculum, out / "paired_bases" / f"penetration_{int(round(100 * p)):03d}.yaml", penetration=float(p))
        for s in a.seeds:
            jobs.append({"base": str(base), "seed": s, "nudges": a.nudges, "shifts": a.shifts, "shift_s": a.shift_s, "dir": str(out / f"penetration_{int(round(100 * p)):03d}" / f"seed_{s}")})
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for f in as_completed([pool.submit(_run, j) for j in jobs]):
            f.result()
    print(json.dumps({"pairs": len(jobs)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
