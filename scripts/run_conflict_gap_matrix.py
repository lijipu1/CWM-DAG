#!/usr/bin/env python3
"""Paired native/controlled matrix for the conflict-gap controller.

The demand, native baseline, episode window and paired gates are produced by
the unchanged historical evaluator (``run_paired_penetration_episode`` with the
base config written by script 163).  Only the controlled policy differs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import importlib.util
import json
import math
import multiprocessing
from pathlib import Path
import sys
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.control.conflict_gap_controller import (  # noqa: E402
    ConflictGapConfig,
    ConflictGapController,
)
from src.evaluation.paired_penetration import (  # noqa: E402
    aggregate_paired_matrix,
    run_paired_penetration_episode,
)

ORIGINAL_WAIT_GATE_S = 2.0
ORIGINAL_TIME_LOSS_GATE_S = 6.5


def _matrix_module():
    path = ROOT / "scripts" / "163_run_v39_fixed_penetration_paired_matrix.py"
    spec = importlib.util.spec_from_file_location("v39_matrix", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _run_pair(job: dict[str, Any]) -> dict[str, Any]:
    gap_config = ConflictGapConfig.from_mapping(job["gap_config"])
    supervisor_spec = job.get("supervisor")
    arbiter_spec = job.get("arbiter")

    def provider(runtime_dir: Path, penetration: float, seed: int, _config: Path):
        hook = None
        if supervisor_spec:
            from src.control.llm_supervisor import build_supervisor

            hook = build_supervisor(
                supervisor_spec,
                base_config=gap_config,
                log_dir=runtime_dir / "supervisor",
                seed=seed,
            )
        arbiter = None
        if arbiter_spec:
            from src.control.llm_arbiter import build_arbiter

            arbiter = build_arbiter(arbiter_spec, log_dir=runtime_dir / "arbiter", seed=seed)

        def factory(**kwargs: Any) -> ConflictGapController:
            return ConflictGapController(
                project_root=ROOT,
                gap_config=gap_config,
                audit_dir=runtime_dir,
                supervisor_hook=hook,
                arbiter_hook=arbiter,
                **kwargs,
            )

        return factory

    comparison = run_paired_penetration_episode(
        project_root=ROOT,
        base_config_path=Path(job["base_path"]),
        output_dir=Path(job["pair_dir"]),
        output_root=Path(job['output_root']) if job.get('output_root') else None,
        seed=int(job["seed"]),
        controller_factory_provider=provider,
    )
    return {"penetration": job["penetration"], "seed": job["seed"], "comparison": comparison}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT, help="Explicit storage root; output must be new and below it")
    parser.add_argument("--curriculum-config", type=Path, default=Path("configs/historical_v348.yaml"))
    parser.add_argument("--penetrations", type=float, nargs="+", default=[0.1, 0.2, 0.4, 0.6, 0.8, 1.0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 73])
    parser.add_argument("--gap-config", type=Path, help="YAML mapping of ConflictGapConfig overrides")
    parser.add_argument("--supervisor", type=Path, help="YAML spec of the slow-loop supervisor")
    parser.add_argument("--arbiter", type=Path, help="YAML spec of the event-triggered order arbiter")
    parser.add_argument("--target-flow", type=float, help="Override vehicles/h (research matrix)")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--isolate-episodes", action="store_true", help="Fresh spawned worker per paired episode; preserve historical default otherwise")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if not output.is_relative_to(args.output_root.resolve()) or output == args.output_root.resolve():
        parser.error("output must stay below the explicitly configured storage root")
    if output.exists() and any(output.iterdir()):
        parser.error("output directory must be new")
    output.mkdir(parents=True, exist_ok=True)
    matrix = _matrix_module()
    curriculum = matrix._load_curriculum((ROOT / args.curriculum_config).resolve())
    if args.target_flow is not None:
        curriculum["episode"]["target_vehicles_per_hour"] = float(args.target_flow)
        curriculum["episode"]["traffic_level"] = f"flow{int(args.target_flow)}"
    gap_raw = (
        yaml.safe_load(args.gap_config.read_text(encoding="utf-8")) if args.gap_config else {}
    ) or {}
    ConflictGapConfig.from_mapping(gap_raw)
    supervisor_raw = (
        yaml.safe_load(args.supervisor.read_text(encoding="utf-8")) if args.supervisor else None
    )
    arbiter_raw = (
        yaml.safe_load(args.arbiter.read_text(encoding="utf-8")) if args.arbiter else None
    )
    (output / "run_spec.json").write_text(
        json.dumps(
            {
                "curriculum_config": str(args.curriculum_config),
                "target_vehicles_per_hour": curriculum["episode"]["target_vehicles_per_hour"],
                "gap_config": {**ConflictGapConfig().__dict__, **gap_raw},
                "supervisor": supervisor_raw,
                "arbiter": arbiter_raw,
                "penetrations": args.penetrations,
                "seeds": args.seeds,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    jobs = []
    for penetration in args.penetrations:
        base_path = matrix._write_base(
            curriculum,
            output / "paired_bases" / f"penetration_{int(round(100 * penetration)):03d}.yaml",
            penetration=float(penetration),
        )
        for seed in args.seeds:
            jobs.append(
                {
                    "penetration": float(penetration),
                    "seed": int(seed),
                    "base_path": str(base_path),
                    "pair_dir": str(
                        output / f"penetration_{int(round(100 * penetration)):03d}" / f"seed_{seed}"
                    ),
                    "gap_config": gap_raw,
                    "output_root": str(args.output_root.resolve()),
                    "supervisor": supervisor_raw,
                    "arbiter": arbiter_raw,
                }
            )
    results = []
    failures = []
    isolation=dict(mp_context=multiprocessing.get_context('spawn'),max_tasks_per_child=1) if args.isolate_episodes else {}
    with ProcessPoolExecutor(max_workers=max(1, args.workers),**isolation) as pool:
        futures = {pool.submit(_run_pair, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # keep the failure visible, never drop silently
                failures.append({"job": job, "error": repr(exc)})
                print(f"FAILED pen={job['penetration']} seed={job['seed']}: {exc!r}", flush=True)
                continue
            results.append(result)
            icv = result["comparison"]["paired_delta"]["icv"]
            print(
                f"pair pen={job['penetration']:.0%} seed={job['seed']}: "
                f"icv dW={icv['mean_waiting_time_delta_seconds']:.3f} "
                f"dTL={icv['mean_time_loss_delta_seconds']:.3f}",
                flush=True,
            )
    results.sort(key=lambda r: (r["penetration"], r["seed"]))
    comparisons = [r["comparison"] for r in results]
    aggregate = aggregate_paired_matrix(comparisons) if comparisons else {}
    summary = summarize(output, results)
    payload = {
        "schema_version": "conflict_gap_paired_matrix_v1",
        "expected_pair_count": len(jobs),
        "completed_pair_count": len(results),
        "pair_count_complete": len(results) == len(jobs) and not failures,
        "failures": failures,
        "aggregate": aggregate,
        "summary": summary,
    }
    (output / "paired_matrix_report.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0 if not failures else 1


def summarize(output: Path, results: list[dict[str, Any]]) -> dict[str, Any]:
    """Vehicle-weighted ICV/HDV deltas, original tail gate and per-pair gates."""

    scenes = []
    totals = {"ICV": [], "HDV": []}
    for result in results:
        comparison = result["comparison"]
        pair_dir = Path(comparison["controlled_episode_summary"]).parent.parent
        rows = list(csv.DictReader((pair_dir / "paired_vehicle_deltas.csv").open(encoding="utf-8")))
        for row in rows:
            totals.setdefault(row["vehicle_type"], []).append(row)
        icv = [r for r in rows if r["vehicle_type"] == "ICV"]
        tails = [
            r for r in icv
            if float(r["waiting_time_delta"]) > ORIGINAL_WAIT_GATE_S
            or float(r["time_loss_delta"]) > ORIGINAL_TIME_LOSS_GATE_S
        ]
        gates = comparison["supervision_gates"]
        scenes.append(
            {
                "scene": f"p{int(round(100 * result['penetration'])):03d}/s{result['seed']}",
                "icv_count": len(icv),
                "icv_tail_count": len(tails),
                "icv_max_wait_regression": max((float(r["waiting_time_delta"]) for r in icv), default=0.0),
                "icv_max_time_loss_regression": max((float(r["time_loss_delta"]) for r in icv), default=0.0),
                "icv_mean_wait_delta": comparison["paired_delta"]["icv"]["mean_waiting_time_delta_seconds"],
                "icv_mean_time_loss_delta": comparison["paired_delta"]["icv"]["mean_time_loss_delta_seconds"],
                "hdv_mean_wait_delta": comparison["paired_delta"]["hdv"].get("mean_waiting_time_delta_seconds"),
                "hdv_mean_time_loss_delta": comparison["paired_delta"]["hdv"].get("mean_time_loss_delta_seconds"),
                "safety_delta": comparison["safety_delta"],
                "failed_gates": sorted(k for k, v in gates.items() if not v),
                "eligible": comparison.get("eligible_for_aggregate"),
            }
        )

    def weighted(rows: list[dict[str, str]], key: str) -> float:
        return sum(float(r[key]) for r in rows) / len(rows) if rows else math.nan

    icv_rows = totals["ICV"]
    hdv_rows = totals["HDV"]
    return {
        "pair_count": len(results),
        "icv_vehicles": len(icv_rows),
        "hdv_vehicles": len(hdv_rows),
        "icv_mean_wait_delta": weighted(icv_rows, "waiting_time_delta"),
        "icv_mean_time_loss_delta": weighted(icv_rows, "time_loss_delta"),
        "icv_native_mean_wait": weighted(icv_rows, "native_waiting_time"),
        "icv_native_mean_time_loss": weighted(icv_rows, "native_time_loss"),
        "hdv_mean_wait_delta": weighted(hdv_rows, "waiting_time_delta"),
        "hdv_mean_time_loss_delta": weighted(hdv_rows, "time_loss_delta"),
        "icv_tail_count_original_gate": sum(
            1 for r in icv_rows
            if float(r["waiting_time_delta"]) > ORIGINAL_WAIT_GATE_S
            or float(r["time_loss_delta"]) > ORIGINAL_TIME_LOSS_GATE_S
        ),
        "icv_max_wait_regression": max((float(r["waiting_time_delta"]) for r in icv_rows), default=0.0),
        "icv_max_time_loss_regression": max((float(r["time_loss_delta"]) for r in icv_rows), default=0.0),
        "hdv_max_time_loss_regression": max((float(r["time_loss_delta"]) for r in hdv_rows), default=0.0),
        "pairs_passing_all_gates": sum(1 for s in scenes if not s["failed_gates"]),
        "scenes": scenes,
    }


if __name__ == "__main__":
    raise SystemExit(main())
