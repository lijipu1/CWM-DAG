#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines.rule_episode_runner import load_rule_config
from src.control.runtime_backends import build_online_runtime, junction_center
from src.evaluation.rule_baseline_gui import (
    CONTROLLED_ICV_COLOR,
    HDV_COLOR,
    ICV_COLOR,
    prepare_gui_scenario,
    run_rule_baseline_traci_episode,
    scenario_label,
)
from src.network.metadata import write_json


ONLINE_GATE = ROOT / "outputs/hierarchical_dreamer/online_canary_v2_20260810/online_activation_gate.json"
ROAD_REPLAY = ROOT / "outputs/hierarchical_dreamer/roadside_replay_v2/manifest.json"
ROAD_WM = ROOT / "outputs/hierarchical_dreamer/roadside_world_model_v2_approved_20260810"
VEHICLE_WM = ROOT / "outputs/vehicle_dreamer/world_model_full_offline/best_checkpoint"
DIFFUSION = ROOT / "outputs/hierarchical_dreamer/roadside_diffusion_v2_causal_final_approved_20260810"
ROAD_ACTOR = ROOT / "outputs/hierarchical_dreamer/roadside_actor_v2_causal_final_approved_20260810"
VEHICLE_ACTOR = ROOT / "outputs/vehicle_dreamer/roadside_conditioned_d7_20260810/best_checkpoint"
DEFAULT_OUTPUT = Path("outputs/hierarchical_dreamer/gui_online_demo_20260811")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize the hard-gated hierarchical Dreamer controller in SUMO-GUI."
    )
    parser.add_argument("--traffic", choices=("low", "medium", "high"), default="medium")
    parser.add_argument("--icv-penetration", type=float, choices=(0.3, 0.5, 0.8), default=0.5)
    parser.add_argument("--seed", type=int, choices=(7, 13, 21, 42), default=42)
    parser.add_argument("--duration", type=float, default=300.0)
    parser.add_argument("--gui-delay-ms", type=int, default=100)
    parser.add_argument("--status-interval", type=float, default=2.0)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--no-print-status", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.duration <= 0.0 or args.gui_delay_ms < 0:
        raise ValueError("duration must be positive and gui-delay-ms must be non-negative")

    output_root = args.output_root if args.output_root.is_absolute() else ROOT / args.output_root
    scenario_dir = output_root.resolve() / scenario_label(
        args.traffic, args.icv_penetration, args.seed
    )
    prepared = prepare_gui_scenario(
        project_root=ROOT,
        traffic=args.traffic,
        icv_penetration=args.icv_penetration,
        seed=args.seed,
        output_dir=scenario_dir,
    )
    config = prepared["config"]
    metadata = {
        "movement_map": _read_json(ROOT / "data/metadata/movement_map.json"),
        "conflict_matrix": _read_json(
            ROOT / "data/metadata/junction_82_conflict_matrix.json"
        ),
        "phase_library": _read_json(
            ROOT / "data/metadata/junction_82_phase_library.json"
        ),
    }
    online_gate = _read_json(ONLINE_GATE)
    if not bool(online_gate.get("ready_for_online_control")):
        raise RuntimeError(f"Reviewed online activation gate is not ready: {ONLINE_GATE}")

    rule_config = load_rule_config(ROOT / "configs/rule_baseline_formal.yaml", config)
    runtime = build_online_runtime(
        online_gate=online_gate,
        output_dir=scenario_dir / "runtime",
        movement_map=metadata["movement_map"],
        conflict_matrix=metadata["conflict_matrix"],
        phase_library=metadata["phase_library"],
        rule_config=rule_config,
        traffic_level=args.traffic,
        icv_penetration=args.icv_penetration,
        junction_center_xy=junction_center(config.path("net_file"), config.junction_id),
        roadside_replay_manifest=ROAD_REPLAY,
        roadside_world_model_checkpoint=ROAD_WM,
        vehicle_world_model_checkpoint=VEHICLE_WM,
        diffusion_checkpoint=DIFFUSION,
        roadside_actor_checkpoint=ROAD_ACTOR,
        vehicle_actor_checkpoint=VEHICLE_ACTOR,
        seed=args.seed,
    )

    print(
        "SUMO color legend: "
        f"ICV green={ICV_COLOR}, model/roadside controlled ICV yellow={CONTROLLED_ICV_COLOR}, "
        f"HDV gray={HDV_COLOR}",
        flush=True,
    )
    summary = run_rule_baseline_traci_episode(
        project_root=ROOT,
        config=config,
        duration=args.duration,
        gui=not args.headless,
        gui_delay_ms=args.gui_delay_ms,
        output_dir=scenario_dir,
        print_status=not args.no_print_status,
        status_interval=args.status_interval,
        hierarchical_runtime=runtime,
        visualize_hierarchical_control=True,
    )
    summary["dreamer_phase_execution_count"] = _dreamer_phase_count(
        scenario_dir / "phase_decisions.csv"
    )
    summary["online_runtime_audit"] = runtime.overlay.audit()
    summary["visual_color_legend"] = {
        "icv_native_or_uncontrolled_green": list(ICV_COLOR),
        "icv_dreamer_or_roadside_controlled_yellow": list(CONTROLLED_ICV_COLOR),
        "hdv_gray": list(HDV_COLOR),
    }
    result = {
        "schema_version": "hierarchical_online_gui_demo_v1",
        "scenario_preparation": prepared["manifest"],
        "summary": summary,
    }
    write_json(scenario_dir / "hierarchical_gui_result.json", result)
    print(
        "Hierarchical GUI demo completed: "
        f"dreamer_phase={summary['dreamer_phase_execution_count']} "
        f"dreamer_motion={summary.get('dreamer_motion_call_count', 0)} "
        f"collision={summary.get('collision_count', 0)} "
        f"deadlock={summary.get('deadlock_count', 0)} "
        f"output={scenario_dir}",
        flush=True,
    )
    return 0


def _dreamer_phase_count(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open(encoding="utf-8", newline="") as handle:
        return sum(
            str(row.get("selection_reason", "")).startswith("dreamerv3")
            for row in csv.DictReader(handle)
        )


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    raise SystemExit(main())
