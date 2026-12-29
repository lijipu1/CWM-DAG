#!/usr/bin/env python3
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines.rule_episode_runner import load_rule_config  # noqa: E402
from src.control.runtime_backends import (  # noqa: E402
    build_online_runtime,
    junction_center,
)
from src.evaluation.rule_baseline_gui import (  # noqa: E402
    run_rule_baseline_traci_episode,
)
from src.traffic.config import load_traffic_config  # noqa: E402


DEFAULT_CONFIG = Path("configs/curriculum/stage_3_fixed_10.yaml")
ONLINE_GATE = Path(
    "outputs/hierarchical_dreamer/"
    "reservation_online_paired_canary_v15_continuous_slot_tracking_20ep_20260811/"
    "online_activation_gate.json"
)
ROAD_REPLAY = Path("outputs/hierarchical_dreamer/roadside_replay_v2/manifest.json")
ROAD_WORLD_MODEL = Path(
    "outputs/hierarchical_dreamer/roadside_world_model_v2_approved_20260810"
)
VEHICLE_WORLD_MODEL = Path(
    "outputs/vehicle_dreamer/world_model_full_offline/best_checkpoint"
)
PHASE_DIFFUSION = Path(
    "outputs/hierarchical_dreamer/"
    "roadside_diffusion_v2_causal_final_approved_20260810"
)
PHASE_ACTOR = Path(
    "outputs/hierarchical_dreamer/"
    "roadside_actor_v2_causal_final_approved_20260810"
)
VEHICLE_ACTOR = Path(
    "outputs/vehicle_dreamer/roadside_conditioned_d7_20260810/best_checkpoint"
)
RESERVATION_DIFFUSION = Path(
    "outputs/hierarchical_dreamer/"
    "reservation_diffusion_v4_agent_windows23_critical4m_approved_20260811"
)
RESERVATION_ACTOR = Path(
    "outputs/hierarchical_dreamer/"
    "reservation_actor_counterfactual_v3_approved_20260811"
)


def main() -> int:
    args = parse_args()
    output_dir = (PROJECT_ROOT / args.output_dir).resolve()
    config = _prepare_visual_config(
        (PROJECT_ROOT / args.config).resolve(), output_dir
    )
    metadata = {
        name: _json(PROJECT_ROOT / path)
        for name, path in {
            "movement_map": "data/metadata/movement_map.json",
            "conflict_matrix": "data/metadata/junction_82_conflict_matrix.json",
            "phase_library": "data/metadata/junction_82_phase_library.json",
        }.items()
    }
    online_gate = _json(PROJECT_ROOT / ONLINE_GATE)
    rule_config = load_rule_config(
        PROJECT_ROOT / "configs/rule_baseline_reservation.yaml", config
    )
    runtime = build_online_runtime(
        online_gate=online_gate,
        output_dir=output_dir / "runtime",
        movement_map=metadata["movement_map"],
        conflict_matrix=metadata["conflict_matrix"],
        phase_library=metadata["phase_library"],
        rule_config=rule_config,
        traffic_level=str(config.raw["traffic_level"]),
        icv_penetration=float(config.raw["icv_penetration"]),
        junction_center_xy=junction_center(
            config.path("net_file"), config.junction_id
        ),
        roadside_replay_manifest=PROJECT_ROOT / ROAD_REPLAY,
        roadside_world_model_checkpoint=PROJECT_ROOT / ROAD_WORLD_MODEL,
        vehicle_world_model_checkpoint=PROJECT_ROOT / VEHICLE_WORLD_MODEL,
        diffusion_checkpoint=PROJECT_ROOT / PHASE_DIFFUSION,
        roadside_actor_checkpoint=PROJECT_ROOT / PHASE_ACTOR,
        vehicle_actor_checkpoint=PROJECT_ROOT / VEHICLE_ACTOR,
        reservation_diffusion_checkpoint=(
            PROJECT_ROOT / RESERVATION_DIFFUSION
        ),
        reservation_actor_checkpoint=PROJECT_ROOT / RESERVATION_ACTOR,
        seed=config.seed,
    )

    print(
        "SUMO visualization legend: HDV=gray, ICV=green, "
        "active roadside grant=yellow, active conflicting HDV=red"
    )
    print(
        "Scenario: "
        f"flow={config.raw['target_vehicles_per_hour']} veh/h, "
        f"fixed ICV penetration={config.raw['icv_penetration']:.0%}, "
        f"seed={config.seed}, control radius=50 m"
    )
    summary = run_rule_baseline_traci_episode(
        project_root=PROJECT_ROOT,
        config=config,
        duration=args.duration,
        gui=True,
        gui_delay_ms=args.gui_delay_ms,
        output_dir=output_dir,
        print_status=not args.no_print_status,
        status_interval=args.status_interval,
        sumo_binary=args.sumo_binary,
        hierarchical_runtime=runtime,
        visualize_hierarchical_control=True,
        wall_step_delay_ms=args.wall_step_delay_ms,
    )
    summary["online_runtime_audit"] = runtime.audit()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize the current fixed-penetration roadside-control scenario in SUMO-GUI."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "outputs/visual_demo/"
            "current_stage3_reservation_dreamer_10pct_seed7"
        ),
    )
    parser.add_argument("--duration", type=float, default=240.0)
    parser.add_argument("--gui-delay-ms", type=int, default=80)
    parser.add_argument("--wall-step-delay-ms", type=int, default=0)
    parser.add_argument("--status-interval", type=float, default=2.0)
    parser.add_argument("--no-print-status", action="store_true")
    parser.add_argument(
        "--sumo-binary",
        type=Path,
        default=Path(
            "/home/pc/anaconda3/envs/hdv-dreamer311/bin/sumo-gui"
        ),
    )
    return parser.parse_args()


def _prepare_visual_config(config_path: Path, output_dir: Path):
    source = load_traffic_config(config_path, PROJECT_ROOT)
    output_dir.mkdir(parents=True, exist_ok=True)
    route_path = output_dir / "traffic.rou.xml"
    generation_path = output_dir / "traffic_generation_summary.json"
    shutil.copy2(source.path("route_file"), route_path)
    shutil.copy2(source.path("generation_summary"), generation_path)
    raw = deepcopy(source.raw)
    raw["run_type"] = "stage3_reservation_dreamer_gui_visualization"
    raw["rule_baseline"] = {
        "config_file": "configs/rule_baseline_reservation.yaml"
    }
    raw["paths"] = dict(raw["paths"])
    raw["paths"].update(
        {
            "route_file": str(route_path.relative_to(PROJECT_ROOT)),
            "generation_summary": str(
                generation_path.relative_to(PROJECT_ROOT)
            ),
            "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        }
    )
    visual_path = output_dir / "gui_effective_input.yaml"
    visual_path.write_text(
        yaml.safe_dump(raw, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return load_traffic_config(visual_path, PROJECT_ROOT)


def _json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


if __name__ == "__main__":
    raise SystemExit(main())
