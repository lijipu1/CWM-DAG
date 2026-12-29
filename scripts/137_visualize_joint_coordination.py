#!/usr/bin/env python3
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys

import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.control.joint_coordination_controller import (  # noqa: E402
    JointCoordinationController,
)
from src.control.efss_residual import V26_CONTROL_SEMANTICS  # noqa: E402
from src.evaluation.rule_baseline_gui import (  # noqa: E402
    CONTROLLED_ICV_COLOR,
    ICV_COLOR,
    run_rule_baseline_traci_episode,
)
from src.traffic.config import load_traffic_config  # noqa: E402


BACKGROUND_HDV_COLOR = (220, 45, 45, 255)
DEFAULT_CONFIG = Path(
    "outputs/joint_coordination_v2/"
    "teacher_acceptance_risk_v2_dev_fix12_seeds29_53_61/"
    "seed_61/joint_teacher_config.yaml"
)
DEFAULT_OUTPUT = Path(
    "outputs/joint_coordination_v2/gui/"
    "current_teacher_fix12_p080_seed61"
)


def main() -> int:
    args = parse_args()
    config_path = _resolve(args.config)
    output_dir = _resolve(args.output_dir)
    config = _prepare_gui_config(config_path, output_dir)
    print(
        "SUMO-GUI current joint-control legend: "
        f"HDV red={BACKGROUND_HDV_COLOR}, "
        f"uncontrolled/native ICV green={ICV_COLOR}, "
        f"roadside-controlled ICV yellow={CONTROLLED_ICV_COLOR}",
        flush=True,
    )
    print(
        "Scenario: "
        f"flow={config.raw['target_vehicles_per_hour']} veh/h, "
        f"fixed ICV penetration={float(config.raw['icv_penetration']):.0%}, "
        f"seed={config.seed}, roadside perception radius="
        f"{_control_zone_distance(config.raw):g} m, "
        "controller=v36 EFSS-residual ST-Graph invariant-precedence transaction",
        flush=True,
    )
    summary = run_rule_baseline_traci_episode(
        project_root=ROOT,
        config=config,
        duration=args.duration,
        gui=True,
        gui_delay_ms=args.gui_delay_ms,
        output_dir=output_dir,
        print_status=not args.no_print_status,
        status_interval=args.status_interval,
        sumo_binary=args.sumo_binary,
        visualize_hierarchical_control=True,
        wall_step_delay_ms=args.wall_step_delay_ms,
        controller_factory=JointCoordinationController,
        hdv_color=BACKGROUND_HDV_COLOR,
    )
    result = {
        "schema_version": "joint_coordination_gui_visualization_v1",
        "source_config": str(config_path),
        "output_dir": str(output_dir),
        "visual_color_legend": {
            "background_hdv_red": list(BACKGROUND_HDV_COLOR),
            "native_or_uncontrolled_icv_green": list(ICV_COLOR),
            "roadside_controlled_icv_yellow": list(CONTROLLED_ICV_COLOR),
        },
        "summary": summary,
    }
    (output_dir / "joint_gui_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize the current joint spatiotemporal controller in SUMO-GUI."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--duration", type=float, default=360.0)
    parser.add_argument("--gui-delay-ms", type=int, default=100)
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
    args = parser.parse_args()
    if (
        args.duration <= 0.0
        or args.gui_delay_ms < 0
        or args.wall_step_delay_ms < 0
        or args.status_interval <= 0.0
    ):
        raise ValueError("Visualization timing values are invalid.")
    return args


def _prepare_gui_config(config_path: Path, output_dir: Path):
    source = load_traffic_config(config_path, ROOT)
    output_dir.mkdir(parents=True, exist_ok=True)
    route_path = output_dir / "traffic.rou.xml"
    generation_path = output_dir / "traffic_generation_summary.json"
    shutil.copy2(source.path("route_file"), route_path)
    shutil.copy2(source.path("generation_summary"), generation_path)
    raw = deepcopy(source.raw)
    raw["run_type"] = "joint_coordination_gui_visualization"
    raw.setdefault("sumo", {})["backend"] = "traci_sumo_gui"
    raw.setdefault("sumo", {})["allow_subprocess_fallback"] = False
    coordination = (
        raw.setdefault("rule_baseline", {})
        .setdefault("overrides", {})
        .setdefault("coordination", {})
    )
    coordination["joint_control_semantics"] = V26_CONTROL_SEMANTICS
    raw["paths"] = dict(raw["paths"])
    raw["paths"].update(
        {
            "route_file": str(route_path.relative_to(ROOT)),
            "generation_summary": str(generation_path.relative_to(ROOT)),
            "output_dir": str(output_dir.relative_to(ROOT)),
        }
    )
    visual_config = output_dir / "gui_effective_input.yaml"
    visual_config.write_text(
        yaml.safe_dump(raw, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return load_traffic_config(visual_config, ROOT)


def _control_zone_distance(raw: dict) -> float:
    overrides = raw.get("rule_baseline", {}).get("overrides", {})
    return float(
        overrides.get("request", {}).get(
            "control_zone_distance",
            overrides.get("coordination", {}).get("control_zone_distance", 0.0),
        )
    )


def _resolve(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


if __name__ == "__main__":
    raise SystemExit(main())
