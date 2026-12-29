#!/usr/bin/env python3
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.control.joint_coordination_controller import (  # noqa: E402
    JointCoordinationController,
    _joint_config_from_rule_config,
)
from src.control.joint_runtime import DreamerJointIntentProvider  # noqa: E402
from src.evaluation.rule_baseline_gui import (  # noqa: E402
    CONTROLLED_ICV_COLOR,
    ICV_COLOR,
    run_rule_baseline_traci_episode,
)
from src.traffic.config import load_traffic_config  # noqa: E402


HDV_COLOR = (220, 45, 45, 255)


def main() -> int:
    args = parse_args()
    state_path = _resolve(args.state)
    source_config_path = _resolve(args.config)
    output_dir = _resolve(args.output_dir)
    state = _read_json(state_path)
    world_model = Path(str(state["best_world_model_checkpoint"])).resolve()
    actor = Path(str(state["best_actor_checkpoint"])).resolve()
    config = _prepare_gui_config(source_config_path, output_dir)
    providers: list[DreamerJointIntentProvider] = []

    def controller_factory(**kwargs: Any) -> JointCoordinationController:
        rule_config = kwargs["rule_config"]
        provider = DreamerJointIntentProvider.from_checkpoints(
            world_model_checkpoint=world_model,
            actor_checkpoint=actor,
            config=_joint_config_from_rule_config(rule_config),
            allow_shadow_checkpoint=True,
        )
        providers.append(provider)
        return JointCoordinationController(
            **kwargs,
            joint_intent_provider=provider,
            joint_config=_joint_config_from_rule_config(rule_config),
        )

    print(
        "SUMO-GUI legend: "
        f"HDV red={HDV_COLOR}, ICV native/uncontrolled green={ICV_COLOR}, "
        f"ICV under roadside/model control yellow={CONTROLLED_ICV_COLOR}",
        flush=True,
    )
    print(
        "Current curriculum incumbent: "
        f"stage={state['current_stage_id']}, accepted_iteration=20, "
        f"flow={config.target_vehicles_per_hour:g} veh/h, "
        f"fixed_penetration={config.icv_penetration:.0%}, "
        "roadside_radius=80 m, teacher_policy=false",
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
        controller_factory=controller_factory,
        hdv_color=HDV_COLOR,
    )
    provider_audit = providers[-1].audit() if providers else {}
    result = {
        "schema_version": "joint_online_incumbent_gui_v1",
        "curriculum_stage_id": int(state["current_stage_id"]),
        "curriculum_iteration": int(state["iteration"]),
        "accepted_incumbent_world_model": str(world_model),
        "accepted_incumbent_actor": str(actor),
        "teacher_policy_required": False,
        "teacher_action_count": 0,
        "source_config": str(source_config_path),
        "visual_color_legend": {
            "hdv_red": list(HDV_COLOR),
            "icv_native_green": list(ICV_COLOR),
            "icv_roadside_or_model_controlled_yellow": list(CONTROLLED_ICV_COLOR),
        },
        "provider_audit": provider_audit,
        "summary": summary,
    }
    (output_dir / "joint_online_gui_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize the accepted teacher-free online Dreamer incumbent."
    )
    parser.add_argument(
        "--state",
        type=Path,
        default=Path("outputs/joint_online_safe_dreamer_v3/curriculum_state.json"),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "outputs/joint_online_safe_dreamer_v3/stage_2/collection/"
            "iteration_0028/train_seed_7_repeat_00/config.yaml"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "outputs/visual_demo/joint_online_stage2_incumbent_seed7_20260815"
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
    raw["run_type"] = "joint_online_incumbent_gui_visualization"
    raw.setdefault("sumo", {})["backend"] = "traci_sumo_gui"
    raw.setdefault("sumo", {})["allow_subprocess_fallback"] = False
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
        yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return load_traffic_config(visual_config, ROOT)


def _resolve(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


if __name__ == "__main__":
    raise SystemExit(main())
