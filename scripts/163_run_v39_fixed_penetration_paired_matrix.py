#!/usr/bin/env python3
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping

import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.roadside.v39_replay import V39ReplayConfig  # noqa: E402
from src.control.v39_contract import V39_CONTROL_SEMANTICS  # noqa: E402
from src.control.v39_dreamer_runtime import V39DreamerPolicyBackend  # noqa: E402
from src.control.v39_model_driven_controller import (  # noqa: E402
    V39EFSSBaselinePolicyBackend,
    V39ModelDrivenController,
)
from src.control.v39_optional_runtime import (  # noqa: E402
    build_v39_optional_providers,
)
from src.control.joint_coordination_controller import _joint_junction_center  # noqa: E402
from src.evaluation.paired_penetration import (  # noqa: E402
    aggregate_paired_matrix,
    run_paired_penetration_episode,
)
from src.training.v39_supervision import (  # noqa: E402
    aggregate_v39_evaluation,
    stage_acceptance,
)


CURRICULUM_SCHEMA = "v39_model_driven_curriculum_stage_v1"
DEFAULT_CURRICULUM = Path("configs/curriculum/v39_stage_4_flow800_10.yaml")
DEFAULT_WORLD_MODEL = Path(
    "outputs/joint_online_safe_dreamer_v39/stage_3_v12_sumo_execution_v6/"
    "iteration_0000/world_model/best_checkpoint"
)
DEFAULT_ACTOR = Path(
    "outputs/joint_online_safe_dreamer_v39/stage_3_v12_sumo_execution_v6/"
    "iteration_0000/actor/best_checkpoint"
)
PENETRATIONS = (0.1, 0.2, 0.4, 0.6, 0.8, 1.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run exact-route SUMO-native versus v39 model-driven control pairs."
        )
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--curriculum-config", type=Path, default=DEFAULT_CURRICULUM)
    parser.add_argument("--world-model", type=Path, default=DEFAULT_WORLD_MODEL)
    parser.add_argument("--actor", type=Path, default=DEFAULT_ACTOR)
    parser.add_argument(
        "--penetrations", type=float, nargs="*", default=list(PENETRATIONS)
    )
    parser.add_argument("--seeds", type=int, nargs="*", default=[7, 13, 21, 42])
    parser.add_argument("--episode-seconds", type=float)
    parser.add_argument(
        "--efss-baseline",
        action="store_true",
        help=(
            "Keep the complete v39 deterministic safety stack but replace the "
            "Dreamer residual with a zero-residual EFSS policy."
        ),
    )
    parser.add_argument(
        "--control-zone-distance-m",
        type=float,
        help=(
            "Evaluation-only roadside perception distance override. The value "
            "is applied consistently to request admission and HDV safety preview."
        ),
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.penetrations or not set(args.penetrations) <= set(PENETRATIONS):
        raise ValueError("v39 penetrations must use 10/20/40/60/80/100 percent.")
    if len(set(args.penetrations)) != len(args.penetrations):
        raise ValueError("Duplicate penetration values are not allowed.")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("v39 paired seeds must be non-empty and unique.")
    if args.episode_seconds is not None and args.episode_seconds <= 0.0:
        raise ValueError("Episode duration override must be positive.")
    if args.control_zone_distance_m is not None and (
        not math.isfinite(args.control_zone_distance_m)
        or args.control_zone_distance_m <= 0.0
    ):
        raise ValueError("Control-zone distance override must be positive and finite.")
    return args


def main() -> int:
    args = parse_args()
    output = _resolve(args.output)
    if not output.is_relative_to(ROOT):
        raise ValueError("Output must remain inside the project root.")
    output.mkdir(parents=True, exist_ok=True)
    curriculum = _load_curriculum(_resolve(args.curriculum_config))
    if args.control_zone_distance_m is not None:
        curriculum = deepcopy(curriculum)
        coordination = dict(curriculum.get("coordination", {}))
        coordination["control_zone_distance_m"] = float(args.control_zone_distance_m)
        curriculum["coordination"] = coordination
    world_model = _resolve(args.world_model)
    actor = _resolve(args.actor)
    if not args.efss_baseline and (not world_model.is_dir() or not actor.is_dir()):
        raise FileNotFoundError("v39 paired evaluation checkpoint is missing.")
    stage_id = int(curriculum["stage_id"])
    target_flow = float(curriculum["episode"]["target_vehicles_per_hour"])
    provider = _controller_provider(
        world_model=world_model,
        actor=actor,
        stage_id=stage_id,
        target_flow=target_flow,
        efss_baseline=bool(args.efss_baseline),
    )
    comparisons: list[dict[str, Any]] = []
    total = len(args.penetrations) * len(args.seeds)
    completed = 0
    for penetration in args.penetrations:
        base_path = _write_base(
            curriculum,
            output
            / "paired_bases"
            / f"penetration_{int(round(100 * penetration)):03d}.yaml",
            penetration=float(penetration),
            control_zone_distance_m=args.control_zone_distance_m,
        )
        for seed in args.seeds:
            completed += 1
            pair_dir = (
                output
                / f"penetration_{int(round(100 * penetration)):03d}"
                / f"seed_{seed}"
            )
            comparison_path = pair_dir / "paired_comparison.json"
            reusable = (
                _read_json(comparison_path)
                if args.resume and comparison_path.is_file()
                else None
            )
            # Resume only complete, contract-eligible pairs. A censored pair
            # must be rerun after supervision fixes instead of being silently
            # carried into a new aggregate report.
            comparison = (
                reusable
                if reusable is not None
                and bool(reusable.get("eligible_for_aggregate", False))
                else run_paired_penetration_episode(
                    project_root=ROOT,
                    base_config_path=base_path,
                    output_dir=pair_dir,
                    seed=int(seed),
                    controller_factory_provider=provider,
                    episode_seconds=args.episode_seconds,
                )
            )
            comparisons.append(comparison)
            icv = comparison["paired_delta"]["icv"]
            print(
                f"v39 pair {completed}/{total} pen={penetration:.0%} seed={seed}: "
                f"icv_wait_delta={icv['mean_waiting_time_delta_seconds']:.3f}s "
                f"icv_time_loss_delta={icv['mean_time_loss_delta_seconds']:.3f}s "
                f"no_regression={comparison['no_regression_passed']}",
                flush=True,
            )
            _write_report(
                output,
                comparisons,
                expected_pair_count=total,
                curriculum=curriculum,
                world_model=world_model,
                actor=actor,
                policy_condition=(
                    "deterministic_efss_zero_residual"
                    if args.efss_baseline
                    else "dreamer_residual"
                ),
            )
    aggregate = aggregate_paired_matrix(comparisons)
    print(json.dumps(aggregate, indent=2, sort_keys=True))
    return 0


def _controller_provider(
    *,
    world_model: Path,
    actor: Path,
    stage_id: int,
    target_flow: float,
    efss_baseline: bool = False,
):
    def provider(
        _runtime_dir: Path,
        penetration: float,
        seed: int,
        _config_path: Path,
    ):
        policy = (
            V39EFSSBaselinePolicyBackend()
            if efss_baseline
            else V39DreamerPolicyBackend(
                world_model_checkpoint=world_model,
                actor_checkpoint=actor,
                exploration_standard_deviation=0.0,
                seed=seed,
                allow_development_checkpoints=True,
                allow_compatible_control_transfer=True,
            )
        )
        replay_config = V39ReplayConfig(
            seed=seed,
            scenario_id=(
                f"v39_paired_stage{stage_id}_p{int(round(100 * penetration)):03d}"
            ),
            curriculum_stage_id=stage_id,
            icv_penetration=penetration,
            target_vehicles_per_hour=target_flow,
        )

        def controller_factory(**kwargs: Any) -> V39ModelDrivenController:
            vlm_provider, diffusion_provider = build_v39_optional_providers(
                coordination=kwargs["rule_config"].get("coordination", {}),
                output_dir=_runtime_dir / "system2",
                project_root=ROOT,
                policy_backend=policy,
                movement_map=kwargs["movement_map"],
                conflict_matrix=kwargs["conflict_matrix"],
                phase_library=kwargs["phase_library"],
                junction_center=_joint_junction_center(kwargs["movement_map"]),
            )
            return V39ModelDrivenController(
                **kwargs,
                policy_backend=policy,
                replay_config=replay_config,
                vlm_guidance_provider=vlm_provider,
                diffusion_risk_provider=diffusion_provider,
            )

        return controller_factory

    return provider


def _load_curriculum(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != CURRICULUM_SCHEMA:
        raise ValueError("Unsupported v39 curriculum config.")
    return value


def _write_base(
    curriculum: Mapping[str, Any],
    path: Path,
    *,
    penetration: float,
    control_zone_distance_m: float | None = None,
) -> Path:
    raw = deepcopy(dict(curriculum["episode"]))
    stage_coordination = curriculum.get("coordination", {})
    if not isinstance(stage_coordination, Mapping):
        raise ValueError("v39 curriculum coordination overrides must be a mapping.")
    coordination_overrides = deepcopy(dict(stage_coordination))
    configured_control_zone_distance = coordination_overrides.pop(
        "control_zone_distance_m", 100.0
    )
    control_zone_distance = float(
        configured_control_zone_distance
        if control_zone_distance_m is None
        else control_zone_distance_m
    )
    if not math.isfinite(control_zone_distance) or control_zone_distance <= 0.0:
        raise ValueError("v39 control-zone distance must be positive and finite.")
    coordination_overrides["joint_control_semantics"] = V39_CONTROL_SEMANTICS
    coordination_overrides["joint_residual_maximum_slot_delay_seconds"] = 8.0
    coordination_overrides["joint_maximum_controlled_icvs"] = 32
    coordination_overrides.setdefault("planning_horizon_seconds", 30.0)
    coordination_overrides.setdefault("joint_diffusion_mode", "disabled")
    coordination_overrides.setdefault("joint_stopline_release_distance_m", 5.0)
    coordination_overrides.setdefault("joint_required_stop_staging_buffer_m", 0.5)
    coordination_overrides.setdefault(
        "joint_conflict_profile_minimum_hdv_pet_seconds", 2.7
    )
    coordination_overrides.setdefault(
        "joint_conflict_profile_minimum_leading_hdv_pet_seconds", 1.5
    )
    coordination_overrides.setdefault("joint_conflict_profile_speed_step_mps", 0.1)
    coordination_overrides.setdefault(
        "minimum_pet",
        coordination_overrides["joint_conflict_profile_minimum_hdv_pet_seconds"],
    )
    raw["icv_penetration"] = float(penetration)
    raw["traffic"] = dict(raw.get("traffic", {}))
    raw["traffic"]["penetration_assignment"] = "exact"
    raw["route_generation"] = dict(raw.get("route_generation", {}))
    raw["route_generation"]["extend_routes_upstream"] = True
    raw["route_generation"]["spawn_distance_to_stop_line"] = max(
        150.0,
        float(raw["route_generation"].get("spawn_distance_to_stop_line", 150.0)),
    )
    raw["paths"] = {
        "net_file": "data/sumo/chongqing_full.net.xml",
        "movement_map": "data/metadata/movement_map.json",
        "route_file": str(path.parent / "placeholder.rou.xml"),
        "generation_summary": str(path.parent / "placeholder_generation.json"),
        "output_dir": str(path.parent / "placeholder_output"),
    }
    raw["rule_baseline"] = {
        "config_file": "configs/rule_baseline_reservation.yaml",
        "overrides": {
            "safety": {"stop_line_buffer": 0.5},
            "request": {"control_zone_distance": control_zone_distance},
            "integration": {
                "hdv_execution_mode": "sumo_native",
                "hdv_priority_detection_distance": control_zone_distance,
                "hdv_hard_safety_preview_distance_m": control_zone_distance,
                "icv_wait_control_mode": "kinematic_stop",
            },
            "coordination": coordination_overrides,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return path


def _write_report(
    output: Path,
    comparisons: list[Mapping[str, Any]],
    *,
    expected_pair_count: int,
    curriculum: Mapping[str, Any],
    world_model: Path,
    actor: Path,
    policy_condition: str = "dreamer_residual",
) -> None:
    aggregate = aggregate_paired_matrix(comparisons)
    summaries = [
        _read_json(Path(str(comparison["controlled_episode_summary"])))
        for comparison in comparisons
    ]
    metrics = aggregate_v39_evaluation(summaries)
    raw_stage_accepted, checks = stage_acceptance(
        int(curriculum["stage_id"]),
        metrics,
        curriculum.get("acceptance"),
        paired_aggregate=aggregate,
    )
    pair_count_complete = len(comparisons) == int(expected_pair_count)
    stage_report = {
        "schema_version": "v39_curriculum_stage_acceptance_v1",
        "stage_id": int(curriculum["stage_id"]),
        "stage_name": str(curriculum["stage_name"]),
        "expected_pair_count": int(expected_pair_count),
        "completed_pair_count": len(comparisons),
        "pair_count_complete": pair_count_complete,
        "accepted": bool(pair_count_complete and raw_stage_accepted),
        "failed_checks": sorted(key for key, value in checks.items() if not value),
        "checks": checks,
        "metrics": metrics.__dict__,
    }
    payload = {
        "schema_version": "v39_fixed_penetration_paired_matrix_v1",
        "control_semantics": V39_CONTROL_SEMANTICS,
        "curriculum_stage_id": int(curriculum["stage_id"]),
        "target_vehicles_per_hour": float(
            curriculum["episode"]["target_vehicles_per_hour"]
        ),
        "control_zone_distance_m": float(
            curriculum.get("coordination", {}).get("control_zone_distance_m", 100.0)
        ),
        "world_model_checkpoint": str(world_model),
        "actor_checkpoint": str(actor),
        "policy_condition": str(policy_condition),
        "traffic_profile": curriculum["episode"].get("traffic_profile"),
        "pair_count": len(comparisons),
        "expected_pair_count": int(expected_pair_count),
        "pair_count_complete": pair_count_complete,
        "comparisons": list(comparisons),
        "aggregate": aggregate,
        "curriculum_stage_acceptance": stage_report,
    }
    (output / "paired_matrix_report.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output / "stage_acceptance.json").write_text(
        json.dumps(stage_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _resolve(path: Path) -> Path:
    value = Path(path)
    return (value if value.is_absolute() else ROOT / value).resolve()


if __name__ == "__main__":
    raise SystemExit(main())
