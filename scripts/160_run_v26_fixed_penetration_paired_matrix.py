#!/usr/bin/env python3
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.control.efss_residual import V26_CONTROL_SEMANTICS  # noqa: E402
from src.control.v26_dreamer_runtime import (  # noqa: E402
    V26DreamerResidualBackend,
)
from src.control.v26_residual_runtime import (  # noqa: E402
    V26ResidualJointIntentProvider,
)
from src.evaluation.paired_penetration import (  # noqa: E402
    aggregate_paired_matrix,
    run_paired_penetration_episode,
)
PENETRATION_STAGE = {0.1: 3, 0.2: 4, 0.4: 5, 0.6: 6, 0.8: 7, 1.0: 8}
V38_DESIGN_FLOW_BASE = Path(
    "configs/curriculum/v26_stage_3_dense_10_seed7.yaml"
)
DEFAULT_WORLD_MODEL = Path(
    "outputs/joint_online_safe_dreamer_v26/stage_3_v26_round1/"
    "world_model/best_checkpoint"
)
DEFAULT_ACTOR = Path(
    "outputs/joint_online_safe_dreamer_v26/stage_3_v26_round1/"
    "imagined_actor/best_checkpoint"
)


def main() -> int:
    args = parse_args()
    output = _resolve(args.output)
    if not output.is_relative_to(ROOT):
        raise ValueError("Output must remain inside the project root.")
    output.mkdir(parents=True, exist_ok=True)
    world_model = None if args.zero_residual else _resolve(args.world_model)
    actor = None if args.zero_residual else _resolve(args.actor)
    provider_factory = (
        _zero_residual_provider_factory()
        if args.zero_residual
        else _provider_factory(world_model, actor)
    )
    comparisons: list[dict[str, Any]] = []
    total = len(args.penetrations) * len(args.seeds)
    current = 0

    for penetration in args.penetrations:
        stage_id = (
            int(args.curriculum_stage_id)
            if args.curriculum_stage_id is not None
            else PENETRATION_STAGE[float(penetration)]
        )
        source = (
            _resolve(args.base_config)
            if args.base_config is not None
            else ROOT / V38_DESIGN_FLOW_BASE
        )
        base_path = _write_v26_base(
            source=source,
            output=output / "paired_bases" / f"penetration_{penetration:.1f}.yaml",
            stage_id=stage_id,
            penetration=float(penetration),
        )
        for seed in args.seeds:
            current += 1
            pair_dir = (
                output
                / f"penetration_{int(round(penetration * 100)):03d}"
                / f"seed_{seed}"
            )
            comparison_path = pair_dir / "paired_comparison.json"
            if args.resume and comparison_path.is_file():
                comparison = _json(comparison_path)
            else:
                comparison = run_paired_penetration_episode(
                    project_root=ROOT,
                    base_config_path=base_path,
                    output_dir=pair_dir,
                    seed=seed,
                    joint_provider_factory=provider_factory,
                    episode_seconds=args.episode_seconds,
                )
            comparisons.append(comparison)
            icv = comparison["paired_delta"]["icv"]
            print(
                f"v26 pair {current}/{total} pen={penetration:.0%} seed={seed}: "
                f"icv_wait_delta={icv['mean_waiting_time_delta_seconds']:.3f}s "
                "icv_time_loss_delta="
                f"{icv['mean_time_loss_delta_seconds']:.3f}s "
                f"no_regression={comparison['no_regression_passed']}",
                flush=True,
            )
            _write_report(
                output=output,
                comparisons=comparisons,
                args=args,
                world_model=world_model,
                actor=actor,
            )
    print(json.dumps(aggregate_paired_matrix(comparisons), indent=2, sort_keys=True))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run exact-route SUMO-native versus v26 residual Dreamer pairs at "
            "fixed ICV penetrations."
        )
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--world-model", type=Path, default=DEFAULT_WORLD_MODEL)
    parser.add_argument("--actor", type=Path, default=DEFAULT_ACTOR)
    parser.add_argument(
        "--base-config",
        type=Path,
        help=(
            "Optional v38 traffic config for a stage gate. The default is the "
            "v38 1400 veh/h design-flow config used by the six-penetration matrix."
        ),
    )
    parser.add_argument(
        "--curriculum-stage-id",
        type=int,
        help=(
            "Override the penetration-to-stage mapping when evaluating an "
            "earlier v38 curriculum stage."
        ),
    )
    parser.add_argument(
        "--penetrations",
        type=float,
        nargs="*",
        default=list(PENETRATION_STAGE),
        choices=list(PENETRATION_STAGE),
    )
    parser.add_argument("--seeds", type=int, nargs="*", default=[7, 13, 21, 42])
    parser.add_argument("--episode-seconds", type=float)
    parser.add_argument(
        "--zero-residual",
        action="store_true",
        help=(
            "Evaluate the frozen EFSS/ST-Graph execution contract before model "
            "training, without loading an older checkpoint."
        ),
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.penetrations or not args.seeds:
        raise ValueError("At least one penetration and seed are required.")
    if len(set(args.penetrations)) != len(args.penetrations):
        raise ValueError("Duplicate penetration values are not allowed.")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Duplicate seeds are not allowed.")
    if args.curriculum_stage_id is not None and args.curriculum_stage_id <= 0:
        raise ValueError("curriculum-stage-id must be positive.")
    if args.episode_seconds is not None and args.episode_seconds <= 0.0:
        raise ValueError("Episode duration override must be positive.")
    return args


def _provider_factory(world_model: Path | None, actor: Path | None):
    if world_model is None or actor is None:
        raise ValueError("Dreamer evaluation requires both model checkpoints.")

    def factory(
        _runtime_dir: Path,
        _penetration: float,
        _seed: int,
        _config_path: Path,
    ) -> V26ResidualJointIntentProvider:
        backend = V26DreamerResidualBackend(
            world_model_checkpoint=world_model,
            actor_checkpoint=actor,
            planning_horizon_seconds=30.0,
            allow_unapproved_development_checkpoint=True,
        )
        return V26ResidualJointIntentProvider(backend)

    return factory


def _zero_residual_provider_factory():
    def factory(
        _runtime_dir: Path,
        _penetration: float,
        _seed: int,
        _config_path: Path,
    ) -> V26ResidualJointIntentProvider:
        return V26ResidualJointIntentProvider()

    return factory


def _write_v26_base(
    *, source: Path, output: Path, stage_id: int, penetration: float
) -> Path:
    raw = deepcopy(yaml.safe_load(source.read_text(encoding="utf-8")))
    if not 0.0 <= penetration <= 1.0:
        raise ValueError("v38 paired penetration must be in [0, 1].")
    raw["icv_penetration"] = float(penetration)
    raw["route_generation"] = dict(raw.get("route_generation", {}))
    raw["route_generation"]["extend_routes_upstream"] = True
    raw["surrogate_safety"] = dict(raw.get("surrogate_safety", {}))
    raw["metrics"] = dict(raw.get("metrics", {}))
    raw["metrics"]["stuck_duration_threshold_seconds"] = 30
    raw["rule_baseline"] = dict(raw.get("rule_baseline", {}))
    overrides = dict(raw["rule_baseline"].get("overrides", {}))
    request = dict(overrides.get("request", {}))
    coordination = dict(overrides.get("coordination", {}))
    coordination.update(
        {
            "joint_control_semantics": V26_CONTROL_SEMANTICS,
            "planning_horizon_seconds": 30.0,
            "joint_residual_maximum_slot_delay_seconds": 8.0,
            "joint_maximum_controlled_icvs": 32,
            "joint_replay_enabled": True,
            "joint_curriculum_stage_id": stage_id,
            "joint_replay_scenario_id": (
                f"v38_stage{stage_id}_p{int(round(100 * penetration)):03d}"
            ),
            "joint_diffusion_mode": "disabled",
        }
    )
    observation_distance = float(request.get("control_zone_distance", -1.0))
    spawn_distance = float(
        raw["route_generation"].get("spawn_distance_to_stop_line", -1.0)
    )
    safety_range = float(raw["surrogate_safety"].get("range_m", -1.0))
    if observation_distance != 100.0 or safety_range != 100.0:
        raise ValueError(
            "v38 paired evaluation requires the frozen 100 m observation contract."
        )
    if spawn_distance <= observation_distance:
        raise ValueError(
            "v38 paired demand must spawn outside the roadside observation zone."
        )
    overrides.update({"request": request, "coordination": coordination})
    raw["rule_baseline"]["overrides"] = overrides
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return output


def _write_report(
    *,
    output: Path,
    comparisons: list[dict[str, Any]],
    args: argparse.Namespace,
    world_model: Path | None,
    actor: Path | None,
) -> None:
    report = aggregate_paired_matrix(comparisons)
    report.update(
        {
            "control_semantics": V26_CONTROL_SEMANTICS,
            "policy_mode": (
                "zero_residual_contract_gate"
                if args.zero_residual
                else "dreamer_residual_actor"
            ),
            "world_model_checkpoint": (
                str(world_model) if world_model is not None else None
            ),
            "actor_checkpoint": str(actor) if actor is not None else None,
            "development_checkpoint": not args.zero_residual,
            "diagnostic_duration_override": args.episode_seconds,
            "requested_penetrations": list(args.penetrations),
            "requested_seeds": list(args.seeds),
        }
    )
    (output / "matrix_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )


def _resolve(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


if __name__ == "__main__":
    raise SystemExit(main())
