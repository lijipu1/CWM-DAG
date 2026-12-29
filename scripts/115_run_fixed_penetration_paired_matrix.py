#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines.rule_episode_runner import load_rule_config  # noqa: E402
from src.control.runtime_backends import (  # noqa: E402
    build_online_runtime,
    junction_center,
)
from src.evaluation.paired_penetration import (  # noqa: E402
    aggregate_paired_matrix,
    run_paired_penetration_episode,
)
from src.training.curriculum_acceptance import STAGE_CONFIGS  # noqa: E402
from src.training.model_curriculum_acceptance import (  # noqa: E402
    PHASE_ACTOR,
    PHASE_DIFFUSION,
    VEHICLE_ACTOR,
    VEHICLE_WORLD_MODEL,
)


PENETRATION_STAGE = {0.1: 3, 0.2: 4, 0.4: 5, 0.6: 6, 0.8: 7, 1.0: 8}
ONLINE_GATE = (
    ROOT
    / "outputs/hierarchical_dreamer/"
    "reservation_online_paired_canary_v15_continuous_slot_tracking_20ep_20260811/"
    "online_activation_gate.json"
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run byte-identical SUMO-native versus hierarchical-control pairs "
            "at fixed ICV penetrations."
        )
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--penetrations",
        type=float,
        nargs="*",
        default=list(PENETRATION_STAGE),
        choices=list(PENETRATION_STAGE),
    )
    parser.add_argument("--seeds", type=int, nargs="*", default=[7, 13, 21, 42])
    parser.add_argument(
        "--episode-seconds",
        type=float,
        help="Diagnostic duration override. Omit for the formal 60/600/180 s window.",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.penetrations or not args.seeds:
        raise ValueError("At least one penetration and seed are required")
    if len(set(args.penetrations)) != len(args.penetrations):
        raise ValueError("Duplicate penetration values are not allowed")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Duplicate seeds are not allowed")
    output = args.output.resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError("Output must remain inside the project root")
    output.mkdir(parents=True, exist_ok=True)
    factory = _runtime_factory()
    comparisons: list[dict[str, Any]] = []
    total = len(args.penetrations) * len(args.seeds)
    current = 0
    for penetration in args.penetrations:
        stage_id = PENETRATION_STAGE[float(penetration)]
        for seed in args.seeds:
            current += 1
            pair_dir = output / f"penetration_{int(penetration * 100):03d}" / f"seed_{seed}"
            comparison_path = pair_dir / "paired_comparison.json"
            if args.resume and comparison_path.is_file():
                comparison = _json(comparison_path)
            else:
                comparison = run_paired_penetration_episode(
                    project_root=ROOT,
                    base_config_path=ROOT / STAGE_CONFIGS[stage_id],
                    output_dir=pair_dir,
                    seed=seed,
                    runtime_factory=factory,
                    episode_seconds=args.episode_seconds,
                )
            comparisons.append(comparison)
            icv = comparison["paired_delta"]["icv"]
            print(
                f"paired {current}/{total} pen={penetration:.0%} seed={seed}: "
                f"icv_wait_delta={icv['mean_waiting_time_delta_seconds']:.3f}s "
                f"worst_regression={icv['maximum_waiting_time_regression_seconds']:.3f}s "
                f"no_regression={comparison['no_regression_passed']}"
            )
            report = aggregate_paired_matrix(comparisons)
            report["diagnostic_duration_override"] = args.episode_seconds
            report["requested_penetrations"] = list(args.penetrations)
            report["requested_seeds"] = list(args.seeds)
            (output / "matrix_report.json").write_text(
                json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
            )
    print(json.dumps(aggregate_paired_matrix(comparisons), indent=2, sort_keys=True))


def _runtime_factory():
    architecture = yaml.safe_load(
        (ROOT / "configs/hierarchical_dreamer.yaml").read_text(encoding="utf-8")
    )
    artifacts = architecture["artifacts"]
    online_gate = _json(ONLINE_GATE)
    if not online_gate.get("ready_for_online_control"):
        raise RuntimeError("Reviewed online activation gate is not ready")
    movement_map = _json(ROOT / "data/metadata/movement_map.json")
    conflict_matrix = _json(
        ROOT / "data/metadata/junction_82_conflict_matrix.json"
    )
    phase_library = _json(ROOT / "data/metadata/junction_82_phase_library.json")
    center = junction_center(ROOT / "data/sumo/chongqing_full.net.xml", "82")
    rule_config = load_rule_config(ROOT / "configs/rule_baseline_reservation.yaml")

    def factory(output_dir: Path, penetration: float, seed: int):
        return build_online_runtime(
            online_gate=online_gate,
            output_dir=output_dir,
            movement_map=movement_map,
            conflict_matrix=conflict_matrix,
            phase_library=phase_library,
            rule_config=rule_config,
            traffic_level="low",
            icv_penetration=penetration,
            junction_center_xy=center,
            roadside_replay_manifest=ROOT / str(artifacts["roadside_replay"]),
            roadside_world_model_checkpoint=(
                ROOT / str(artifacts["roadside_world_model"])
            ).parent,
            vehicle_world_model_checkpoint=ROOT / VEHICLE_WORLD_MODEL,
            diffusion_checkpoint=ROOT / PHASE_DIFFUSION,
            roadside_actor_checkpoint=ROOT / PHASE_ACTOR,
            vehicle_actor_checkpoint=ROOT / VEHICLE_ACTOR,
            reservation_diffusion_checkpoint=(
                ROOT / str(artifacts["reservation_diffusion"])
            ).parent,
            reservation_actor_checkpoint=(
                ROOT / str(artifacts["reservation_actor_critic"])
            ).parent,
            seed=seed,
        )

    return factory


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


if __name__ == "__main__":
    main()
