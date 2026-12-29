#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines.rule_episode_runner import RuleEpisodeRunner, load_rule_config  # noqa: E402
from src.control.runtime_backends import (  # noqa: E402
    CONTROL_OBSERVATION_SCHEMA,
    build_online_runtime,
    junction_center,
)
from src.training.supervisor import SupervisorConfig, TrainingSupervisor  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run paired online canary for reservation Dreamer control."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-shadow", type=Path, required=True)
    parser.add_argument("--shadow-gate", type=Path, required=True)
    parser.add_argument("--road-replay", type=Path, required=True)
    parser.add_argument("--road-wm", type=Path, required=True)
    parser.add_argument("--reservation-diffusion", type=Path, required=True)
    parser.add_argument("--reservation-actor", type=Path, required=True)
    parser.add_argument(
        "--phase-diffusion",
        type=Path,
        default=ROOT
        / "outputs/hierarchical_dreamer/roadside_diffusion_v2_causal_final_approved_20260810",
    )
    parser.add_argument(
        "--phase-actor",
        type=Path,
        default=ROOT
        / "outputs/hierarchical_dreamer/roadside_actor_v2_causal_final_approved_20260810",
    )
    parser.add_argument(
        "--vehicle-wm",
        type=Path,
        default=ROOT / "outputs/vehicle_dreamer/world_model_full_offline/best_checkpoint",
    )
    parser.add_argument(
        "--vehicle-actor",
        type=Path,
        default=ROOT
        / "outputs/vehicle_dreamer/roadside_conditioned_d7_20260810/best_checkpoint",
    )
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--episode-seconds", type=float, default=60.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--reservation-only-diagnostic", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.episodes < 20 or args.episode_seconds <= 0.0:
        raise ValueError("Formal online canary requires at least 20 positive episodes.")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "movement_map": _read_json(ROOT / "data/metadata/movement_map.json"),
        "conflict_matrix": _read_json(
            ROOT / "data/metadata/junction_82_conflict_matrix.json"
        ),
        "phase_library": _read_json(
            ROOT / "data/metadata/junction_82_phase_library.json"
        ),
    }
    rule_config = load_rule_config(ROOT / "configs/rule_baseline_reservation.yaml")
    center = junction_center(ROOT / "data/sumo/chongqing_full.net.xml", "82")
    activation = _activation_gate(args, output)
    rows: list[dict[str, Any]] = []
    cases = _baseline_cases(args.baseline_shadow, args.episodes)
    for index, (attempt, level, penetration, seed, baseline) in enumerate(cases):
        name = f"reservation_online_{attempt:03d}_{level}_{int(penetration * 100)}_seed{seed}"
        episode_dir = output / "episodes" / name
        summary_path = episode_dir / "episode_summary.json"
        if args.resume and summary_path.is_file():
            summary = _read_json(summary_path)
            summary.update(_decision_audit(episode_dir / "phase_decisions.csv"))
            summary_path.write_text(
                json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
            )
            rows.append(_paired_row(summary, baseline))
            continue
        config_path = _write_episode_config(
            output / "configs" / f"{name}.yaml",
            episode_dir=episode_dir,
            level=level,
            penetration=penetration,
            seed=seed,
            episode_seconds=args.episode_seconds,
        )
        runtime = build_online_runtime(
            online_gate=activation,
            output_dir=episode_dir / "runtime",
            movement_map=metadata["movement_map"],
            conflict_matrix=metadata["conflict_matrix"],
            phase_library=metadata["phase_library"],
            rule_config=rule_config,
            traffic_level=level,
            icv_penetration=penetration,
            junction_center_xy=center,
            roadside_replay_manifest=args.road_replay,
            roadside_world_model_checkpoint=args.road_wm,
            vehicle_world_model_checkpoint=args.vehicle_wm,
            diffusion_checkpoint=args.phase_diffusion,
            roadside_actor_checkpoint=args.phase_actor,
            vehicle_actor_checkpoint=args.vehicle_actor,
            reservation_diffusion_checkpoint=args.reservation_diffusion,
            reservation_actor_checkpoint=args.reservation_actor,
            seed=seed,
        )
        supervisor = TrainingSupervisor(
            episode_dir / "supervision",
            SupervisorConfig(
                deadlock_speed_threshold=0.1,
                deadlock_consecutive_steps=120,
                reservation_slot_denial_consecutive_steps=120,
            ),
        )
        summary = RuleEpisodeRunner(ROOT).run(
            config_path, hierarchical_runtime=runtime, supervisor=supervisor
        )
        summary["online_seed"] = seed
        summary["online_runtime_audit"] = runtime.audit()
        summary.update(_decision_audit(episode_dir / "phase_decisions.csv"))
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
        )
        rows.append(_paired_row(summary, baseline))
        gate = _write_gate(args, output, activation, rows)
        print(
            f"reservation online {index + 1}/{args.episodes} {name}: "
            f"collision={summary.get('collision_count', 0)} "
            f"deadlock={summary.get('deadlock_count', 0)} "
            f"executed={summary.get('reservation_model_execution_count', 0)} "
            f"throughput_ratio={gate['throughput_ratio']:.3f}"
        )
    print(json.dumps(_write_gate(args, output, activation, rows), indent=2, sort_keys=True))


def _activation_gate(args: argparse.Namespace, output: Path) -> dict[str, Any]:
    shadow = _read_json(args.shadow_gate)
    actor = _read_json(args.reservation_actor / "manifest.json")
    diffusion = _read_json(args.reservation_diffusion / "manifest.json")
    checks = {
        "shadow_passed": bool(shadow.get("passed")),
        "shadow_episode_count": int(shadow.get("episode_count", 0)) >= 100,
        "shadow_checkpoint_match": shadow.get("checkpoint_sha256")
        == actor.get("checkpoint_sha256"),
        "actor_control_approved": bool(actor.get("approved_for_control")),
        "diffusion_control_approved": bool(diffusion.get("approved_for_control")),
        "seed100_untouched": int(shadow.get("seed100_access_count", -1)) == 0,
    }
    gate = {
        "schema_version": "reservation_online_activation_review_v1",
        "ready_for_online_control": all(checks.values()),
        "control_observation_schema": CONTROL_OBSERVATION_SCHEMA,
        "checks": checks,
        "reservation_actor_checkpoint_sha256": actor.get("checkpoint_sha256"),
        "reservation_diffusion_checkpoint_sha256": diffusion.get(
            "checkpoint_sha256"
        ),
        "shadow_gate_sha256": _sha256(args.shadow_gate),
        "reservation_only_diagnostic": bool(args.reservation_only_diagnostic),
        "vehicle_starvation_enter_seconds": 10.0,
        "vehicle_safe_grant_enter_seconds": 0.6,
        "vehicle_minimum_wait_probability": 0.50,
        "reservation_minimum_alternative_score_margin": 0.35,
    }
    path = output / "online_activation_gate.json"
    path.write_text(json.dumps(gate, indent=2, sort_keys=True), encoding="utf-8")
    if not gate["ready_for_online_control"]:
        raise RuntimeError(f"Reservation online activation failed: {checks}")
    return gate


def _baseline_cases(
    root: Path, count: int
) -> list[tuple[int, str, float, int, dict[str, Any]]]:
    paths = sorted(Path(root).glob("episodes/reservation_shadow_*/episode_summary.json"))
    cases: list[tuple[int, str, float, int, dict[str, Any]]] = []
    pattern = re.compile(
        r"reservation_shadow_(\d+)_(low|medium|high)_(30|50|80)_seed(\d+)"
    )
    for path in paths:
        match = pattern.fullmatch(path.parent.name)
        if match is None:
            continue
        attempt, level, penetration, seed = match.groups()
        cases.append(
            (
                int(attempt),
                level,
                int(penetration) / 100.0,
                int(seed),
                _read_json(path),
            )
        )
        if len(cases) == count:
            return cases
    raise FileNotFoundError(
        f"Only {len(cases)} paired shadow baselines exist, expected {count}."
    )


def _write_episode_config(
    path: Path,
    *,
    episode_dir: Path,
    level: str,
    penetration: float,
    seed: int,
    episode_seconds: float,
) -> Path:
    template = yaml.safe_load(
        (
            ROOT
            / f"configs/experiments/rule_formal_{level}_{int(penetration * 100)}_seed42.yaml"
        ).read_text(encoding="utf-8")
    )
    template["seed"] = seed
    template["run_type"] = "reservation_dreamer_online_canary"
    template["rule_baseline"] = {
        "config_file": "configs/rule_baseline_reservation.yaml"
    }
    warmup = min(10.0, episode_seconds * 0.2)
    cooldown = min(10.0, episode_seconds * 0.2)
    template["warmup_seconds"] = warmup
    template["simulation_seconds"] = max(0.2, episode_seconds - warmup - cooldown)
    template["cooldown_seconds"] = cooldown
    relative = episode_dir.relative_to(ROOT)
    template["paths"].update(
        {
            "route_file": str(relative / "traffic.rou.xml"),
            "generation_summary": str(
                relative / "traffic_generation_summary.json"
            ),
            "output_dir": str(relative),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(template, sort_keys=False), encoding="utf-8")
    return path


def _decision_audit(path: Path) -> dict[str, int]:
    executed = 0
    conservative_earliest_anchor = 0
    diffusion_abstention = 0
    infeasible = 0
    model_errors = 0
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            source = str(row.get("reservation_selection_source", ""))
            executed += int(source.startswith("dreamerv3_rs_reservation_actor"))
            conservative_earliest_anchor += int(
                source
                == "dreamerv3_rs_reservation_actor_conservative_earliest_anchor"
            )
            diffusion_abstention += int(
                source
                == "dreamerv3_rs_reservation_diffusion_abstain_rule_candidate"
            )
            selected = str(row.get("selected_reservation_candidate_id", ""))
            mask = json.loads(row.get("reservation_candidate_mask", "") or "{}")
            infeasible += int(bool(selected) and not bool(mask.get(selected, False)))
            model_errors += int(bool(row.get("reservation_model_error")))
    return {
        "reservation_model_execution_count": executed,
        "reservation_conservative_earliest_anchor_count": (
            conservative_earliest_anchor
        ),
        "reservation_diffusion_abstention_count": diffusion_abstention,
        "selected_infeasible_plan_count": infeasible,
        "reservation_model_error_count": model_errors,
    }


def _paired_row(online: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    return {
        "online": online,
        "baseline": baseline,
        "online_throughput": float(online["measurement_metrics"]["throughput"]),
        "baseline_throughput": float(baseline["measurement_metrics"]["throughput"]),
        "online_wait": float(online["measurement_metrics"]["average_waiting_time"]),
        "baseline_wait": float(baseline["measurement_metrics"]["average_waiting_time"]),
    }


def _write_gate(
    args: argparse.Namespace,
    output: Path,
    activation: dict[str, Any],
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    online = [row["online"] for row in rows]
    collision_count = sum(int(row.get("collision_count", 0)) for row in online)
    deadlock_count = sum(int(row.get("deadlock_count", 0)) for row in online)
    illegal_count = sum(
        int(row.get("selected_infeasible_plan_count", 0))
        + int(row.get("safety_gate_bypass_count", 0))
        + int(row.get("unauthorized_stopline_crossing_count", 0))
        for row in online
    )
    model_error_count = sum(
        int(row.get("hierarchical_model_error_count", 0))
        + int(row.get("reservation_model_error_count", 0))
        for row in online
    )
    inference_error_count = sum(
        int(row.get("online_runtime_audit", {}).get(
            "reservation_diffusion_inference_error_count", 0
        ))
        for row in online
    )
    supervision_failure_count = sum(
        int(bool(row.get("training_terminated_early"))) for row in online
    )
    execution_count = sum(
        int(row.get("reservation_model_execution_count", 0)) for row in online
    )
    abstention_count = sum(
        int(row.get("reservation_diffusion_abstention_count", 0))
        for row in online
    )
    prediction_count = sum(
        int(row.get("online_runtime_audit", {}).get(
            "reservation_diffusion_prediction_count", 0
        ))
        for row in online
    )
    online_throughput = sum(row["online_throughput"] for row in rows)
    baseline_throughput = sum(row["baseline_throughput"] for row in rows)
    throughput_ratio = online_throughput / max(baseline_throughput, 1.0)
    online_wait = float(np.mean([row["online_wait"] for row in rows])) if rows else 0.0
    baseline_wait = float(np.mean([row["baseline_wait"] for row in rows])) if rows else 0.0
    wait_ratio = online_wait / max(baseline_wait, 1.0e-6)
    maximum_avoidable_wait = max(
        (float(row.get("maximum_avoidable_icv_request_wait_seconds", 0.0)) for row in online),
        default=0.0,
    )
    online_hdv_hard_braking = sum(
        int(row.get("hdv_hard_braking_count", 0)) for row in online
    )
    baseline_hdv_hard_braking = sum(
        int(row["baseline"].get("hdv_hard_braking_count", 0)) for row in rows
    )
    hard_error_count = (
        collision_count
        + deadlock_count
        + illegal_count
        + model_error_count
        + inference_error_count
        + supervision_failure_count
    )
    gate = {
        "schema_version": "reservation_online_paired_canary_v1",
        "control_observation_schema": activation[
            "control_observation_schema"
        ],
        "episode_count": len(rows),
        "requested_episode_count": args.episodes,
        "collision_count": collision_count,
        "deadlock_count": deadlock_count,
        "illegal_action_count": illegal_count,
        "model_error_count": model_error_count,
        "reservation_diffusion_inference_error_count": inference_error_count,
        "supervision_failure_count": supervision_failure_count,
        "reservation_model_execution_count": execution_count,
        "reservation_diffusion_abstention_count": abstention_count,
        "reservation_diffusion_prediction_count": prediction_count,
        "online_measurement_throughput": online_throughput,
        "baseline_measurement_throughput": baseline_throughput,
        "throughput_ratio": throughput_ratio,
        "online_average_waiting_time": online_wait,
        "baseline_average_waiting_time": baseline_wait,
        "waiting_time_ratio": wait_ratio,
        "maximum_avoidable_icv_request_wait_seconds": maximum_avoidable_wait,
        "online_hdv_hard_braking_count": online_hdv_hard_braking,
        "baseline_hdv_hard_braking_count": baseline_hdv_hard_braking,
        "throughput_noninferior": throughput_ratio >= 0.98,
        "waiting_time_noninferior": online_wait <= baseline_wait * 1.05 + 0.05,
        "avoidable_wait_passed": maximum_avoidable_wait <= 10.2,
        "hdv_hard_braking_noninferior": (
            online_hdv_hard_braking <= baseline_hdv_hard_braking
        ),
        "actual_model_control_observed": execution_count > 0,
        "activation_gate_sha256": _sha256(output / "online_activation_gate.json"),
        "reservation_actor_checkpoint_sha256": activation[
            "reservation_actor_checkpoint_sha256"
        ],
        "seed100_access_count": 0,
        "hard_error_count": hard_error_count,
    }
    gate["passed"] = bool(
        len(rows) >= args.episodes
        and hard_error_count == 0
        and execution_count > 0
        and prediction_count > 0
        and gate["throughput_noninferior"]
        and gate["waiting_time_noninferior"]
        and gate["avoidable_wait_passed"]
        and gate["hdv_hard_braking_noninferior"]
    )
    (output / "reservation_online_canary_gate.json").write_text(
        json.dumps(gate, indent=2, sort_keys=True), encoding="utf-8"
    )
    return gate


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
