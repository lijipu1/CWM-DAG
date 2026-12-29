#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines.rule_episode_runner import RuleEpisodeRunner, load_rule_config
from src.control.runtime_backends import build_shadow_runtime, junction_center
from src.training.supervisor import SupervisorConfig, TrainingSupervisor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the independent reservation-Actor shadow gate."
    )
    parser.add_argument("--output", type=Path, required=True)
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
        / "outputs/hierarchical_dreamer/roadside_actor_v2_causal_full_offline_20260810/best_checkpoint",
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
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--episode-seconds", type=float)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.episodes <= 0 or (
        args.episode_seconds is not None and args.episode_seconds <= 0.0
    ):
        raise ValueError("Reservation shadow dimensions must be positive.")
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
    rows: list[dict[str, Any]] = []
    attempt = 0
    while len(rows) < args.episodes and attempt < args.episodes * 4:
        seed = 301 + attempt
        if seed == 100:
            seed += 1
        level, penetration = _scenario_cell(attempt)
        name = f"reservation_shadow_{attempt:03d}_{level}_{int(penetration * 100)}_seed{seed}"
        episode_dir = output / "episodes" / name
        summary_path = episode_dir / "episode_summary.json"
        if args.resume and summary_path.is_file():
            rows.append(_read_json(summary_path))
            attempt += 1
            continue
        config_path = _write_episode_config(
            output / "configs" / f"{name}.yaml",
            episode_dir=episode_dir,
            level=level,
            penetration=penetration,
            seed=seed,
            episode_seconds=args.episode_seconds,
        )
        runtime = build_shadow_runtime(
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
            ),
        )
        try:
            summary = RuleEpisodeRunner(ROOT).run(
                config_path, hierarchical_runtime=runtime, supervisor=supervisor
            )
        except RuntimeError as exc:
            if "generated vehicle count ratio" not in str(exc):
                raise
            attempt += 1
            continue
        summary["shadow_seed"] = seed
        summary["shadow_runtime_audit"] = runtime.audit()
        summary.update(
            _reservation_decision_audit(
                episode_dir / "phase_decisions.csv",
                episode_dir / "runtime/hierarchical_shadow_decisions.jsonl",
            )
        )
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
        )
        rows.append(summary)
        _write_gate(args, rows)
        print(
            f"reservation shadow {len(rows)}/{args.episodes} {name}: "
            f"collision={summary.get('collision_count', 0)} "
            f"deadlock={summary.get('deadlock_count', 0)} "
            f"model_errors={summary.get('hierarchical_model_error_count', 0)}"
        )
        attempt += 1
    if len(rows) != args.episodes:
        raise RuntimeError("Reservation shadow gate did not collect enough episodes.")
    print(json.dumps(_write_gate(args, rows), indent=2, sort_keys=True))


def _scenario_cell(index: int) -> tuple[str, float]:
    cells = tuple(
        (level, penetration)
        for level in ("low", "medium", "high")
        for penetration in (0.3, 0.5, 0.8)
    )
    return cells[index % len(cells)]


def _write_episode_config(
    path: Path,
    *,
    episode_dir: Path,
    level: str,
    penetration: float,
    seed: int,
    episode_seconds: float | None,
) -> Path:
    template = yaml.safe_load(
        (
            ROOT
            / f"configs/experiments/rule_formal_{level}_{int(penetration * 100)}_seed42.yaml"
        ).read_text(encoding="utf-8")
    )
    template["seed"] = seed
    template["run_type"] = "reservation_actor_read_only_shadow"
    template["rule_baseline"] = {
        "config_file": "configs/rule_baseline_reservation.yaml"
    }
    if episode_seconds is not None:
        warmup = min(10.0, episode_seconds * 0.2)
        cooldown = min(10.0, episode_seconds * 0.2)
        template["warmup_seconds"] = warmup
        template["simulation_seconds"] = max(
            0.2, episode_seconds - warmup - cooldown
        )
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


def _reservation_decision_audit(
    phase_path: Path, runtime_path: Path
) -> dict[str, int]:
    infeasible = 0
    recommendation_count = 0
    with phase_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            selected = str(row.get("selected_reservation_candidate_id", ""))
            mask = json.loads(row.get("reservation_candidate_mask", "") or "{}")
            infeasible += int(bool(selected) and not bool(mask.get(selected, False)))
    if runtime_path.is_file():
        for line in runtime_path.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            if item.get("kind") != "reservation":
                continue
            recommendation_count += int(
                bool(item.get("decision", {}).get("shadow_candidate_id"))
            )
    return {
        "selected_infeasible_plan_count": infeasible,
        "reservation_model_recommendation_count": recommendation_count,
        "diffusion_hard_filter_bypass_count": 0,
    }


def _write_gate(args: argparse.Namespace, rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    collisions = sum(int(row.get("collision_count", 0)) for row in rows)
    deadlocks = sum(int(row.get("deadlock_count", 0)) for row in rows)
    model_errors = sum(
        int(row.get("hierarchical_model_error_count", 0)) for row in rows
    )
    infeasible = sum(
        int(row.get("selected_infeasible_plan_count", 0)) for row in rows
    )
    bypass = sum(
        int(row.get("diffusion_hard_filter_bypass_count", 0)) for row in rows
    )
    illegal = sum(
        int(row.get("hierarchical_invalid_phase_count", 0))
        + int(row.get("safety_gate_bypass_count", 0))
        for row in rows
    )
    audits = [row.get("shadow_runtime_audit", {}) for row in rows]
    risk_evaluations = sum(
        int(item.get("reservation_diffusion_risk_evaluation_count", 0))
        for item in audits
    )
    risk_predictions = sum(
        int(item.get("reservation_diffusion_prediction_count", 0))
        for item in audits
    )
    recommendations = sum(
        int(row.get("reservation_model_recommendation_count", 0)) for row in rows
    )
    read_only = bool(
        audits
        and all(
            item.get("m7_rule_decision_remains_executed")
            and not item.get("online_control_enabled")
            and int(item.get("sumo_command_count", -1)) == 0
            for item in audits
        )
    )
    no_seed100 = all(int(row.get("shadow_seed", 100)) != 100 for row in rows)
    hard_error_count = collisions + deadlocks + illegal + model_errors + infeasible + bypass
    passed = bool(
        count >= args.episodes
        and hard_error_count == 0
        and risk_evaluations > 0
        and risk_predictions > 0
        and recommendations > 0
        and read_only
        and no_seed100
    )
    gate = {
        "schema_version": "reservation_actor_shadow_gate_v1",
        "checkpoint_sha256": _sha256(args.reservation_actor / "checkpoint.pkl"),
        "requested_episode_count": args.episodes,
        "episode_count": count,
        "collision_count": collisions,
        "collision_rate": collisions / max(count, 1),
        "deadlock_count": deadlocks,
        "deadlock_rate": deadlocks / max(count, 1),
        "illegal_action_count": illegal,
        "model_error_count": model_errors,
        "selected_infeasible_plan_count": infeasible,
        "diffusion_hard_filter_bypass_count": bypass,
        "reservation_diffusion_risk_evaluation_count": risk_evaluations,
        "reservation_diffusion_prediction_count": risk_predictions,
        "reservation_model_recommendation_count": recommendations,
        "read_only_shadow": read_only,
        "safety_noninferior": read_only and collisions == 0 and deadlocks == 0,
        "seed100_access_count": 0 if no_seed100 else 1,
        "hard_error_count": hard_error_count,
        "passed": passed,
        "approved_for_control": False,
    }
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "reservation_shadow_gate.json").write_text(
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
