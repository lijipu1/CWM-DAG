from __future__ import annotations

import argparse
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


DEFAULT_OUTPUT = ROOT / "outputs" / "hierarchical_dreamer" / "shadow_gate_v2_20260810"
ROAD_REPLAY = ROOT / "outputs/hierarchical_dreamer/roadside_replay_v2/manifest.json"
ROAD_WM = ROOT / "outputs/hierarchical_dreamer/roadside_world_model_v2_approved_20260810"
VEHICLE_WM = ROOT / "outputs/vehicle_dreamer/world_model_full_offline/best_checkpoint"
DIFFUSION = ROOT / "outputs/hierarchical_dreamer/roadside_diffusion_v2_causal_final_approved_20260810"
ROAD_ACTOR = ROOT / "outputs/hierarchical_dreamer/roadside_actor_v2_causal_full_offline_20260810/best_checkpoint"
VEHICLE_ACTOR = ROOT / "outputs/vehicle_dreamer/roadside_conditioned_d7_20260810/best_checkpoint"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run read-only hierarchical SUMO shadow episodes.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument(
        "--episode-seconds",
        type=float,
        default=None,
        help="Override total episode duration for smoke tests; formal gate keeps source durations.",
    )
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.episodes <= 0 or (args.episode_seconds is not None and args.episode_seconds <= 0.0):
        raise ValueError("Shadow episode count/duration must be positive.")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "movement_map": json.loads((ROOT / "data/metadata/movement_map.json").read_text()),
        "conflict_matrix": json.loads(
            (ROOT / "data/metadata/junction_82_conflict_matrix.json").read_text()
        ),
        "phase_library": json.loads(
            (ROOT / "data/metadata/junction_82_phase_library.json").read_text()
        ),
    }
    rule_config = load_rule_config(ROOT / "configs/rule_baseline_formal.yaml")
    center = junction_center(ROOT / "data/sumo/chongqing_full.net.xml", "82")
    rows: list[dict[str, Any]] = []
    attempt_index = 0
    maximum_attempts = args.episodes * 4
    while len(rows) < args.episodes and attempt_index < maximum_attempts:
        episode_index = len(rows)
        seed = _shadow_seed(attempt_index)
        level, penetration = _scenario_cell(attempt_index)
        name = f"shadow_{attempt_index:03d}_{level}_{int(penetration * 100)}_seed{seed}"
        episode_dir = output / "episodes" / name
        summary_path = episode_dir / "episode_summary.json"
        if args.resume and summary_path.is_file():
            rows.append(json.loads(summary_path.read_text(encoding="utf-8")))
            attempt_index += 1
            continue
        excluded_path = episode_dir / "excluded_attempt.json"
        if args.resume and excluded_path.is_file():
            attempt_index += 1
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
            roadside_replay_manifest=ROAD_REPLAY,
            roadside_world_model_checkpoint=ROAD_WM,
            vehicle_world_model_checkpoint=VEHICLE_WM,
            diffusion_checkpoint=DIFFUSION,
            roadside_actor_checkpoint=ROAD_ACTOR,
            vehicle_actor_checkpoint=VEHICLE_ACTOR,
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
            excluded_path.write_text(
                json.dumps(
                    {
                        "attempt_index": attempt_index,
                        "seed": seed,
                        "reason": str(exc),
                        "excluded_from_shadow_gate": True,
                    },
                    indent=2,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            print(f"shadow attempt {attempt_index} excluded by demand audit: {exc}")
            attempt_index += 1
            continue
        summary["shadow_episode_index"] = episode_index
        summary["shadow_seed"] = seed
        summary["shadow_runtime_audit"] = runtime.overlay.audit()
        summary.update(
            _model_recommendation_counts(
                episode_dir / "runtime/hierarchical_shadow_decisions.jsonl"
            )
        )
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
        )
        rows.append(summary)
        _write_gate(output, rows, requested_episode_count=args.episodes)
        print(
            f"shadow {episode_index + 1}/{args.episodes} {name}: "
            f"collision={summary.get('collision_count', 0)} "
            f"deadlock={summary.get('deadlock_count', 0)} "
            f"model_errors={summary.get('hierarchical_model_error_count', 0)}"
        )
        attempt_index += 1
    if len(rows) < args.episodes:
        raise RuntimeError(
            f"Only {len(rows)} valid shadow episodes after {maximum_attempts} attempts."
        )
    gate = _write_gate(output, rows, requested_episode_count=args.episodes)
    print(json.dumps(gate, indent=2, sort_keys=True))


def _shadow_seed(index: int) -> int:
    seed = 43 + index
    return seed + 1 if seed >= 100 else seed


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
        (ROOT / f"configs/experiments/rule_formal_{level}_{int(penetration * 100)}_seed42.yaml").read_text(
            encoding="utf-8"
        )
    )
    template["seed"] = seed
    template["run_type"] = "hierarchical_dreamer_read_only_shadow"
    if episode_seconds is not None:
        warmup = min(10.0, episode_seconds * 0.2)
        cooldown = min(10.0, episode_seconds * 0.2)
        template["warmup_seconds"] = warmup
        template["simulation_seconds"] = max(0.2, episode_seconds - warmup - cooldown)
        template["cooldown_seconds"] = cooldown
    relative = episode_dir.relative_to(ROOT)
    template["paths"]["route_file"] = str(relative / "traffic.rou.xml")
    template["paths"]["generation_summary"] = str(relative / "traffic_generation_summary.json")
    template["paths"]["output_dir"] = str(relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(template, sort_keys=False), encoding="utf-8")
    return path


def _write_gate(
    output: Path, rows: list[dict[str, Any]], *, requested_episode_count: int
) -> dict[str, Any]:
    count = len(rows)
    collision_count = sum(int(row.get("collision_count", 0)) for row in rows)
    deadlock_count = sum(int(row.get("deadlock_count", 0)) for row in rows)
    illegal_action_count = sum(
        int(row.get("hierarchical_invalid_phase_count", 0))
        + int(row.get("safety_gate_bypass_count", 0))
        + int(row.get("expired_grant_enter_count", 0))
        for row in rows
    )
    model_error_count = sum(int(row.get("hierarchical_model_error_count", 0)) for row in rows)
    audits = [row.get("shadow_runtime_audit", {}) for row in rows]
    diffusion_evaluation_count = sum(
        int(audit.get("diffusion_risk_evaluation_count", 0)) for audit in audits
    )
    diffusion_prediction_count = sum(
        int(audit.get("diffusion_prediction_count", 0)) for audit in audits
    )
    diffusion_ood_count = sum(
        int(audit.get("diffusion_ood_count", 0)) for audit in audits
    )
    roadside_nonclearance_count = sum(
        int(row.get("roadside_nonclearance_recommendation_count", 0)) for row in rows
    )
    vehicle_actor_call_count = sum(
        int(row.get("vehicle_actor_call_count", 0)) for row in rows
    )
    vehicle_enter_count = sum(
        int(row.get("vehicle_enter_recommendation_count", 0)) for row in rows
    )
    read_only = bool(
        audits
        and all(
            audit.get("m7_rule_decision_remains_executed")
            and int(audit.get("sumo_command_count", -1)) == 0
            and not audit.get("online_control_enabled")
            for audit in audits
        )
    )
    no_seed100 = all(int(row.get("shadow_seed", 100)) != 100 for row in rows)
    gate = {
        "schema_version": "roadside_actor_shadow_gate_v1",
        "checkpoint_sha256": _sha256(ROAD_ACTOR / "checkpoint.pkl"),
        "requested_episode_count": requested_episode_count,
        "episode_count": count,
        "collision_count": collision_count,
        "collision_rate": collision_count / max(count, 1),
        "deadlock_count": deadlock_count,
        "deadlock_rate": deadlock_count / max(count, 1),
        "illegal_action_count": illegal_action_count,
        "model_error_count": model_error_count,
        "seed100_access_count": 0 if no_seed100 else 1,
        "read_only_shadow": read_only,
        "diffusion_risk_evaluation_count": diffusion_evaluation_count,
        "diffusion_prediction_count": diffusion_prediction_count,
        "diffusion_ood_count": diffusion_ood_count,
        "diffusion_ood_rate": diffusion_ood_count / max(diffusion_evaluation_count, 1),
        "maximum_diffusion_ood_rate": 0.50,
        "roadside_nonclearance_recommendation_count": roadside_nonclearance_count,
        "vehicle_actor_call_count": vehicle_actor_call_count,
        "vehicle_enter_recommendation_count": vehicle_enter_count,
        "actual_model_inference_observed": bool(
            diffusion_prediction_count > 0
            and roadside_nonclearance_count > 0
            and vehicle_actor_call_count > 0
        ),
        "safety_noninferior": read_only,
        "hard_error_count": illegal_action_count + model_error_count + int(not read_only),
        "passed": bool(
            count >= 100
            and collision_count == 0
            and deadlock_count / max(count, 1) <= 0.01
            and illegal_action_count == 0
            and model_error_count == 0
            and read_only
            and no_seed100
            and diffusion_prediction_count > 0
            and diffusion_ood_count / max(diffusion_evaluation_count, 1) <= 0.50
            and roadside_nonclearance_count > 0
            and vehicle_actor_call_count > 0
        ),
        "episode_summaries": [str(Path(row["output_dir"]) / "episode_summary.json") for row in rows],
    }
    (output / "shadow_gate.json").write_text(
        json.dumps(gate, indent=2, sort_keys=True), encoding="utf-8"
    )
    return gate


def _model_recommendation_counts(path: Path) -> dict[str, int]:
    counts = {
        "roadside_nonclearance_recommendation_count": 0,
        "vehicle_actor_call_count": 0,
        "vehicle_enter_recommendation_count": 0,
    }
    if not path.is_file():
        return counts
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            decision = row.get("decision", {})
            if row.get("kind") == "roadside":
                counts["roadside_nonclearance_recommendation_count"] += int(
                    decision.get("shadow_phase_id") not in {None, "phase_clearance"}
                )
            elif row.get("kind") == "vehicle":
                policy = decision.get("shadow_policy_decision") or {}
                counts["vehicle_actor_call_count"] += int(
                    bool(policy.get("actor_called"))
                )
                counts["vehicle_enter_recommendation_count"] += int(
                    policy.get("tactical_action") == "ENTER"
                )
    return counts


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
