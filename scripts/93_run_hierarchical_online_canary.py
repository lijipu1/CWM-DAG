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
from src.control.runtime_backends import build_online_runtime, junction_center
from src.training.supervisor import SupervisorConfig, TrainingSupervisor


DEFAULT_OUTPUT = ROOT / "outputs/hierarchical_dreamer/online_canary_v1_20260810"
SHADOW_GATE = ROOT / "outputs/hierarchical_dreamer/shadow_gate_v2_20260810/shadow_gate.json"
ROAD_REPLAY = ROOT / "outputs/hierarchical_dreamer/roadside_replay_v2/manifest.json"
ROAD_WM = ROOT / "outputs/hierarchical_dreamer/roadside_world_model_v2_approved_20260810"
VEHICLE_WM = ROOT / "outputs/vehicle_dreamer/world_model_full_offline/best_checkpoint"
DIFFUSION = ROOT / "outputs/hierarchical_dreamer/roadside_diffusion_v2_causal_final_approved_20260810"
ROAD_ACTOR = ROOT / "outputs/hierarchical_dreamer/roadside_actor_v2_causal_final_approved_20260810"
VEHICLE_ACTOR = ROOT / "outputs/vehicle_dreamer/roadside_conditioned_d7_20260810/best_checkpoint"
VEHICLE_GATE = ROOT / "outputs/vehicle_dreamer/roadside_conditioned_d6_d7_gate_20260810/overall_gate.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run hard-gated hierarchical SUMO online canary episodes.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--episode-seconds", type=float, default=120.0)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.episodes <= 0 or args.episode_seconds <= 0.0:
        raise ValueError("Canary episode count/duration must be positive.")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "movement_map": _read_json(ROOT / "data/metadata/movement_map.json"),
        "conflict_matrix": _read_json(ROOT / "data/metadata/junction_82_conflict_matrix.json"),
        "phase_library": _read_json(ROOT / "data/metadata/junction_82_phase_library.json"),
    }
    rule_config = load_rule_config(ROOT / "configs/rule_baseline_formal.yaml")
    center = junction_center(ROOT / "data/sumo/chongqing_full.net.xml", "82")
    online_gate = _reviewed_online_gate(output)
    rows: list[dict[str, Any]] = []
    attempt_index = 0
    maximum_attempts = args.episodes * 4
    while len(rows) < args.episodes and attempt_index < maximum_attempts:
        episode_index = len(rows)
        seed = _canary_seed(attempt_index)
        level, penetration = _scenario_cell(attempt_index)
        name = f"canary_{attempt_index:03d}_{level}_{int(penetration * 100)}_seed{seed}"
        episode_dir = output / "episodes" / name
        summary_path = episode_dir / "episode_summary.json"
        if args.resume and summary_path.is_file():
            rows.append(_read_json(summary_path))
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
        runtime = build_online_runtime(
            online_gate=online_gate,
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
            SupervisorConfig(deadlock_speed_threshold=0.1, deadlock_consecutive_steps=120),
        )
        try:
            summary = RuleEpisodeRunner(ROOT).run(
                config_path, hierarchical_runtime=runtime, supervisor=supervisor
            )
        except RuntimeError as exc:
            if "generated vehicle count ratio" not in str(exc):
                raise
            excluded_path.parent.mkdir(parents=True, exist_ok=True)
            excluded_path.write_text(
                json.dumps(
                    {
                        "attempt_index": attempt_index,
                        "seed": seed,
                        "reason": str(exc),
                        "excluded_from_online_gate": True,
                    },
                    indent=2,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            print(f"canary attempt {attempt_index} excluded by demand audit: {exc}")
            attempt_index += 1
            continue
        summary["canary_episode_index"] = episode_index
        summary["canary_seed"] = seed
        summary["online_runtime_audit"] = runtime.overlay.audit()
        summary["dreamer_phase_execution_count"] = _dreamer_phase_execution_count(
            episode_dir / "phase_decisions.csv"
        )
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
        )
        rows.append(summary)
        _write_gate(output, rows, requested_episode_count=args.episodes, online_gate=online_gate)
        print(
            f"canary {episode_index + 1}/{args.episodes} {name}: "
            f"collision={summary.get('collision_count', 0)} "
            f"deadlock={summary.get('deadlock_count', 0)} "
            f"model_errors={summary.get('hierarchical_model_error_count', 0)} "
            f"dreamer_phase={summary['dreamer_phase_execution_count']} "
            f"dreamer_motion={summary.get('dreamer_motion_call_count', 0)}"
        )
        attempt_index += 1
    if len(rows) < args.episodes:
        raise RuntimeError(
            f"Only {len(rows)} valid online canary episodes after {maximum_attempts} attempts."
        )
    gate = _write_gate(
        output, rows, requested_episode_count=args.episodes, online_gate=online_gate
    )
    print(json.dumps(gate, indent=2, sort_keys=True))


def _reviewed_online_gate(output: Path) -> dict[str, Any]:
    shadow = _read_json(SHADOW_GATE)
    actor = _read_json(ROAD_ACTOR / "manifest.json")
    vehicle = _read_json(VEHICLE_GATE)
    checks = {
        "shadow_gate_passed": bool(shadow.get("passed")),
        "shadow_episode_count": int(shadow.get("episode_count", 0)) >= 100,
        "shadow_safety": float(shadow.get("collision_rate", 1.0)) == 0.0
        and float(shadow.get("deadlock_rate", 1.0)) <= 0.01,
        "shadow_read_only": bool(shadow.get("read_only_shadow")),
        "roadside_actor_approved": bool(actor.get("approved_for_control")),
        "actor_hash_matches_shadow": str(actor.get("checkpoint_sha256", ""))
        == str(shadow.get("checkpoint_sha256", "")),
        "vehicle_conditioned_gate": bool(vehicle.get("d6_pass"))
        and bool(vehicle.get("d7_pass"))
        and bool(vehicle.get("roadside_latent_conditioned")),
        "seed100_untouched": int(shadow.get("seed100_access_count", 1)) == 0
        and int(actor.get("seed100_access_count", 1)) == 0,
    }
    ready = all(checks.values())
    gate = {
        "schema_version": "hierarchical_online_activation_review_v1",
        "ready_for_online_control": ready,
        "checks": checks,
        "shadow_gate": str(SHADOW_GATE),
        "shadow_gate_sha256": _sha256(SHADOW_GATE),
        "roadside_actor_checkpoint_sha256": actor.get("checkpoint_sha256"),
        "vehicle_actor_gate": str(VEHICLE_GATE),
    }
    (output / "online_activation_gate.json").write_text(
        json.dumps(gate, indent=2, sort_keys=True), encoding="utf-8"
    )
    if not ready:
        raise RuntimeError(f"Online activation review failed: {checks}")
    return gate


def _canary_seed(index: int) -> int:
    seed = 201 + index
    return seed + 1 if seed == 100 else seed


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
    episode_seconds: float,
) -> Path:
    template = yaml.safe_load(
        (ROOT / f"configs/experiments/rule_formal_{level}_{int(penetration * 100)}_seed42.yaml").read_text(
            encoding="utf-8"
        )
    )
    template["seed"] = seed
    template["run_type"] = "hierarchical_dreamer_online_canary"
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


def _dreamer_phase_execution_count(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open(encoding="utf-8", newline="") as handle:
        return sum(
            str(row.get("selection_reason", "")).startswith("dreamerv3")
            for row in csv.DictReader(handle)
        )


def _write_gate(
    output: Path,
    rows: list[dict[str, Any]],
    *,
    requested_episode_count: int,
    online_gate: dict[str, Any],
) -> dict[str, Any]:
    count = len(rows)
    collision_count = sum(int(row.get("collision_count", 0)) for row in rows)
    deadlock_count = sum(int(row.get("deadlock_count", 0)) for row in rows)
    illegal_action_count = sum(
        int(row.get("hierarchical_invalid_phase_count", 0))
        + int(row.get("safety_gate_bypass_count", 0))
        + int(row.get("expired_grant_enter_count", 0))
        + int(row.get("phase_hold_violation_count", 0))
        + int(row.get("clearance_violation_count", 0))
        for row in rows
    )
    model_error_count = sum(int(row.get("hierarchical_model_error_count", 0)) for row in rows)
    dreamer_phase_count = sum(int(row.get("dreamer_phase_execution_count", 0)) for row in rows)
    dreamer_motion_count = sum(int(row.get("dreamer_motion_call_count", 0)) for row in rows)
    motion_fallback_count = sum(
        int(row.get("hierarchical_motion_fallback_count", 0)) for row in rows
    )
    audits = [row.get("online_runtime_audit", {}) for row in rows]
    online_wiring = bool(
        audits
        and all(
            audit.get("online_control_enabled")
            and audit.get("commands_are_executed_by_rule_controller")
            and int(audit.get("sumo_command_count", -1)) == 0
            for audit in audits
        )
    )
    no_seed100 = all(int(row.get("canary_seed", 100)) != 100 for row in rows)
    actual_model_control = dreamer_phase_count > 0 and dreamer_motion_count > 0
    gate = {
        "schema_version": "hierarchical_online_canary_gate_v1",
        "requested_episode_count": requested_episode_count,
        "episode_count": count,
        "collision_count": collision_count,
        "collision_rate": collision_count / max(count, 1),
        "deadlock_count": deadlock_count,
        "deadlock_rate": deadlock_count / max(count, 1),
        "illegal_action_count": illegal_action_count,
        "model_error_count": model_error_count,
        "dreamer_phase_execution_count": dreamer_phase_count,
        "dreamer_motion_call_count": dreamer_motion_count,
        "hierarchical_motion_fallback_count": motion_fallback_count,
        "actual_model_control_observed": actual_model_control,
        "online_wiring_valid": online_wiring,
        "seed100_access_count": 0 if no_seed100 else 1,
        "activation_review_sha256": _sha256(output / "online_activation_gate.json"),
        "roadside_actor_checkpoint_sha256": online_gate["roadside_actor_checkpoint_sha256"],
        "hard_error_count": illegal_action_count + model_error_count,
        "passed": bool(
            count >= 20
            and collision_count == 0
            and deadlock_count == 0
            and illegal_action_count == 0
            and model_error_count == 0
            and actual_model_control
            and online_wiring
            and no_seed100
        ),
        "episode_summaries": [
            str(Path(row["output_dir"]) / "episode_summary.json") for row in rows
        ],
    }
    (output / "online_canary_gate.json").write_text(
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
