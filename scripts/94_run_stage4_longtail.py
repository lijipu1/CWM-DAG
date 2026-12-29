from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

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
from src.env.bev_renderer import BEVBounds, BEVRenderer  # noqa: E402
from src.env.long_tail_scenarios import (  # noqa: E402
    LONG_TAIL_EVENT_CODES,
    LongTailScenarioConfig,
    LongTailScenarioHook,
)
from src.models.vlm_planner import (  # noqa: E402
    EpisodeVLMGuidanceCoordinator,
    StructuredVLMPlanner,
    build_vlm_provider,
)
from src.training.supervisor import SupervisorConfig, TrainingSupervisor  # noqa: E402


DEFAULT_OUTPUT = ROOT / "outputs/hierarchical_dreamer/stage4_longtail_v1_20260810"
ROAD_REPLAY = ROOT / "outputs/hierarchical_dreamer/roadside_replay_v2/manifest.json"
ROAD_WM = (
    ROOT / "outputs/hierarchical_dreamer/roadside_world_model_v2_approved_20260810"
)
VEHICLE_WM = ROOT / "outputs/vehicle_dreamer/world_model_full_offline/best_checkpoint"
DIFFUSION = (
    ROOT
    / "outputs/hierarchical_dreamer/roadside_diffusion_v2_causal_final_approved_20260810"
)
PHASE_ACTOR = (
    ROOT
    / "outputs/hierarchical_dreamer/roadside_actor_v2_causal_final_approved_20260810"
)
RESERVATION_DIFFUSION = ROOT / (
    "outputs/hierarchical_dreamer/"
    "reservation_diffusion_v4_agent_windows23_critical4m_approved_20260811"
)
RESERVATION_ACTOR = ROOT / (
    "outputs/hierarchical_dreamer/reservation_actor_counterfactual_v3_approved_20260811"
)
VEHICLE_ACTOR = (
    ROOT / "outputs/vehicle_dreamer/roadside_conditioned_d7_20260810/best_checkpoint"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run paired Stage-4 SUMO long-tail episodes."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--provider",
        choices=("baseline", "structured_local", "openai_compatible"),
        default="baseline",
    )
    parser.add_argument("--episode-seconds", type=float, default=60.0)
    parser.add_argument("--online-canary-gate", type=Path, required=True)
    parser.add_argument("--phase-actor", type=Path, default=PHASE_ACTOR)
    parser.add_argument(
        "--reservation-diffusion", type=Path, default=RESERVATION_DIFFUSION
    )
    parser.add_argument("--reservation-actor", type=Path, default=RESERVATION_ACTOR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.episode_seconds < 30.0:
        raise ValueError("Stage-4 episodes must be at least 30 seconds.")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    activation = _activation_gate(
        args.online_canary_gate,
        args.reservation_diffusion,
        args.reservation_actor,
    )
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
    excluded_attempts: list[dict[str, Any]] = []
    coordinator_audits: dict[str, Any] = {}
    attempt_index = 0
    for kind in ("low_friction", "conflict_obstacle", "emergency_vehicle"):
        hook_template = LongTailScenarioHook(LongTailScenarioConfig(kind))
        coordinator = _coordinator(
            provider_name=args.provider,
            output_dir=output / "vlm" / kind,
            center=center,
            expected_hazard_codes=hook_template.event_codes,
        )
        for pair_episode in range(2):
            episode_index = len(rows)
            accepted = False
            for _replacement in range(8):
                seed = 401 + attempt_index
                role = "observe" if pair_episode == 0 else "apply"
                name = f"stage4_{kind}_{role}_attempt{attempt_index:02d}_seed{seed}"
                episode_dir = output / "episodes" / name
                hook = LongTailScenarioHook(LongTailScenarioConfig(kind))
                coordinator.set_structured_scene_provider(hook.structured_observations)
                active_guidance = coordinator.begin_episode(
                    pair_episode, event_codes=()
                )
                config_path = _write_episode_config(
                    output / "configs" / f"{name}.yaml",
                    episode_dir=episode_dir,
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
                    traffic_level="low",
                    icv_penetration=0.8,
                    junction_center_xy=center,
                    roadside_replay_manifest=ROAD_REPLAY,
                    roadside_world_model_checkpoint=ROAD_WM,
                    vehicle_world_model_checkpoint=VEHICLE_WM,
                    diffusion_checkpoint=DIFFUSION,
                    roadside_actor_checkpoint=args.phase_actor.resolve(),
                    vehicle_actor_checkpoint=VEHICLE_ACTOR,
                    reservation_diffusion_checkpoint=(
                        args.reservation_diffusion.resolve()
                    ),
                    reservation_actor_checkpoint=args.reservation_actor.resolve(),
                    guidance_provider=coordinator,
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
                try:
                    summary = RuleEpisodeRunner(ROOT).run(
                        config_path,
                        hierarchical_runtime=runtime,
                        supervisor=supervisor,
                        scenario_hook=hook,
                    )
                except RuntimeError as exc:
                    if "generated vehicle count ratio" not in str(exc):
                        raise
                    exclusion = {
                        "attempt_index": attempt_index,
                        "scenario": kind,
                        "pair_episode": pair_episode,
                        "seed": seed,
                        "reason": str(exc),
                        "excluded_from_stage4_gate": True,
                    }
                    excluded_attempts.append(exclusion)
                    exclusion_path = episode_dir / "excluded_attempt.json"
                    exclusion_path.parent.mkdir(parents=True, exist_ok=True)
                    exclusion_path.write_text(
                        json.dumps(exclusion, indent=2, sort_keys=True),
                        encoding="utf-8",
                    )
                    print(
                        f"stage4 attempt {attempt_index} excluded by demand audit: {exc}"
                    )
                    attempt_index += 1
                    continue
                summary.update(
                    {
                        "stage4_scenario": kind,
                        "stage4_pair_episode": pair_episode,
                        "stage4_attempt_index": attempt_index,
                        "stage4_active_guidance_source": active_guidance.source,
                        "stage4_runtime_audit": runtime.overlay.audit(),
                        "stage4_reservation_runtime_audit": runtime.audit(),
                        **_reservation_decision_audit(
                            episode_dir / "phase_decisions.csv"
                        ),
                    }
                )
                summary_path = episode_dir / "episode_summary.json"
                summary_path.write_text(
                    json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
                )
                rows.append(summary)
                print(
                    f"stage4 {episode_index + 1}/6 {name}: "
                    f"activated={hook.audit()['event_activated']} "
                    f"collision={summary.get('collision_count', 0)} "
                    f"deadlock={summary.get('deadlock_count', 0)}"
                )
                attempt_index += 1
                accepted = True
                break
            if not accepted:
                raise RuntimeError(
                    f"No demand-valid Stage-4 episode for {kind}/{pair_episode} after 8 attempts."
                )
        coordinator_audits[kind] = coordinator.audit()
    gate = _write_gate(
        output,
        rows,
        coordinator_audits,
        provider=args.provider,
        excluded_attempts=excluded_attempts,
    )
    print(json.dumps(gate, indent=2, sort_keys=True))


def _coordinator(
    *,
    provider_name: str,
    output_dir: Path,
    center: tuple[float, float],
    expected_hazard_codes: tuple[str, ...],
) -> EpisodeVLMGuidanceCoordinator:
    config = yaml.safe_load(
        (ROOT / "configs/hierarchical_dreamer.yaml").read_text(encoding="utf-8")
    )["vlm"]
    config = dict(config)
    config["provider"] = provider_name
    if provider_name == "openai_compatible":
        missing = [
            name for name in ("VLM_ENDPOINT", "VLM_MODEL") if not os.environ.get(name)
        ]
        if missing:
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "external_vlm_blocker.json").write_text(
                json.dumps(
                    {
                        "blocked": True,
                        "missing_environment_variables": missing,
                        "no_external_vlm_request_sent": True,
                    },
                    indent=2,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            raise RuntimeError(
                f"Stage-4 external VLM is missing environment variables: {missing}"
            )
    provider = build_vlm_provider(config)
    planner = StructuredVLMPlanner(
        provider,
        frequency_hz=None if provider_name == "openai_compatible" else 0.5,
        reward_keys=(
            "throughput",
            "delay",
            "safety",
            "smooth_phase",
            "coordination_stability",
        ),
        hazard_code_vocabulary=tuple(LONG_TAIL_EVENT_CODES.values()),
    )
    renderer = BEVRenderer(
        BEVBounds(
            center[0] - 100.0, center[0] + 100.0, center[1] - 100.0, center[1] + 100.0
        )
    )
    return EpisodeVLMGuidanceCoordinator(
        planner,
        renderer,
        output_dir=output_dir,
        event_codes=expected_hazard_codes,
        expected_hazard_codes=expected_hazard_codes,
    )


def _activation_gate(
    canary_path: Path, diffusion_dir: Path, actor_dir: Path
) -> dict[str, Any]:
    canary_path = canary_path.resolve()
    diffusion_dir = diffusion_dir.resolve()
    actor_dir = actor_dir.resolve()
    canary = _read_json(canary_path)
    diffusion = _read_json(diffusion_dir / "manifest.json")
    actor = _read_json(actor_dir / "manifest.json")
    checks = {
        "online_canary_passed": bool(canary.get("passed")),
        "online_canary_episode_count": int(canary.get("episode_count", 0)) >= 20,
        "online_observation_schema_current": canary.get("control_observation_schema")
        == CONTROL_OBSERVATION_SCHEMA,
        "diffusion_control_approved": bool(diffusion.get("approved_for_control")),
        "actor_control_approved": bool(actor.get("approved_for_control")),
        "actor_hash_matches_canary": actor.get("checkpoint_sha256")
        == canary.get("reservation_actor_checkpoint_sha256"),
        "diffusion_predictions_observed": int(
            canary.get("reservation_diffusion_prediction_count", 0)
        )
        > 0,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Stage-4 activation is blocked: {checks}")
    return {
        "ready_for_online_control": True,
        "control_observation_schema": CONTROL_OBSERVATION_SCHEMA,
        "checks": checks,
        "online_canary_gate": str(canary_path),
        "online_canary_gate_sha256": _sha256(canary_path),
        "reservation_actor_checkpoint_sha256": actor.get("checkpoint_sha256"),
        "reservation_diffusion_checkpoint_sha256": diffusion.get("checkpoint_sha256"),
        "reservation_minimum_alternative_score_margin": 0.35,
        "vehicle_minimum_wait_probability": 0.50,
    }


def _write_episode_config(
    path: Path, *, episode_dir: Path, seed: int, episode_seconds: float
) -> Path:
    template = yaml.safe_load(
        (ROOT / "configs/curriculum/stage_6_fixed_80_longtail.yaml").read_text(
            encoding="utf-8"
        )
    )
    template["seed"] = seed
    template["run_type"] = "hierarchical_dreamer_stage4_longtail"
    template["rule_baseline"] = {
        "config_file": "configs/rule_baseline_reservation.yaml"
    }
    warmup = min(10.0, episode_seconds * 0.2)
    cooldown = min(10.0, episode_seconds * 0.2)
    template["warmup_seconds"] = warmup
    template["simulation_seconds"] = episode_seconds - warmup - cooldown
    template["cooldown_seconds"] = cooldown
    relative = episode_dir.relative_to(ROOT)
    template["paths"]["route_file"] = str(relative / "traffic.rou.xml")
    template["paths"]["generation_summary"] = str(
        relative / "traffic_generation_summary.json"
    )
    template["paths"]["output_dir"] = str(relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(template, sort_keys=False), encoding="utf-8")
    return path


def _write_gate(
    output: Path,
    rows: list[dict[str, Any]],
    coordinator_audits: dict[str, Any],
    *,
    provider: str,
    excluded_attempts: list[dict[str, Any]],
) -> dict[str, Any]:
    hard_errors = sum(
        sum(int(value) for value in row.get("hard_counters", {}).values())
        + int(row.get("hierarchical_model_error_count", 0))
        + int(
            row.get("long_tail_scenario_audit", {}).get("sumo_command_error_count", 0)
        )
        for row in rows
    )
    successful = sum(
        int(
            row.get("long_tail_scenario_audit", {}).get("event_activated")
            and int(row.get("collision_count", 0)) == 0
            and int(row.get("deadlock_count", 0)) == 0
        )
        for row in rows
    )
    fallback_safety = bool(
        len(rows) == 6 and successful == len(rows) and hard_errors == 0
    )
    reservation_actor_executions = sum(
        int(row.get("reservation_model_execution_count", 0)) for row in rows
    )
    reservation_abstentions = sum(
        int(row.get("reservation_diffusion_abstention_count", 0))
        + int(
            row.get("stage4_reservation_runtime_audit", {}).get(
                "reservation_diffusion_unavailable_fallback_count", 0
            )
        )
        for row in rows
    )
    reservation_dreamer_executions = sum(
        int(row.get("dreamer_reservation_execution_count", 0)) for row in rows
    )
    reservation_runtime_calls = sum(
        int(
            row.get("stage4_reservation_runtime_audit", {}).get(
                "runtime_reservation_call_count", 0
            )
        )
        for row in rows
    )
    reservation_risk_evaluations = sum(
        int(
            row.get("stage4_reservation_runtime_audit", {}).get(
                "reservation_diffusion_risk_evaluation_count", 0
            )
        )
        for row in rows
    )
    reservation_ood = sum(
        int(
            row.get("stage4_reservation_runtime_audit", {}).get(
                "reservation_diffusion_ood_count", 0
            )
        )
        for row in rows
    )
    reservation_predictions = sum(
        int(
            row.get("stage4_reservation_runtime_audit", {}).get(
                "reservation_diffusion_prediction_count", 0
            )
        )
        for row in rows
    )
    reservation_inference_errors = sum(
        int(
            row.get("stage4_reservation_runtime_audit", {}).get(
                "reservation_diffusion_inference_error_count", 0
            )
        )
        for row in rows
    )
    reservation_model_control = bool(
        reservation_runtime_calls > 0
        and reservation_dreamer_executions > 0
        and reservation_risk_evaluations > 0
        and reservation_predictions + reservation_ood == reservation_risk_evaluations
        and reservation_inference_errors == 0
    )
    longtail_ood_fail_closed = bool(
        reservation_ood > 0
        and reservation_abstentions > 0
        and reservation_predictions == 0
        and reservation_ood == reservation_risk_evaluations
        and reservation_abstentions == reservation_dreamer_executions
    )
    semantic = bool(
        provider in {"openai_compatible", "structured_local"}
        and all(
            audit.get("expected_hazard_hit_count", 0) > 0
            and audit.get("active_hazard_query_count", 0) > 0
            and audit.get("hazard_false_positive_count", 1) == 0
            and audit.get("hazard_wrong_class_count", 1) == 0
            and audit.get("guidance_applies_at_episode_boundary_only")
            for audit in coordinator_audits.values()
        )
    )
    gate = {
        "schema_version": "stage4_vlm_longtail_gate_v1",
        "provider": provider,
        "episode_count": len(rows),
        "scenario_count": 3,
        "paired_observe_apply_episodes": True,
        "excluded_demand_attempt_count": len(excluded_attempts),
        "excluded_demand_attempts": excluded_attempts,
        "collision_count": sum(int(row.get("collision_count", 0)) for row in rows),
        "deadlock_count": sum(int(row.get("deadlock_count", 0)) for row in rows),
        "hard_error_count": hard_errors,
        "control_observation_schema": CONTROL_OBSERVATION_SCHEMA,
        "target_vehicles_per_hour": 1400,
        "fixed_icv_penetration": 0.8,
        "spawn_distance_to_stop_line_m": 65.0,
        "control_zone_distance_m": 50.0,
        "reservation_actor_execution_count": reservation_actor_executions,
        "reservation_dreamer_execution_count": reservation_dreamer_executions,
        "reservation_runtime_call_count": reservation_runtime_calls,
        "reservation_diffusion_risk_evaluation_count": (reservation_risk_evaluations),
        "reservation_diffusion_ood_count": reservation_ood,
        "reservation_diffusion_abstention_count": reservation_abstentions,
        "reservation_diffusion_prediction_count": reservation_predictions,
        "reservation_diffusion_inference_error_count": (reservation_inference_errors),
        "actual_reservation_model_control_observed": reservation_model_control,
        "longtail_ood_fail_closed": longtail_ood_fail_closed,
        "long_tail_success_rate": successful / max(len(rows), 1),
        "fallback_safety_passed": fallback_safety,
        "vlm_semantic_passed": semantic,
        "passed": fallback_safety and semantic and reservation_model_control,
        "coordinator_audits": coordinator_audits,
        "episode_summaries": [
            str(Path(row["output_dir"]) / "episode_summary.json") for row in rows
        ],
    }
    (output / "stage4_gate.json").write_text(
        json.dumps(gate, indent=2, sort_keys=True), encoding="utf-8"
    )
    return gate


def _reservation_decision_audit(path: Path) -> dict[str, int]:
    actor_executions = 0
    diffusion_abstentions = 0
    model_errors = 0
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            source = str(row.get("reservation_selection_source", ""))
            actor_executions += int(source.startswith("dreamerv3_rs_reservation_actor"))
            diffusion_abstentions += int(
                source == "dreamerv3_rs_reservation_diffusion_abstain_rule_candidate"
            )
            model_errors += int(bool(row.get("reservation_model_error")))
    return {
        "reservation_model_execution_count": actor_executions,
        "reservation_diffusion_abstention_count": diffusion_abstentions,
        "reservation_model_error_count": model_errors,
    }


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
