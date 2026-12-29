from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import yaml

from src.baselines.rule_episode_runner import (
    DemandGenerationAuditError,
    RuleEpisodeRunner,
    load_rule_config,
)
from src.control.runtime_backends import build_online_runtime, junction_center
from src.curriculum.stage_manager import StageManager
from src.evaluation.paired_penetration import run_paired_penetration_episode
from src.training.curriculum_acceptance import STAGE_CONFIGS
from src.training.curriculum_loop import aggregate_stage_metrics
from src.training.supervisor import SupervisorConfig, TrainingSupervisor


PHASE_DIFFUSION = (
    "outputs/hierarchical_dreamer/"
    "roadside_diffusion_v2_causal_final_approved_20260810"
)
PHASE_ACTOR = (
    "outputs/hierarchical_dreamer/"
    "roadside_actor_v2_causal_final_approved_20260810"
)
VEHICLE_WORLD_MODEL = "outputs/vehicle_dreamer/world_model_full_offline/best_checkpoint"
VEHICLE_ACTOR = (
    "outputs/vehicle_dreamer/roadside_conditioned_d7_20260810/best_checkpoint"
)


def run_model_curriculum_acceptance(
    *,
    project_root: Path,
    stage_id: int,
    episodes: int,
    output_dir: Path,
    episode_seconds: float | None = None,
    resume: bool = False,
    episode_start: int = 1,
    reservation_diffusion_checkpoint: Path | None = None,
    reservation_shadow_only: bool = False,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    output = Path(output_dir).resolve()
    if stage_id not in STAGE_CONFIGS or episodes <= 0 or episode_start <= 0:
        raise ValueError("Curriculum stage and episode count are invalid.")
    if episode_seconds is not None and episode_seconds <= 0.0:
        raise ValueError("episode_seconds must be positive when provided.")
    if not output.is_relative_to(root):
        raise ValueError("Curriculum output must remain inside the project root.")
    output.mkdir(parents=True, exist_ok=True)

    architecture = yaml.safe_load(
        (root / "configs/hierarchical_dreamer.yaml").read_text(encoding="utf-8")
    )
    artifacts = architecture["artifacts"]
    selected_reservation_diffusion = (
        Path(reservation_diffusion_checkpoint).resolve()
        if reservation_diffusion_checkpoint is not None
        else (root / str(artifacts["reservation_diffusion"])).parent
    )
    stage4_gate = _json(root / str(artifacts["stage4_vlm_gate"]))
    online_gate = _json(
        root
        / "outputs/hierarchical_dreamer/"
        "reservation_online_paired_canary_v15_continuous_slot_tracking_20ep_20260811/"
        "online_activation_gate.json"
    )
    if reservation_shadow_only:
        online_gate = dict(online_gate)
        online_gate["reservation_shadow_only"] = True
    if not online_gate.get("ready_for_online_control"):
        raise RuntimeError("Reviewed reservation online activation gate is not ready.")

    base = yaml.safe_load(
        (root / STAGE_CONFIGS[stage_id]).read_text(encoding="utf-8")
    )
    formal_duration = episode_seconds is None
    penetration = float(base["icv_penetration"])
    metadata = {
        "movement_map": _json(root / "data/metadata/movement_map.json"),
        "conflict_matrix": _json(
            root / "data/metadata/junction_82_conflict_matrix.json"
        ),
        "phase_library": _json(
            root / "data/metadata/junction_82_phase_library.json"
        ),
    }
    center = junction_center(root / "data/sumo/chongqing_full.net.xml", "82")
    reservation_rule = load_rule_config(
        root / "configs/rule_baseline_reservation.yaml"
    )
    runner = RuleEpisodeRunner(root)
    summaries: list[dict[str, Any]] = []

    episode = episode_start
    maximum_candidate_episode = episode_start + episodes * 4
    while len(summaries) < episodes:
        if episode >= maximum_candidate_episode:
            raise RuntimeError(
                "Too many curriculum scenarios failed demand generation audit."
            )
        episode_dir = output / "episodes" / f"episode_{episode:04d}"
        summary_path = episode_dir / (
            "controlled/episode_summary.json"
            if stage_id >= 3
            else "online/episode_summary.json"
        )
        rejection_path = episode_dir / "scenario_rejection.json"
        if resume and summary_path.is_file():
            summaries.append(_json(summary_path))
            episode += 1
            continue
        if resume and rejection_path.is_file():
            episode += 1
            continue
        seed = int(base["seed"]) + stage_id * 10_000 + episode - 1
        def runtime_factory(
            runtime_output: Path,
            runtime_penetration: float,
            runtime_seed: int,
        ) -> Any:
            return build_online_runtime(
                online_gate=online_gate,
                output_dir=runtime_output,
                movement_map=metadata["movement_map"],
                conflict_matrix=metadata["conflict_matrix"],
                phase_library=metadata["phase_library"],
                rule_config=reservation_rule,
                traffic_level="low",
                icv_penetration=runtime_penetration,
                junction_center_xy=center,
                roadside_replay_manifest=(
                    root / str(artifacts["roadside_replay"])
                ),
                roadside_world_model_checkpoint=(
                    root / str(artifacts["roadside_world_model"])
                ).parent,
                vehicle_world_model_checkpoint=root / VEHICLE_WORLD_MODEL,
                diffusion_checkpoint=root / PHASE_DIFFUSION,
                roadside_actor_checkpoint=root / PHASE_ACTOR,
                vehicle_actor_checkpoint=root / VEHICLE_ACTOR,
                reservation_diffusion_checkpoint=(
                    selected_reservation_diffusion
                ),
                reservation_actor_checkpoint=(
                    root / str(artifacts["reservation_actor_critic"])
                ).parent,
                seed=runtime_seed,
            )

        baseline_summary: dict[str, Any] | None = None
        comparison: dict[str, Any] | None = None
        try:
            if stage_id >= 3:
                comparison = run_paired_penetration_episode(
                    project_root=root,
                    base_config_path=root / STAGE_CONFIGS[stage_id],
                    output_dir=episode_dir,
                    seed=seed,
                    runtime_factory=runtime_factory,
                    episode_seconds=episode_seconds,
                )
                summary = _json(summary_path)
                runtime_audit = dict(
                    comparison.get("controlled_runtime_audit", {})
                )
                baseline_summary = _json(
                    Path(str(comparison["native_episode_summary"]))
                )
                _attach_paired_metrics(summary, comparison)
            else:
                online_config = _episode_config(
                    root=root,
                    base=base,
                    episode_dir=episode_dir / "online",
                    seed=seed,
                    episode_seconds=episode_seconds,
                    rule_config="configs/rule_baseline_reservation.yaml",
                )
                runtime = runtime_factory(
                    episode_dir / "online" / "runtime", penetration, seed
                )
                summary = runner.run(
                    online_config,
                    hierarchical_runtime=runtime,
                    supervisor=TrainingSupervisor(
                        episode_dir / "online" / "supervision",
                        SupervisorConfig(
                            deadlock_speed_threshold=0.1,
                            deadlock_consecutive_steps=120,
                            reservation_slot_denial_consecutive_steps=120,
                        ),
                    ),
                )
                runtime_audit = runtime.audit()
        except DemandGenerationAuditError as error:
            _write_scenario_rejection(
                rejection_path,
                episode=episode,
                seed=seed,
                source=("paired" if stage_id >= 3 else "online"),
                error=error,
            )
            episode += 1
            continue
        summary["curriculum_stage_id"] = stage_id
        summary["curriculum_seed"] = seed
        summary["model_runtime_audit"] = runtime_audit
        summary["reservation_diffusion_checkpoint"] = str(
            selected_reservation_diffusion
        )
        summary["reservation_shadow_only"] = reservation_shadow_only
        summary["mean_delay_improvement"] = _delay_improvement(
            summary, baseline_summary
        )
        if stage_id == 8:
            summary["long_tail_success_rate"] = float(
                stage4_gate.get("long_tail_success_rate", 0.0)
            )
            summary["vlm_semantic_passed"] = bool(
                stage4_gate.get("vlm_semantic_passed")
            )
            summary["vlm_guidance_count"] = int(
                stage4_gate.get("vlm_semantic_passed", False)
            )
        summary["formal_stage_duration"] = formal_duration
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
        )
        summaries.append(summary)
        progress = _write_progress(
            output,
            stage_id=stage_id,
            requested=episodes,
            formal_duration=formal_duration,
            summaries=summaries,
            stage4_gate=stage4_gate,
        )
        print(
            f"curriculum stage {stage_id} episode "
            f"{len(summaries)}/{episodes} (global {episode}): "
            f"completion={float(summary.get('completion_rate', 0.0)):.3f} "
            f"collision={int(summary.get('collision_count', 0))} "
            f"deadlock={int(summary.get('deadlock_count', 0))} "
            f"model_episodes={progress['actual_model_episode_count']}"
        )
        episode += 1

    return _write_progress(
        output,
        stage_id=stage_id,
        requested=episodes,
        formal_duration=formal_duration,
        summaries=summaries,
        stage4_gate=stage4_gate,
    )


def _write_progress(
    output: Path,
    *,
    stage_id: int,
    requested: int,
    formal_duration: bool,
    summaries: list[dict[str, Any]],
    stage4_gate: dict[str, Any],
) -> dict[str, Any]:
    metrics = aggregate_stage_metrics(summaries)
    manager = StageManager()
    manager.current_stage_id = stage_id
    decision = manager.evaluate(metrics)
    actual_model_episodes = sum(
        int(
            int(item.get("dreamer_roadside_execution_count", 0)) > 0
            and int(item.get("dreamer_vehicle_decision_count", 0)) > 0
        )
        for item in summaries
    )
    eligible = bool(
        formal_duration
        and len(summaries) >= requested
        and decision.passed
        and actual_model_episodes == len(summaries)
        and not any(bool(item.get("reservation_shadow_only")) for item in summaries)
        and (stage_id != 8 or stage4_gate.get("passed"))
    )
    payload = {
        "schema_version": "reservation_model_curriculum_acceptance_v2_paired",
        "stage": asdict(manager.current),
        "episodes_requested": requested,
        "episodes_completed": len(summaries),
        "formal_stage_duration": formal_duration,
        "metrics": asdict(metrics),
        "decision": asdict(decision),
        "actual_model_episode_count": actual_model_episodes,
        "stage4_vlm_gate": stage4_gate.get("passed") if stage_id == 8 else None,
        "eligible_for_stage_promotion": eligible,
        "episode_summaries": [
            str(Path(item["output_dir"]) / "episode_summary.json")
            for item in summaries
        ],
    }
    (output / "model_acceptance.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    (output / "stage_metrics.json").write_text(
        json.dumps(asdict(metrics), indent=2, sort_keys=True), encoding="utf-8"
    )
    return payload


def _episode_config(
    *,
    root: Path,
    base: dict[str, Any],
    episode_dir: Path,
    seed: int,
    episode_seconds: float | None,
    rule_config: str,
) -> Path:
    raw = deepcopy(base)
    raw["seed"] = seed
    raw["run_type"] = "reservation_model_curriculum_acceptance"
    raw["rule_baseline"] = {"config_file": rule_config}
    if episode_seconds is not None:
        warmup = min(10.0, episode_seconds * 0.15)
        cooldown = min(15.0, episode_seconds * 0.25)
        raw["warmup_seconds"] = warmup
        raw["simulation_seconds"] = max(
            float(raw["simulation_step"]), episode_seconds - warmup - cooldown
        )
        raw["cooldown_seconds"] = cooldown
    relative = episode_dir.relative_to(root)
    raw["paths"] = dict(raw["paths"])
    raw["paths"].update(
        {
            "route_file": str(relative / "traffic.rou.xml"),
            "generation_summary": str(relative / "traffic_generation_summary.json"),
            "output_dir": str(relative),
        }
    )
    episode_dir.mkdir(parents=True, exist_ok=True)
    path = episode_dir / "scenario_config.yaml"
    path.write_text(
        yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return path


def _delay_improvement(
    online: dict[str, Any], baseline: dict[str, Any] | None
) -> float:
    if baseline is None:
        return 0.0
    online_delay = float(
        online.get("measurement_metrics", {}).get(
            "average_waiting_time", online.get("average_waiting_time", 0.0)
        )
    )
    baseline_delay = float(
        baseline.get("measurement_metrics", {}).get(
            "average_waiting_time", baseline.get("average_waiting_time", 0.0)
        )
    )
    if baseline_delay <= 1.0e-9:
        return 0.0
    return (baseline_delay - online_delay) / baseline_delay


def _attach_paired_metrics(
    summary: dict[str, Any], comparison: dict[str, Any]
) -> None:
    route_identity = comparison.get("route_identity", {})
    vehicle_identity = comparison.get("vehicle_manifest_identity", {})
    pair_contract = comparison.get("pair_contract", {})
    gates = comparison.get("supervision_gates", {})
    paired_delta = comparison.get("paired_delta", {})
    icv_delta = paired_delta.get("icv", {})
    native = comparison.get("native", {})
    controlled = comparison.get("controlled", {})
    native_safety = native.get("surrogate_safety", {})
    controlled_safety = controlled.get("surrogate_safety", {})
    safety_gate_names = (
        "collision_noninferiority",
        "critical_conflict_noninferiority",
        "emergency_braking_noninferiority",
        "teleport_noninferiority",
    )
    summary.update(
        {
            "paired_contract_passed": bool(
                route_identity.get("passed")
                and vehicle_identity.get("passed")
                and pair_contract.get("only_control_condition_differs")
            ),
            "paired_no_regression_passed": bool(
                comparison.get("no_regression_passed")
            ),
            "paired_safety_noninferior": all(
                bool(gates.get(name)) for name in safety_gate_names
            ),
            "paired_icv_wait_improvement_seconds": -float(
                icv_delta.get("mean_waiting_time_delta_seconds", 0.0)
            ),
            "paired_icv_time_loss_improvement_seconds": -float(
                icv_delta.get("mean_time_loss_delta_seconds", 0.0)
            ),
            "paired_critical_conflict_reduction": float(
                native_safety.get("critical_encounter_count", 0)
            )
            - float(controlled_safety.get("critical_encounter_count", 0)),
            "paired_maximum_icv_wait_regression_seconds": float(
                icv_delta.get(
                    "maximum_waiting_time_regression_seconds", 0.0
                )
            ),
            "paired_comparison_schema": comparison.get("schema_version"),
        }
    )


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _write_scenario_rejection(
    path: Path,
    *,
    episode: int,
    seed: int,
    source: str,
    error: DemandGenerationAuditError,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": "curriculum_scenario_rejection_v1",
                "episode": episode,
                "seed": seed,
                "source": source,
                "reason": "demand_generation_audit",
                "message": str(error),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
