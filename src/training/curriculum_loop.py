from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from src.curriculum.stage_manager import StageDecision, StageManager, StageMetrics, StageSpec
from src.training.supervisor import EpisodeBoundaryConfigCatalog, FailureEvent, TrainingSupervisor


class CurriculumEpisodeRunner(Protocol):
    def __call__(
        self,
        *,
        stage: StageSpec,
        episode: int,
        preset: Mapping[str, Any],
        supervisor: TrainingSupervisor,
    ) -> Mapping[str, Any]:
        ...


@dataclass(frozen=True)
class CurriculumLoopConfig:
    maximum_episodes_per_stage: int = 1000
    evaluation_interval: int = 25
    auto_tune_after_episodes: int = 500

    def __post_init__(self) -> None:
        if min(
            self.maximum_episodes_per_stage,
            self.evaluation_interval,
            self.auto_tune_after_episodes,
        ) <= 0:
            raise ValueError("Curriculum loop intervals must be positive.")


DEFAULT_PRESETS: dict[str, dict[str, Any]] = {
    "nominal": {
        "safety_weight_multiplier": 1.0,
        "collision_threshold_multiplier": 1.0,
        "wait_penalty_threshold_multiplier": 1.0,
    },
    "safety_emphasis": {
        "safety_weight_multiplier": 1.2,
        "collision_threshold_multiplier": 0.8,
        "wait_penalty_threshold_multiplier": 1.0,
    },
    "mobility_recovery": {
        "safety_weight_multiplier": 1.0,
        "collision_threshold_multiplier": 1.0,
        "wait_penalty_threshold_multiplier": 0.8,
    },
}


class CurriculumTrainingLoop:
    """Measured stage progression with rollback and registered boundary tuning."""

    def __init__(
        self,
        *,
        stage_manager: StageManager,
        supervisor: TrainingSupervisor,
        output_dir: Path,
        config: CurriculumLoopConfig | None = None,
        preset_catalog: EpisodeBoundaryConfigCatalog | None = None,
        save_checkpoint: Callable[[int, Mapping[str, Any]], str] | None = None,
        restore_checkpoint: Callable[[str], Any] | None = None,
    ) -> None:
        self.stage_manager = stage_manager
        self.supervisor = supervisor
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or CurriculumLoopConfig()
        self.preset_catalog = preset_catalog or EpisodeBoundaryConfigCatalog(DEFAULT_PRESETS)
        self.save_checkpoint = save_checkpoint
        self.restore_checkpoint = restore_checkpoint
        self.history: list[dict[str, Any]] = []
        self.best_safe_reward = float("-inf")
        self.current_preset_name = "nominal"

    def run_current_stage(self, runner: CurriculumEpisodeRunner) -> StageDecision:
        stage = self.stage_manager.current
        summaries: list[Mapping[str, Any]] = []
        last_decision = self.stage_manager.evaluate(_empty_metrics())
        for episode in range(1, self.config.maximum_episodes_per_stage + 1):
            self.supervisor.low_speed_steps = 0
            preset = self.preset_catalog.select(
                self.current_preset_name, at_episode_boundary=True
            )
            summary = dict(
                runner(
                    stage=stage,
                    episode=episode,
                    preset=preset,
                    supervisor=self.supervisor,
                )
            )
            summaries.append(summary)
            reward = float(summary.get("total_reward", summary.get("episode_reward", 0.0)))
            collision_rate = float(summary.get("collision_count", 0) > 0)
            deadlock_rate = float(summary.get("deadlock_count", 0) > 0)
            hard_errors = _hard_error_count(summary)
            if collision_rate == 0.0 and deadlock_rate == 0.0 and hard_errors == 0:
                if reward > self.best_safe_reward and self.save_checkpoint is not None:
                    checkpoint = self.save_checkpoint(episode, summary)
                    self.supervisor.register_best_checkpoint(checkpoint)
                    self.best_safe_reward = reward
            recovery: Mapping[str, Any] | None = None
            boundary_change: Mapping[str, Any] | None = None
            if summary.get("supervision_failure"):
                event = FailureEvent(**summary["supervision_failure"])
                recovery, boundary_change = self._recover(event, episode)
            if episode % self.config.evaluation_interval == 0:
                metrics = aggregate_stage_metrics(summaries)
                last_decision = self.stage_manager.evaluate(metrics)
                evaluation_event = self.supervisor.observe_evaluation(
                    step=episode,
                    reward=reward,
                    collision_rate=metrics.collision_rate,
                    deadlock_rate=metrics.deadlock_rate,
                    snapshot={
                        "stage": asdict(stage),
                        "metrics": asdict(metrics),
                        "latest_summary": summary,
                        "preset": self.current_preset_name,
                    },
                )
                if (
                    evaluation_event is not None
                    and episode >= self.config.auto_tune_after_episodes
                ):
                    recovery, boundary_change = self._recover(evaluation_event, episode)
                if last_decision.passed:
                    self.stage_manager.advance(last_decision)
                    self.stage_manager.save(self.output_dir / "curriculum_state.json")
            self.history.append(
                {
                    "stage_id": stage.stage_id,
                    "episode": episode,
                    "reward": reward,
                    "collision_rate": collision_rate,
                    "deadlock_rate": deadlock_rate,
                    "hard_error_count": hard_errors,
                    "preset": self.current_preset_name,
                    "recovery": dict(recovery) if recovery else None,
                    "boundary_change": dict(boundary_change) if boundary_change else None,
                    "stage_decision": asdict(last_decision),
                }
            )
            self._write_history()
            if last_decision.passed:
                return last_decision
        return last_decision

    def _recover(
        self, event: FailureEvent, episode: int
    ) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        recovery = self.supervisor.recovery_action(event)
        checkpoint = recovery.get("checkpoint_ref")
        if checkpoint and self.restore_checkpoint is not None:
            self.restore_checkpoint(str(checkpoint))
        preset_name = (
            "safety_emphasis"
            if event.code in {"collision_rate_nonzero", "non_finite_metric", "invalid_speed"}
            else "mobility_recovery"
        )
        selected = self.preset_catalog.select(preset_name, at_episode_boundary=True)
        self.current_preset_name = preset_name
        change = {
            "effective_from_episode": episode + 1,
            "preset": preset_name,
            "values": dict(selected),
            "trigger": event.code,
        }
        return recovery, change

    def _write_history(self) -> None:
        temporary = self.output_dir / "curriculum_history.json.tmp"
        temporary.write_text(json.dumps(self.history, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(self.output_dir / "curriculum_history.json")


def aggregate_stage_metrics(summaries: Sequence[Mapping[str, Any]]) -> StageMetrics:
    if not summaries:
        return _empty_metrics()
    count = len(summaries)
    return StageMetrics(
        episodes=count,
        completion_rate=_mean(summaries, "completion_rate", default=0.0),
        collision_rate=sum(int(item.get("collision_count", 0) > 0) for item in summaries) / count,
        deadlock_rate=sum(int(item.get("deadlock_count", 0) > 0) for item in summaries) / count,
        abrupt_control_rate=_mean(summaries, "abrupt_control_rate", default=0.0),
        mean_delay_improvement=_mean(summaries, "mean_delay_improvement", default=0.0),
        long_tail_success_rate=_mean(summaries, "long_tail_success_rate", default=0.0),
        hard_error_count=sum(_hard_error_count(item) for item in summaries),
        grant_consumption_rate=_ratio_of_sums(
            summaries, "grant_consumed_count", "grant_issued_count", default=1.0
        ),
        spawn_boundary_violation_rate=_ratio_of_sums(
            summaries,
            "spawn_boundary_violation_count",
            "generated_vehicle_count",
            default=0.0,
        ),
        hdv_control_command_count=sum(
            int(item.get("hdv_control_command_count", 0)) for item in summaries
        ),
        maximum_grants_per_decision=_mean(
            summaries, "maximum_grants_per_decision", default=0.0
        ),
        mean_grants_per_granting_decision=_mean(
            summaries, "mean_grants_per_granting_decision", default=0.0
        ),
        clearance_decision_fraction=_mean(
            summaries, "clearance_decision_fraction", default=0.0
        ),
        parallel_grant_episode_rate=sum(
            int(float(item.get("parallel_grant_decision_count", 0)) > 0)
            for item in summaries
        )
        / count,
        multi_movement_grant_episode_rate=sum(
            int(float(item.get("multi_movement_grant_decision_count", 0)) > 0)
            for item in summaries
        )
        / count,
        roadside_model_episode_rate=sum(
            int(float(item.get("dreamer_roadside_execution_count", 0)) > 0)
            for item in summaries
        )
        / count,
        vehicle_model_episode_rate=sum(
            int(float(item.get("dreamer_vehicle_decision_count", 0)) > 0)
            for item in summaries
        )
        / count,
        diffusion_episode_rate=sum(
            int(_diffusion_prediction_count(item) > 0)
            for item in summaries
        )
        / count,
        vlm_episode_rate=sum(
            int(
                bool(item.get("vlm_semantic_passed"))
                or float(item.get("vlm_guidance_count", 0)) > 0
            )
            for item in summaries
        )
        / count,
        paired_contract_episode_rate=sum(
            int(bool(item.get("paired_contract_passed"))) for item in summaries
        )
        / count,
        paired_no_regression_episode_rate=sum(
            int(bool(item.get("paired_no_regression_passed")))
            for item in summaries
        )
        / count,
        safety_noninferiority_episode_rate=sum(
            int(bool(item.get("paired_safety_noninferior")))
            for item in summaries
        )
        / count,
        mean_icv_wait_improvement_seconds=_mean(
            summaries, "paired_icv_wait_improvement_seconds", default=0.0
        ),
        mean_icv_time_loss_improvement_seconds=_mean(
            summaries, "paired_icv_time_loss_improvement_seconds", default=0.0
        ),
        mean_critical_conflict_reduction=_mean(
            summaries, "paired_critical_conflict_reduction", default=0.0
        ),
    )


def _hard_error_count(summary: Mapping[str, Any]) -> int:
    counters = summary.get("hard_counters", {})
    controller_errors = (
        sum(int(value) for value in counters.values())
        if isinstance(counters, Mapping)
        else 0
    )
    warnings = summary.get("sumo_warning_counts", {})
    emergency_braking = (
        int(
            warnings.get(
                "controlled_emergency_braking_count",
                warnings.get("emergency_braking_count", 0),
            )
        )
        if isinstance(warnings, Mapping)
        else 0
    )
    return controller_errors + emergency_braking


def _diffusion_prediction_count(summary: Mapping[str, Any]) -> int:
    for audit_key in ("model_runtime_audit", "hierarchical_runtime_audit"):
        audit = summary.get(audit_key)
        if not isinstance(audit, Mapping):
            continue
        if "reservation_diffusion_risk_evaluation_count" in audit:
            return int(audit.get("reservation_diffusion_prediction_count", 0))
        if "diffusion_prediction_count" in audit:
            return int(audit.get("diffusion_prediction_count", 0))
    return int(summary.get("diffusion_risk_evaluation_count", 0))


def _mean(summaries: Sequence[Mapping[str, Any]], key: str, *, default: float) -> float:
    return sum(float(item.get(key, default)) for item in summaries) / len(summaries)


def _ratio_of_sums(
    summaries: Sequence[Mapping[str, Any]],
    numerator: str,
    denominator: str,
    *,
    default: float,
) -> float:
    denominator_sum = sum(float(item.get(denominator, 0.0)) for item in summaries)
    if denominator_sum <= 0.0:
        return default
    return sum(float(item.get(numerator, 0.0)) for item in summaries) / denominator_sum


def _empty_metrics() -> StageMetrics:
    return StageMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)
