from __future__ import annotations

from pathlib import Path

from src.curriculum.stage_manager import StageManager, StageSpec
from src.training.curriculum_loop import (
    CurriculumLoopConfig,
    CurriculumTrainingLoop,
    aggregate_stage_metrics,
)
from src.training.supervisor import SupervisorConfig, TrainingSupervisor


def test_curriculum_loop_advances_only_after_measured_gate(tmp_path: Path) -> None:
    stage = StageSpec(
        1,
        "test_stage",
        {},
        2,
        {"completion_rate": ("min", 1.0), "collision_rate": ("max", 0.0)},
    )
    manager = StageManager((stage,))
    supervisor = TrainingSupervisor(
        tmp_path / "diagnosis",
        SupervisorConfig(plateau_evaluation_windows=3),
    )
    loop = CurriculumTrainingLoop(
        stage_manager=manager,
        supervisor=supervisor,
        output_dir=tmp_path / "curriculum",
        config=CurriculumLoopConfig(
            maximum_episodes_per_stage=3,
            evaluation_interval=1,
            auto_tune_after_episodes=3,
        ),
    )

    def runner(**kwargs):
        del kwargs
        return {
            "completion_rate": 1.0,
            "collision_count": 0,
            "deadlock_count": 0,
            "hard_counters": {},
            "episode_reward": 1.0,
        }

    decision = loop.run_current_stage(runner)
    assert decision.passed
    assert len(loop.history) == 2
    assert (tmp_path / "curriculum/curriculum_state.json").is_file()


def test_curriculum_loop_uses_registered_safety_preset_after_failure(tmp_path: Path) -> None:
    stage = StageSpec(1, "test", {}, 2, {"collision_rate": ("max", 0.0)})
    supervisor = TrainingSupervisor(
        tmp_path / "diagnosis",
        SupervisorConfig(plateau_evaluation_windows=3),
    )
    loop = CurriculumTrainingLoop(
        stage_manager=StageManager((stage,)),
        supervisor=supervisor,
        output_dir=tmp_path / "curriculum",
        config=CurriculumLoopConfig(2, 1, 1),
    )

    def runner(**kwargs):
        del kwargs
        return {
            "completion_rate": 0.0,
            "collision_count": 1,
            "deadlock_count": 0,
            "hard_counters": {},
            "episode_reward": 0.0,
        }

    decision = loop.run_current_stage(runner)
    assert not decision.passed
    assert loop.current_preset_name == "safety_emphasis"
    assert loop.history[0]["boundary_change"]["effective_from_episode"] == 2


def test_batch_service_metrics_are_aggregated_for_stage_gate() -> None:
    metrics = aggregate_stage_metrics(
        [
            {
                "maximum_grants_per_decision": 3,
                "mean_grants_per_granting_decision": 1.5,
                "clearance_decision_fraction": 0.05,
                "parallel_grant_decision_count": 2,
                "multi_movement_grant_decision_count": 1,
            },
            {
                "maximum_grants_per_decision": 2,
                "mean_grants_per_granting_decision": 1.25,
                "clearance_decision_fraction": 0.1,
                "parallel_grant_decision_count": 0,
                "multi_movement_grant_decision_count": 0,
            },
        ]
    )

    assert metrics.maximum_grants_per_decision == 2.5
    assert metrics.mean_grants_per_granting_decision == 1.375
    assert metrics.clearance_decision_fraction == 0.07500000000000001
    assert metrics.parallel_grant_episode_rate == 0.5
    assert metrics.multi_movement_grant_episode_rate == 0.5


def test_paired_no_regression_metrics_are_aggregated() -> None:
    metrics = aggregate_stage_metrics(
        [
            {
                "paired_contract_passed": True,
                "paired_no_regression_passed": True,
                "paired_safety_noninferior": True,
                "paired_icv_wait_improvement_seconds": 0.2,
                "paired_icv_time_loss_improvement_seconds": 0.4,
                "paired_critical_conflict_reduction": 1,
            },
            {
                "paired_contract_passed": True,
                "paired_no_regression_passed": False,
                "paired_safety_noninferior": True,
                "paired_icv_wait_improvement_seconds": 0.1,
                "paired_icv_time_loss_improvement_seconds": 0.2,
                "paired_critical_conflict_reduction": 0,
            },
        ]
    )

    assert metrics.paired_contract_episode_rate == 1.0
    assert metrics.paired_no_regression_episode_rate == 0.5
    assert metrics.safety_noninferiority_episode_rate == 1.0
    assert abs(metrics.mean_icv_wait_improvement_seconds - 0.15) < 1.0e-12
    assert metrics.mean_critical_conflict_reduction == 0.5


def test_emergency_braking_is_a_curriculum_hard_error() -> None:
    metrics = aggregate_stage_metrics(
        [
            {
                "hard_counters": {},
                "sumo_warning_counts": {"emergency_braking_count": 1},
            }
        ]
    )

    assert metrics.hard_error_count == 1


def test_native_background_emergency_braking_is_not_a_model_hard_error() -> None:
    metrics = aggregate_stage_metrics(
        [
            {
                "hard_counters": {},
                "sumo_warning_counts": {
                    "emergency_braking_count": 1,
                    "controlled_emergency_braking_count": 0,
                    "background_emergency_braking_count": 1,
                },
            }
        ]
    )

    assert metrics.hard_error_count == 0


def test_reservation_diffusion_gate_requires_actual_prediction() -> None:
    metrics = aggregate_stage_metrics(
        [
            {
                "diffusion_risk_evaluation_count": 100,
                "hierarchical_runtime_audit": {
                    "reservation_diffusion_risk_evaluation_count": 3,
                    "reservation_diffusion_prediction_count": 0,
                },
            },
            {
                "diffusion_risk_evaluation_count": 100,
                "model_runtime_audit": {
                    "reservation_diffusion_risk_evaluation_count": 4,
                    "reservation_diffusion_prediction_count": 4,
                },
            },
        ]
    )

    assert metrics.diffusion_episode_rate == 0.5
