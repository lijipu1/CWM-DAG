from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Mapping, Sequence


RS_COMPONENTS = (
    "throughput",
    "delay",
    "safety",
    "smooth_phase",
)

JOINT_RS_COMPONENTS = (
    "throughput",
    "delay",
    "safety",
    "coordination_stability",
)


@dataclass(frozen=True)
class RoadsideRewardConfig:
    weights: Mapping[str, float]
    collision_risk_threshold: float = 0.05
    collision_risk_penalty: float = 20.0
    phase_switch_cost: float = 1.0
    individual_wait_regression_penalty: float = 2.0
    critical_conflict_difference_scale: float = 5.0

    def __post_init__(self) -> None:
        if set(self.weights) != set(RS_COMPONENTS):
            raise ValueError(f"Roadside reward weights must define {RS_COMPONENTS}.")
        if not 0.0 <= self.collision_risk_threshold <= 1.0:
            raise ValueError("collision_risk_threshold must be in [0, 1].")

    @classmethod
    def default(cls) -> "RoadsideRewardConfig":
        return cls(
            weights={
                "throughput": 1.0,
                "delay": 1.0,
                "safety": 1.0,
                "smooth_phase": 1.0,
            }
        )

    @classmethod
    def for_curriculum_stage(
        cls,
        stage_id: int,
        *,
        training_preset: Mapping[str, float] | None = None,
    ) -> "RoadsideRewardConfig":
        profiles = {
            1: {"throughput": 3.0, "delay": 0.25, "safety": 8.0, "smooth_phase": 0.5},
            2: {"throughput": 5.0, "delay": 1.0, "safety": 10.0, "smooth_phase": 2.0},
            3: {"throughput": 5.0, "delay": 1.1, "safety": 12.0, "smooth_phase": 2.0},
            4: {"throughput": 4.5, "delay": 1.3, "safety": 14.0, "smooth_phase": 2.0},
            5: {"throughput": 4.0, "delay": 1.5, "safety": 15.0, "smooth_phase": 2.0},
            6: {"throughput": 4.0, "delay": 1.5, "safety": 20.0, "smooth_phase": 2.5},
            7: {"throughput": 4.5, "delay": 1.5, "safety": 20.0, "smooth_phase": 2.5},
            8: {"throughput": 4.5, "delay": 1.5, "safety": 25.0, "smooth_phase": 3.0},
            9: {"throughput": 5.0, "delay": 2.0, "safety": 25.0, "smooth_phase": 3.0},
            10: {"throughput": 5.0, "delay": 2.0, "safety": 30.0, "smooth_phase": 3.0},
        }
        if stage_id not in profiles:
            raise ValueError(f"Unsupported curriculum stage: {stage_id}")
        preset = dict(training_preset or {})
        safety_multiplier = float(preset.get("safety_weight_multiplier", 1.0))
        threshold_multiplier = float(preset.get("collision_threshold_multiplier", 1.0))
        weights = dict(profiles[stage_id])
        weights["safety"] *= safety_multiplier
        return cls(
            weights=weights,
            collision_risk_threshold=max(0.01, min(0.2, 0.05 * threshold_multiplier)),
            collision_risk_penalty=20.0,
            phase_switch_cost=1.0,
        )


@dataclass(frozen=True)
class RoadsideRewardBreakdown:
    raw: Mapping[str, float]
    weighted: Mapping[str, float]
    effective_weights: Mapping[str, float] = field(default_factory=dict)

    @property
    def total(self) -> float:
        return float(sum(self.weighted.values()))


class RoadsideRewardCalculator:
    def __init__(self, config: RoadsideRewardConfig | None = None) -> None:
        self.config = config or RoadsideRewardConfig.default()

    def compute(
        self,
        *,
        completed_vehicle_count: int,
        waiting_times: Sequence[float],
        maximum_predicted_collision_probability: float,
        phase_changed: bool,
        reward_multipliers: Mapping[str, float] | None = None,
        baseline_completed_vehicle_count: int | None = None,
        baseline_waiting_times: Sequence[float] | None = None,
        maximum_individual_wait_regression_seconds: float = 0.0,
        critical_conflict_count: int = 0,
        baseline_critical_conflict_count: int | None = None,
    ) -> RoadsideRewardBreakdown:
        if completed_vehicle_count < 0:
            raise ValueError("completed_vehicle_count must be non-negative.")
        if (
            baseline_completed_vehicle_count is not None
            and baseline_completed_vehicle_count < 0
        ):
            raise ValueError("baseline_completed_vehicle_count must be non-negative.")
        if any(value < 0.0 or not math.isfinite(value) for value in waiting_times):
            raise ValueError("waiting_times must be finite and non-negative.")
        baseline_waits = tuple(baseline_waiting_times or ())
        if any(value < 0.0 or not math.isfinite(value) for value in baseline_waits):
            raise ValueError("baseline_waiting_times must be finite and non-negative.")
        if maximum_individual_wait_regression_seconds < 0.0 or not math.isfinite(
            maximum_individual_wait_regression_seconds
        ):
            raise ValueError(
                "maximum_individual_wait_regression_seconds must be finite and non-negative."
            )
        if critical_conflict_count < 0 or (
            baseline_critical_conflict_count is not None
            and baseline_critical_conflict_count < 0
        ):
            raise ValueError("Critical-conflict counts must be non-negative.")
        probability = float(maximum_predicted_collision_probability)
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError(
                "maximum_predicted_collision_probability must be in [0, 1]."
            )
        multipliers = dict(reward_multipliers or {})
        unknown = set(multipliers) - set(RS_COMPONENTS)
        if unknown:
            raise ValueError(
                f"Unknown VLM roadside reward multipliers: {sorted(unknown)}"
            )
        if any(
            not math.isfinite(float(value)) or not 0.8 <= float(value) <= 1.2
            for value in multipliers.values()
        ):
            raise ValueError("VLM roadside reward multipliers must be in [0.8, 1.2].")
        throughput = float(completed_vehicle_count)
        if baseline_completed_vehicle_count is not None:
            throughput -= float(baseline_completed_vehicle_count)
        delay = -sum(math.log1p(value) for value in waiting_times)
        if baseline_waiting_times is not None:
            delay += sum(math.log1p(value) for value in baseline_waits)
            delay -= (
                self.config.individual_wait_regression_penalty
                * maximum_individual_wait_regression_seconds
            )
        safety = (
            -self.config.collision_risk_penalty
            if probability > self.config.collision_risk_threshold
            else 0.0
        )
        if baseline_critical_conflict_count is not None:
            safety += self.config.critical_conflict_difference_scale * (
                baseline_critical_conflict_count - critical_conflict_count
            )
        raw = {
            "throughput": throughput,
            "delay": delay,
            "safety": safety,
            "smooth_phase": -self.config.phase_switch_cost if phase_changed else 0.0,
        }
        effective_weights = {
            key: float(self.config.weights[key]) * float(multipliers.get(key, 1.0))
            for key in RS_COMPONENTS
        }
        weighted = {key: raw[key] * effective_weights[key] for key in RS_COMPONENTS}
        return RoadsideRewardBreakdown(
            raw=raw,
            weighted=weighted,
            effective_weights=effective_weights,
        )


@dataclass(frozen=True)
class JointRoadsideRewardConfig:
    """Reward contract for continuous multi-ICV trajectory coordination."""

    weights: Mapping[str, float]
    collision_risk_threshold: float = 0.2
    predicted_collision_penalty: float = 20.0
    observed_collision_penalty: float = 100.0
    emergency_braking_penalty: float = 20.0
    target_retime_cost_per_second: float = 0.5
    unnecessary_stop_cost: float = 2.0
    scheduled_arrival_delay_cost_per_second: float = 1.5
    speed_reduction_cost_per_mps: float = 0.25
    avoidable_speed_loss_cost_per_second: float = 2.0
    grant_revocation_cost: float = 3.0
    native_fallback_cost: float = 4.0
    tracking_safety_rejection_penalty: float = 5.0
    counterfactual_background_critical_penalty: float = 5.0
    counterfactual_wait_delta_cost_per_second: float = 2.0
    counterfactual_time_loss_delta_cost_per_second: float = 1.0
    counterfactual_efficiency_delta_clip_seconds: float = 20.0

    def __post_init__(self) -> None:
        if set(self.weights) != set(JOINT_RS_COMPONENTS):
            raise ValueError(
                f"Joint Roadside reward weights must define {JOINT_RS_COMPONENTS}."
            )
        values = (
            *self.weights.values(),
            self.predicted_collision_penalty,
            self.observed_collision_penalty,
            self.emergency_braking_penalty,
            self.target_retime_cost_per_second,
            self.unnecessary_stop_cost,
            self.scheduled_arrival_delay_cost_per_second,
            self.speed_reduction_cost_per_mps,
            self.avoidable_speed_loss_cost_per_second,
            self.grant_revocation_cost,
            self.native_fallback_cost,
            self.tracking_safety_rejection_penalty,
            self.counterfactual_background_critical_penalty,
            self.counterfactual_wait_delta_cost_per_second,
            self.counterfactual_time_loss_delta_cost_per_second,
            self.counterfactual_efficiency_delta_clip_seconds,
        )
        if any(
            not math.isfinite(float(value)) or float(value) < 0.0 for value in values
        ):
            raise ValueError(
                "Joint Roadside reward values must be finite and non-negative."
            )
        if not 0.0 <= self.collision_risk_threshold <= 1.0:
            raise ValueError("Joint collision risk threshold must be in [0, 1].")
        if self.counterfactual_efficiency_delta_clip_seconds <= 0.0:
            raise ValueError(
                "Counterfactual efficiency delta clip must be positive."
            )

    @classmethod
    def default(cls) -> "JointRoadsideRewardConfig":
        return cls(
            weights={
                "throughput": 5.0,
                "delay": 0.02,
                "safety": 1.0,
                "coordination_stability": 0.5,
            }
        )

    @classmethod
    def for_curriculum_stage(cls, stage_id: int) -> "JointRoadsideRewardConfig":
        if not 1 <= int(stage_id) <= 10:
            raise ValueError(f"Unsupported joint curriculum stage: {stage_id}")
        safety = (8.0, 10.0, 12.0, 14.0, 15.0, 20.0, 20.0, 25.0, 25.0, 30.0)[
            int(stage_id) - 1
        ]
        throughput = (6.0, 6.0, 5.8, 5.4, 5.0, 5.0, 5.5, 5.5, 6.0, 6.0)[
            int(stage_id) - 1
        ]
        delay = (0.50, 0.35, 0.30, 0.28, 0.25, 0.25, 0.20, 0.20, 0.20, 0.20)[
            int(stage_id) - 1
        ]
        return cls(
            weights={
                "throughput": throughput,
                "delay": delay,
                "safety": safety,
                "coordination_stability": 0.5,
            }
        )


class JointRoadsideRewardCalculator:
    def __init__(self, config: JointRoadsideRewardConfig | None = None) -> None:
        self.config = config or JointRoadsideRewardConfig.default()

    def compute(
        self,
        *,
        completed_vehicle_count: int,
        waiting_times: Sequence[float],
        maximum_predicted_collision_probability: float,
        observed_collision_count: int = 0,
        emergency_braking_count: int = 0,
        target_retime_seconds: float = 0.0,
        unnecessary_stop_count: int = 0,
        scheduled_arrival_delay_seconds: float = 0.0,
        speed_reduction_mps: float = 0.0,
        avoidable_speed_loss_seconds: float = 0.0,
        grant_revocation_count: int = 0,
        native_fallback_count: int = 0,
        tracking_safety_rejection_count: int = 0,
        reward_multipliers: Mapping[str, float] | None = None,
    ) -> RoadsideRewardBreakdown:
        integer_values = (
            completed_vehicle_count,
            observed_collision_count,
            emergency_braking_count,
            unnecessary_stop_count,
            grant_revocation_count,
            native_fallback_count,
            tracking_safety_rejection_count,
        )
        if any(int(value) != value or value < 0 for value in integer_values):
            raise ValueError(
                "Joint Roadside count inputs must be non-negative integers."
            )
        if any(value < 0.0 or not math.isfinite(value) for value in waiting_times):
            raise ValueError(
                "Joint Roadside waiting times must be finite and non-negative."
            )
        probability = float(maximum_predicted_collision_probability)
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError("Joint collision probability must be in [0, 1].")
        if target_retime_seconds < 0.0 or not math.isfinite(target_retime_seconds):
            raise ValueError("Joint target retime must be finite and non-negative.")
        continuous_delay_values = (
            scheduled_arrival_delay_seconds,
            speed_reduction_mps,
            avoidable_speed_loss_seconds,
        )
        if any(
            value < 0.0 or not math.isfinite(value) for value in continuous_delay_values
        ):
            raise ValueError("Joint continuous delay must be finite and non-negative.")
        multipliers = dict(reward_multipliers or {})
        unknown = set(multipliers) - set(JOINT_RS_COMPONENTS)
        if unknown:
            raise ValueError(f"Unknown VLM joint reward multipliers: {sorted(unknown)}")
        if any(
            not math.isfinite(float(value)) or not 0.8 <= float(value) <= 1.2
            for value in multipliers.values()
        ):
            raise ValueError("VLM joint reward multipliers must be in [0.8, 1.2].")
        raw = {
            "throughput": float(completed_vehicle_count),
            "delay": (
                -sum(math.log1p(float(value)) for value in waiting_times)
                - self.config.scheduled_arrival_delay_cost_per_second
                * scheduled_arrival_delay_seconds
                - self.config.speed_reduction_cost_per_mps
                * speed_reduction_mps
                - self.config.avoidable_speed_loss_cost_per_second
                * avoidable_speed_loss_seconds
            ),
            "safety": (
                -self.config.predicted_collision_penalty
                if probability > self.config.collision_risk_threshold
                else 0.0
            )
            - self.config.observed_collision_penalty * observed_collision_count
            - self.config.emergency_braking_penalty * emergency_braking_count
            - self.config.tracking_safety_rejection_penalty
            * tracking_safety_rejection_count,
            "coordination_stability": (
                -self.config.target_retime_cost_per_second * target_retime_seconds
                - self.config.unnecessary_stop_cost * unnecessary_stop_count
                - self.config.grant_revocation_cost * grant_revocation_count
                - self.config.native_fallback_cost * native_fallback_count
            ),
        }
        effective_weights = {
            key: float(self.config.weights[key]) * float(multipliers.get(key, 1.0))
            for key in JOINT_RS_COMPONENTS
        }
        weighted = {
            key: raw[key] * effective_weights[key] for key in JOINT_RS_COMPONENTS
        }
        return RoadsideRewardBreakdown(raw, weighted, effective_weights)
