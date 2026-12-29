from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.rewards.vehicle_reward_components import COMPONENT_NAMES, DEFAULT_REWARD_WEIGHTS, RewardBreakdown


@dataclass(frozen=True)
class VehicleRewardConfig:
    weights: dict[str, float]
    low_ttc_seconds: float = 2.5
    low_pet_seconds: float = 1.5
    excessive_acceleration: float = 3.0
    excessive_deceleration: float = -6.0
    jerk_threshold: float = 5.0
    safe_wait_penalty_scale: float = 0.1
    safe_wait_reward_scale: float = 0.25
    authorized_wait_threshold_frames: int = 15
    native_progress_regression_scale: float = 2.0
    native_wait_regression_scale: float = 2.0
    reservation_delay_scale: float = 0.5
    weight_status: str = "engineering_initial_value"

    @classmethod
    def default(cls) -> "VehicleRewardConfig":
        return cls(weights=dict(DEFAULT_REWARD_WEIGHTS))

    @classmethod
    def for_curriculum_stage(
        cls,
        stage_id: int,
        *,
        training_preset: dict[str, float] | None = None,
    ) -> "VehicleRewardConfig":
        if stage_id not in range(1, 11):
            raise ValueError(f"Unsupported curriculum stage: {stage_id}")
        weights = dict(DEFAULT_REWARD_WEIGHTS)
        weights.update(
            {
                "progress_reward": 2.0 if stage_id <= 2 else 1.5,
                "route_completion_reward": 15.0 if stage_id == 1 else 12.0,
                "safe_enter_reward": 2.0 if stage_id <= 2 else 1.5,
                "unnecessary_wait_penalty": (
                    -1.0 if stage_id == 1 else (-1.5 if stage_id == 2 else -2.0)
                ),
                "action_switch_penalty": -0.5,
                "collision_penalty": -150.0 if stage_id <= 2 else -200.0,
                "low_ttc_penalty": -10.0 if stage_id <= 2 else -15.0,
                "low_pet_penalty": -10.0 if stage_id <= 2 else -15.0,
            }
        )
        preset = dict(training_preset or {})
        safety_multiplier = float(preset.get("safety_weight_multiplier", 1.0))
        for name in ("collision_penalty", "low_ttc_penalty", "low_pet_penalty"):
            weights[name] *= safety_multiplier
        wait_threshold_multiplier = float(
            preset.get("wait_penalty_threshold_multiplier", 1.0)
        )
        return cls(
            weights=weights,
            safe_wait_penalty_scale=1.0,
            safe_wait_reward_scale=0.5,
            authorized_wait_threshold_frames=max(
                1, round((10 if stage_id <= 2 else 5) * wait_threshold_multiplier)
            ),
            native_progress_regression_scale=2.0 if stage_id <= 2 else 4.0,
            native_wait_regression_scale=2.0 if stage_id <= 2 else 4.0,
            reservation_delay_scale=0.5 if stage_id <= 2 else 1.0,
            weight_status=f"curriculum_stage_{stage_id}_engineering_initial_value",
        )

    def __post_init__(self) -> None:
        if set(self.weights) != set(COMPONENT_NAMES):
            raise ValueError("Reward weights must define every component exactly once.")
        if self.authorized_wait_threshold_frames <= 0:
            raise ValueError("authorized_wait_threshold_frames must be positive.")


class VehicleRewardCalculator:
    def __init__(self, config: VehicleRewardConfig | None = None):
        self.config = config or VehicleRewardConfig.default()

    def compute(
        self,
        *,
        current: dict[str, Any],
        next_state: dict[str, Any] | None,
        tactical_action: str | None,
        motion_action: str | None,
        safety_allowed: bool,
        previous_tactical_action: str | None = None,
        previous_motion_action: str | None = None,
        completed: bool = False,
        collision: bool = False,
        stopline_violation: bool = False,
        downstream_blocked: bool = False,
        ttc: float | None = None,
        pet: float | None = None,
        time_step: float = 0.2,
        longitudinal_speed: float | None = None,
        maximum_speed: float | None = None,
        authorized: bool = False,
        authorized_wait_frames: int = 0,
        conflict_risk_present: bool | None = None,
        enter_induced_hdv_hard_brake: bool = False,
        native_counterfactual_progress: float | None = None,
        native_counterfactual_wait_seconds: float | None = None,
        reservation_delay_seconds: float = 0.0,
    ) -> RewardBreakdown:
        raw = {name: 0.0 for name in COMPONENT_NAMES}
        current_pos = _as_float(current.get("lane_position"), 0.0)
        next_pos = _as_float((next_state or {}).get("lane_position"), current_pos)
        same_lane = not next_state or current.get("lane_id") == next_state.get("lane_id")
        speed = longitudinal_speed
        if speed is None and "longitudinal_speed" in current:
            speed = _as_float(current.get("longitudinal_speed"), 0.0)
        speed_limit = maximum_speed
        if speed_limit is None and "maximum_speed" in current:
            speed_limit = _as_float(current.get("maximum_speed"), 0.0)
        if speed is not None and speed_limit is not None and speed_limit > 0.0:
            raw["progress_reward"] = min(1.0, max(0.0, float(speed) / float(speed_limit)))
        else:
            raw["progress_reward"] = (
                max(0.0, next_pos - current_pos) / 10.0 if same_lane else 0.0
            )

        inside = _as_bool(current.get("inside_target_junction") or current.get("inside_conflict_zone"))
        next_inside = _as_bool((next_state or {}).get("inside_target_junction") or (next_state or {}).get("inside_conflict_zone"))
        if inside and not next_inside:
            raw["conflict_zone_exit_reward"] = 1.0
        if completed:
            raw["route_completion_reward"] = 1.0
        safe_ttc = ttc is None or ttc >= self.config.low_ttc_seconds
        safe_pet = pet is None or pet >= self.config.low_pet_seconds
        if (
            not inside
            and next_inside
            and safety_allowed
            and safe_ttc
            and safe_pet
            and not enter_induced_hdv_hard_brake
            and tactical_action == "ENTER"
        ):
            raw["safe_enter_reward"] = 1.0

        risk_present = (
            not safety_allowed if conflict_risk_present is None else bool(conflict_risk_present)
        )
        if tactical_action == "WAIT" and risk_present:
            raw["safe_enter_reward"] = self.config.safe_wait_reward_scale

        raw["time_cost"] = time_step
        if tactical_action == "WAIT" and safety_allowed and not downstream_blocked:
            excess = max(
                0,
                int(authorized_wait_frames) - self.config.authorized_wait_threshold_frames,
            )
            growth = 1.0 + excess / self.config.authorized_wait_threshold_frames
            raw["unnecessary_wait_penalty"] = self.config.safe_wait_penalty_scale * (
                growth if authorized else 1.0
            )
        native_regression = 0.0
        if native_counterfactual_progress is not None:
            controlled_progress = max(0.0, next_pos - current_pos) if same_lane else 0.0
            native_regression += self.config.native_progress_regression_scale * max(
                0.0,
                float(native_counterfactual_progress) - controlled_progress,
            )
        if native_counterfactual_wait_seconds is not None:
            controlled_wait = _as_float(
                (next_state or {}).get("waiting_time"),
                _as_float(current.get("waiting_time"), 0.0),
            )
            native_regression += self.config.native_wait_regression_scale * max(
                0.0,
                controlled_wait - float(native_counterfactual_wait_seconds),
            )
        native_regression += self.config.reservation_delay_scale * max(
            0.0, float(reservation_delay_seconds)
        )
        raw["unnecessary_wait_penalty"] += native_regression
        if collision:
            raw["collision_penalty"] = 1.0
        if ttc is not None and ttc < self.config.low_ttc_seconds:
            raw["low_ttc_penalty"] = (self.config.low_ttc_seconds - ttc) / self.config.low_ttc_seconds
        if pet is not None and pet < self.config.low_pet_seconds:
            raw["low_pet_penalty"] = (self.config.low_pet_seconds - pet) / self.config.low_pet_seconds
        if enter_induced_hdv_hard_brake and tactical_action == "ENTER":
            raw["low_ttc_penalty"] = max(raw["low_ttc_penalty"], 1.0)
        if downstream_blocked:
            raw["downstream_block_penalty"] = 1.0
        if stopline_violation:
            raw["stopline_violation_penalty"] = 1.0

        accel = _as_float(current.get("acceleration"), 0.0)
        next_accel = _as_float((next_state or {}).get("acceleration"), accel)
        if accel > self.config.excessive_acceleration:
            raw["excessive_acceleration_penalty"] = (accel - self.config.excessive_acceleration) / self.config.excessive_acceleration
        if accel < self.config.excessive_deceleration:
            raw["excessive_deceleration_penalty"] = (self.config.excessive_deceleration - accel) / abs(self.config.excessive_deceleration)
        jerk = abs(next_accel - accel) / max(time_step, 1e-6)
        if jerk > self.config.jerk_threshold:
            raw["jerk_penalty"] = (jerk - self.config.jerk_threshold) / self.config.jerk_threshold
        if previous_tactical_action and tactical_action and previous_tactical_action != tactical_action:
            raw["action_switch_penalty"] = 1.0
        elif previous_motion_action and motion_action and previous_motion_action != motion_action:
            raw["action_switch_penalty"] = 1.0

        weighted = {name: raw[name] * self.config.weights[name] for name in COMPONENT_NAMES}
        return RewardBreakdown(weighted)


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}
