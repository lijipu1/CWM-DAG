from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from src.agents.vehicle.dreamer_adapter.action_adapter import DreamerActionAdapter, MOTION_ACTIONS, TACTICAL_ACTIONS


@dataclass(frozen=True)
class VehiclePolicyLogits:
    tactical_logits: np.ndarray
    motion_logits: np.ndarray


class VehiclePolicyBackend(Protocol):
    checkpoint_id: str
    roadside_latent_conditioned: bool

    def logits(self, vehicle_latent: np.ndarray, roadside_latent_context: np.ndarray) -> VehiclePolicyLogits:
        ...


@dataclass(frozen=True)
class VehicleControlDecision:
    actor_called: bool
    tactical_action: str | None
    motion_action: str | None
    tactical_probability: tuple[float, float]
    motion_probability: tuple[float, float, float, float]
    requested_control_mode: str
    reason_code: str


class DreamerV3VehicleAgent:
    """Execution adapter for the existing TacticalActor and MotionActor heads."""

    def __init__(
        self,
        policy: VehiclePolicyBackend,
        *,
        seed: int = 0,
        minimum_wait_probability: float = 0.5,
    ) -> None:
        if not getattr(policy, "checkpoint_id", ""):
            raise ValueError("A reviewed Vehicle Actor checkpoint identifier is required.")
        if not getattr(policy, "roadside_latent_conditioned", False):
            raise ValueError(
                "Vehicle Actor checkpoint was not trained with Roadside latent context."
            )
        if not 0.5 <= minimum_wait_probability <= 1.0:
            raise ValueError("Vehicle minimum Wait probability must be in [0.5, 1].")
        self.policy = policy
        self.action_adapter = DreamerActionAdapter()
        self.rng = np.random.default_rng(seed)
        self.minimum_wait_probability = float(minimum_wait_probability)

    def decide(
        self,
        *,
        vehicle_type: str,
        grant_valid: bool,
        safety_allowed: bool,
        inside_conflict_zone: bool,
        execution_right: bool = False,
        vehicle_latent: np.ndarray,
        roadside_latent_context: np.ndarray,
        deterministic: bool = True,
        force_safe_enter: bool = False,
        force_safe_enter_reason: str = "authorized_starvation_enter_override",
    ) -> VehicleControlDecision:
        mask = self.action_adapter.masks_for_vehicle(
            vehicle_type=vehicle_type,
            grant_valid=grant_valid,
            safety_allowed=safety_allowed,
            inside_conflict_zone=inside_conflict_zone,
            execution_right=execution_right,
        )
        if not mask.actor_call_allowed:
            return VehicleControlDecision(
                actor_called=False,
                tactical_action=None,
                motion_action=None,
                tactical_probability=(0.0, 0.0),
                motion_probability=(0.0, 0.0, 0.0, 0.0),
                requested_control_mode=mask.control_mode_if_wait,
                reason_code=mask.reason,
            )
        output = self.policy.logits(vehicle_latent, roadside_latent_context)
        tactical = _masked_probabilities(output.tactical_logits, mask.tactical_mask)
        tactical_index = _choose(tactical, deterministic, self.rng)
        tactical_action = TACTICAL_ACTIONS[tactical_index]
        safe_enter_override = bool(tactical_action == "WAIT" and force_safe_enter)
        low_confidence_wait_override = bool(
            tactical_action == "WAIT"
            and not force_safe_enter
            and tactical[tactical_index] < self.minimum_wait_probability
        )
        if (
            tactical_action == "WAIT"
            and not safe_enter_override
            and not low_confidence_wait_override
        ):
            return VehicleControlDecision(
                True,
                tactical_action,
                None,
                tuple(float(value) for value in tactical),
                (0.0, 0.0, 0.0, 0.0),
                "SUMO_WAIT",
                "wait_uses_native_sumo",
            )
        if safe_enter_override or low_confidence_wait_override:
            tactical_action = "ENTER"
        if not any(mask.motion_mask):
            return VehicleControlDecision(
                True,
                tactical_action,
                None,
                tuple(float(value) for value in tactical),
                (0.0, 0.0, 0.0, 0.0),
                "SUMO_WAIT",
                "safety_gate_denied_motion",
            )
        motion = _masked_probabilities(output.motion_logits, mask.motion_mask)
        motion_index = _choose(motion, deterministic, self.rng)
        return VehicleControlDecision(
            True,
            tactical_action,
            MOTION_ACTIONS[motion_index],
            tuple(float(value) for value in tactical),
            tuple(float(value) for value in motion),
            "DREAMER_ENTER",
            (
                force_safe_enter_reason
                if safe_enter_override
                else "authorized_low_confidence_wait_enter_override"
                if low_confidence_wait_override
                else "authorized_enter_motion_requested"
            ),
        )


def _masked_probabilities(logits: np.ndarray, mask: tuple[int, ...]) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64).reshape(-1)
    allowed = np.asarray(mask, dtype=bool)
    if values.shape != allowed.shape or not allowed.any() or not np.isfinite(values).all():
        raise ValueError("Invalid policy logits or action mask.")
    values = np.where(allowed, values, -np.inf)
    values -= np.max(values[allowed])
    probabilities = np.where(allowed, np.exp(values), 0.0)
    return probabilities / probabilities.sum()


def _choose(probabilities: np.ndarray, deterministic: bool, rng: np.random.Generator) -> int:
    if deterministic:
        return int(np.argmax(probabilities))
    return int(rng.choice(len(probabilities), p=probabilities))
