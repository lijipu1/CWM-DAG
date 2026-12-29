from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from src.control.joint_coordination import (
    JointCoordinationAction,
    JointCoordinationContext,
    JointIntentProvider,
    VehiclePassageIntent,
)
@dataclass(frozen=True)
class JointSafeExplorationConfig:
    """Bounded behavior exploration before the hard traffic-law projector."""

    seed: int
    exploration_probability: float = 1.0
    maximum_arrival_delay_seconds: float = 1.0
    priority_noise: float = 0.20
    minimum_target_speed_mps: float = 6.0
    maximum_target_speed_mps: float = 13.89
    urgent_service_age_seconds: float = 4.0

    def __post_init__(self) -> None:
        values = (
            self.exploration_probability,
            self.maximum_arrival_delay_seconds,
            self.priority_noise,
            self.minimum_target_speed_mps,
            self.maximum_target_speed_mps,
            self.urgent_service_age_seconds,
        )
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("Joint exploration configuration must be finite.")
        if not 0.0 <= self.exploration_probability <= 1.0:
            raise ValueError("Joint exploration probability must be in [0, 1].")
        if self.maximum_arrival_delay_seconds < 0.0 or self.priority_noise < 0.0:
            raise ValueError("Joint exploration bounds must be non-negative.")
        if (
            self.minimum_target_speed_mps <= 0.0
            or self.minimum_target_speed_mps > self.maximum_target_speed_mps
        ):
            raise ValueError("Joint exploration speed range is invalid.")
        if self.urgent_service_age_seconds <= 0.0:
            raise ValueError("Urgent service age must be positive.")


class SafeExplorationJointIntentProvider:
    """Collect environment experience without a teacher-policy dependency.

    The provider starts from each vehicle's kinematic ETA, adds bounded action
    exploration, and delegates legality and collision feasibility to the
    existing hard projector. Once a Dreamer provider exists, epsilon
    exploration is applied around its action while the executed projected
    action is still fed back to the causal RSSM.
    """

    def __init__(
        self,
        config: JointSafeExplorationConfig,
        *,
        model_provider: JointIntentProvider | None = None,
    ) -> None:
        self.config = config
        self.model_provider = model_provider
        self.reset()

    @property
    def latest_latent(self) -> np.ndarray | None:
        latent = getattr(self.model_provider, "latest_latent", None)
        return None if latent is None else np.asarray(latent, np.float32).copy()

    def reset(self) -> None:
        self.rng = np.random.default_rng(self.config.seed)
        self._cached_time: float | None = None
        self._cached_key: tuple[str, ...] = ()
        self._cached_action: JointCoordinationAction | None = None
        self._cached_model_action: JointCoordinationAction | None = None
        self._cached_explore = False
        self.select_count = 0
        self.exploration_action_count = 0
        self.model_action_count = 0
        self.kinematic_action_count = 0
        self.arrival_advance_intent_count = 0
        self.arrival_delay_intent_count = 0
        self.same_time_cache_hit_count = 0
        reset = getattr(self.model_provider, "reset", None)
        if callable(reset):
            reset()

    def bind_projector(self, projector: Any) -> None:
        bind = getattr(self.model_provider, "bind_projector", None)
        if callable(bind):
            bind(projector)

    def bind_risk_scene_builder(self, scene_builder: Any) -> None:
        bind = getattr(self.model_provider, "bind_risk_scene_builder", None)
        if callable(bind):
            bind(scene_builder)

    def select(self, context: JointCoordinationContext) -> JointCoordinationAction:
        now = float(context.simulation_time)
        request_key = tuple(sorted(request.vehicle_id for request in context.requests))
        if self._cached_time is not None and now < self._cached_time - 1.0e-9:
            raise ValueError("Joint exploration time moved backwards.")
        if (
            self._cached_time is not None
            and abs(now - self._cached_time) <= 1.0e-9
            and request_key == self._cached_key
            and self._cached_action is not None
        ):
            self.same_time_cache_hit_count += 1
            return self._cached_action

        if self._cached_time is None or now > self._cached_time + 1.0e-9:
            self._cached_model_action = (
                self.model_provider.select(context)
                if self.model_provider is not None
                else None
            )
            self._cached_explore = bool(
                self.rng.random() < self.config.exploration_probability
            )
            self._cached_time = now
        base = self._base_action(context, self._cached_model_action)
        action = self._explore(context, base) if self._cached_explore else base
        self._cached_key = request_key
        self._cached_action = action
        self.select_count += 1
        if self._cached_explore:
            self.exploration_action_count += 1
        elif self._cached_model_action is not None:
            self.model_action_count += 1
        else:
            self.kinematic_action_count += 1
        return action

    def record_executed(
        self,
        context: JointCoordinationContext,
        action: JointCoordinationAction,
    ) -> None:
        commit = getattr(self.model_provider, "record_executed", None)
        if callable(commit):
            commit(context, action)

    def audit(self) -> dict[str, Any]:
        model_audit = getattr(self.model_provider, "audit", None)
        return {
            "policy": "dreamerv3_environment_safe_exploration",
            "teacher_policy_required": False,
            "teacher_action_count": 0,
            "hard_projector_remains_authority": True,
            "exploration_probability": self.config.exploration_probability,
            "select_count": self.select_count,
            "exploration_action_count": self.exploration_action_count,
            "model_action_count": self.model_action_count,
            "kinematic_action_count": self.kinematic_action_count,
            "arrival_time_exploration": (
                "full_model_to_kinematic_eta_advance_plus_bounded_delay"
            ),
            "arrival_advance_intent_count": self.arrival_advance_intent_count,
            "arrival_delay_intent_count": self.arrival_delay_intent_count,
            "same_time_cache_hit_count": self.same_time_cache_hit_count,
            "model_provider": model_audit() if callable(model_audit) else None,
        }

    def _base_action(
        self,
        context: JointCoordinationContext,
        model_action: JointCoordinationAction | None,
    ) -> JointCoordinationAction:
        request_by_id = {
            request.vehicle_id: request for request in context.requests
        }
        model_by_id = {
            intent.vehicle_id: intent
            for intent in (model_action.intents if model_action is not None else ())
        }
        natural = self._kinematic_intents(context)
        natural_by_id = {intent.vehicle_id: intent for intent in natural}
        intents = tuple(
            model_by_id.get(vehicle_id, natural_by_id[vehicle_id])
            for vehicle_id in request_by_id
        )
        return JointCoordinationAction(
            simulation_time=context.simulation_time,
            intents=intents,
            source=(
                "dreamerv3_rs_joint_model"
                if model_action is not None
                else "kinematic_eta_environment_bootstrap"
            ),
        )

    def _kinematic_intents(
        self, context: JointCoordinationContext
    ) -> tuple[VehiclePassageIntent, ...]:
        ordered = sorted(
            context.requests,
            key=lambda request: (
                float(request.estimated_arrival_time)
                - min(60.0, request.service_age_at(context.simulation_time)),
                request.request_time,
                request.vehicle_id,
            ),
        )
        count = max(len(ordered), 1)
        return tuple(
            VehiclePassageIntent(
                vehicle_id=request.vehicle_id,
                priority=1.0 - index / count,
                desired_arrival_time=max(
                    context.simulation_time,
                    float(request.estimated_arrival_time),
                ),
                target_crossing_speed=min(
                    self.config.maximum_target_speed_mps,
                    max(self.config.minimum_target_speed_mps, float(request.speed)),
                ),
                flexibility=0.5,
            )
            for index, request in enumerate(ordered)
        )

    def _explore(
        self,
        context: JointCoordinationContext,
        base: JointCoordinationAction,
    ) -> JointCoordinationAction:
        base_by_id = {intent.vehicle_id: intent for intent in base.intents}
        previous_by_id = {
            passage.vehicle_id: passage
            for passage in (
                context.previous_plan.passages
                if context.previous_plan is not None
                else ()
            )
        }
        intents: list[VehiclePassageIntent] = []
        for request in context.requests:
            current = base_by_id[request.vehicle_id]
            urgent = (
                request.service_age_at(context.simulation_time)
                >= self.config.urgent_service_age_seconds
            )
            # A model that has learned an over-conservative slot must receive
            # environment evidence for earlier actions as well as later ones.
            # The kinematic ETA and the hard projector remain the lower safety
            # bounds, so this changes exploration coverage rather than traffic
            # law or collision authority.
            kinematic_eta = max(
                context.simulation_time,
                float(request.estimated_arrival_time),
            )
            maximum_advance = max(
                self.config.maximum_arrival_delay_seconds,
                float(current.desired_arrival_time) - kinematic_eta,
            )
            arrival_shift = (
                -maximum_advance
                if urgent
                else float(
                    self.rng.uniform(
                        -maximum_advance,
                        self.config.maximum_arrival_delay_seconds,
                    )
                )
            )
            desired_arrival = max(
                kinematic_eta,
                current.desired_arrival_time + arrival_shift,
            )
            previous = previous_by_id.get(request.vehicle_id)
            if previous is not None and (
                previous.target_stopline_time >= context.simulation_time - 1.0e-9
            ):
                desired_arrival = max(
                    context.simulation_time,
                    min(desired_arrival, previous.target_stopline_time),
                )
            if desired_arrival < current.desired_arrival_time - 1.0e-9:
                self.arrival_advance_intent_count += 1
            elif desired_arrival > current.desired_arrival_time + 1.0e-9:
                self.arrival_delay_intent_count += 1
            priority = float(
                np.clip(
                    current.priority
                    + self.rng.uniform(
                        -self.config.priority_noise,
                        self.config.priority_noise,
                    )
                    + (self.config.priority_noise if urgent else 0.0),
                    0.0,
                    1.0,
                )
            )
            speed_floor = min(
                self.config.maximum_target_speed_mps,
                max(
                    self.config.minimum_target_speed_mps,
                    float(request.speed),
                ),
            )
            target_speed = float(
                self.rng.uniform(speed_floor, self.config.maximum_target_speed_mps)
                if speed_floor < self.config.maximum_target_speed_mps
                else speed_floor
            )
            intents.append(
                VehiclePassageIntent(
                    vehicle_id=request.vehicle_id,
                    priority=priority,
                    desired_arrival_time=desired_arrival,
                    target_crossing_speed=target_speed,
                    flexibility=float(self.rng.uniform(0.25, 0.85)),
                )
            )
        return JointCoordinationAction(
            simulation_time=context.simulation_time,
            intents=tuple(intents),
            source=(
                "dreamerv3_rs_bounded_environment_exploration"
                if self.model_provider is not None
                else "bounded_environment_exploration_cold_start"
            ),
        )
