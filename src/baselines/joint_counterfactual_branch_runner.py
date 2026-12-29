from __future__ import annotations

from collections import Counter
import copy
import csv
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src.agents.roadside.joint_replay import JointReplayConfig, JointReplayRecorder
from src.baselines.rule_episode_runner import (
    _due,
    _leader_info,
    _libsumo_command,
    _safe_collision_ids,
    load_rule_config,
)
from src.control.joint_coordination import (
    JointCoordinationAction,
    JointCoordinationContext,
    TeacherJointIntentProvider,
    VehiclePassageIntent,
    _arrival_time_bounds,
)
from src.control.joint_coordination_controller import JointCoordinationController
from src.control.joint_coordination_controller import _joint_config_from_rule_config
from src.control.joint_graph_scheduler import (
    JOINT_GRAPH_SCHEDULE_STRATEGIES,
    generate_joint_graph_schedules,
)
from src.control.joint_runtime import (
    DreamerJointIntentProvider,
    ReadOnlyJointShadowIntentProvider,
)
from src.env.libsumo_diagnostic import import_libsumo_for_runtime
from src.env.state_reader import VehicleState, read_libsumo_vehicle_states
from src.env.vehicle_registry import VehicleRegistry
from src.evaluation.surrogate_safety import GeometryPETCalculator
from src.models.joint_diffusion_wm import JointPlanRiskSceneBuilder
from src.rewards.rs_reward import JointRoadsideRewardConfig
from src.rules.rule_config import load_hdv_rule_config
from src.traffic.config import load_traffic_config
from src.traffic.joint_seed_contract import (
    LEGACY_JOINT_SEEDS,
    validate_joint_seed_access,
)


JOINT_COUNTERFACTUAL_BRANCH_SCHEMA = "sumo_joint_intent_counterfactual_branch_v1"
JOINT_BRANCH_STRATEGIES = (
    "teacher",
    "reverse_priority",
    "compressed_arrival",
    "conservative_delay",
)
JOINT_LOCAL_BRANCH_STRATEGIES = (
    "local_delay_highest_priority",
    "local_delay_second_priority",
    "local_swap_top_two",
)
JOINT_BOUNDARY_BRANCH_STRATEGIES = (
    "boundary_minimum_pet",
    "boundary_intermediate_buffer",
    "boundary_extra_buffer",
    "boundary_reverse_minimum_pet",
    "boundary_reverse_extra_buffer",
)
JOINT_ACTOR_ONPOLICY_BRANCH_STRATEGIES = (
    "actor_base",
    *JOINT_BOUNDARY_BRANCH_STRATEGIES,
)
JOINT_GRAPH_BRANCH_STRATEGIES = JOINT_GRAPH_SCHEDULE_STRATEGIES
JOINT_ACTOR_GRAPH_BRANCH_STRATEGIES = (
    "actor_base",
    *JOINT_GRAPH_BRANCH_STRATEGIES,
)
JOINT_ACTOR_TIMING_BRANCH_STRATEGIES = (
    "actor_base",
    "actor_kinematic_eta",
    "actor_kinematic_eta_fast",
    "actor_service_age_eta",
)
# Match the runtime roadside request/perception zone. Boundary branches remain
# offline-only, but they must sample the same advance-decision states as control.
JOINT_BOUNDARY_MAXIMUM_DISTANCE_TO_STOP_LINE_M = 80.0
ALL_JOINT_BRANCH_STRATEGIES = (
    *JOINT_BRANCH_STRATEGIES,
    *JOINT_LOCAL_BRANCH_STRATEGIES,
    *JOINT_BOUNDARY_BRANCH_STRATEGIES,
    *JOINT_GRAPH_BRANCH_STRATEGIES,
    *JOINT_ACTOR_TIMING_BRANCH_STRATEGIES[1:],
    "actor_base",
)


class CounterfactualJointIntentProvider:
    """Change one decision-time intent; every hard constraint remains downstream."""

    def __init__(
        self,
        strategy: str,
        *,
        forced_time: float,
        forced_until: float,
        conflict_matrix: Mapping[str, Any] | None = None,
        target_pair_ids: tuple[str, str] | None = None,
        anchor_previous_plan: bool = True,
        boundary_minimum_pet_seconds: float = 1.5,
        boundary_traversal_seconds: float = 6.5,
        graph_schedule_maximum_vehicles: int = 12,
        graph_commitment_seconds: float = 2.0,
        base_action: JointCoordinationAction | None = None,
        base_provider: Any | None = None,
    ) -> None:
        if strategy not in ALL_JOINT_BRANCH_STRATEGIES:
            raise ValueError(f"Unknown Joint counterfactual strategy: {strategy}")
        self.strategy = strategy
        self.forced_time = float(forced_time)
        self.forced_until = float(forced_until)
        self.conflict_matrix = dict(conflict_matrix or {})
        if self.forced_until < self.forced_time:
            raise ValueError("Joint counterfactual interval is invalid.")
        self.teacher = TeacherJointIntentProvider()
        self.forced_selection_count = 0
        self.requested_target_pair_ids = target_pair_ids
        self.anchor_previous_plan = bool(anchor_previous_plan)
        self.boundary_minimum_pet_seconds = float(boundary_minimum_pet_seconds)
        self.boundary_traversal_seconds = float(boundary_traversal_seconds)
        self.graph_schedule_maximum_vehicles = int(graph_schedule_maximum_vehicles)
        self.graph_commitment_seconds = float(graph_commitment_seconds)
        if (
            self.boundary_minimum_pet_seconds < 0.0
            or self.boundary_traversal_seconds <= 0.0
            or self.graph_schedule_maximum_vehicles <= 0
            or self.graph_commitment_seconds <= 0.0
        ):
            raise ValueError("Joint branch scheduling contract is invalid.")
        self.target_pair_ids: tuple[str, str] | None = target_pair_ids
        self.base_action = base_action
        self.base_provider = base_provider
        self.persistent_intents: dict[str, VehiclePassageIntent] = {}
        self.commitment_vehicle_ids: tuple[str, ...] = ()
        self.coordination_waves: tuple[tuple[str, ...], ...] = ()
        self._initial_forced_action: JointCoordinationAction | None = None

    def select(self, context: JointCoordinationContext) -> JointCoordinationAction:
        selection_context = (
            replace(context, previous_plan=None)
            if (
                self.strategy in JOINT_BOUNDARY_BRANCH_STRATEGIES
                and not self.anchor_previous_plan
                and self.forced_selection_count == 0
            )
            else context
        )
        teacher = (
            self.base_provider.select(selection_context)
            if self.base_provider is not None
            else self.teacher.select(selection_context)
        )
        now = float(context.simulation_time)
        if now < self.forced_time - 1.0e-6 or now > self.forced_until + 1.0e-6:
            return teacher
        self.forced_selection_count += 1
        if self.base_action is not None and self.forced_selection_count == 1:
            if abs(self.base_action.simulation_time - now) > 1.0e-6:
                raise ValueError("Joint fixed base action has a stale timestamp.")
            active_ids = {request.vehicle_id for request in context.requests}
            base_ids = {intent.vehicle_id for intent in self.base_action.intents}
            if base_ids != active_ids:
                raise ValueError(
                    "Joint fixed base action differs from active requests."
                )
            teacher = self.base_action
        if (
            self.strategy
            in (
                *JOINT_BOUNDARY_BRANCH_STRATEGIES,
                *JOINT_GRAPH_BRANCH_STRATEGIES,
                *JOINT_ACTOR_TIMING_BRANCH_STRATEGIES,
                "actor_base",
            )
            and self.forced_selection_count > 1
        ):
            if (
                self.strategy
                in (
                    *JOINT_GRAPH_BRANCH_STRATEGIES,
                    *JOINT_ACTOR_TIMING_BRANCH_STRATEGIES[1:],
                )
                and now
                > self.forced_time + self.graph_commitment_seconds + 1.0e-9
            ):
                return teacher
            if (
                not self.persistent_intents
                and self._initial_forced_action is not None
                and abs(now - self.forced_time) <= 1.0e-6
            ):
                return self._initial_forced_action
            return self._persistent_boundary_action(teacher, now=now)
        if self.strategy in JOINT_BOUNDARY_BRANCH_STRATEGIES:
            selected = _select_boundary_conflict_pair(
                teacher.intents,
                context=selection_context,
                conflict_matrix=self.conflict_matrix,
                preferred_pair_ids=self.requested_target_pair_ids,
            )
            self.target_pair_ids = (
                None if selected is None else (selected[0], selected[1])
            )
        if self.strategy in JOINT_GRAPH_BRANCH_STRATEGIES:
            schedules = generate_joint_graph_schedules(
                base_action=teacher,
                context=selection_context,
                movements_conflict=lambda left, right: _movements_conflict(
                    self.conflict_matrix, left, right
                ),
                requests_conflict=lambda left, right: (
                    _lane_pair_has_geometry_conflict(
                        self.conflict_matrix,
                        left.movement_id,
                        left.lane_id,
                        right.movement_id,
                        right.lane_id,
                    )
                ),
                maximum_vehicles=self.graph_schedule_maximum_vehicles,
            )
            selected_schedule = next(
                (item for item in schedules if item.strategy == self.strategy),
                None,
            )
            if selected_schedule is None:
                action = teacher
            else:
                self.commitment_vehicle_ids = (
                    selected_schedule.affected_vehicle_ids
                )
                self.coordination_waves = selected_schedule.waves
                action = JointCoordinationAction(
                    simulation_time=selected_schedule.action.simulation_time,
                    intents=selected_schedule.action.intents,
                    source=f"sumo_counterfactual_joint_{self.strategy}",
                )
        else:
            action = counterfactual_joint_action(
                teacher,
                strategy=self.strategy,
                context=selection_context,
                conflict_matrix=self.conflict_matrix,
                target_pair_ids=self.target_pair_ids,
                boundary_minimum_pet_seconds=(self.boundary_minimum_pet_seconds),
                boundary_traversal_seconds=self.boundary_traversal_seconds,
            )
            if self.strategy in JOINT_ACTOR_TIMING_BRANCH_STRATEGIES[1:]:
                self.commitment_vehicle_ids = tuple(
                    intent.vehicle_id for intent in action.intents
                )
        if self.strategy in (
            *JOINT_BOUNDARY_BRANCH_STRATEGIES,
            *JOINT_GRAPH_BRANCH_STRATEGIES,
            *JOINT_ACTOR_TIMING_BRANCH_STRATEGIES,
            "actor_base",
        ):
            self._initial_forced_action = action
        return action

    def record_executed(
        self,
        context: JointCoordinationContext,
        action: JointCoordinationAction,
    ) -> None:
        if (
            self.strategy
            not in (
                *JOINT_BOUNDARY_BRANCH_STRATEGIES,
                *JOINT_GRAPH_BRANCH_STRATEGIES,
                *JOINT_ACTOR_TIMING_BRANCH_STRATEGIES,
                "actor_base",
            )
            or (
                self.strategy in JOINT_BOUNDARY_BRANCH_STRATEGIES
                and self.target_pair_ids is None
            )
            or (
                self.strategy
                in (
                    *JOINT_GRAPH_BRANCH_STRATEGIES,
                    *JOINT_ACTOR_TIMING_BRANCH_STRATEGIES[1:],
                )
                and (
                    not self.commitment_vehicle_ids
                    or context.simulation_time
                    > self.forced_time + self.graph_commitment_seconds + 1.0e-9
                )
            )
        ):
            if self.base_provider is not None:
                self.base_provider.record_executed(context, action)
            return
        target_ids = set(
            self.commitment_vehicle_ids
            if self.strategy
            in (
                *JOINT_GRAPH_BRANCH_STRATEGIES,
                *JOINT_ACTOR_TIMING_BRANCH_STRATEGIES[1:],
            )
            else self.target_pair_ids or ()
        )
        for intent in action.intents:
            if intent.vehicle_id in target_ids:
                # The controller passes the action after the statutory hard
                # projection. Persist that executable time; a later hard
                # constraint may still postpone or reject it.
                self.persistent_intents[intent.vehicle_id] = intent
        if self.base_provider is not None:
            self.base_provider.record_executed(context, action)

    def _persistent_boundary_action(
        self,
        teacher: JointCoordinationAction,
        *,
        now: float,
    ) -> JointCoordinationAction:
        transformed: list[VehiclePassageIntent] = []
        for intent in teacher.intents:
            persistent = self.persistent_intents.get(intent.vehicle_id)
            if persistent is None or persistent.desired_arrival_time < now - 1.0e-9:
                transformed.append(intent)
                continue
            transformed.append(
                VehiclePassageIntent(
                    vehicle_id=intent.vehicle_id,
                    priority=max(intent.priority, persistent.priority),
                    desired_arrival_time=persistent.desired_arrival_time,
                    target_crossing_speed=persistent.target_crossing_speed,
                    flexibility=1.0,
                )
            )
        return JointCoordinationAction(
            simulation_time=teacher.simulation_time,
            intents=tuple(transformed),
            source=f"sumo_counterfactual_joint_{self.strategy}_persistent",
        )

    def reset(self) -> None:
        self.teacher.reset()
        if self.base_provider is not None:
            self.base_provider.reset()
        self.forced_selection_count = 0
        self.target_pair_ids = self.requested_target_pair_ids
        self.persistent_intents.clear()
        self.commitment_vehicle_ids = ()
        self.coordination_waves = ()
        self._initial_forced_action = None


def counterfactual_joint_action(
    teacher: JointCoordinationAction,
    *,
    strategy: str,
    context: JointCoordinationContext | None = None,
    conflict_matrix: Mapping[str, Any] | None = None,
    target_pair_ids: tuple[str, str] | None = None,
    boundary_minimum_pet_seconds: float = 1.5,
    boundary_traversal_seconds: float = 6.5,
) -> JointCoordinationAction:
    if strategy not in ALL_JOINT_BRANCH_STRATEGIES:
        raise ValueError(f"Unknown Joint counterfactual strategy: {strategy}")
    intents = list(teacher.intents)
    if strategy in {"teacher", "actor_base"}:
        transformed = intents
    elif strategy in JOINT_ACTOR_TIMING_BRANCH_STRATEGIES[1:]:
        if context is None:
            raise ValueError("Actor timing counterfactuals require a traffic context.")
        transformed = _actor_timing_counterfactual_intents(
            intents,
            context=context,
            strategy=strategy,
        )
    elif len(intents) < 2:
        transformed = intents
    elif strategy == "reverse_priority":
        priorities = sorted(intent.priority for intent in intents)
        ordered = sorted(
            range(len(intents)),
            key=lambda index: (-intents[index].priority, intents[index].vehicle_id),
        )
        replacement = {
            source_index: priorities[rank] for rank, source_index in enumerate(ordered)
        }
        transformed = [
            VehiclePassageIntent(
                vehicle_id=intent.vehicle_id,
                priority=float(replacement[index]),
                desired_arrival_time=intent.desired_arrival_time,
                target_crossing_speed=intent.target_crossing_speed,
                flexibility=intent.flexibility,
            )
            for index, intent in enumerate(intents)
        ]
    elif strategy == "compressed_arrival":
        now = teacher.simulation_time
        transformed = [
            VehiclePassageIntent(
                vehicle_id=intent.vehicle_id,
                priority=intent.priority,
                desired_arrival_time=now
                + max(0.2, 0.55 * (intent.desired_arrival_time - now)),
                target_crossing_speed=max(10.0, intent.target_crossing_speed),
                flexibility=1.0,
            )
            for intent in intents
        ]
    elif strategy == "conservative_delay":
        now = teacher.simulation_time
        ordered_ids = {
            intent.vehicle_id: rank
            for rank, intent in enumerate(
                sorted(
                    intents,
                    key=lambda item: (-item.priority, item.vehicle_id),
                )
            )
        }
        transformed = [
            VehiclePassageIntent(
                vehicle_id=intent.vehicle_id,
                priority=intent.priority,
                desired_arrival_time=max(
                    intent.desired_arrival_time
                    + 1.0
                    + 0.4 * ordered_ids[intent.vehicle_id],
                    now + 1.0,
                ),
                target_crossing_speed=max(
                    4.0, min(8.0, 0.65 * intent.target_crossing_speed)
                ),
                flexibility=1.0,
            )
            for intent in intents
        ]
    elif strategy in JOINT_BOUNDARY_BRANCH_STRATEGIES:
        if context is None:
            raise ValueError(
                "Boundary Joint counterfactuals require a traffic context."
            )
        transformed = _boundary_counterfactual_intents(
            intents,
            context=context,
            conflict_matrix=conflict_matrix or {},
            preferred_pair_ids=target_pair_ids,
            minimum_pet_seconds=boundary_minimum_pet_seconds,
            traversal_seconds=boundary_traversal_seconds,
            extra_buffer_seconds={
                "boundary_minimum_pet": 0.0,
                "boundary_intermediate_buffer": 0.75,
                "boundary_extra_buffer": 1.5,
                "boundary_reverse_minimum_pet": 0.0,
                "boundary_reverse_extra_buffer": 1.5,
            }[strategy],
            reverse_order=strategy.startswith("boundary_reverse_"),
        )
    elif strategy in {
        "local_delay_highest_priority",
        "local_delay_second_priority",
    }:
        rank = 0 if strategy == "local_delay_highest_priority" else 1
        ordered = sorted(
            range(len(intents)),
            key=lambda index: (
                -intents[index].priority,
                intents[index].desired_arrival_time,
                intents[index].vehicle_id,
            ),
        )
        selected = ordered[min(rank, len(ordered) - 1)]
        transformed = [
            (
                VehiclePassageIntent(
                    vehicle_id=intent.vehicle_id,
                    priority=max(0.0, 0.25 * intent.priority),
                    desired_arrival_time=intent.desired_arrival_time + 2.0,
                    target_crossing_speed=max(
                        4.0, min(7.0, 0.7 * intent.target_crossing_speed)
                    ),
                    flexibility=1.0,
                )
                if index == selected
                else intent
            )
            for index, intent in enumerate(intents)
        ]
    else:
        ordered = sorted(
            range(len(intents)),
            key=lambda index: (
                -intents[index].priority,
                intents[index].desired_arrival_time,
                intents[index].vehicle_id,
            ),
        )
        first, second = ordered[:2]
        transformed = list(intents)
        transformed[first] = VehiclePassageIntent(
            vehicle_id=intents[first].vehicle_id,
            priority=intents[second].priority,
            desired_arrival_time=intents[second].desired_arrival_time,
            target_crossing_speed=intents[first].target_crossing_speed,
            flexibility=1.0,
        )
        transformed[second] = VehiclePassageIntent(
            vehicle_id=intents[second].vehicle_id,
            priority=intents[first].priority,
            desired_arrival_time=intents[first].desired_arrival_time,
            target_crossing_speed=intents[second].target_crossing_speed,
            flexibility=1.0,
        )
    return JointCoordinationAction(
        simulation_time=teacher.simulation_time,
        intents=tuple(transformed),
        source=f"sumo_counterfactual_joint_{strategy}",
    )


def _actor_timing_counterfactual_intents(
    intents: list[VehiclePassageIntent],
    *,
    context: JointCoordinationContext,
    strategy: str,
) -> list[VehiclePassageIntent]:
    request_by_id = {request.vehicle_id: request for request in context.requests}
    if strategy not in JOINT_ACTOR_TIMING_BRANCH_STRATEGIES[1:]:
        raise ValueError(f"Unknown Actor timing strategy: {strategy}")
    service_order = {
        request.vehicle_id: rank
        for rank, request in enumerate(
            sorted(
                context.requests,
                key=lambda item: (
                    -item.service_age_at(context.simulation_time),
                    item.estimated_arrival_time,
                    item.vehicle_id,
                ),
            )
        )
    }
    transformed: list[VehiclePassageIntent] = []
    for intent in intents:
        request = request_by_id.get(intent.vehicle_id)
        if request is None:
            transformed.append(intent)
            continue
        earliest = max(
            float(context.simulation_time),
            float(request.estimated_arrival_time),
        )
        priority = intent.priority
        target_speed = intent.target_crossing_speed
        if strategy == "actor_kinematic_eta_fast":
            priority = max(priority, 0.9)
            target_speed = max(target_speed, 11.0)
        elif strategy == "actor_service_age_eta":
            count = max(len(service_order), 1)
            priority = max(priority, 1.0 - 0.8 * service_order[intent.vehicle_id] / count)
        transformed.append(
            VehiclePassageIntent(
                vehicle_id=intent.vehicle_id,
                priority=float(min(1.0, priority)),
                desired_arrival_time=earliest,
                target_crossing_speed=float(target_speed),
                flexibility=1.0,
            )
        )
    return transformed


def _boundary_counterfactual_intents(
    intents: list[VehiclePassageIntent],
    *,
    context: JointCoordinationContext,
    conflict_matrix: Mapping[str, Any],
    preferred_pair_ids: tuple[str, str] | None,
    minimum_pet_seconds: float,
    traversal_seconds: float,
    extra_buffer_seconds: float,
    reverse_order: bool,
) -> list[VehiclePassageIntent]:
    if (
        extra_buffer_seconds < 0.0
        or minimum_pet_seconds < 0.0
        or traversal_seconds <= 0.0
    ):
        raise ValueError("Boundary Joint timing values are invalid.")
    selected = _select_boundary_conflict_pair(
        intents,
        context=context,
        conflict_matrix=conflict_matrix,
        preferred_pair_ids=preferred_pair_ids,
    )
    if selected is None:
        return intents
    left_id, right_id, left_time, right_time = selected
    now = float(context.simulation_time)
    previous_by_id = {
        passage.vehicle_id: passage
        for passage in (
            context.previous_plan.passages if context.previous_plan is not None else ()
        )
    }
    previous_pair_available = left_id in previous_by_id and right_id in previous_by_id
    ordered = sorted(
        ((left_time, left_id), (right_time, right_id)),
        key=lambda value: (
            (
                previous_by_id[value[1]].target_stopline_time
                if previous_pair_available
                else value[0]
            ),
            value[1],
        ),
    )
    if reverse_order:
        ordered.reverse()
    (first_time, first_id), (second_time, second_id) = ordered
    first_time = max(now, float(first_time))
    # The hard projector owns the lane-resolved conflict-point PET constraint.
    # Applying traversal + PET here would serialize the full junction and turn
    # these continuous timing branches into a virtual traffic signal.
    second_time = (
        max(
            now,
            float(second_time),
            first_time if reverse_order else now,
        )
        + extra_buffer_seconds
    )
    # Only the later conflicting ICV receives the explicit additional buffer.
    transformed: list[VehiclePassageIntent] = []
    for intent in intents:
        if intent.vehicle_id == first_id:
            transformed.append(
                VehiclePassageIntent(
                    vehicle_id=intent.vehicle_id,
                    priority=1.0,
                    desired_arrival_time=first_time,
                    target_crossing_speed=max(9.0, intent.target_crossing_speed),
                    flexibility=1.0,
                )
            )
        elif intent.vehicle_id == second_id:
            transformed.append(
                VehiclePassageIntent(
                    vehicle_id=intent.vehicle_id,
                    priority=0.99,
                    desired_arrival_time=second_time,
                    target_crossing_speed=max(9.0, intent.target_crossing_speed),
                    flexibility=1.0,
                )
            )
        else:
            transformed.append(intent)
    return transformed


def _select_boundary_conflict_pair(
    intents: tuple[VehiclePassageIntent, ...] | list[VehiclePassageIntent],
    *,
    context: JointCoordinationContext,
    conflict_matrix: Mapping[str, Any],
    preferred_pair_ids: tuple[str, str] | None = None,
) -> tuple[str, str, float, float] | None:
    request_by_id = {request.vehicle_id: request for request in context.requests}
    intent_by_id = {intent.vehicle_id: intent for intent in intents}
    if preferred_pair_ids is not None:
        left_id, right_id = preferred_pair_ids
        left = request_by_id.get(left_id)
        right = request_by_id.get(right_id)
        if (
            left is None
            or right is None
            or left_id not in intent_by_id
            or right_id not in intent_by_id
            or not _boundary_request_pair_is_eligible(
                left,
                right,
                conflict_matrix=conflict_matrix,
            )
        ):
            return None
        previous_by_id = {
            passage.vehicle_id: passage
            for passage in (
                context.previous_plan.passages
                if context.previous_plan is not None
                else ()
            )
        }
        return (
            left_id,
            right_id,
            float(
                previous_by_id.get(left_id, intent_by_id[left_id]).target_stopline_time
                if left_id in previous_by_id
                else intent_by_id[left_id].desired_arrival_time
            ),
            float(
                previous_by_id.get(
                    right_id, intent_by_id[right_id]
                ).target_stopline_time
                if right_id in previous_by_id
                else intent_by_id[right_id].desired_arrival_time
            ),
        )
    selected_from_previous = _minimum_pet_previous_pair(
        context,
        request_by_id=request_by_id,
        conflict_matrix=conflict_matrix,
    )
    candidates: list[tuple[float, str, str]] = []
    for left_index, left in enumerate(intents):
        left_request = request_by_id.get(left.vehicle_id)
        if left_request is None:
            continue
        for right in intents[left_index + 1 :]:
            right_request = request_by_id.get(right.vehicle_id)
            if right_request is None:
                continue
            if not _boundary_request_pair_is_eligible(
                left_request,
                right_request,
                conflict_matrix=conflict_matrix,
            ):
                continue
            arrival_gap = abs(
                float(left_request.estimated_arrival_time)
                - float(right_request.estimated_arrival_time)
            )
            candidates.append((arrival_gap, left.vehicle_id, right.vehicle_id))
    if selected_from_previous is not None:
        return selected_from_previous
    elif candidates:
        _, left_id, right_id = min(candidates)
        left_time = next(
            intent.desired_arrival_time
            for intent in intents
            if intent.vehicle_id == left_id
        )
        right_time = next(
            intent.desired_arrival_time
            for intent in intents
            if intent.vehicle_id == right_id
        )
    else:
        return None
    return left_id, right_id, float(left_time), float(right_time)


def _minimum_pet_previous_pair(
    context: JointCoordinationContext,
    *,
    request_by_id: Mapping[str, Any],
    conflict_matrix: Mapping[str, Any],
) -> tuple[str, str, float, float] | None:
    plan = context.previous_plan
    if plan is None:
        return None
    passage_by_id = {passage.vehicle_id: passage for passage in plan.passages}
    candidates: list[tuple[float, str, str, float, float]] = []
    for row in plan.conflict_schedule:
        left = request_by_id.get(row.first_vehicle_id)
        right = request_by_id.get(row.second_vehicle_id)
        left_passage = passage_by_id.get(row.first_vehicle_id)
        right_passage = passage_by_id.get(row.second_vehicle_id)
        if (
            left is None
            or right is None
            or left.inside_conflict_zone
            or right.inside_conflict_zone
            or left.distance_to_stop_line
            > JOINT_BOUNDARY_MAXIMUM_DISTANCE_TO_STOP_LINE_M
            or right.distance_to_stop_line
            > JOINT_BOUNDARY_MAXIMUM_DISTANCE_TO_STOP_LINE_M
            or left_passage is None
            or right_passage is None
            or not math.isfinite(row.pet_seconds)
            or not _lane_pair_has_geometry_conflict(
                conflict_matrix,
                left.movement_id,
                left.lane_id,
                right.movement_id,
                right.lane_id,
            )
        ):
            continue
        candidates.append(
            (
                float(row.pet_seconds),
                row.first_vehicle_id,
                row.second_vehicle_id,
                float(left_passage.target_stopline_time),
                float(right_passage.target_stopline_time),
            )
        )
    if not candidates:
        return None
    _, left_id, right_id, left_time, right_time = min(candidates)
    return left_id, right_id, left_time, right_time


def _lane_pair_has_geometry_conflict(
    conflict_matrix: Mapping[str, Any],
    left_movement_id: str,
    left_lane_id: str,
    right_movement_id: str,
    right_lane_id: str,
) -> bool:
    matrix = conflict_matrix.get("matrix", conflict_matrix)
    relation = matrix.get(left_movement_id, {}).get(right_movement_id, {})
    if not relation.get("conflict"):
        return False
    evidence = relation.get("geometry_evidence", {})
    points = tuple(evidence.get("crossing_points", ())) + tuple(
        evidence.get("merge_points", ())
    )
    return any(
        (
            not point.get("incoming_lanes_a")
            or left_lane_id in point.get("incoming_lanes_a", ())
        )
        and (
            not point.get("incoming_lanes_b")
            or right_lane_id in point.get("incoming_lanes_b", ())
        )
        for point in points
        if isinstance(point, Mapping)
    )


def _movements_conflict(
    conflict_matrix: Mapping[str, Any],
    left_movement_id: str,
    right_movement_id: str,
) -> bool:
    if left_movement_id == right_movement_id:
        return False
    matrix = conflict_matrix.get("matrix", conflict_matrix)
    return bool(
        matrix.get(left_movement_id, {})
        .get(right_movement_id, {})
        .get("conflict", False)
    )


def _boundary_request_pair_is_eligible(
    left: Any,
    right: Any,
    *,
    conflict_matrix: Mapping[str, Any],
) -> bool:
    return bool(
        not left.inside_conflict_zone
        and not right.inside_conflict_zone
        and left.distance_to_stop_line <= JOINT_BOUNDARY_MAXIMUM_DISTANCE_TO_STOP_LINE_M
        and right.distance_to_stop_line
        <= JOINT_BOUNDARY_MAXIMUM_DISTANCE_TO_STOP_LINE_M
        and left.lane_id != right.lane_id
        and _lane_pair_has_geometry_conflict(
            conflict_matrix,
            left.movement_id,
            left.lane_id,
            right.movement_id,
            right.lane_id,
        )
    )


def _responsive_boundary_pairs(
    controller: JointCoordinationController,
    *,
    conflict_matrix: Mapping[str, Any],
    excluded_pairs: set[frozenset[str]] | None = None,
    maximum_pairs: int = 12,
    simulation_time: float | None = None,
    horizon_seconds: float | None = None,
    teacher_pet_observation_times: Mapping[frozenset[str], float] | None = None,
    preferred_teacher_pet_lead_seconds: float | None = None,
    teacher_pet_lead_tolerance_seconds: float = 0.5,
) -> tuple[tuple[str, str], ...]:
    if maximum_pairs <= 0:
        raise ValueError("Maximum responsive boundary pair count must be positive.")
    excluded = excluded_pairs or set()
    if (simulation_time is None) != (horizon_seconds is None):
        raise ValueError(
            "Boundary pair sampling time and horizon must be provided together."
        )
    if teacher_pet_lead_tolerance_seconds < 0.0:
        raise ValueError("Teacher PET lead tolerance must be non-negative.")
    if (
        preferred_teacher_pet_lead_seconds is not None
        and preferred_teacher_pet_lead_seconds <= 0.0
    ):
        raise ValueError("Preferred teacher PET lead must be positive.")
    requests = tuple(controller.request_manager.active_requests())
    candidates = []
    for request in requests:
        state = controller.state_by_vehicle.get(request.vehicle_id)
        rolling_window = (
            _request_rolling_arrival_window(
                request,
                simulation_time=float(simulation_time),
                config=controller.joint_config,
            )
            if simulation_time is not None
            else None
        )
        if (
            state is None
            or request.inside_conflict_zone
            or request.distance_to_stop_line
            > JOINT_BOUNDARY_MAXIMUM_DISTANCE_TO_STOP_LINE_M
            or controller._longitudinal_leader_info(state)[0] is not None
            or (simulation_time is not None and rolling_window is None)
        ):
            continue
        candidates.append(request)
    pairs = [
        (
            (
                abs(
                    float(teacher_pet_observation_times[pair_key])
                    - float(simulation_time)
                    - preferred_teacher_pet_lead_seconds
                )
                if teacher_pet_observation_times is not None
                and preferred_teacher_pet_lead_seconds is not None
                and simulation_time is not None
                else 0.0
            ),
            (
                float(teacher_pet_observation_times[pair_key])
                if teacher_pet_observation_times is not None
                and pair_key in teacher_pet_observation_times
                else max(
                    float(left.estimated_arrival_time),
                    float(right.estimated_arrival_time),
                )
            ),
            max(
                float(left.estimated_arrival_time),
                float(right.estimated_arrival_time),
            ),
            abs(
                float(left.estimated_arrival_time) - float(right.estimated_arrival_time)
            ),
            left.vehicle_id,
            right.vehicle_id,
        )
        for left_index, left in enumerate(candidates)
        for right in candidates[left_index + 1 :]
        for pair_key in (frozenset((left.vehicle_id, right.vehicle_id)),)
        if _boundary_request_pair_is_eligible(
            left,
            right,
            conflict_matrix=conflict_matrix,
        )
        and pair_key not in excluded
        and (
            teacher_pet_observation_times is None
            or (
                pair_key in teacher_pet_observation_times
                and simulation_time is not None
                and horizon_seconds is not None
                and float(teacher_pet_observation_times[pair_key])
                > simulation_time + 1.0e-9
                and float(teacher_pet_observation_times[pair_key])
                <= simulation_time + horizon_seconds + 1.0e-9
                and (
                    preferred_teacher_pet_lead_seconds is None
                    or abs(
                        float(teacher_pet_observation_times[pair_key])
                        - simulation_time
                        - preferred_teacher_pet_lead_seconds
                    )
                    <= teacher_pet_lead_tolerance_seconds + 1.0e-9
                )
            )
        )
    ]
    return tuple(
        (left_id, right_id)
        for _, _, _, _, left_id, right_id in sorted(pairs)[:maximum_pairs]
    )


def _request_rolling_arrival_window(
    request: Any,
    *,
    simulation_time: float,
    config: Any,
) -> tuple[float, float] | None:
    """Return the executable no-stop arrival interval for offline sampling."""

    at_stopline = bool(
        float(request.distance_to_stop_line)
        <= float(config.stopline_release_distance_m)
    )
    earliest_offset, latest_offset = _arrival_time_bounds(
        distance=(0.0 if at_stopline else float(request.distance_to_stop_line)),
        speed=float(request.speed),
        minimum_entry_speed=float(config.minimum_entry_speed_mps),
        maximum_entry_speed=float(config.maximum_entry_speed_mps),
        maximum_acceleration=float(config.maximum_acceleration_mps2),
        comfortable_deceleration=float(config.comfortable_deceleration_mps2),
    )
    earliest = max(
        simulation_time + earliest_offset,
        (simulation_time if at_stopline else float(request.estimated_arrival_time)),
    )
    if latest_offset is None or simulation_time + latest_offset + 1.0e-9 < earliest:
        return None
    latest = max(earliest, simulation_time + latest_offset)
    if latest - earliest + 1.0e-9 < float(config.control_interval_seconds):
        return None
    return float(earliest), float(latest)


def _teacher_pet_observation_times(
    *,
    trajectory_path: Path,
    geometry_pet_calculator: GeometryPETCalculator,
) -> dict[frozenset[str], float]:
    trajectories: dict[str, list[dict[str, Any]]] = {}
    icv_ids: set[str] = set()
    with Path(trajectory_path).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            vehicle_id = str(row["vehicle_id"])
            value: dict[str, Any] = dict(row)
            trajectories.setdefault(vehicle_id, []).append(value)
            if str(row.get("vehicle_type", "")) == "ICV":
                icv_ids.add(vehicle_id)
    observations: dict[frozenset[str], float] = {}
    ordered_ids = sorted(icv_ids)
    for left_index, left_id in enumerate(ordered_ids):
        for right_id in ordered_ids[left_index + 1 :]:
            pet, evidence = geometry_pet_calculator.pair_pet(
                left_id,
                right_id,
                trajectories=trajectories,
            )
            if pet is None:
                continue
            observation_time = _pet_observation_time_from_evidence(
                evidence, target_pet_seconds=float(pet)
            )
            if observation_time is not None:
                observations[frozenset((left_id, right_id))] = observation_time
    return observations


def _pet_observation_time_from_evidence(
    evidence: Mapping[str, Any],
    *,
    target_pet_seconds: float,
) -> float | None:
    candidates: list[tuple[float, float]] = []
    for point in evidence.get("points", ()):
        if not isinstance(point, Mapping) or point.get("pet_seconds") is None:
            continue
        ego = point.get("ego_passage")
        foe = point.get("foe_passage")
        if not isinstance(ego, Mapping) or not isinstance(foe, Mapping):
            continue
        candidates.append(
            (
                abs(float(point["pet_seconds"]) - target_pet_seconds),
                max(float(ego["entry_time"]), float(foe["entry_time"])),
            )
        )
    return min(candidates)[1] if candidates else None


def _preflight_boundary_projected_plan_signatures(
    *,
    snapshot: JointCoordinationController,
    strategies: tuple[str, ...],
    target_pair_ids: tuple[str, str],
    conflict_matrix: Mapping[str, Any],
    simulation_time: float,
    forced_until: float,
    libsumo: Any,
    anchor_previous_plan: bool,
    offline_reservation_minimum_pet_seconds: float,
    maximum_target_pair_pet_observation_seconds: float | None = None,
    diagnostic_rows: list[dict[str, Any]] | None = None,
    base_action: JointCoordinationAction | None = None,
    base_provider: DreamerJointIntentProvider | None = None,
) -> set[str]:
    signatures: set[str] = set()
    for strategy in strategies:
        branch = copy.deepcopy(snapshot)
        _set_offline_reservation_minimum_pet(
            branch,
            minimum_pet_seconds=offline_reservation_minimum_pet_seconds,
        )
        branch.joint_intent_provider = CounterfactualJointIntentProvider(
            strategy,
            forced_time=simulation_time,
            forced_until=forced_until,
            conflict_matrix=conflict_matrix,
            target_pair_ids=target_pair_ids,
            anchor_previous_plan=anchor_previous_plan,
            boundary_minimum_pet_seconds=(offline_reservation_minimum_pet_seconds),
            boundary_traversal_seconds=(
                snapshot.reservation_manager.config.traversal_seconds
            ),
            base_action=base_action,
            base_provider=(base_provider.fork() if base_provider is not None else None),
        )
        branch.joint_replay_recorder = None
        branch.decide_roadside(simulation_time, libsumo=libsumo)
        plan = branch.current_joint_plan
        provider = branch.joint_intent_provider
        selected_pair = getattr(provider, "target_pair_ids", None)
        proposed = getattr(provider, "_initial_forced_action", None)
        executed = branch.current_joint_action
        diagnostic: dict[str, Any] = {
            "simulation_time": simulation_time,
            "strategy": strategy,
            "requested_target_pair_ids": list(target_pair_ids),
            "selected_target_pair_ids": (
                list(selected_pair) if selected_pair is not None else None
            ),
            "proposed_target_intents": _target_intent_diagnostics(
                proposed, target_pair_ids
            ),
            "executed_target_intents": _target_intent_diagnostics(
                executed, target_pair_ids
            ),
            "projected_target_passages": _target_passage_diagnostics(
                plan, target_pair_ids
            ),
            "target_native_fallback_reasons": {
                vehicle_id: branch.joint_native_fallback_reason_by_vehicle.get(
                    vehicle_id
                )
                for vehicle_id in target_pair_ids
                if vehicle_id in branch.joint_native_fallback_vehicle_ids
            },
            "rejected_vehicle_ids": (
                list(plan.rejected_vehicle_ids) if plan is not None else None
            ),
        }
        if (
            plan is None
            or selected_pair is None
            or tuple(selected_pair) != target_pair_ids
        ):
            diagnostic["preflight_status"] = "missing_or_mismatched_plan_pair"
            if diagnostic_rows is not None:
                diagnostic_rows.append(diagnostic)
            return set()
        observation_time = _planned_pair_pet_observation_time(
            plan, target_pair_ids=target_pair_ids
        )
        diagnostic["planned_pair_pet_observation_time"] = observation_time
        if maximum_target_pair_pet_observation_seconds is not None:
            if (
                observation_time is None
                or observation_time
                > simulation_time + maximum_target_pair_pet_observation_seconds + 1.0e-9
            ):
                diagnostic["preflight_status"] = "pair_outside_trajectory_horizon"
                if diagnostic_rows is not None:
                    diagnostic_rows.append(diagnostic)
                continue
        signature = _plan_signature(asdict(plan), forced_time=simulation_time)
        signature_sha256 = hashlib.sha256(
            json.dumps(signature, separators=(",", ":"), sort_keys=True).encode()
        ).hexdigest()
        signatures.add(signature_sha256)
        diagnostic.update(
            {
                "preflight_status": "eligible_signature",
                "projected_plan_signature_sha256": signature_sha256,
            }
        )
        if diagnostic_rows is not None:
            diagnostic_rows.append(diagnostic)
    return signatures


def _preflight_actor_timing_plan_signatures(
    *,
    snapshot: JointCoordinationController,
    strategies: tuple[str, ...],
    conflict_matrix: Mapping[str, Any],
    simulation_time: float,
    forced_until: float,
    libsumo: Any,
    offline_reservation_minimum_pet_seconds: float,
    commitment_seconds: float,
    base_action: JointCoordinationAction,
    base_provider: DreamerJointIntentProvider,
) -> set[str]:
    signatures: set[str] = set()
    for strategy in strategies:
        branch = copy.deepcopy(snapshot)
        _set_offline_reservation_minimum_pet(
            branch,
            minimum_pet_seconds=offline_reservation_minimum_pet_seconds,
        )
        branch.joint_intent_provider = CounterfactualJointIntentProvider(
            strategy,
            forced_time=simulation_time,
            forced_until=forced_until,
            conflict_matrix=conflict_matrix,
            boundary_minimum_pet_seconds=(offline_reservation_minimum_pet_seconds),
            boundary_traversal_seconds=(
                snapshot.reservation_manager.config.traversal_seconds
            ),
            graph_commitment_seconds=commitment_seconds,
            base_action=base_action,
            base_provider=base_provider.fork(),
        )
        branch.joint_replay_recorder = None
        branch.decide_roadside(simulation_time, libsumo=libsumo)
        plan = branch.current_joint_plan
        action = branch.current_joint_action
        if (
            plan is None
            or action is None
            or f"sumo_counterfactual_joint_{strategy}" not in action.source
        ):
            continue
        signature = _plan_signature(asdict(plan), forced_time=simulation_time)
        signatures.add(json.dumps(signature, separators=(",", ":"), sort_keys=True))
    return signatures


def _target_intent_diagnostics(
    action: JointCoordinationAction | None,
    target_pair_ids: tuple[str, str],
) -> list[dict[str, Any]]:
    if action is None:
        return []
    targets = set(target_pair_ids)
    return [
        {
            "vehicle_id": intent.vehicle_id,
            "priority": intent.priority,
            "desired_arrival_time": intent.desired_arrival_time,
            "target_crossing_speed": intent.target_crossing_speed,
            "flexibility": intent.flexibility,
        }
        for intent in action.intents
        if intent.vehicle_id in targets
    ]


def _target_passage_diagnostics(
    plan: Any | None,
    target_pair_ids: tuple[str, str],
) -> list[dict[str, Any]]:
    if plan is None:
        return []
    targets = set(target_pair_ids)
    return [
        {
            "vehicle_id": passage.vehicle_id,
            "target_stopline_time": passage.target_stopline_time,
            "earliest_arrival_time": passage.earliest_arrival_time,
            "latest_no_stop_arrival_time": passage.latest_no_stop_arrival_time,
            "requires_stop": passage.requires_stop,
            "projection_delay_seconds": passage.projection_delay_seconds,
        }
        for passage in plan.passages
        if passage.vehicle_id in targets
    ]


def _planned_pair_pet_observation_time(
    plan: Any,
    *,
    target_pair_ids: tuple[str, str],
) -> float | None:
    target = frozenset(target_pair_ids)
    observations = [
        max(float(row.first_interval[1]), float(row.second_interval[1]))
        for row in plan.conflict_schedule
        if frozenset((row.first_vehicle_id, row.second_vehicle_id)) == target
    ]
    return max(observations) if observations else None


def _set_offline_reservation_minimum_pet(
    controller: JointCoordinationController,
    *,
    minimum_pet_seconds: float,
) -> None:
    updated = replace(
        controller.reservation_manager.config,
        minimum_pet=float(minimum_pet_seconds),
    )
    controller.reservation_manager.config = updated
    controller._base_joint_reservation_config = updated


class UnstableJointBranchPoint(RuntimeError):
    pass


def run_joint_counterfactual_branches(
    *,
    project_root: Path,
    config_path: Path,
    output_dir: Path,
    source_scenario_id: str | None = None,
    horizon_steps: int = 25,
    trajectory_stride_steps: int = 1,
    safety_outcome_horizon_steps: int | None = None,
    maximum_branch_points: int = 20,
    minimum_branch_spacing_seconds: float = 4.0,
    branch_strategies: tuple[str, ...] = JOINT_BRANCH_STRATEGIES,
    offline_reservation_minimum_pet_seconds: float | None = None,
    require_target_pair_within_trajectory_horizon: bool = False,
    minimum_target_pair_pet_delta_seconds: float = 0.05,
    failed_target_pair_cooldown_seconds: float = 5.0,
    accepted_target_pair_cooldown_seconds: float = 15.0,
    maximum_preflight_target_pairs: int = 12,
    teacher_trajectory_path: Path | None = None,
    preferred_teacher_pet_lead_seconds: float | None = None,
    teacher_pet_lead_tolerance_seconds: float = 0.5,
    allowed_seeds: tuple[int, ...] = LEGACY_JOINT_SEEDS,
    world_model_checkpoint: Path | None = None,
    actor_checkpoint: Path | None = None,
    actor_parent_execution: bool = False,
    branch_trigger: str = "periodic",
    graph_schedule_maximum_vehicles: int = 12,
    graph_commitment_seconds: float = 2.0,
    minimum_accepted_group_trajectory_delta_m: float | None = None,
) -> dict[str, Any]:
    if trajectory_stride_steps <= 0:
        raise ValueError("Joint trajectory stride must be positive.")
    trajectory_horizon_simulation_steps = horizon_steps * trajectory_stride_steps
    outcome_horizon_steps = int(
        safety_outcome_horizon_steps
        if safety_outcome_horizon_steps is not None
        else trajectory_horizon_simulation_steps
    )
    if min(horizon_steps, outcome_horizon_steps, maximum_branch_points) <= 0:
        raise ValueError("Joint branch horizon and point count must be positive.")
    if outcome_horizon_steps < trajectory_horizon_simulation_steps:
        raise ValueError(
            "Joint safety outcome horizon cannot be shorter than the trajectory horizon."
        )
    if minimum_target_pair_pet_delta_seconds < 0.0:
        raise ValueError("Joint target-pair PET delta must be non-negative.")
    if failed_target_pair_cooldown_seconds < 0.0:
        raise ValueError("Joint failed target-pair cooldown must be non-negative.")
    if accepted_target_pair_cooldown_seconds < 0.0:
        raise ValueError("Joint accepted target-pair cooldown must be non-negative.")
    if maximum_preflight_target_pairs <= 0:
        raise ValueError("Joint maximum preflight pair count must be positive.")
    if teacher_pet_lead_tolerance_seconds < 0.0:
        raise ValueError("Joint teacher PET lead tolerance must be non-negative.")
    if (
        preferred_teacher_pet_lead_seconds is not None
        and preferred_teacher_pet_lead_seconds <= 0.0
    ):
        raise ValueError("Joint preferred teacher PET lead must be positive.")
    if minimum_branch_spacing_seconds < 0.0:
        raise ValueError("Joint branch spacing must be non-negative.")
    if branch_trigger not in {"periodic", "new_request"}:
        raise ValueError("Joint branch trigger must be periodic or new_request.")
    if graph_schedule_maximum_vehicles <= 0 or graph_commitment_seconds <= 0.0:
        raise ValueError("Joint graph branch scheduling values must be positive.")
    if (
        minimum_accepted_group_trajectory_delta_m is not None
        and minimum_accepted_group_trajectory_delta_m <= 0.0
    ):
        raise ValueError("Accepted graph trajectory delta must be positive.")
    branch_strategies = tuple(branch_strategies)
    if (
        not branch_strategies
        or len(set(branch_strategies)) != len(branch_strategies)
        or any(
            strategy not in ALL_JOINT_BRANCH_STRATEGIES
            for strategy in branch_strategies
        )
    ):
        raise ValueError("Joint branch strategy set is invalid.")
    root = Path(project_root).resolve()
    actor_on_distribution = (
        world_model_checkpoint is not None or actor_checkpoint is not None
    )
    if actor_parent_execution and not actor_on_distribution:
        raise ValueError("Actor parent execution requires RSSM and Actor checkpoints.")
    if actor_on_distribution and (
        world_model_checkpoint is None or actor_checkpoint is None
    ):
        raise ValueError(
            "Actor-on-distribution branches require both RSSM and Actor checkpoints."
        )
    if actor_on_distribution and "actor_base" not in branch_strategies:
        raise ValueError(
            "Actor-on-distribution branches require an actor_base comparison."
        )
    resolved_world_model_checkpoint = (
        Path(world_model_checkpoint).resolve()
        if world_model_checkpoint is not None
        else None
    )
    resolved_actor_checkpoint = (
        Path(actor_checkpoint).resolve() if actor_checkpoint is not None else None
    )
    config_path = Path(config_path).resolve()
    config = load_traffic_config(config_path, root)
    validate_joint_seed_access(config.seed, allowed_seeds=allowed_seeds)
    if not config.path("route_file").is_file():
        raise FileNotFoundError(
            "Audited Joint route file is required; branch generation never regenerates traffic."
        )
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    movement_map = _read_json(config.path("movement_map"))
    conflict = _read_json(root / "data/metadata/junction_82_conflict_matrix.json")
    phases = _read_json(root / "data/metadata/junction_82_phase_library.json")
    rule_config_path = root / str(
        config.raw.get("rule_baseline", {}).get(
            "config_file", "configs/rule_baseline_reservation.yaml"
        )
    )
    rule_config = load_rule_config(rule_config_path, config)
    rule_config = copy.deepcopy(rule_config)
    coordination = rule_config.setdefault("coordination", {})
    # The parent rollout must record its own causal observation and previous
    # action sequence. Branch controllers use independent recorders, so their
    # counterfactual transitions never enter this parent replay.
    coordination["joint_replay_enabled"] = True
    statutory_minimum_pet = float(rule_config["safety"]["minimum_pet"])
    baseline_reservation_minimum_pet = float(rule_config["coordination"]["minimum_pet"])
    offline_minimum_pet = (
        baseline_reservation_minimum_pet
        if offline_reservation_minimum_pet_seconds is None
        else float(offline_reservation_minimum_pet_seconds)
    )
    if not (
        statutory_minimum_pet <= offline_minimum_pet <= baseline_reservation_minimum_pet
    ):
        raise ValueError(
            "Offline reservation PET must remain between the statutory floor "
            "and the accepted runtime engineering margin."
        )
    boundary_anchor_previous_plan = bool(
        abs(offline_minimum_pet - baseline_reservation_minimum_pet) <= 1.0e-9
    )
    # SSM devices do not support SUMO saveState/loadState. Branch safety is
    # evaluated from restored trajectories at exact mapped conflict points.
    config.raw.setdefault("surrogate_safety", {})["enabled"] = False
    scenario_id = source_scenario_id or str(
        rule_config["coordination"].get(
            "joint_replay_scenario_id",
            f"joint_p{int(config.icv_penetration * 100):03d}_seed{config.seed}",
        )
    )
    coordination["joint_replay_scenario_id"] = scenario_id
    registry = VehicleRegistry(movement_map, config.path("route_file"))
    geometry_pet_calculator = GeometryPETCalculator(
        movement_map=movement_map,
        conflict_matrix=conflict,
        net_path=config.path("net_file"),
    )
    resolved_teacher_trajectory_path = (
        Path(teacher_trajectory_path).resolve()
        if teacher_trajectory_path is not None
        else None
    )
    if (
        resolved_teacher_trajectory_path is not None
        and not resolved_teacher_trajectory_path.is_file()
    ):
        raise FileNotFoundError(
            f"Teacher trajectory for offline branch sampling is missing: "
            f"{resolved_teacher_trajectory_path}"
        )
    teacher_observation_times = (
        _teacher_pet_observation_times(
            trajectory_path=resolved_teacher_trajectory_path,
            geometry_pet_calculator=geometry_pet_calculator,
        )
        if resolved_teacher_trajectory_path is not None
        else None
    )
    joint_config = _joint_config_from_rule_config(rule_config)
    parent_provider: Any = TeacherJointIntentProvider()
    if actor_on_distribution:
        assert resolved_world_model_checkpoint is not None
        assert resolved_actor_checkpoint is not None
        model_provider = DreamerJointIntentProvider.from_checkpoints(
            world_model_checkpoint=resolved_world_model_checkpoint,
            actor_checkpoint=resolved_actor_checkpoint,
            config=joint_config,
            allow_shadow_checkpoint=True,
        )
        parent_provider = (
            model_provider
            if actor_parent_execution
            else ReadOnlyJointShadowIntentProvider(
                model_provider=model_provider,
                config=joint_config,
                teacher_provider=TeacherJointIntentProvider(),
                self_recurrent_actor_continuity=True,
            )
        )
    controller = JointCoordinationController(
        movement_map=movement_map,
        conflict_matrix=conflict,
        phase_library=phases,
        hdv_rule_config=load_hdv_rule_config(root / "configs/hdv_rules.yaml"),
        rule_config=rule_config,
        joint_intent_provider=parent_provider,
        joint_config=joint_config,
    )
    observation_distance_m = float(
        controller.joint_scene_encoder.config.control_zone_distance_m
    )
    result = import_libsumo_for_runtime()
    if not result.ok:
        raise RuntimeError(f"libsumo unavailable: {result.error_message}")
    libsumo = result.module
    rows: list[dict[str, Any]] = []
    branch_point_count = 0
    probed_point_count = 0
    unstable_point_count = 0
    insufficient_unique_plan_count = 0
    ineffective_branch_point_count = 0
    duplicate_plan_count = 0
    unobserved_target_pair_count = 0
    unresponsive_target_pair_count = 0
    preflight_candidate_pair_count = 0
    preflight_diagnostics: list[dict[str, Any]] = []
    target_pair_retry_after: dict[frozenset[str], float] = {}
    strategy_counts: Counter[str] = Counter()
    last_probe_time = -1.0e9
    maximum_restore_error_by_field = {
        field: 0.0 for field in ("x", "y", "speed", "acceleration")
    }
    state_path = out / "joint_branch_state.xml.gz"
    parent_replay_manifest: dict[str, Any] | None = None
    parent_provider_audit: dict[str, Any] = {}
    parent_replay_closure_decision_count = 0
    previous_active_request_ids: frozenset[str] = frozenset()
    try:
        libsumo.start(_libsumo_command(config, out))
        last_arrived: list[str] = []
        last_teleported: list[str] = []
        last_collided: list[str] = []
        while (
            libsumo.simulation.getTime() < config.end_seconds
            and branch_point_count < maximum_branch_points
        ):
            parent_decision_ready = False
            now = float(libsumo.simulation.getTime())
            states = read_libsumo_vehicle_states(libsumo, registry, config.junction_id)
            controller.observe(
                simulation_time=now,
                vehicle_states=states,
                arrived=last_arrived,
                teleported=last_teleported,
                collided=last_collided,
                leader_info=_leader_info(libsumo, states),
            )
            due = (
                now - controller.roadside.last_decision_time + 1.0e-9
                >= controller.timing.roadside_decision_interval
            )
            active_requests = tuple(controller.request_manager.active_requests())
            active_request_count = len(active_requests)
            active_request_ids = frozenset(
                request.vehicle_id for request in active_requests
            )
            new_request_ids = active_request_ids - previous_active_request_ids
            previous_active_request_ids = active_request_ids
            boundary_only = bool(
                set(branch_strategies) & set(JOINT_BOUNDARY_BRANCH_STRATEGIES)
            ) and set(branch_strategies).issubset(
                {*JOINT_BOUNDARY_BRANCH_STRATEGIES, "actor_base"}
            )
            graph_only = bool(
                set(branch_strategies) & set(JOINT_GRAPH_BRANCH_STRATEGIES)
            ) and set(branch_strategies).issubset(
                {*JOINT_GRAPH_BRANCH_STRATEGIES, "actor_base"}
            )
            timing_only = bool(
                set(branch_strategies)
                & set(JOINT_ACTOR_TIMING_BRANCH_STRATEGIES[1:])
            ) and set(branch_strategies).issubset(
                set(JOINT_ACTOR_TIMING_BRANCH_STRATEGIES)
            )
            graph_conflict_available = any(
                left.lane_id != right.lane_id
                and _lane_pair_has_geometry_conflict(
                    conflict,
                    left.movement_id,
                    left.lane_id,
                    right.movement_id,
                    right.lane_id,
                )
                for left_index, left in enumerate(active_requests)
                for right in active_requests[left_index + 1 :]
            )
            expired_pairs = [
                pair
                for pair, retry_after in target_pair_retry_after.items()
                if retry_after <= now + 1.0e-9
            ]
            for pair in expired_pairs:
                target_pair_retry_after.pop(pair, None)
            boundary_target_pairs = (
                _responsive_boundary_pairs(
                    controller,
                    conflict_matrix=conflict,
                    excluded_pairs=set(target_pair_retry_after),
                    maximum_pairs=maximum_preflight_target_pairs,
                    simulation_time=now,
                    horizon_seconds=(
                        trajectory_horizon_simulation_steps * config.simulation_step
                    ),
                    teacher_pet_observation_times=teacher_observation_times,
                    preferred_teacher_pet_lead_seconds=(
                        preferred_teacher_pet_lead_seconds
                    ),
                    teacher_pet_lead_tolerance_seconds=(
                        teacher_pet_lead_tolerance_seconds
                    ),
                )
                if boundary_only
                else ()
            )
            if branch_trigger == "new_request":
                boundary_target_pairs = tuple(
                    pair
                    for pair in boundary_target_pairs
                    if set(pair) & new_request_ids
                )
            should_branch = bool(
                due
                and active_request_count >= (1 if timing_only else 2)
                and (branch_trigger != "new_request" or bool(new_request_ids))
                and now - last_probe_time >= minimum_branch_spacing_seconds
                and (not boundary_only or bool(boundary_target_pairs))
                and (not graph_only or graph_conflict_available)
            )
            if should_branch:
                last_probe_time = now
                probed_point_count += 1
                snapshot = _lightweight_snapshot(controller)
                actor_base_action: JointCoordinationAction | None = None
                actor_inputs: dict[str, np.ndarray] | None = None
                actor_runtime_snapshot: DreamerJointIntentProvider | None = None
                if actor_on_distribution:
                    controller.decide_roadside(now, libsumo=libsumo)
                    parent_decision_ready = True
                    preview_provider = controller.joint_intent_provider
                    if actor_parent_execution:
                        actor_base_action = getattr(
                            preview_provider, "latest_model_proposal", None
                        )
                        actor_inputs = getattr(
                            preview_provider, "latest_actor_inputs", None
                        )
                        preview_model = preview_provider
                    else:
                        actor_base_action = getattr(
                            preview_provider, "latest_model_proposal", None
                        )
                        actor_inputs = getattr(
                            preview_provider, "latest_model_actor_inputs", None
                        )
                        preview_model = getattr(
                            preview_provider, "model_provider", None
                        )
                    actor_runtime_snapshot = (
                        preview_model.fork()
                        if isinstance(preview_model, DreamerJointIntentProvider)
                        else None
                    )
                    if actor_base_action is None or actor_inputs is None:
                        raise RuntimeError(
                            "Actor-on-distribution branch has no synchronized proposal."
                        )
                    if abs(actor_base_action.simulation_time - now) > 1.0e-6:
                        raise RuntimeError(
                            "Actor-on-distribution proposal timestamp is stale."
                        )
                forced_until = now + outcome_horizon_steps * config.simulation_step
                if timing_only:
                    if (
                        actor_base_action is None
                        or actor_runtime_snapshot is None
                    ):
                        raise RuntimeError(
                            "Actor timing preflight requires a synchronized Actor."
                        )
                    timing_signatures = _preflight_actor_timing_plan_signatures(
                        snapshot=snapshot,
                        strategies=branch_strategies,
                        conflict_matrix=conflict,
                        simulation_time=now,
                        forced_until=forced_until,
                        libsumo=libsumo,
                        offline_reservation_minimum_pet_seconds=offline_minimum_pet,
                        commitment_seconds=graph_commitment_seconds,
                        base_action=actor_base_action,
                        base_provider=actor_runtime_snapshot,
                    )
                    if len(timing_signatures) < 2:
                        insufficient_unique_plan_count += 1
                        duplicate_plan_count += max(
                            0, len(branch_strategies) - len(timing_signatures)
                        )
                        if _due(
                            now,
                            controller.timing.vehicle_decision_interval,
                            config.simulation_step,
                        ):
                            controller.decide_vehicles(now, libsumo=libsumo)
                            controller.execute(libsumo, now)
                        controller.tick_phase_time(config.simulation_step)
                        libsumo.simulationStep()
                        last_arrived = list(
                            libsumo.simulation.getArrivedIDList()
                        )
                        last_teleported = list(
                            libsumo.simulation.getStartingTeleportIDList()
                        ) + list(libsumo.simulation.getEndingTeleportIDList())
                        last_collided = _safe_collision_ids(libsumo.simulation)
                        continue
                boundary_target_pair: tuple[str, str] | None = None
                if boundary_only:
                    for candidate_pair in boundary_target_pairs:
                        preflight_candidate_pair_count += 1
                        preflight_signatures = (
                            _preflight_boundary_projected_plan_signatures(
                                snapshot=snapshot,
                                strategies=branch_strategies,
                                target_pair_ids=candidate_pair,
                                conflict_matrix=conflict,
                                simulation_time=now,
                                forced_until=forced_until,
                                libsumo=libsumo,
                                anchor_previous_plan=boundary_anchor_previous_plan,
                                offline_reservation_minimum_pet_seconds=(
                                    offline_minimum_pet
                                ),
                                maximum_target_pair_pet_observation_seconds=(
                                    trajectory_horizon_simulation_steps
                                    * config.simulation_step
                                    if require_target_pair_within_trajectory_horizon
                                    else None
                                ),
                                diagnostic_rows=preflight_diagnostics,
                                base_action=actor_base_action,
                                base_provider=actor_runtime_snapshot,
                            )
                        )
                        if len(preflight_signatures) >= 2:
                            boundary_target_pair = candidate_pair
                            break
                    if boundary_target_pair is None:
                        insufficient_unique_plan_count += 1
                        if not parent_decision_ready:
                            controller.decide_roadside(now, libsumo=libsumo)
                        if _due(
                            now,
                            controller.timing.vehicle_decision_interval,
                            config.simulation_step,
                        ):
                            controller.decide_vehicles(now, libsumo=libsumo)
                            controller.execute(libsumo, now)
                        controller.tick_phase_time(config.simulation_step)
                        libsumo.simulationStep()
                        last_arrived = list(libsumo.simulation.getArrivedIDList())
                        last_teleported = list(
                            libsumo.simulation.getStartingTeleportIDList()
                        ) + list(libsumo.simulation.getEndingTeleportIDList())
                        last_collided = _safe_collision_ids(libsumo.simulation)
                        continue
                visible = tuple(
                    state
                    for state in states
                    if state.inside_target_junction
                    or (
                        state.distance_to_stop_line is not None
                        and 0.0
                        <= state.distance_to_stop_line
                        <= observation_distance_m
                    )
                )
                libsumo.simulation.saveState(str(state_path))
                state_hash = _state_hash(visible)
                initial_ids = tuple(sorted(state.vehicle_id for state in visible))
                unique_rows: dict[str, dict[str, Any]] = {}
                stable = True
                for strategy in branch_strategies:
                    libsumo.simulation.loadState(str(state_path))
                    branch = copy.deepcopy(snapshot)
                    _set_offline_reservation_minimum_pet(
                        branch,
                        minimum_pet_seconds=offline_minimum_pet,
                    )
                    branch.joint_intent_provider = CounterfactualJointIntentProvider(
                        strategy,
                        forced_time=now,
                        forced_until=forced_until,
                        conflict_matrix=conflict,
                        target_pair_ids=boundary_target_pair,
                        anchor_previous_plan=boundary_anchor_previous_plan,
                        boundary_minimum_pet_seconds=offline_minimum_pet,
                        boundary_traversal_seconds=(
                            branch.reservation_manager.config.traversal_seconds
                        ),
                        graph_schedule_maximum_vehicles=(
                            graph_schedule_maximum_vehicles
                        ),
                        graph_commitment_seconds=graph_commitment_seconds,
                        base_action=actor_base_action,
                        base_provider=(
                            actor_runtime_snapshot.fork()
                            if actor_runtime_snapshot is not None
                            else None
                        ),
                    )
                    branch.joint_replay_recorder = _branch_replay_recorder(
                        controller=branch,
                        source_recorder=controller.joint_replay_recorder,
                        conflict_matrix=conflict,
                        movement_map=movement_map,
                        seed=config.seed,
                        scenario_id=scenario_id,
                        icv_penetration=config.icv_penetration,
                        target_vehicles_per_hour=config.target_vehicles_per_hour,
                        traffic_level=config.traffic_level,
                    )
                    try:
                        outcome = _rollout(
                            libsumo=libsumo,
                            registry=registry,
                            controller=branch,
                            config=config,
                            initial_ids=initial_ids,
                            trajectory_horizon=horizon_steps,
                            trajectory_stride_steps=trajectory_stride_steps,
                            outcome_horizon=outcome_horizon_steps,
                            strategy=strategy,
                            forced_time=now,
                            geometry_pet_calculator=geometry_pet_calculator,
                            observation_distance_m=observation_distance_m,
                        )
                    except UnstableJointBranchPoint:
                        stable = False
                        break
                    signature = str(outcome["executed_plan_sha256"])
                    if signature in unique_rows:
                        duplicate_plan_count += 1
                        continue
                    unique_rows[signature] = {
                        "source_scenario_id": scenario_id,
                        "seed": config.seed,
                        "traffic_level": config.traffic_level,
                        "icv_penetration": config.icv_penetration,
                        "simulation_time": now,
                        "initial_state_sha256": state_hash,
                        "initial_vehicles": [state.to_row() for state in visible],
                        "horizon_steps": horizon_steps,
                        "safety_outcome_horizon_steps": outcome_horizon_steps,
                        "label_source": "same_state_sumo_joint_intent_branch_rollout",
                        "actor_on_distribution": actor_on_distribution,
                        "actor_base_action": (
                            asdict(actor_base_action)
                            if actor_base_action is not None
                            else None
                        ),
                        "actor_source_latent_sha256": (
                            _array_sha256(actor_inputs["latent"])
                            if actor_inputs is not None
                            else None
                        ),
                        "actor_guidance": (
                            actor_inputs["guidance"].tolist()
                            if actor_inputs is not None
                            else None
                        ),
                        "actor_request_mask": (
                            actor_inputs["request_mask"].tolist()
                            if actor_inputs is not None
                            else None
                        ),
                        "actor_continuity_action": (
                            actor_inputs["continuity_action"].tolist()
                            if actor_inputs is not None
                            else None
                        ),
                        "actor_continuity_slot_mask": (
                            actor_inputs["continuity_slot_mask"].tolist()
                            if actor_inputs is not None
                            else None
                        ),
                        **outcome,
                    }
                libsumo.simulation.loadState(str(state_path))
                restore_errors = _state_restore_errors(
                    states,
                    read_libsumo_vehicle_states(libsumo, registry, config.junction_id),
                )
                for field, error in restore_errors.items():
                    maximum_restore_error_by_field[field] = max(
                        maximum_restore_error_by_field[field], error
                    )
                if (
                    any(restore_errors[field] > 1.0e-2 for field in ("x", "y", "speed"))
                    or restore_errors["acceleration"] > 0.05
                ):
                    raise RuntimeError(
                        f"SUMO state restore mismatch after Joint branches: {restore_errors}"
                    )
                target_pair_observed = True
                target_pair_responsive = True
                if require_target_pair_within_trajectory_horizon:
                    unique_rows = {
                        signature: row
                        for signature, row in unique_rows.items()
                        if row.get(
                            "trajectory_horizon_target_pair_executed_pet_seconds"
                        )
                        is not None
                    }
                    finite_target_pet = [
                        float(
                            row["trajectory_horizon_target_pair_executed_pet_seconds"]
                        )
                        for row in unique_rows.values()
                    ]
                    target_pair_observed = len(finite_target_pet) >= 2
                    target_pair_responsive = bool(
                        target_pair_observed
                        and max(finite_target_pet) - min(finite_target_pet)
                        >= minimum_target_pair_pet_delta_seconds
                    )
                group_trajectory_delta = (
                    _maximum_group_trajectory_delta(tuple(unique_rows.values()))
                    if len(unique_rows) >= 2
                    else 0.0
                )
                group_trajectory_effective = bool(
                    minimum_accepted_group_trajectory_delta_m is None
                    or group_trajectory_delta
                    >= minimum_accepted_group_trajectory_delta_m
                )
                if (
                    stable
                    and len(unique_rows) >= 2
                    and target_pair_observed
                    and target_pair_responsive
                    and group_trajectory_effective
                ):
                    point_rows = list(unique_rows.values())
                    rows.extend(point_rows)
                    for row in point_rows:
                        strategy_counts[str(row["branch_strategy"])] += 1
                    branch_point_count += 1
                    if boundary_target_pair is not None:
                        target_pair_retry_after[frozenset(boundary_target_pair)] = (
                            now + accepted_target_pair_cooldown_seconds
                        )
                elif stable:
                    insufficient_unique_plan_count += 1
                    if len(unique_rows) >= 2 and not group_trajectory_effective:
                        ineffective_branch_point_count += 1
                    if not target_pair_observed:
                        unobserved_target_pair_count += 1
                        if boundary_target_pair is not None:
                            target_pair_retry_after[frozenset(boundary_target_pair)] = (
                                now + failed_target_pair_cooldown_seconds
                            )
                    elif not target_pair_responsive:
                        unresponsive_target_pair_count += 1
                        if boundary_target_pair is not None:
                            target_pair_retry_after[frozenset(boundary_target_pair)] = (
                                now + failed_target_pair_cooldown_seconds
                            )
                else:
                    unstable_point_count += 1

            if not parent_decision_ready:
                controller.decide_roadside(now, libsumo=libsumo)
            if _due(
                now,
                controller.timing.vehicle_decision_interval,
                config.simulation_step,
            ):
                controller.decide_vehicles(now, libsumo=libsumo)
                controller.execute(libsumo, now)
            controller.tick_phase_time(config.simulation_step)
            libsumo.simulationStep()
            last_arrived = list(libsumo.simulation.getArrivedIDList())
            last_teleported = list(
                libsumo.simulation.getStartingTeleportIDList()
            ) + list(libsumo.simulation.getEndingTeleportIDList())
            last_collided = _safe_collision_ids(libsumo.simulation)
        # A branch accepted on the final loop iteration is still the recorder's
        # pending source transition. Observe one more parent state and decide
        # once to close it; do not execute or advance SUMO after this closure.
        if getattr(controller.joint_replay_recorder, "pending", None) is not None:
            now = float(libsumo.simulation.getTime())
            states = read_libsumo_vehicle_states(libsumo, registry, config.junction_id)
            controller.observe(
                simulation_time=now,
                vehicle_states=states,
                arrived=last_arrived,
                teleported=last_teleported,
                collided=last_collided,
                leader_info=_leader_info(libsumo, states),
            )
            controller.decide_roadside(now, libsumo=libsumo)
            parent_replay_closure_decision_count = 1
        controller.finalize(float(libsumo.simulation.getTime()))
        audit = getattr(parent_provider, "audit", None)
        parent_provider_audit = dict(audit()) if callable(audit) else {}
        parent_replay_dir = out / "parent_replay"
        parent_replay_manifest = controller.save_joint_replay(parent_replay_dir)
        if parent_replay_manifest is None:
            raise RuntimeError("Joint branch parent rollout produced no causal replay.")
        (parent_replay_dir / "manifest.json").write_text(
            json.dumps(parent_replay_manifest, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    finally:
        try:
            libsumo.close()
        except Exception:
            pass
        controller.close()

    data_path = out / "joint_counterfactual_branches.jsonl"
    with data_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    preflight_diagnostic_path = out / "preflight_diagnostics.jsonl"
    with preflight_diagnostic_path.open("w", encoding="utf-8") as handle:
        for row in preflight_diagnostics:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    manifest = {
        "schema_version": JOINT_COUNTERFACTUAL_BRANCH_SCHEMA,
        "source_scenario_id": scenario_id,
        "seed": config.seed,
        "branch_strategies": list(branch_strategies),
        "actor_on_distribution": actor_on_distribution,
        "parent_execution_policy": (
            "dreamerv3_actor"
            if actor_parent_execution
            else "teacher_with_actor_shadow"
            if actor_on_distribution
            else "teacher"
        ),
        "actor_parent_execution": bool(actor_parent_execution),
        "teacher_action_count": (
            0
            if actor_parent_execution
            else int(parent_provider_audit.get("executed_teacher_action_count", 0))
        ),
        "parent_provider_audit": parent_provider_audit,
        "actor_base_action_required": actor_on_distribution,
        "actor_closed_loop_branch_continuation": actor_on_distribution,
        "branch_trigger": branch_trigger,
        "graph_schedule_maximum_vehicles": graph_schedule_maximum_vehicles,
        "graph_commitment_seconds": graph_commitment_seconds,
        "minimum_accepted_group_trajectory_delta_m": (
            minimum_accepted_group_trajectory_delta_m
        ),
        "minimum_probe_spacing_seconds": minimum_branch_spacing_seconds,
        "timing_branch_zero_step_hard_projection_preflight": True,
        "graph_actor_closed_loop_after_commitment": bool(
            actor_on_distribution
            and set(branch_strategies) & set(JOINT_GRAPH_BRANCH_STRATEGIES)
        ),
        "world_model_checkpoint_sha256": (
            _sha256(resolved_world_model_checkpoint / "checkpoint.pkl")
            if resolved_world_model_checkpoint is not None
            else None
        ),
        "actor_checkpoint_sha256": (
            _sha256(resolved_actor_checkpoint / "checkpoint.pkl")
            if resolved_actor_checkpoint is not None
            else None
        ),
        "strategy_sample_counts": dict(strategy_counts),
        "probed_branch_point_count": probed_point_count,
        "branch_point_count": branch_point_count,
        "unstable_branch_point_count": unstable_point_count,
        "insufficient_unique_plan_point_count": insufficient_unique_plan_count,
        "ineffective_branch_point_count": ineffective_branch_point_count,
        "duplicate_projected_plan_count": duplicate_plan_count,
        "sample_count": len(rows),
        "horizon_steps": horizon_steps,
        "trajectory_stride_steps": trajectory_stride_steps,
        "trajectory_step_seconds": (trajectory_stride_steps * config.simulation_step),
        "trajectory_horizon_seconds": (
            trajectory_horizon_simulation_steps * config.simulation_step
        ),
        "safety_outcome_horizon_steps": outcome_horizon_steps,
        "outcome_horizon_seconds": outcome_horizon_steps * config.simulation_step,
        "statutory_minimum_pet_seconds": statutory_minimum_pet,
        "accepted_runtime_reservation_minimum_pet_seconds": (
            baseline_reservation_minimum_pet
        ),
        "offline_branch_reservation_minimum_pet_seconds": offline_minimum_pet,
        "offline_safety_boundary_exploration": bool(
            offline_minimum_pet < baseline_reservation_minimum_pet - 1.0e-9
        ),
        "offline_safety_boundary_control_approved": False,
        "target_pair_required_within_trajectory_horizon": bool(
            require_target_pair_within_trajectory_horizon
        ),
        "minimum_target_pair_pet_delta_seconds": (
            minimum_target_pair_pet_delta_seconds
        ),
        "failed_target_pair_cooldown_seconds": failed_target_pair_cooldown_seconds,
        "accepted_target_pair_cooldown_seconds": (
            accepted_target_pair_cooldown_seconds
        ),
        "maximum_preflight_target_pairs": maximum_preflight_target_pairs,
        "preflight_candidate_pair_count": preflight_candidate_pair_count,
        "preflight_diagnostic_row_count": len(preflight_diagnostics),
        "preflight_diagnostic_path": str(preflight_diagnostic_path),
        "preflight_diagnostic_sha256": _sha256(preflight_diagnostic_path),
        "offline_target_pair_sampling_uses_teacher_future": bool(
            resolved_teacher_trajectory_path is not None
        ),
        "teacher_future_used_as_model_input": False,
        "teacher_future_used_for_online_control": False,
        "teacher_pet_observable_pair_count": (
            len(teacher_observation_times)
            if teacher_observation_times is not None
            else 0
        ),
        "preferred_teacher_pet_lead_seconds": (preferred_teacher_pet_lead_seconds),
        "teacher_pet_lead_tolerance_seconds": (teacher_pet_lead_tolerance_seconds),
        "teacher_trajectory_path": (
            str(resolved_teacher_trajectory_path)
            if resolved_teacher_trajectory_path is not None
            else None
        ),
        "teacher_trajectory_sha256": (
            _sha256(resolved_teacher_trajectory_path)
            if resolved_teacher_trajectory_path is not None
            else None
        ),
        "unobserved_target_pair_point_count": unobserved_target_pair_count,
        "unresponsive_target_pair_point_count": unresponsive_target_pair_count,
        "trajectory_horizon_semantics": (
            "uniformly_strided_horizon_frames_used_for_joint_diffusion_"
            "trajectory_training"
        ),
        "safety_outcome_horizon_semantics": (
            "longer_same_state_rollout_used_only_for_causal_executed_safety_labels"
        ),
        "seed100_access_count": 0,
        "sumo_backend": "libsumo",
        "formal_route_sha256": _sha256(config.path("route_file")),
        "parent_replay_manifest": parent_replay_manifest,
        "parent_replay_captures_same_run_branch_states": True,
        "counterfactual_branches_excluded_from_parent_replay": True,
        "parent_replay_closure_decision_count": (parent_replay_closure_decision_count),
        "maximum_state_restore_error_by_field": maximum_restore_error_by_field,
        "state_restore_tolerance": {
            "x": 1.0e-2,
            "y": 1.0e-2,
            "speed": 1.0e-2,
            "acceleration": 0.05,
        },
        "all_plans_passed_same_hard_projector": True,
        "identical_projected_plans_removed": True,
        "eligible_for_joint_counterfactual_audit": bool(
            rows and branch_point_count and len(rows) >= 2 * branch_point_count
        ),
        "approved_for_joint_counterfactual_training": False,
        "data_sha256": _sha256(data_path),
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def _lightweight_snapshot(
    controller: JointCoordinationController,
) -> JointCoordinationController:
    rows = controller.rows
    current_hdv = controller._current_hdv_decision_rows
    current_control = controller._current_control_rows
    replay = controller.joint_replay_recorder
    provider = controller.joint_intent_provider
    try:
        controller.rows = {key: [] for key in rows}
        controller._current_hdv_decision_rows = []
        controller._current_control_rows = []
        controller.joint_replay_recorder = None
        # Branches replace the intent provider immediately. Avoid copying a
        # synchronized JAX RSSM/Actor stack into every SUMO branch snapshot.
        controller.joint_intent_provider = TeacherJointIntentProvider()
        return copy.deepcopy(controller)
    finally:
        controller.rows = rows
        controller._current_hdv_decision_rows = current_hdv
        controller._current_control_rows = current_control
        controller.joint_replay_recorder = replay
        controller.joint_intent_provider = provider


def _array_sha256(value: Any) -> str:
    array = np.asarray(value, np.float32)
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def _rollout(
    *,
    libsumo: Any,
    registry: VehicleRegistry,
    controller: JointCoordinationController,
    config: Any,
    initial_ids: tuple[str, ...],
    trajectory_horizon: int,
    trajectory_stride_steps: int,
    outcome_horizon: int,
    strategy: str,
    forced_time: float,
    geometry_pet_calculator: GeometryPETCalculator,
    observation_distance_m: float,
) -> dict[str, Any]:
    if observation_distance_m <= 0.0:
        raise ValueError("Joint branch observation distance must be positive.")
    trajectory: list[dict[str, Any]] = []
    safety_outcome_trajectory: list[dict[str, Any]] = []
    collisions: set[str] = set()
    teleports: set[str] = set()
    arrived_all: set[str] = set()
    crossed_initial: set[str] = set()
    waiting_integral = 0.0
    progress_meters = 0.0
    previous_distance = {
        vehicle_id: state.distance_to_stop_line
        for vehicle_id, state in controller.state_by_vehicle.items()
        if vehicle_id in initial_ids
    }
    last_arrived: list[str] = []
    last_teleported: list[str] = []
    last_collided: list[str] = []
    executed_action: Mapping[str, Any] | None = None
    executed_plan: Mapping[str, Any] | None = None
    proposed_joint_action: list[float] | None = None
    source_request_mask: list[float] | None = None
    source_agent_ids: tuple[str, ...] = ()
    joint_plan_embedding: list[float] | None = None
    source_agent_condition: list[list[float]] | None = None
    source_agent_mask: list[float] | None = None
    source_collision_pair_mask: list[list[float]] | None = None
    source_icv_slot_ids: list[str] | None = None
    source_hdv_slot_ids: list[str] | None = None
    target_pair_ids: tuple[str, str] | None = None
    graph_commitment_vehicle_ids: tuple[str, ...] = ()
    graph_coordination_waves: tuple[tuple[str, ...], ...] = ()
    vehicle_lengths: dict[str, float] = {}
    vehicle_widths: dict[str, float] = {}
    outcome_vehicle_ids = set(initial_ids)
    initial_vehicle_rows = [
        controller.state_by_vehicle[vehicle_id].to_row()
        for vehicle_id in initial_ids
        if vehicle_id in controller.state_by_vehicle
    ]
    for vehicle_id in initial_ids:
        try:
            vehicle_lengths[vehicle_id] = float(libsumo.vehicle.getLength(vehicle_id))
            vehicle_widths[vehicle_id] = float(libsumo.vehicle.getWidth(vehicle_id))
        except Exception:
            vehicle_lengths[vehicle_id] = 5.0
            vehicle_widths[vehicle_id] = 1.8
    for step in range(outcome_horizon):
        now = float(libsumo.simulation.getTime())
        states = read_libsumo_vehicle_states(libsumo, registry, config.junction_id)
        if step:
            controller.observe(
                simulation_time=now,
                vehicle_states=states,
                arrived=last_arrived,
                teleported=last_teleported,
                collided=last_collided,
                leader_info=_leader_info(libsumo, states),
            )
        controller.decide_roadside(now, libsumo=libsumo)
        if step == 0:
            if (
                controller.current_joint_action is None
                or controller.current_joint_plan is None
            ):
                raise UnstableJointBranchPoint(
                    "Joint branch produced no executed plan."
                )
            expected_source = f"sumo_counterfactual_joint_{strategy}"
            if (
                step == 0
                and expected_source not in controller.current_joint_action.source
            ):
                raise UnstableJointBranchPoint(
                    "Joint branch silently fell back from its forced intent."
                )
            provider = controller.joint_intent_provider
            if int(getattr(provider, "forced_selection_count", 0)) <= 0:
                raise UnstableJointBranchPoint("Joint branch intent was not selected.")
            selected_pair = getattr(provider, "target_pair_ids", None)
            target_pair_ids = (
                tuple(str(value) for value in selected_pair)
                if selected_pair is not None
                else None
            )
            graph_commitment_vehicle_ids = tuple(
                str(value)
                for value in getattr(provider, "commitment_vehicle_ids", ())
            )
            graph_coordination_waves = tuple(
                tuple(str(value) for value in wave)
                for wave in getattr(provider, "coordination_waves", ())
            )
            executed_action = asdict(controller.current_joint_action)
            executed_plan = asdict(controller.current_joint_plan)
            scene = controller.current_joint_scene_encoding
            if scene is None:
                raise UnstableJointBranchPoint(
                    "Joint branch has no stable scene slots."
                )
            source_agent_ids = tuple(
                value or ""
                for value in (
                    tuple(scene.icv_slot_vehicle_ids)
                    + tuple(scene.hdv_slot_vehicle_ids)
                )
            )
            recorder = controller.joint_replay_recorder
            pending = getattr(recorder, "pending", None)
            if pending is None:
                raise UnstableJointBranchPoint(
                    "Joint branch recorder did not capture the executed condition."
                )
            joint_plan_embedding = pending.joint_plan_embedding.tolist()
            proposed_joint_action = pending.proposed_joint_action.tolist()
            source_request_mask = pending.request_mask.tolist()
            source_agent_condition = pending.source_agent_condition.tolist()
            source_agent_mask = pending.source_agent_mask.tolist()
            source_collision_pair_mask = pending.source_collision_pair_mask.tolist()
            source_icv_slot_ids = pending.source_icv_slot_ids.tolist()
            source_hdv_slot_ids = pending.source_hdv_slot_ids.tolist()
        if _due(
            now,
            controller.timing.vehicle_decision_interval,
            config.simulation_step,
        ):
            controller.decide_vehicles(now, libsumo=libsumo)
            controller.execute(libsumo, now)
        controller.tick_phase_time(config.simulation_step)
        libsumo.simulationStep()
        post_states = read_libsumo_vehicle_states(libsumo, registry, config.junction_id)
        post = {state.vehicle_id: state for state in post_states}
        outcome_vehicle_ids.update(
            state.vehicle_id
            for state in post_states
            if state.inside_target_junction
            or (
                state.distance_to_stop_line is not None
                and 0.0
                <= state.distance_to_stop_line
                <= observation_distance_m
            )
        )
        for vehicle_id in initial_ids:
            state = post.get(vehicle_id)
            previous = previous_distance.get(vehicle_id)
            if state is None:
                continue
            current = state.distance_to_stop_line
            if previous is not None and current is not None:
                progress_meters += max(0.0, previous - current)
            if previous is not None and (
                state.inside_target_junction or current is None
            ):
                crossed_initial.add(vehicle_id)
            previous_distance[vehicle_id] = current
        waiting_integral += config.simulation_step * sum(
            math.log1p(max(0.0, state.waiting_time))
            for state in post_states
            if state.inside_target_junction
            or (
                state.distance_to_stop_line is not None
                and 0.0
                <= state.distance_to_stop_line
                <= observation_distance_m
            )
        )
        outcome_frame = {
            "step": step + 1,
            "simulation_time": float(libsumo.simulation.getTime()),
            "vehicles": [
                post[vehicle_id].to_row()
                for vehicle_id in sorted(outcome_vehicle_ids)
                if vehicle_id in post
            ],
        }
        safety_outcome_trajectory.append(outcome_frame)
        if _trajectory_sample_due(
            step=step,
            horizon=trajectory_horizon,
            stride=trajectory_stride_steps,
        ):
            trajectory.append(
                {
                    "step": len(trajectory) + 1,
                    "simulation_step": step + 1,
                    "simulation_time": float(libsumo.simulation.getTime()),
                    "vehicles": [
                        post[vehicle_id].to_row()
                        for vehicle_id in initial_ids
                        if vehicle_id in post
                    ],
                }
            )
        for vehicle_id in outcome_vehicle_ids:
            if vehicle_id in vehicle_lengths or vehicle_id not in post:
                continue
            try:
                vehicle_lengths[vehicle_id] = float(
                    libsumo.vehicle.getLength(vehicle_id)
                )
                vehicle_widths[vehicle_id] = float(libsumo.vehicle.getWidth(vehicle_id))
            except Exception:
                vehicle_lengths[vehicle_id] = 5.0
                vehicle_widths[vehicle_id] = 1.8
        last_arrived = list(libsumo.simulation.getArrivedIDList())
        last_teleported = list(libsumo.simulation.getStartingTeleportIDList()) + list(
            libsumo.simulation.getEndingTeleportIDList()
        )
        last_collided = _safe_collision_ids(libsumo.simulation)
        arrived_all.update(last_arrived)
        teleports.update(last_teleported)
        collisions.update(last_collided)
    if executed_action is None or executed_plan is None:
        raise UnstableJointBranchPoint(
            "Joint branch did not capture its first decision."
        )
    if any(
        value is None
        for value in (
            joint_plan_embedding,
            source_agent_condition,
            source_agent_mask,
            source_collision_pair_mask,
            source_icv_slot_ids,
            source_hdv_slot_ids,
            proposed_joint_action,
            source_request_mask,
        )
    ):
        raise UnstableJointBranchPoint("Joint branch condition capture is incomplete.")
    plan_signature = _plan_signature(executed_plan, forced_time=forced_time)
    geometry_rows = _trajectory_rows_by_vehicle(
        initial_vehicles=initial_vehicle_rows,
        frames=safety_outcome_trajectory,
    )
    trajectory_horizon_geometry_rows = _trajectory_rows_by_vehicle(
        initial_vehicles=initial_vehicle_rows,
        frames=safety_outcome_trajectory[
            : trajectory_horizon * trajectory_stride_steps
        ],
    )
    geometry_summary = geometry_pet_calculator.minimum_pet(
        trajectories=geometry_rows,
        vehicle_lengths=vehicle_lengths,
        vehicle_widths=vehicle_widths,
    )
    trajectory_horizon_geometry_summary = geometry_pet_calculator.minimum_pet(
        trajectories=trajectory_horizon_geometry_rows,
        vehicle_lengths=vehicle_lengths,
        vehicle_widths=vehicle_widths,
    )
    target_pair_pet: float | None = None
    target_pair_evidence: dict[str, object] | None = None
    trajectory_horizon_target_pair_pet: float | None = None
    trajectory_horizon_target_pair_evidence: dict[str, object] | None = None
    if target_pair_ids is not None:
        target_pair_pet, target_pair_evidence = geometry_pet_calculator.pair_pet(
            *target_pair_ids,
            trajectories=geometry_rows,
            vehicle_lengths=vehicle_lengths,
            vehicle_widths=vehicle_widths,
        )
        (
            trajectory_horizon_target_pair_pet,
            trajectory_horizon_target_pair_evidence,
        ) = geometry_pet_calculator.pair_pet(
            *target_pair_ids,
            trajectories=trajectory_horizon_geometry_rows,
            vehicle_lengths=vehicle_lengths,
            vehicle_widths=vehicle_widths,
        )
    return {
        "branch_strategy": strategy,
        "executed_action": executed_action,
        "proposed_joint_action": proposed_joint_action,
        "source_request_mask": source_request_mask,
        "executed_plan": executed_plan,
        "executed_plan_sha256": hashlib.sha256(
            json.dumps(plan_signature, separators=(",", ":"), sort_keys=True).encode()
        ).hexdigest(),
        "source_agent_ids": list(source_agent_ids),
        "joint_plan_embedding": joint_plan_embedding,
        "source_agent_condition": source_agent_condition,
        "source_agent_mask": source_agent_mask,
        "source_collision_pair_mask": source_collision_pair_mask,
        "source_icv_slot_ids": source_icv_slot_ids,
        "source_hdv_slot_ids": source_hdv_slot_ids,
        "trajectory": trajectory,
        "safety_outcome_trajectory": safety_outcome_trajectory,
        "target_conflict_pair_ids": list(target_pair_ids or ()),
        "graph_commitment_vehicle_ids": list(graph_commitment_vehicle_ids),
        "graph_coordination_waves": [
            list(wave) for wave in graph_coordination_waves
        ],
        "target_pair_executed_pet_seconds": target_pair_pet,
        "target_pair_geometry_evidence": target_pair_evidence,
        "trajectory_horizon_target_pair_executed_pet_seconds": (
            trajectory_horizon_target_pair_pet
        ),
        "trajectory_horizon_target_pair_geometry_evidence": (
            trajectory_horizon_target_pair_evidence
        ),
        "minimum_executed_geometry_pet_seconds": (geometry_summary.minimum_pet_seconds),
        "minimum_executed_geometry_pet_pair_ids": list(
            geometry_summary.minimum_pair_ids or ()
        ),
        "resolved_executed_geometry_pet_pair_count": (
            geometry_summary.resolved_pair_count
        ),
        "minimum_executed_geometry_pet_evidence": (
            geometry_summary.minimum_pair_evidence
        ),
        "trajectory_horizon_minimum_executed_geometry_pet_seconds": (
            trajectory_horizon_geometry_summary.minimum_pet_seconds
        ),
        "trajectory_horizon_minimum_executed_geometry_pet_pair_ids": list(
            trajectory_horizon_geometry_summary.minimum_pair_ids or ()
        ),
        "trajectory_horizon_resolved_executed_geometry_pet_pair_count": (
            trajectory_horizon_geometry_summary.resolved_pair_count
        ),
        "trajectory_horizon_minimum_executed_geometry_pet_evidence": (
            trajectory_horizon_geometry_summary.minimum_pair_evidence
        ),
        "collision_ids": sorted(collisions),
        "teleport_ids": sorted(teleports),
        "arrived_initial_ids": sorted(arrived_all.intersection(initial_ids)),
        "crossed_initial_ids": sorted(crossed_initial),
        "progress_meters": float(progress_meters),
        "waiting_log_integral": float(waiting_integral),
    }


def _trajectory_sample_due(*, step: int, horizon: int, stride: int) -> bool:
    completed_steps = step + 1
    return bool(
        stride > 0
        and completed_steps % stride == 0
        and completed_steps // stride <= horizon
    )


def _maximum_group_trajectory_delta(
    rows: tuple[Mapping[str, Any], ...],
) -> float:
    maximum = 0.0
    for left_index, left in enumerate(rows):
        for right in rows[left_index + 1 :]:
            for left_frame, right_frame in zip(
                left.get("trajectory", ()),
                right.get("trajectory", ()),
                strict=False,
            ):
                left_by_id = {
                    str(value["vehicle_id"]): value
                    for value in left_frame.get("vehicles", ())
                }
                right_by_id = {
                    str(value["vehicle_id"]): value
                    for value in right_frame.get("vehicles", ())
                }
                for vehicle_id in set(left_by_id) & set(right_by_id):
                    left_vehicle = left_by_id[vehicle_id]
                    right_vehicle = right_by_id[vehicle_id]
                    maximum = max(
                        maximum,
                        float(
                            np.hypot(
                                float(left_vehicle["x"])
                                - float(right_vehicle["x"]),
                                float(left_vehicle["y"])
                                - float(right_vehicle["y"]),
                            )
                        ),
                    )
    return maximum


def _trajectory_rows_by_vehicle(
    *,
    initial_vehicles: Any,
    frames: list[Mapping[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for row in initial_vehicles:
        value = dict(row)
        result.setdefault(str(value["vehicle_id"]), []).append(value)
    for frame in frames:
        for row in frame.get("vehicles", ()):
            value = dict(row)
            result.setdefault(str(value["vehicle_id"]), []).append(value)
    return result


def _branch_replay_recorder(
    *,
    controller: JointCoordinationController,
    source_recorder: JointReplayRecorder | None,
    conflict_matrix: Mapping[str, Any],
    movement_map: Mapping[str, Any],
    seed: int,
    scenario_id: str,
    icv_penetration: float,
    target_vehicles_per_hour: float,
    traffic_level: str,
) -> JointReplayRecorder:
    encoder = controller.joint_scene_encoder
    center = tuple(float(value) for value in encoder.junction_center)
    scene_builder = JointPlanRiskSceneBuilder(
        conflict_matrix,
        maximum_agents=(encoder.config.maximum_icvs + encoder.config.maximum_hdvs),
        junction_center=center,
        planning_horizon_seconds=controller.joint_config.planning_horizon_seconds,
    )
    del movement_map  # Center and slots come from the controller's reviewed encoder.
    if source_recorder is not None:
        replay_config = replace(
            source_recorder.replay_config,
            seed=int(seed),
            scenario_id=str(scenario_id),
            icv_penetration=float(icv_penetration),
            target_vehicles_per_hour=float(target_vehicles_per_hour),
            traffic_level=str(traffic_level),
            observation_control_zone_distance_m=(
                encoder.config.control_zone_distance_m
            ),
            observation_position_scale_m=encoder.config.position_scale_m,
        )
        reward_config = source_recorder.reward_calculator.config
    else:
        replay_config = JointReplayConfig(
            seed=int(seed),
            scenario_id=str(scenario_id),
            icv_penetration=float(icv_penetration),
            target_vehicles_per_hour=float(target_vehicles_per_hour),
            traffic_level=str(traffic_level),
            observation_control_zone_distance_m=(
                encoder.config.control_zone_distance_m
            ),
            observation_position_scale_m=encoder.config.position_scale_m,
        )
        reward_config = JointRoadsideRewardConfig.default()
    return JointReplayRecorder(
        coordination_config=controller.joint_config,
        scene_builder=scene_builder,
        replay_config=replay_config,
        reward_config=reward_config,
    )


def _plan_signature(plan: Mapping[str, Any], *, forced_time: float) -> dict[str, Any]:
    passages = sorted(
        (
            str(item["vehicle_id"]),
            str(item["movement_id"]),
            round(float(item["target_stopline_time"]) - forced_time, 3),
            round(float(item["target_crossing_speed"]), 3),
            bool(item["requires_stop"]),
        )
        for item in plan.get("passages", ())
    )
    return {
        "passages": passages,
        "rejected_vehicle_ids": sorted(plan.get("rejected_vehicle_ids", ())),
        "all_hard_constraints_satisfied": bool(
            plan.get("all_hard_constraints_satisfied", False)
        ),
    }


def _state_hash(states: tuple[VehicleState, ...]) -> str:
    payload = [
        (
            state.vehicle_id,
            state.vehicle_type,
            state.movement_id,
            state.x,
            state.y,
            state.speed,
            state.acceleration,
            state.distance_to_stop_line,
        )
        for state in sorted(states, key=lambda item: item.vehicle_id)
    ]
    return hashlib.sha256(
        json.dumps(payload, separators=(",", ":")).encode()
    ).hexdigest()


def _state_restore_errors(
    before: list[VehicleState], after: list[VehicleState]
) -> dict[str, float]:
    left = {item.vehicle_id: item for item in before}
    right = {item.vehicle_id: item for item in after}
    if set(left) != set(right):
        return {field: float("inf") for field in ("x", "y", "speed", "acceleration")}
    return {
        field: max(
            (
                abs(
                    getattr(left[vehicle_id], field) - getattr(right[vehicle_id], field)
                )
                for vehicle_id in left
            ),
            default=0.0,
        )
        for field in ("x", "y", "speed", "acceleration")
    }


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
