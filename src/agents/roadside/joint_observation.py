from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from src.phase.icv_request import ICVRequest


JOINT_OBSERVATION_SCHEMA = "roadside_joint_scene_v2_persistent_service_age"
JOINT_MOVEMENT_ORDER = (
    "E_L",
    "E_S",
    "E_R",
    "S_L",
    "S_S",
    "S_R",
    "W_L",
    "W_S",
    "W_R",
    "N_L",
    "N_S",
    "N_R",
)
JOINT_MOVEMENT_INDEX = {
    movement_id: index for index, movement_id in enumerate(JOINT_MOVEMENT_ORDER)
}
JOINT_AGENT_FEATURES = (
    *(f"movement_{movement_id}" for movement_id in JOINT_MOVEMENT_ORDER),
    "distance_to_stopline_fraction",
    "speed_fraction",
    "acceleration_fraction",
    "log_waiting_time_fraction",
    "inside_target_junction",
    "relative_x",
    "relative_y",
    "arrival_time_fraction",
    "downstream_available",
    "statutory_priority",
)
JOINT_MOVEMENT_AGGREGATE_FEATURES = (
    "icv_count_fraction",
    "hdv_count_fraction",
    "stopped_count_fraction",
    "inside_count_fraction",
    "mean_speed_fraction",
    "log_waiting_time_fraction",
)
JOINT_GLOBAL_FEATURES = (
    *(f"{movement_id}_{name}" for movement_id in JOINT_MOVEMENT_ORDER for name in JOINT_MOVEMENT_AGGREGATE_FEATURES),
    "total_icv_count_fraction",
    "total_hdv_count_fraction",
    "total_inside_count_fraction",
    "total_stopped_count_fraction",
    "icv_penetration",
    "simulation_time_sine",
    "simulation_time_cosine",
    "active_request_count_fraction",
)


@dataclass(frozen=True)
class JointObservationConfig:
    maximum_icvs: int = 32
    maximum_hdvs: int = 32
    control_zone_distance_m: float = 50.0
    position_scale_m: float = 50.0
    speed_scale_mps: float = 13.89
    acceleration_scale_mps2: float = 6.0
    waiting_time_scale_seconds: float = 60.0
    planning_horizon_seconds: float = 12.0
    count_scale: float = 8.0
    time_period_seconds: float = 120.0

    def __post_init__(self) -> None:
        values = (
            self.maximum_icvs,
            self.maximum_hdvs,
            self.control_zone_distance_m,
            self.position_scale_m,
            self.speed_scale_mps,
            self.acceleration_scale_mps2,
            self.waiting_time_scale_seconds,
            self.planning_horizon_seconds,
            self.count_scale,
            self.time_period_seconds,
        )
        if min(values) <= 0:
            raise ValueError("Joint observation configuration values must be positive.")

    @property
    def agent_feature_dimension(self) -> int:
        return len(JOINT_AGENT_FEATURES)

    @property
    def global_feature_dimension(self) -> int:
        return len(JOINT_GLOBAL_FEATURES)

    @property
    def observation_dimension(self) -> int:
        return (
            self.global_feature_dimension
            + (self.maximum_icvs + self.maximum_hdvs)
            * self.agent_feature_dimension
            + self.maximum_icvs
            + self.maximum_hdvs
        )

    @property
    def action_dimension(self) -> int:
        return self.maximum_icvs * 4


@dataclass(frozen=True)
class JointSceneEncoding:
    value: np.ndarray
    valid_mask: np.ndarray
    icv_slot_vehicle_ids: tuple[str | None, ...]
    hdv_slot_vehicle_ids: tuple[str | None, ...]
    schema_version: str = JOINT_OBSERVATION_SCHEMA

    def __post_init__(self) -> None:
        value = np.asarray(self.value)
        mask = np.asarray(self.valid_mask)
        if value.ndim != 1 or mask.shape != value.shape:
            raise ValueError("Joint scene value/mask shapes are invalid.")
        if not np.isfinite(value).all() or not np.isfinite(mask).all():
            raise ValueError("Joint scene encoding contains NaN or Inf.")
        if np.any((mask < 0.0) | (mask > 1.0)):
            raise ValueError("Joint scene valid_mask must be in [0, 1].")


class StableVehicleSlotAllocator:
    """Keep every visible vehicle in the same tensor slot until it leaves.

    New vehicles fill free slots by physical priority. Existing vehicles are
    never evicted merely because a closer vehicle appeared; this prevents a
    single action dimension from changing identity between adjacent frames.
    """

    def __init__(self, maximum_slots: int) -> None:
        if maximum_slots <= 0:
            raise ValueError("maximum_slots must be positive.")
        self.maximum_slots = int(maximum_slots)
        self._slot_vehicle_ids: list[str | None] = [None] * self.maximum_slots
        self._vehicle_slots: dict[str, int] = {}

    @property
    def slot_vehicle_ids(self) -> tuple[str | None, ...]:
        return tuple(self._slot_vehicle_ids)

    def reset(self) -> None:
        self._slot_vehicle_ids[:] = [None] * self.maximum_slots
        self._vehicle_slots.clear()

    def update(
        self,
        vehicle_ids: Sequence[str],
        *,
        priority: Mapping[str, tuple[Any, ...]] | None = None,
    ) -> tuple[str | None, ...]:
        active = set(str(vehicle_id) for vehicle_id in vehicle_ids)
        if len(active) != len(vehicle_ids):
            raise ValueError("Stable slot update contains duplicate vehicle IDs.")
        for vehicle_id, slot in tuple(self._vehicle_slots.items()):
            if vehicle_id in active:
                continue
            self._vehicle_slots.pop(vehicle_id)
            self._slot_vehicle_ids[slot] = None

        new_ids = active - set(self._vehicle_slots)
        priorities = priority or {}
        ordered = sorted(
            new_ids,
            key=lambda vehicle_id: (
                priorities.get(vehicle_id, (math.inf, vehicle_id)),
                vehicle_id,
            ),
        )
        free_slots = [
            slot
            for slot, vehicle_id in enumerate(self._slot_vehicle_ids)
            if vehicle_id is None
        ]
        for slot, vehicle_id in zip(free_slots, ordered):
            self._slot_vehicle_ids[slot] = vehicle_id
            self._vehicle_slots[vehicle_id] = slot
        return self.slot_vehicle_ids


class JointSceneEncoder:
    """Encode global movement flow plus stable per-vehicle ICV/HDV slots."""

    def __init__(
        self,
        config: JointObservationConfig | None = None,
        *,
        junction_center: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        self.config = config or JointObservationConfig()
        if len(junction_center) != 2 or not all(
            math.isfinite(float(value)) for value in junction_center
        ):
            raise ValueError("junction_center must contain two finite values.")
        self.junction_center = tuple(float(value) for value in junction_center)
        self.icv_slots = StableVehicleSlotAllocator(self.config.maximum_icvs)
        self.hdv_slots = StableVehicleSlotAllocator(self.config.maximum_hdvs)

    def reset(self) -> None:
        self.icv_slots.reset()
        self.hdv_slots.reset()

    def encode(
        self,
        vehicle_states: Sequence[Any],
        *,
        simulation_time: float,
        requests: Mapping[str, ICVRequest] | Sequence[ICVRequest] = (),
        icv_penetration: float | None = None,
        statutory_priority_hdv_ids: frozenset[str] = frozenset(),
    ) -> JointSceneEncoding:
        if not math.isfinite(simulation_time) or simulation_time < 0.0:
            raise ValueError("simulation_time must be finite and non-negative.")
        request_by_id = (
            dict(requests)
            if isinstance(requests, Mapping)
            else {request.vehicle_id: request for request in requests}
        )
        visible = [
            state
            for state in vehicle_states
            if self._visible(state)
        ]
        state_by_id = {str(state.vehicle_id): state for state in visible}
        if len(state_by_id) != len(visible):
            raise ValueError("Joint scene contains duplicate vehicle IDs.")
        icv_ids = [
            vehicle_id
            for vehicle_id, state in state_by_id.items()
            if str(getattr(state, "vehicle_type", "")).upper() == "ICV"
        ]
        hdv_ids = [
            vehicle_id
            for vehicle_id, state in state_by_id.items()
            if str(getattr(state, "vehicle_type", "")).upper() == "HDV"
        ]
        priority = {
            vehicle_id: self._slot_priority(state_by_id[vehicle_id])
            for vehicle_id in state_by_id
        }
        icv_slot_ids = self.icv_slots.update(icv_ids, priority=priority)
        hdv_slot_ids = self.hdv_slots.update(hdv_ids, priority=priority)
        if icv_penetration is None:
            denominator = len(icv_ids) + len(hdv_ids)
            penetration = len(icv_ids) / denominator if denominator else 0.0
        else:
            penetration = float(icv_penetration)
            if not 0.0 <= penetration <= 1.0:
                raise ValueError("icv_penetration must be in [0, 1].")

        global_values = self._global_features(
            visible,
            simulation_time=simulation_time,
            icv_penetration=penetration,
            active_request_count=len(request_by_id),
            request_by_id=request_by_id,
        )
        icv_values, icv_valid, icv_presence = self._slot_features(
            icv_slot_ids,
            state_by_id=state_by_id,
            request_by_id=request_by_id,
            simulation_time=simulation_time,
            statutory_priority_hdv_ids=statutory_priority_hdv_ids,
        )
        hdv_values, hdv_valid, hdv_presence = self._slot_features(
            hdv_slot_ids,
            state_by_id=state_by_id,
            request_by_id=request_by_id,
            simulation_time=simulation_time,
            statutory_priority_hdv_ids=statutory_priority_hdv_ids,
        )
        value = np.concatenate(
            [global_values, icv_values, hdv_values, icv_presence, hdv_presence]
        ).astype(np.float32)
        valid_mask = np.concatenate(
            [
                np.ones_like(global_values, np.float32),
                icv_valid,
                hdv_valid,
                np.ones_like(icv_presence, np.float32),
                np.ones_like(hdv_presence, np.float32),
            ]
        ).astype(np.float32)
        if value.shape != (self.config.observation_dimension,):
            raise RuntimeError("Joint scene encoder produced an invalid dimension.")
        return JointSceneEncoding(
            value=value,
            valid_mask=valid_mask,
            icv_slot_vehicle_ids=icv_slot_ids,
            hdv_slot_vehicle_ids=hdv_slot_ids,
        )

    def _visible(self, state: Any) -> bool:
        if bool(getattr(state, "inside_target_junction", False)):
            return True
        distance = getattr(state, "distance_to_stop_line", None)
        if distance is None:
            return False
        try:
            value = float(distance)
        except (TypeError, ValueError):
            return False
        return 0.0 <= value <= self.config.control_zone_distance_m + 1.0e-9

    def _slot_priority(self, state: Any) -> tuple[Any, ...]:
        return (
            0 if bool(getattr(state, "inside_target_junction", False)) else 1,
            _distance(state, self.config.control_zone_distance_m),
            str(getattr(state, "vehicle_id", "")),
        )

    def _global_features(
        self,
        states: Sequence[Any],
        *,
        simulation_time: float,
        icv_penetration: float,
        active_request_count: int,
        request_by_id: Mapping[str, ICVRequest],
    ) -> np.ndarray:
        values: list[float] = []
        for movement_id in JOINT_MOVEMENT_ORDER:
            rows = [
                state
                for state in states
                if str(getattr(state, "movement_id", "")) == movement_id
            ]
            speeds = [max(0.0, float(getattr(state, "speed", 0.0))) for state in rows]
            waiting = [
                self._service_age_or_native_waiting(
                    state,
                    request=request_by_id.get(
                        str(getattr(state, "vehicle_id", ""))
                    ),
                    simulation_time=simulation_time,
                )
                for state in rows
            ]
            values.extend(
                (
                    _clip01(
                        sum(
                            str(getattr(state, "vehicle_type", "")).upper()
                            == "ICV"
                            for state in rows
                        )
                        / self.config.count_scale
                    ),
                    _clip01(
                        sum(
                            str(getattr(state, "vehicle_type", "")).upper()
                            == "HDV"
                            for state in rows
                        )
                        / self.config.count_scale
                    ),
                    _clip01(sum(speed < 0.1 for speed in speeds) / self.config.count_scale),
                    _clip01(
                        sum(
                            bool(getattr(state, "inside_target_junction", False))
                            for state in rows
                        )
                        / self.config.count_scale
                    ),
                    _clip01(
                        (sum(speeds) / len(speeds) if speeds else 0.0)
                        / self.config.speed_scale_mps
                    ),
                    _clip01(
                        sum(math.log1p(value) for value in waiting)
                        / (self.config.count_scale * math.log1p(self.config.waiting_time_scale_seconds))
                    ),
                )
            )
        icv_count = sum(
            str(getattr(state, "vehicle_type", "")).upper() == "ICV"
            for state in states
        )
        hdv_count = sum(
            str(getattr(state, "vehicle_type", "")).upper() == "HDV"
            for state in states
        )
        phase = 2.0 * math.pi * simulation_time / self.config.time_period_seconds
        values.extend(
            (
                _clip01(icv_count / self.config.maximum_icvs),
                _clip01(hdv_count / self.config.maximum_hdvs),
                _clip01(
                    sum(
                        bool(getattr(state, "inside_target_junction", False))
                        for state in states
                    )
                    / self.config.count_scale
                ),
                _clip01(
                    sum(float(getattr(state, "speed", 0.0)) < 0.1 for state in states)
                    / self.config.count_scale
                ),
                icv_penetration,
                math.sin(phase),
                math.cos(phase),
                _clip01(active_request_count / self.config.maximum_icvs),
            )
        )
        result = np.asarray(values, np.float32)
        if result.shape != (self.config.global_feature_dimension,):
            raise RuntimeError("Joint global feature dimension is invalid.")
        return result

    def _slot_features(
        self,
        slot_ids: Sequence[str | None],
        *,
        state_by_id: Mapping[str, Any],
        request_by_id: Mapping[str, ICVRequest],
        simulation_time: float,
        statutory_priority_hdv_ids: frozenset[str],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rows: list[np.ndarray] = []
        validity: list[np.ndarray] = []
        presence: list[float] = []
        for vehicle_id in slot_ids:
            state = state_by_id.get(vehicle_id or "")
            if state is None:
                rows.append(np.zeros(self.config.agent_feature_dimension, np.float32))
                validity.append(np.zeros(self.config.agent_feature_dimension, np.float32))
                presence.append(0.0)
                continue
            request = request_by_id.get(str(vehicle_id))
            rows.append(
                self._agent_features(
                    state,
                    request=request,
                    simulation_time=simulation_time,
                    statutory_priority=(str(vehicle_id) in statutory_priority_hdv_ids),
                )
            )
            validity.append(np.ones(self.config.agent_feature_dimension, np.float32))
            presence.append(1.0)
        return (
            np.concatenate(rows).astype(np.float32),
            np.concatenate(validity).astype(np.float32),
            np.asarray(presence, np.float32),
        )

    def _agent_features(
        self,
        state: Any,
        *,
        request: ICVRequest | None,
        simulation_time: float,
        statutory_priority: bool,
    ) -> np.ndarray:
        movement = np.zeros(len(JOINT_MOVEMENT_ORDER), np.float32)
        movement_index = JOINT_MOVEMENT_INDEX.get(
            str(getattr(state, "movement_id", ""))
        )
        if movement_index is not None:
            movement[movement_index] = 1.0
        distance = _distance(state, self.config.control_zone_distance_m)
        speed = max(0.0, float(getattr(state, "speed", 0.0)))
        service_age = self._service_age_or_native_waiting(
            state,
            request=request,
            simulation_time=simulation_time,
        )
        if request is not None:
            arrival_offset = max(
                0.0, float(request.estimated_arrival_time) - simulation_time
            )
            downstream = bool(request.downstream_available)
        else:
            arrival_offset = distance / max(speed, 0.1)
            downstream = True
        center_x, center_y = self.junction_center
        values = np.asarray(
            (
                _clip01(distance / self.config.control_zone_distance_m),
                _clip01(speed / self.config.speed_scale_mps),
                float(
                    np.clip(
                        float(getattr(state, "acceleration", 0.0))
                        / self.config.acceleration_scale_mps2,
                        -1.0,
                        1.0,
                    )
                ),
                _clip01(
                    math.log1p(service_age)
                    / math.log1p(self.config.waiting_time_scale_seconds)
                ),
                float(bool(getattr(state, "inside_target_junction", False))),
                float(
                    np.clip(
                        (float(getattr(state, "x", center_x)) - center_x)
                        / self.config.position_scale_m,
                        -1.0,
                        1.0,
                    )
                ),
                float(
                    np.clip(
                        (float(getattr(state, "y", center_y)) - center_y)
                        / self.config.position_scale_m,
                        -1.0,
                        1.0,
                    )
                ),
                _clip01(arrival_offset / self.config.planning_horizon_seconds),
                float(downstream),
                float(statutory_priority),
            ),
            np.float32,
        )
        return np.concatenate([movement, values]).astype(np.float32)

    @staticmethod
    def _service_age_or_native_waiting(
        state: Any,
        *,
        request: ICVRequest | None,
        simulation_time: float,
    ) -> float:
        if request is not None:
            return request.service_age_at(simulation_time)
        return max(0.0, float(getattr(state, "waiting_time", 0.0)))


def _distance(state: Any, fallback: float) -> float:
    if bool(getattr(state, "inside_target_junction", False)):
        return 0.0
    value = getattr(state, "distance_to_stop_line", None)
    try:
        result = float(value)
    except (TypeError, ValueError):
        result = fallback
    return max(0.0, result)


def _clip01(value: float) -> float:
    return float(np.clip(float(value), 0.0, 1.0))
