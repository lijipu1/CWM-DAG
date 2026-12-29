from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import numpy as np

from src.agents.roadside.joint_actor_critic import joint_guidance_vector
from src.agents.roadside.joint_observation import JointSceneEncoding
from src.control.efss_residual import EFSSResult
from src.models.vlm_planner import VLMGuidance


V39_OBSERVATION_SCHEMA = "roadside_v39_scene_efss_risk_vlm_v1"
V39_EFSS_FEATURES = (
    "present",
    "earliest_offset_fraction",
    "latest_offset_fraction",
    "natural_offset_fraction",
    "baseline_speed_fraction",
    "requires_stop",
)


@dataclass(frozen=True)
class V39SceneEncoding:
    value: np.ndarray
    valid_mask: np.ndarray
    icv_slot_vehicle_ids: tuple[str | None, ...]
    hdv_slot_vehicle_ids: tuple[str | None, ...]
    base_observation_dimension: int
    schema_version: str = V39_OBSERVATION_SCHEMA

    def __post_init__(self) -> None:
        value = np.asarray(self.value)
        mask = np.asarray(self.valid_mask)
        if value.ndim != 1 or mask.shape != value.shape:
            raise ValueError("v39 observation shapes are invalid.")
        if not np.isfinite(value).all() or not np.isfinite(mask).all():
            raise ValueError("v39 observation contains NaN or Inf.")
        if np.any((mask < 0.0) | (mask > 1.0)):
            raise ValueError("v39 observation mask must be in [0, 1].")


def encode_v39_scene(
    scene: JointSceneEncoding,
    *,
    efss_result: EFSSResult,
    guidance: VLMGuidance | None,
    diffusion_risk: Mapping[str, Any] | None,
    planning_horizon_seconds: float,
    speed_scale_mps: float = 13.89,
) -> V39SceneEncoding:
    if planning_horizon_seconds <= 0.0 or speed_scale_mps <= 0.0:
        raise ValueError("v39 observation scales must be positive.")
    efss_by_id = efss_result.by_vehicle_id()
    efss_values: list[float] = []
    efss_valid: list[float] = []
    for vehicle_id in scene.icv_slot_vehicle_ids:
        slot = efss_by_id.get(vehicle_id) if vehicle_id is not None else None
        if slot is None:
            efss_values.extend((0.0,) * len(V39_EFSS_FEATURES))
            efss_valid.extend((0.0,) * len(V39_EFSS_FEATURES))
            continue
        efss_values.extend(
            (
                1.0,
                _fraction(
                    slot.earliest_entry_time - efss_result.simulation_time,
                    planning_horizon_seconds,
                ),
                _fraction(
                    slot.latest_entry_time - efss_result.simulation_time,
                    planning_horizon_seconds,
                ),
                _fraction(
                    slot.natural_entry_time - efss_result.simulation_time,
                    planning_horizon_seconds,
                ),
                _fraction(slot.baseline_entry_speed_mps, speed_scale_mps),
                float(slot.requires_stop),
            )
        )
        efss_valid.extend((1.0,) * len(V39_EFSS_FEATURES))

    risk = dict(diffusion_risk or {})
    maximum_probability = _probability(
        risk.get(
            "maximum_collision_probability",
            risk.get("predicted_collision_probability", 0.0),
        )
    )
    per_vehicle_source = risk.get("vehicle_probabilities", {})
    per_vehicle = (
        dict(per_vehicle_source)
        if isinstance(per_vehicle_source, Mapping)
        else {}
    )
    risk_values = [maximum_probability]
    risk_valid = [float(bool(diffusion_risk))]
    for vehicle_id in scene.icv_slot_vehicle_ids:
        available = vehicle_id is not None and vehicle_id in per_vehicle
        risk_values.append(
            _probability(per_vehicle.get(vehicle_id, 0.0))
            if vehicle_id is not None
            else 0.0
        )
        risk_valid.append(float(available))

    guidance_values = joint_guidance_vector(guidance or VLMGuidance())
    value = np.concatenate(
        (
            np.asarray(scene.value, np.float32),
            np.asarray(efss_values, np.float32),
            np.asarray(risk_values, np.float32),
            np.asarray(guidance_values, np.float32),
        )
    )
    valid_mask = np.concatenate(
        (
            np.asarray(scene.valid_mask, np.float32),
            np.asarray(efss_valid, np.float32),
            np.asarray(risk_valid, np.float32),
            np.ones_like(guidance_values, np.float32),
        )
    )
    return V39SceneEncoding(
        value=value,
        valid_mask=valid_mask,
        icv_slot_vehicle_ids=scene.icv_slot_vehicle_ids,
        hdv_slot_vehicle_ids=scene.hdv_slot_vehicle_ids,
        base_observation_dimension=int(np.asarray(scene.value).size),
    )


def v39_observation_dimension(base_dimension: int, maximum_icvs: int) -> int:
    if base_dimension <= 0 or maximum_icvs <= 0:
        raise ValueError("v39 observation dimensions must be positive.")
    return (
        int(base_dimension)
        + int(maximum_icvs) * len(V39_EFSS_FEATURES)
        + 1
        + int(maximum_icvs)
        + 8
    )


def _fraction(value: float, scale: float) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("v39 observation feature must be finite.")
    return float(np.clip(number / float(scale), 0.0, 1.0))


def _probability(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number):
        return 0.0
    return float(np.clip(number, 0.0, 1.0))
