from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import numpy as np

from src.agents.roadside.joint_actor_critic import joint_guidance_vector
from src.agents.roadside.joint_observation import JointSceneEncoding
from src.control.efss_residual import EFSSResult
from src.models.vlm_planner import VLMGuidance


V26_OBSERVATION_SCHEMA = "roadside_joint_scene_v26_efss_risk_vlm_v1"
V26_EFSS_FEATURES = (
    "present",
    "earliest_offset_fraction",
    "latest_offset_fraction",
    "natural_offset_fraction",
    "baseline_speed_fraction",
    "requires_stop",
)


@dataclass(frozen=True)
class V26SceneEncoding:
    value: np.ndarray
    valid_mask: np.ndarray
    icv_slot_vehicle_ids: tuple[str | None, ...]
    hdv_slot_vehicle_ids: tuple[str | None, ...]
    base_observation_dimension: int
    schema_version: str = V26_OBSERVATION_SCHEMA

    def __post_init__(self) -> None:
        value = np.asarray(self.value)
        mask = np.asarray(self.valid_mask)
        if value.ndim != 1 or mask.shape != value.shape:
            raise ValueError("v26 observation value/mask shapes are invalid.")
        if not np.isfinite(value).all() or not np.isfinite(mask).all():
            raise ValueError("v26 observation contains NaN or Inf.")
        if not 0 < self.base_observation_dimension < value.size:
            raise ValueError("v26 base observation dimension is invalid.")


def encode_v26_scene(
    scene: JointSceneEncoding,
    *,
    efss_result: EFSSResult,
    guidance: VLMGuidance | None,
    diffusion_risk: Mapping[str, Any] | None,
    planning_horizon_seconds: float,
    speed_scale_mps: float = 13.89,
) -> V26SceneEncoding:
    """Append only causal EFSS, risk, and slow-system metadata to the scene."""

    if planning_horizon_seconds <= 0.0 or speed_scale_mps <= 0.0:
        raise ValueError("v26 observation scales must be positive.")
    by_id = efss_result.by_vehicle_id()
    efss_values: list[float] = []
    efss_valid: list[float] = []
    for vehicle_id in scene.icv_slot_vehicle_ids:
        slot = by_id.get(vehicle_id) if vehicle_id is not None else None
        if slot is None:
            efss_values.extend((0.0,) * len(V26_EFSS_FEATURES))
            efss_valid.extend((0.0,) * len(V26_EFSS_FEATURES))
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
        efss_valid.extend((1.0,) * len(V26_EFSS_FEATURES))

    risk = dict(diffusion_risk or {})
    maximum_probability = _probability(
        risk.get(
            "maximum_collision_probability",
            risk.get("predicted_collision_probability", 0.0),
        )
    )
    vehicle_probabilities_source = risk.get("vehicle_probabilities", {})
    vehicle_probabilities = (
        dict(vehicle_probabilities_source)
        if isinstance(vehicle_probabilities_source, Mapping)
        else {}
    )
    risk_values = [maximum_probability]
    risk_valid = [float(bool(diffusion_risk))]
    for vehicle_id in scene.icv_slot_vehicle_ids:
        available = vehicle_id is not None and vehicle_id in vehicle_probabilities
        risk_values.append(
            _probability(vehicle_probabilities.get(vehicle_id, 0.0))
            if vehicle_id is not None
            else 0.0
        )
        risk_valid.append(float(available))

    guidance_value = joint_guidance_vector(guidance or VLMGuidance())
    guidance_valid = np.ones_like(guidance_value, np.float32)
    value = np.concatenate(
        (
            np.asarray(scene.value, np.float32),
            np.asarray(efss_values, np.float32),
            np.asarray(risk_values, np.float32),
            guidance_value,
        )
    )
    valid_mask = np.concatenate(
        (
            np.asarray(scene.valid_mask, np.float32),
            np.asarray(efss_valid, np.float32),
            np.asarray(risk_valid, np.float32),
            guidance_valid,
        )
    )
    return V26SceneEncoding(
        value=value,
        valid_mask=valid_mask,
        icv_slot_vehicle_ids=scene.icv_slot_vehicle_ids,
        hdv_slot_vehicle_ids=scene.hdv_slot_vehicle_ids,
        base_observation_dimension=int(np.asarray(scene.value).size),
    )


def v26_observation_dimension(
    base_observation_dimension: int, maximum_icvs: int
) -> int:
    if base_observation_dimension <= 0 or maximum_icvs <= 0:
        raise ValueError("v26 observation dimensions must be positive.")
    return (
        int(base_observation_dimension)
        + int(maximum_icvs) * len(V26_EFSS_FEATURES)
        + 1
        + int(maximum_icvs)
        + 8
    )


def _fraction(value: float, scale: float) -> float:
    if not math.isfinite(float(value)):
        raise ValueError("v26 observation feature must be finite.")
    return float(np.clip(float(value) / float(scale), 0.0, 1.0))


def _probability(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(result):
        return 0.0
    return float(np.clip(result, 0.0, 1.0))
