from __future__ import annotations

import numpy as np

from src.agents.roadside.joint_observation import JointSceneEncoding
from src.agents.roadside.v26_observation import (
    encode_v26_scene,
    v26_observation_dimension,
)
from src.control.efss_residual import EFSSResult, EarliestFeasibleSafeSlot
from src.models.vlm_planner import VLMGuidance


def test_v26_observation_appends_causal_efss_risk_and_vlm_features() -> None:
    scene = JointSceneEncoding(
        value=np.ones(10, np.float32),
        valid_mask=np.ones(10, np.float32),
        icv_slot_vehicle_ids=("icv", None),
        hdv_slot_vehicle_ids=(None,),
    )
    efss = EFSSResult(
        simulation_time=5.0,
        slots=(
            EarliestFeasibleSafeSlot(
                vehicle_id="icv",
                movement_id="E_S",
                lane_id="east",
                earliest_entry_time=8.0,
                latest_entry_time=12.0,
                baseline_entry_speed_mps=8.0,
                natural_entry_time=7.0,
                requires_stop=False,
            ),
        ),
        rejections=(),
    )

    result = encode_v26_scene(
        scene,
        efss_result=efss,
        guidance=VLMGuidance(),
        diffusion_risk={
            "maximum_collision_probability": 0.25,
            "vehicle_probabilities": {"icv": 0.2},
        },
        planning_horizon_seconds=20.0,
    )

    assert result.value.shape == (v26_observation_dimension(10, 2),)
    assert result.value[10] == 1.0
    assert np.count_nonzero(result.valid_mask) < result.valid_mask.size
