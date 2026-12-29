from __future__ import annotations

import numpy as np

from src.models.reservation_counterfactual_dataset_builder import _branch_return
from src.training.reservation_actor_training import _fixed_groups


def test_branch_return_penalizes_emergency_braking() -> None:
    common = {
        "crossed_initial_ids": ["icv"],
        "arrived_initial_ids": [],
        "progress_meters": 10.0,
        "waiting_log_integral": 2.0,
        "collision_ids": [],
        "teleport_ids": [],
    }
    smooth, _ = _branch_return(
        {
            **common,
            "trajectory": [{"vehicles": [{"acceleration": -2.0}]}],
        }
    )
    emergency, components = _branch_return(
        {
            **common,
            "trajectory": [{"vehicles": [{"acceleration": -9.0}]}],
        }
    )

    assert emergency == smooth - 20.0
    assert components[2] == -20.0


def test_validation_groups_retain_final_partial_batch() -> None:
    groups = _fixed_groups(
        np.arange(79), batch_size=64, maximum_batches=8, seed=42
    )

    assert [len(group) for group in groups] == [64, 15]
    assert len(np.unique(np.concatenate(groups))) == 79
