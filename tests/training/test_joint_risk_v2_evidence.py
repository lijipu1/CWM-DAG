from __future__ import annotations

from src.training.joint_risk_v2_evidence import _evidence_from_rows


def test_risk_v2_evidence_attributes_only_same_state_increment() -> None:
    rows = [
        _row("a", 7, "minimum", accelerations=(-5.0, -1.0)),
        _row("a", 7, "extra", accelerations=(-5.0, -1.0, -5.0)),
        _row("b", 13, "minimum", accelerations=(-1.0,)),
        _row("b", 13, "extra", accelerations=(-1.0,), collision=True),
    ]
    keys = {
        ("scenario_7", 1_000, "a"),
        ("scenario_13", 1_000, "b"),
    }

    evidence = _evidence_from_rows(rows, effective_keys=keys)

    assert evidence["effective_group_count"] == 2
    assert evidence["label_varying_group_count"] == 2
    assert evidence["causal_positive_sample_count"] == 2
    assert evidence["causal_negative_sample_count"] == 2
    assert evidence["absolute_adverse_sample_count"] == 3
    assert evidence["background_adverse_sample_count"] == 1


def _row(
    state: str,
    seed: int,
    strategy: str,
    *,
    accelerations: tuple[float, ...],
    collision: bool = False,
) -> dict:
    frames = [
        {
            "vehicles": [
                {"vehicle_id": "vehicle", "acceleration": acceleration}
            ]
        }
        for acceleration in accelerations
    ]
    return {
        "source_scenario_id": f"scenario_{seed}",
        "simulation_time": 1.0,
        "initial_state_sha256": state,
        "seed": seed,
        "branch_strategy": strategy,
        "target_conflict_pair_ids": [f"left_{state}", f"right_{state}"],
        "initial_vehicles": [{"vehicle_id": "vehicle", "acceleration": 0.0}],
        "trajectory": frames,
        "safety_outcome_trajectory": frames,
        "collision_ids": ["collision"] if collision else [],
    }
