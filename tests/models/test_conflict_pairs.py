from src.models.conflict_pairs import is_coordination_conflict


def test_same_movement_is_owned_by_longitudinal_safety_layer() -> None:
    matrix = {
        "E_S": {
            "E_S": {"conflict": True, "conflict_types": ["same_movement"]},
            "N_S": {
                "conflict": True,
                "conflict_types": ["trajectory_crossing"],
            },
        }
    }

    assert not is_coordination_conflict(matrix, "E_S", "E_S")
    assert is_coordination_conflict(matrix, "E_S", "N_S")
    assert not is_coordination_conflict(matrix, "E_S", "W_S")
