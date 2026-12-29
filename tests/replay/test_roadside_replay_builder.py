from __future__ import annotations

import csv
import json

import numpy as np

from src.agents.roadside.replay_builder import build_roadside_replay
from src.agents.roadside.replay_builder import discover_scenarios


def _write_csv(path, fieldnames, rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_build_roadside_replay_is_onehot_masked_and_excludes_seed100(tmp_path) -> None:
    scenarios = tmp_path / "scenarios"
    scenario = scenarios / "rule_formal_low_30_seed7"
    scenario.mkdir(parents=True)
    (scenarios / "rule_formal_low_30_seed100").mkdir()
    phase_library = tmp_path / "phases.json"
    phase_library.write_text(
        json.dumps({"phases": [{"phase_id": "phase_clearance", "movement_ids": []}, {"phase_id": "phase_001_E_L", "movement_ids": ["E_L"]}]}),
        encoding="utf-8",
    )
    global_fields = [
        "simulation_time", "icv_count", "hdv_count", "network_vehicle_count", "inside_target_junction_count",
        "cumulative_arrived", "cumulative_collision",
    ]
    _write_csv(
        scenario / "global_state.csv",
        global_fields,
        [
            {"simulation_time": "1.0", "icv_count": "1", "hdv_count": "0", "network_vehicle_count": "1", "inside_target_junction_count": "0", "cumulative_arrived": "0", "cumulative_collision": "0"},
            {"simulation_time": "2.0", "icv_count": "1", "hdv_count": "0", "network_vehicle_count": "1", "inside_target_junction_count": "0", "cumulative_arrived": "1", "cumulative_collision": "0"},
        ],
    )
    trajectory_fields = [
        "simulation_time",
        "vehicle_id",
        "vehicle_type",
        "movement_id",
        "speed",
        "acceleration",
        "waiting_time",
        "inside_target_junction",
        "distance_to_stop_line",
    ]
    _write_csv(
        scenario / "vehicle_trajectory.csv",
        trajectory_fields,
        [
            {"simulation_time": "1.0", "vehicle_id": "icv", "vehicle_type": "ICV", "movement_id": "E_L", "speed": "0", "acceleration": "0", "waiting_time": "1", "inside_target_junction": "False", "distance_to_stop_line": "20"},
            {"simulation_time": "1.0", "vehicle_id": "far_hdv", "vehicle_type": "HDV", "movement_id": "E_L", "speed": "10", "acceleration": "0", "waiting_time": "0", "inside_target_junction": "False", "distance_to_stop_line": "60"},
            {"simulation_time": "2.0", "vehicle_id": "icv", "vehicle_type": "ICV", "movement_id": "E_L", "speed": "1", "acceleration": "1", "waiting_time": "0", "inside_target_junction": "False", "distance_to_stop_line": "10"},
        ],
    )
    decision_fields = ["simulation_time", "selected_phase_id", "phase_changed", "selection_reason"]
    _write_csv(
        scenario / "phase_decisions.csv",
        decision_fields,
        [
            {"simulation_time": "1.0", "selected_phase_id": "phase_001_E_L", "phase_changed": "True", "selection_reason": "highest_deterministic_rule_score"},
            {"simulation_time": "2.0", "selected_phase_id": "phase_001_E_L", "phase_changed": "False", "selection_reason": "minimum_phase_hold_active"},
        ],
    )
    candidate_fields = ["simulation_time", "phase_id", "feasible"]
    _write_csv(
        scenario / "candidate_phases.csv",
        candidate_fields,
        [
            {"simulation_time": "1.0", "phase_id": "phase_clearance", "feasible": "True"},
            {"simulation_time": "1.0", "phase_id": "phase_001_E_L", "feasible": "True"},
            {"simulation_time": "2.0", "phase_id": "phase_clearance", "feasible": "True"},
        ],
    )
    output = tmp_path / "output"
    manifest = build_roadside_replay(scenarios_dir=scenarios, phase_library_path=phase_library, output_dir=output)
    with np.load(output / "roadside_replay_v1.npz") as replay:
        assert replay["phase_action"].shape == (2, 2)
        assert np.allclose(replay["phase_action"].sum(-1), 1.0)
        assert not np.any(replay["phase_action"] * (1.0 - replay["phase_action_mask"]))
        assert replay["phase_candidate_mask"][1, 1] == 0.0
        assert replay["phase_action_mask"][1, 1] == 1.0
        assert replay["seed"].tolist() == [7, 7]
        assert replay["is_first"].tolist() == [True, False]
        assert replay["is_terminal"].tolist() == [False, True]
        assert replay["observation"][0, 0] == 1.0
        assert replay["observation"][0, 2] == 0.0
        assert replay["observation"][0, 96:100].tolist() == [1.0, 0.0, 1.0, 0.0]
    assert manifest["seed100_access_count"] == 0
    assert manifest["scenario_count"] == 1


def test_discover_scenarios_accepts_fixed_penetration_curriculum(tmp_path) -> None:
    scenarios = tmp_path / "scenarios"
    scenarios.mkdir()
    for penetration in (10, 20, 40, 60, 80, 100):
        (scenarios / f"rule_formal_low_{penetration}_seed7").mkdir()
    (scenarios / "rule_formal_low_30_seed7").mkdir()
    (scenarios / "rule_formal_low_50_seed100").mkdir()

    discovered = discover_scenarios(
        scenarios,
        allowed_seeds=frozenset({7, 13, 21, 42}),
    )

    assert {item["icv_penetration"] for item in discovered} == {
        0.1,
        0.2,
        0.3,
        0.4,
        0.6,
        0.8,
        1.0,
    }
    assert all(item["seed"] != 100 for item in discovered)
