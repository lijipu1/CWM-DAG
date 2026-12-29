from __future__ import annotations

import csv
import json
from pathlib import Path

from src.rl.downstream_features import compute_downstream_features
from src.rl.online_risk_features import compute_online_risk_features


PROJECT_ROOT = Path(__file__).resolve().parents[2]
M8A5_DIR = PROJECT_ROOT / "outputs" / "vehicle_rl_preparation_v2"


def test_online_observation_built_before_action() -> None:
    spec = _json(M8A5_DIR / "observation_spec_v2.json")
    row = _first_transition()
    observation = json.loads(row["observation"])
    assert spec["built_before_action"] is True
    assert observation["metadata"]["built_before_action"] is True


def test_online_observation_has_no_future_state() -> None:
    spec = _json(M8A5_DIR / "observation_spec_v2.json")
    assert spec["no_future_information"] is True
    assert not any("future" in field for field in spec["field_order"])
    assert all("future" not in item["source"].lower() for item in spec["fields"])


def test_missing_reason_is_explicit() -> None:
    observation = json.loads(_first_transition()["observation"])
    for field, valid in observation["valid_mask"].items():
        reason = observation["missing_reason"][field]
        assert (valid == 1 and reason == "") or (valid == 0 and reason)


def test_semantic_missing_not_counted_as_source_failure() -> None:
    rows = list(csv.DictReader((M8A5_DIR / "replay" / "observation_quality.csv").open(newline="", encoding="utf-8")))
    assert sum(int(row["semantic_missing_count"]) for row in rows) > 0
    assert sum(int(row["unexpected_missing_count"]) for row in rows) == 0


def test_unexpected_missing_rate() -> None:
    summary = _json(M8A5_DIR / "replay" / "replay_v2_summary.json")
    assert summary["unexpected_missing_rate"] == 0.0
    assert summary["source_status_counts"] == {"ok": summary["transition_count"]}


def test_ttc_has_current_state_only() -> None:
    movement_map = _json(PROJECT_ROOT / "data" / "metadata" / "movement_map.json")
    conflict = _json(PROJECT_ROOT / "data" / "metadata" / "junction_82_conflict_matrix.json")
    ego = {"vehicle_id": "ego", "movement_id": "E_L", "x": 0, "y": 0, "speed": 5, "lane_position": 40, "inside_target_junction": False}
    other = {"vehicle_id": "other", "movement_id": "S_S", "x": 10, "y": 0, "speed": 2, "lane_position": 45, "inside_target_junction": False}
    result = compute_online_risk_features(ego=ego, current_states=[ego, other], conflict_matrix=conflict)
    assert result.predicted_ttc is None or 0 <= result.predicted_ttc <= 20
    assert "no-future-trajectory" in result.prediction_assumptions


def test_pet_has_current_state_only() -> None:
    conflict = _json(PROJECT_ROOT / "data" / "metadata" / "junction_82_conflict_matrix.json")
    ego = {"vehicle_id": "ego", "movement_id": "E_L", "x": 0, "y": 0, "speed": 5, "lane_position": 40, "inside_target_junction": False}
    other = {"vehicle_id": "other", "movement_id": "S_S", "x": 10, "y": 0, "speed": 2, "lane_position": 45, "inside_target_junction": False}
    result = compute_online_risk_features(ego=ego, current_states=[ego, other], conflict_matrix=conflict)
    assert result.predicted_pet is None or 0 <= result.predicted_pet <= 20
    assert "constant-speed-current-state" in result.prediction_assumptions


def test_risk_features_use_measured_stopline_distance_and_fifty_meter_scope() -> None:
    conflict = _json(PROJECT_ROOT / "data" / "metadata" / "junction_82_conflict_matrix.json")
    ego = {
        "vehicle_id": "ego",
        "movement_id": "E_L",
        "x": 0,
        "y": 0,
        "speed": 5,
        "lane_position": 2,
        "distance_to_stop_line": 10,
        "inside_target_junction": False,
    }
    outside = {
        "vehicle_id": "outside",
        "movement_id": "S_S",
        "x": 10,
        "y": 0,
        "speed": 2,
        "lane_position": 49,
        "distance_to_stop_line": 60,
        "inside_target_junction": False,
    }

    result = compute_online_risk_features(
        ego=ego,
        current_states=[ego, outside],
        conflict_matrix=conflict,
        control_zone_distance=50.0,
    )

    assert result.nearest_conflicting_vehicle_exists is False


def test_downstream_space_uses_target_exit() -> None:
    movement_map = _json(PROJECT_ROOT / "data" / "metadata" / "movement_map.json")
    ego = {"vehicle_id": "ego", "movement_id": "E_L", "lane_position": 5}
    result = compute_downstream_features(ego=ego, current_states=[ego], movement_map=movement_map)
    assert result.validity is True
    assert result.target_exit_edge == next(item["outgoing_edge"] for item in movement_map["movements"] if item["movement"] == "E_L")
    assert result.downstream_available is True


def test_downstream_space_ignores_unreachable_parallel_exit_lane() -> None:
    movement_map = _json(PROJECT_ROOT / "data" / "metadata" / "movement_map.json")
    ego = {
        "vehicle_id": "ego",
        "movement_id": "N_L",
        "lane_id": "-30_3",
        "lane_position": 4.0,
    }
    parallel = {
        "vehicle_id": "parallel",
        "edge_id": "66",
        "lane_id": "66_0",
        "lane_position": 1.0,
        "speed": 0.0,
    }
    target = {
        "vehicle_id": "target",
        "edge_id": "66",
        "lane_id": "66_1",
        "lane_position": 9.0,
        "speed": 0.0,
    }

    result = compute_downstream_features(
        ego=ego,
        current_states=[ego, parallel, target],
        movement_map=movement_map,
    )

    assert result.downstream_vehicle_count == 1
    assert result.downstream_space == 9.0
    assert result.downstream_available is True


def test_downstream_space_projects_a_vehicle_that_is_leaving_exit() -> None:
    movement_map = _json(PROJECT_ROOT / "data" / "metadata" / "movement_map.json")
    ego = {"vehicle_id": "ego", "movement_id": "N_L", "lane_id": "-30_3"}
    leaving = {
        "vehicle_id": "leaving",
        "edge_id": "66",
        "lane_id": "66_1",
        "lane_position": 1.4,
        "speed": 13.89,
    }

    result = compute_downstream_features(
        ego=ego,
        current_states=[ego, leaving],
        movement_map=movement_map,
    )

    assert result.nearest_downstream_vehicle_gap == 1.4
    assert round(float(result.downstream_space), 2) == 15.29
    assert result.downstream_available is True


def _first_transition() -> dict[str, str]:
    with (M8A5_DIR / "replay" / "vehicle_transitions_v2.csv").open(newline="", encoding="utf-8") as file:
        return next(csv.DictReader(file))


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
