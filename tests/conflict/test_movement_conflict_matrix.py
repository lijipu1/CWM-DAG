from src.conflict.movement_conflict_matrix import _mirror_relation


def test_mirror_relation_swaps_crossing_point_lane_roles() -> None:
    relation = {
        "movement_a": "A",
        "movement_b": "B",
        "conflict": True,
        "conflict_types": ["trajectory_crossing"],
        "geometry_evidence": {
            "internal_lanes_a": ["lane_a"],
            "internal_lanes_b": ["lane_b"],
            "crossing_points": [
                {"lane_a": "lane_a", "lane_b": "lane_b", "x": 1.0, "y": 2.0}
            ],
        },
        "internal_lanes": ["lane_a", "lane_b"],
    }

    mirrored = _mirror_relation(relation)

    assert mirrored["movement_a"] == "B"
    assert mirrored["movement_b"] == "A"
    assert mirrored["geometry_evidence"]["internal_lanes_a"] == ["lane_b"]
    assert mirrored["geometry_evidence"]["internal_lanes_b"] == ["lane_a"]
    assert mirrored["geometry_evidence"]["crossing_points"] == [
        {"lane_a": "lane_b", "lane_b": "lane_a", "x": 1.0, "y": 2.0}
    ]


def test_mirror_relation_swaps_conflict_distances_and_incoming_lanes() -> None:
    relation = {
        "movement_a": "A",
        "movement_b": "B",
        "conflict": True,
        "conflict_types": ["trajectory_crossing"],
        "geometry_evidence": {
            "internal_lanes_a": ["internal_a"],
            "internal_lanes_b": ["internal_b"],
            "incoming_lanes_a": ["incoming_a"],
            "incoming_lanes_b": ["incoming_b"],
            "crossing_points": [
                {
                    "lane_a": "internal_a",
                    "lane_b": "internal_b",
                    "distance_from_stop_line_a_m": 12.0,
                    "distance_from_stop_line_b_m": 34.0,
                    "incoming_lanes_a": ["incoming_a"],
                    "incoming_lanes_b": ["incoming_b"],
                    "x": 1.0,
                    "y": 2.0,
                }
            ],
            "merge_points": [],
        },
        "internal_lanes": ["internal_a", "internal_b"],
    }

    mirrored = _mirror_relation(relation)
    point = mirrored["geometry_evidence"]["crossing_points"][0]

    assert mirrored["geometry_evidence"]["incoming_lanes_a"] == ["incoming_b"]
    assert mirrored["geometry_evidence"]["incoming_lanes_b"] == ["incoming_a"]
    assert point["distance_from_stop_line_a_m"] == 34.0
    assert point["distance_from_stop_line_b_m"] == 12.0
    assert point["incoming_lanes_a"] == ["incoming_b"]
    assert point["incoming_lanes_b"] == ["incoming_a"]
