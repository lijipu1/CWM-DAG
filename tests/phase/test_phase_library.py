import json
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase.candidate_generator import CandidateGenerator
from src.phase.icv_request import ICVRequest
from src.phase.phase_library import build_phase_library, is_phase_conflict_free
from src.rules.hdv_state import HDVState


MATRIX_PATH = PROJECT_ROOT / "data" / "metadata" / "junction_82_conflict_matrix.json"
PHASE_LIBRARY_PATH = PROJECT_ROOT / "data" / "metadata" / "junction_82_phase_library.json"
MOVEMENT_MAP_PATH = PROJECT_ROOT / "data" / "metadata" / "movement_map.json"


def test_phase_library_contains_only_conflict_free_sets() -> None:
    library = _phase_library()
    matrix = _matrix()

    assert library["phase_count"] > 12
    for phase in library["phases"]:
        assert phase["conflict_free"] is True
        assert is_phase_conflict_free(phase["movement_ids"], matrix)


def test_phase_ids_are_deterministic(tmp_path: Path) -> None:
    first = build_phase_library(
        movement_map_path=MOVEMENT_MAP_PATH,
        conflict_matrix_path=MATRIX_PATH,
        output_path=tmp_path / "phase_a.json",
    )
    second = build_phase_library(
        movement_map_path=MOVEMENT_MAP_PATH,
        conflict_matrix_path=MATRIX_PATH,
        output_path=tmp_path / "phase_b.json",
    )

    assert [phase["phase_id"] for phase in first["phases"]] == [
        phase["phase_id"] for phase in second["phases"]
    ]


def test_candidate_requires_active_request() -> None:
    candidates = CandidateGenerator(_matrix()).generate(
        requests=[],
        phase_library=_phase_library(),
    )

    assert candidates
    assert all(candidate.phase_id == "phase_clearance" for candidate in candidates)


def test_candidate_respects_hdv_conflict() -> None:
    movement_a, movement_b = _conflict_pair()
    request = _request("icv_1", movement_a)
    hdv = _hdv("hdv_1", movement_b, inside=True)

    candidates = CandidateGenerator(_matrix()).generate(
        requests=[request],
        phase_library=_phase_library(),
        hdv_states=[hdv],
    )

    blocked = [
        candidate
        for candidate in candidates
        if movement_a in candidate.movement_ids and candidate.phase_id != "phase_clearance"
    ]
    assert blocked
    assert all(not candidate.feasible for candidate in blocked)
    assert any("hdv_immediate_conflict" in candidate.rejection_reasons.values() for candidate in blocked)


def test_predictive_candidate_can_plan_behind_hdv_inside_conflict_zone() -> None:
    movement_a, movement_b = _conflict_pair()
    candidates = CandidateGenerator(
        _matrix(),
        block_hdv_immediate_conflicts=False,
        block_hdv_inside_conflicts=False,
    ).generate(
        requests=[_request("icv_1", movement_a)],
        phase_library=_phase_library(),
        hdv_states=[_hdv("hdv_1", movement_b, inside=True)],
    )

    assert any(
        candidate.feasible and movement_a in candidate.movement_ids
        for candidate in candidates
    )


def test_candidate_respects_downstream_space() -> None:
    request = _request("icv_1", "E_S", downstream=False)

    candidates = CandidateGenerator(_matrix()).generate(
        requests=[request],
        phase_library=_phase_library(),
    )

    blocked = [
        candidate
        for candidate in candidates
        if "E_S" in candidate.movement_ids and candidate.phase_id != "phase_clearance"
    ]
    assert blocked
    assert all(not candidate.feasible for candidate in blocked)
    assert all(candidate.downstream_status["icv_1"] is False for candidate in blocked)


def test_same_movement_occupancy_allows_platoon_followers() -> None:
    candidates = CandidateGenerator(_matrix()).generate(
        requests=[_request("icv_follow", "E_S")],
        phase_library=_phase_library(),
        occupied_movements={"E_S"},
    )

    matching = [
        candidate
        for candidate in candidates
        if "E_S" in candidate.movement_ids and candidate.phase_id != "phase_clearance"
    ]
    assert matching
    assert any(candidate.feasible for candidate in matching)


def test_clearance_idle_state_does_not_delay_first_service_phase() -> None:
    candidates = CandidateGenerator(_matrix()).generate(
        requests=[_request("icv_1", "E_S")],
        phase_library=_phase_library(),
        current_phase_id="phase_clearance",
        current_phase_age=0.0,
        minimum_hold_time=6.0,
    )

    assert any(
        candidate.feasible and "E_S" in candidate.movement_ids
        for candidate in candidates
    )


def _phase_library() -> dict:
    _ensure_phase_library()
    return json.loads(PHASE_LIBRARY_PATH.read_text(encoding="utf-8"))


def _matrix() -> dict:
    return json.loads(MATRIX_PATH.read_text(encoding="utf-8"))


def _ensure_phase_library() -> None:
    if PHASE_LIBRARY_PATH.exists():
        return
    subprocess.run(
        [sys.executable, "scripts/15_build_phase_library.py"],
        cwd=PROJECT_ROOT,
        check=True,
    )


def _request(vehicle_id: str, movement_id: str, *, downstream: bool = True) -> ICVRequest:
    return ICVRequest(
        vehicle_id=vehicle_id,
        movement_id=movement_id,
        approach=movement_id[0],
        turn=movement_id[2],
        lane_id=f"edge_{movement_id[0]}_0",
        distance_to_stop_line=8.0,
        speed=3.0,
        request_time=0.0,
        waiting_time=4.0,
        estimated_arrival_time=2.0,
        downstream_available=downstream,
        inside_conflict_zone=False,
    )


def _hdv(vehicle_id: str, movement_id: str, *, inside: bool) -> HDVState:
    return HDVState(
        vehicle_id=vehicle_id,
        movement_id=movement_id,
        approach=movement_id[0],
        turn=movement_id[2],
        edge_id=f"edge_{movement_id[0]}",
        lane_id=f"edge_{movement_id[0]}_0",
        speed=3.0,
        acceleration=0.0,
        distance_to_stop_line=8.0,
        distance_to_conflict_zone=5.0,
        inside_conflict_zone=inside,
        leader_id=None,
        leader_gap=None,
        waiting_time=0.0,
        arrival_sequence=1,
        downstream_available=True,
    )


def _conflict_pair() -> tuple[str, str]:
    matrix = _matrix()
    movements = matrix["movement_ids"]
    for index, movement_a in enumerate(movements):
        for movement_b in movements[index + 1 :]:
            if matrix["matrix"][movement_a][movement_b]["conflict"]:
                return movement_a, movement_b
    raise AssertionError("No conflict pair found.")
