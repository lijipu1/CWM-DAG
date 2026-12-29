import csv
import importlib.util
import json
from pathlib import Path


SPEC = importlib.util.spec_from_file_location(
    "candidate_comparison", Path(__file__).resolve().parents[1] / "scripts/compare_control_candidates.py"
)
COMPARISON = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COMPARISON)


def make_run(root, waiting_delta, native_wait):
    scene = root / "penetration_060/seed_73"
    scene.mkdir(parents=True)
    (root / "paired_matrix_report.json").write_text(json.dumps({
        "pair_count_complete": True, "pair_count": 1, "expected_pair_count": 1,
        "aggregate": {"formal_acceptance_passed": False},
    }))
    (scene / "paired_comparison.json").write_text(json.dumps({
        "safety_delta": {}, "supervision_gates": {},
    }))
    row = dict(vehicle_id="car", vehicle_type="ICV", movement_id="W_S",
               native_waiting_time=native_wait, native_time_loss=1, native_duration=20,
               waiting_time_delta=waiting_delta, time_loss_delta=0)
    with (scene / "paired_vehicle_deltas.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(row))
        writer.writeheader()
        writer.writerow(row)


def test_candidate_comparison_detects_changed_native_arm_and_never_promotes(tmp_path):
    base, candidate = tmp_path / "base", tmp_path / "candidate"
    make_run(base, 3, 0)
    make_run(candidate, 0, 1)
    report = COMPARISON.compare(base, candidate)
    assert not report["all_native_arms_identical"]
    assert not report["promotion"]
    assert report["scenes"][0]["native_changes"][0]["field"] == "native_waiting_time"


def test_candidate_comparison_reports_raw_resolved_tail_on_identical_native_arm(tmp_path):
    base, candidate = tmp_path / "base", tmp_path / "candidate"
    make_run(base, 3, 0)
    make_run(candidate, 2, 0)
    report = COMPARISON.compare(base, candidate)
    assert report["all_native_arms_identical"]
    assert report["scenes"][0]["resolved_tail_ids"] == ["car"]
    assert report["scenes"][0]["candidate_icv"]["raw_icv_tail_count"] == 0
    assert not report["promotion"]
