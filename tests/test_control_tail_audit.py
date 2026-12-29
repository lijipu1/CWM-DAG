import csv
import importlib.util
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location(
    "tail_audit", Path(__file__).resolve().parents[1] / "scripts/audit_control_tails.py"
)
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_tail_audit_keeps_raw_thresholds_and_does_not_carry_stale_plans(tmp_path):
    matrix = tmp_path / "matrix"
    scene = matrix / "penetration_060/seed_73"
    paired = []
    for vid, kind, wait, loss in [("boundary", "ICV", 2, 6.5),
                                  ("bad", "ICV", 2.2, 7),
                                  ("hdv", "HDV", 30, 40)]:
        paired.append(dict(vehicle_id=vid, vehicle_type=kind,
            waiting_time_delta=wait, time_loss_delta=loss,
            safety_justified_regression="True"))
    write(scene / "paired_vehicle_deltas.csv", paired)
    base = dict(vehicle_id="bad", speed="0", grant_reserved_entry_time="",
                transition_reason="transaction_replan_safe_approach")
    write(scene / "controlled/control_modes.csv", [dict(simulation_time="1.0", **base),
                                                   dict(simulation_time="1.2", **base)])
    write(scene / "controlled/joint_coordination_plans.csv", [
        dict(simulation_time="1.0", vehicle_id="bad", requires_stop="False")])
    for name in ("safety_decisions", "vehicle_trajectory"):
        write(scene / f"controlled/{name}.csv", [dict(simulation_time="1.0", vehicle_id="bad")])
    output = tmp_path / "result"
    report = AUDIT.audit(matrix, output)
    assert report["paired_vehicle_count"] == 3
    assert report["paired_icv_count"] == 2
    assert report["tail_vehicle_count"] == 1  # Safety label does not exempt raw tail.
    tail = AUDIT.read_rows(output / "tails.csv")[0]
    assert tail["stopped_with_same_tick_no_stop_plan"] == "1"
    timeline = AUDIT.read_rows(output / "penetration_060/seed_73/tail_timeline.csv")
    assert timeline[1]["plan_record_present"] == "False"
    assert timeline[1]["plan_requires_stop"] == ""
    with pytest.raises(ValueError, match="empty output"):
        AUDIT.audit(matrix, output)


def test_tail_audit_rejects_nonfinite_metrics_and_duplicate_log_identity(tmp_path):
    with pytest.raises(ValueError, match="Nonfinite"):
        AUDIT.number({"waiting_time_delta": "nan"}, "waiting_time_delta")
    log = tmp_path / "duplicate.csv"
    row = dict(simulation_time="1.0", vehicle_id="car")
    write(log, [row, row])
    with pytest.raises(ValueError, match="Duplicate log identity"):
        AUDIT.index_rows(log, {"car"})
