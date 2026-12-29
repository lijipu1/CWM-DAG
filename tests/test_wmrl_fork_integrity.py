"""Reject corrupt/partial counterfactual data before emitting done.json."""
import copy
import json
from types import SimpleNamespace

import pytest

from scripts.wmrl_fork_collect import validate_collection
from scripts.wmrl_fork_report import summarize
from src.evaluation.counterfactual_fork import clone_controller


def fixture_data(tmp_path):
    pair = tmp_path / "teacher/f800/penetration_100/seed_1061"
    out = tmp_path / "probe"
    xml = '<tripinfos><tripinfo id="v" arrival="-1" timeLoss="2" waitingTime="1"/></tripinfos>'
    for directory in (pair, out):
        (directory / "controlled").mkdir(parents=True)
        (directory / "controlled/tripinfo.xml").write_text(xml)
    teacher = dict(name="teacher", option="teacher", cand=None,
                   initial_time_loss={"v": 0.0}, arrived=[], remaining_ids=["v"], collisions=[],
                   final_outcomes={"v": {"time_loss": 2.0, "waiting_time": 1.0, "unfinished": True}})
    repeat = copy.deepcopy(teacher)
    repeat["name"] = "teacher_repeat"
    record = {"fork_time": 90.0, "observation": {"time": 90.0}, "branches": [teacher, repeat]}
    (out / "forks.jsonl").write_text(json.dumps(record) + "\n")
    return pair, out, record


def test_unfinished_vehicle_is_retained_and_validated(tmp_path):
    pair, out, _ = fixture_data(tmp_path)
    result = validate_collection(pair, out, 1)
    assert result["complete_vehicle_outcomes"]
    assert result["main_vehicle_count"] == 1


def test_no_eligible_candidate_is_not_positive_fork_evidence(tmp_path):
    pair,out,_=fixture_data(tmp_path)
    (out/'forks.jsonl').write_text('')
    result=validate_collection(pair,out,0)
    assert result['main_tripinfo_equal'] and not result['teacher_replays_equal']
    assert not result['action_observation_aligned']
    with pytest.raises(RuntimeError):validate_collection(pair,out,1)
    (out/'controlled/tripinfo.xml').write_text('<tripinfos/>')
    with pytest.raises(RuntimeError):validate_collection(pair,out,0)


@pytest.mark.parametrize("failure", ["missing_record", "replay_drift", "missing_vehicle", "main_drift", "stale_observation"])
def test_invalid_data_cannot_pass_validation(tmp_path, failure):
    pair, out, record = fixture_data(tmp_path)
    if failure == "missing_record":
        (out / "forks.jsonl").write_text("")
    elif failure == "main_drift":
        (out / "controlled/tripinfo.xml").write_text('<tripinfos/>')
    else:
        if failure == "stale_observation":
            record["observation"]["time"] = 89.8
        elif failure == "replay_drift":
            record["branches"][1]["final_outcomes"]["v"]["waiting_time"] = 4.0
        else:
            for branch in record["branches"]:
                branch["final_outcomes"] = {}
        (out / "forks.jsonl").write_text(json.dumps(record) + "\n")
    with pytest.raises(RuntimeError):
        validate_collection(pair, out, 1)


def test_clone_preserves_parent_logs_and_independent_decision_state():
    logs = [{"important": "parent history"}]
    controller = SimpleNamespace(rl_log=logs, rows={"control": [1]},
                                 decisions={"v": 1}, geometry=object())
    twin = clone_controller(controller)
    assert controller.rl_log is logs
    assert controller.rows == {"control": [1]}
    assert twin.rl_log == []
    assert twin.geometry is controller.geometry
    twin.decisions["v"] = 9
    assert controller.decisions["v"] == 1


@pytest.mark.parametrize("different_cohort", [False, True])
def test_report_keeps_validation_split_and_refuses_partial_cohort_scores(tmp_path, different_cohort):
    pair, out, record = fixture_data(tmp_path)
    branch = copy.deepcopy(record["branches"][0])
    branch.update(name="delay:v", option="delay", cand="v")
    branch["final_outcomes"]["v"]["time_loss"] = 5.0
    if different_cohort:
        branch["final_outcomes"]["new"] = {"time_loss": 1.0, "waiting_time": 0.0, "unfinished": True}
        branch["remaining_ids"].append("new")
    record["branches"].append(branch)
    (out / "forks.jsonl").write_text(json.dumps(record) + "\n")
    done = dict(backend="isolated_restart_v1", pair=str(pair), forks=1,
                validation=validate_collection(pair, out, 1))
    (out / "done.json").write_text(json.dumps(done))
    report = summarize(out, {1061})
    assert report["episodes"][0]["split"] == "validation"
    assert report["formal_acceptance_evaluated"] is False
    result = report["trials"][0]
    if different_cohort:
        assert result["time_loss_delta_sum"] is None
        assert result["option_only"] == ["new"]
    else:
        assert result["time_loss_delta_sum"] == 3.0
