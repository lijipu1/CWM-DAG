import importlib.util
from copy import deepcopy
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("branch_gate", Path(__file__).resolve().parents[1]/"scripts/compare_same_state_cohort_branch.py")
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


def snapshot():
    return dict(simulation_time=100., root_id="a", affected_ids=["a", "b"],
        sumo_state_sha256="physical_and_rng", sumo_rng_tags=["rngState"],
        proposal={"entry_time": 105}, controller_sha256="raw_controller",
        controller_state={"policy_backend": {"previous_action": "a", "dyn_carry": "latent"},
                          "_accepted_passages": {"a": 105},
                          "v39_bounded_work_conserving_rejection_samples": [{"a": 1}, {"b": 2}]})


def test_equal_replay_is_admitted():
    assert gate.snapshot_comparison(snapshot(), snapshot())["decision_state_equal"]


def test_different_rssm_carry_rejects_causal_claim():
    a = snapshot(); b = deepcopy(a)
    b["controller_state"]["policy_backend"]["dyn_carry"] = "different"
    assert not gate.snapshot_comparison(a, b)["decision_state_equal"]


def test_missing_rng_state_rejects_causal_claim():
    a = snapshot(); b = deepcopy(a); b["sumo_rng_tags"] = []
    assert not gate.snapshot_comparison(a, b)["decision_state_equal"]


def test_audit_order_difference_is_explicit_and_not_misreported_as_raw_identity():
    a = snapshot(); b = deepcopy(a)
    b["controller_state"]["v39_bounded_work_conserving_rejection_samples"].reverse()
    b["controller_sha256"] = "different_raw_bytes"
    result = gate.snapshot_comparison(a, b)
    assert result["decision_state_equal"] and not result["raw_controller_digest_equal"]
    assert result["audit_only_order_differences"]


def test_different_audit_records_are_not_hidden_by_order_normalization():
    a = snapshot(); b = deepcopy(a)
    b["controller_state"]["v39_bounded_work_conserving_rejection_samples"].append({"a": 1})
    assert not gate.snapshot_comparison(a, b)["decision_state_equal"]


def test_reservation_or_proposal_difference_rejects_causal_claim():
    a = snapshot(); b = deepcopy(a); b["proposal"]["entry_time"] += .2
    assert not gate.snapshot_comparison(a, b)["decision_state_equal"]
