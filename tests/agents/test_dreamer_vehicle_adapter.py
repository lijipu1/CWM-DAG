from __future__ import annotations

import csv
import json
from pathlib import Path

from src.agents.vehicle.dreamer_adapter import (
    DreamerActionAdapter,
    DreamerObservationAdapter,
    DreamerReplayAdapter,
    VehicleDreamerEnvAdapter,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INTEGRATION_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "integration"


def test_vehicle_adapter_observation_shape() -> None:
    row = _first_transition()
    adapter = DreamerObservationAdapter()
    encoded = adapter.encode(row["observation"])
    values, masks = adapter.split(encoded)
    assert encoded.shape == (60,)
    assert values.shape == (30,)
    assert masks.shape == (30,)


def test_vehicle_adapter_action_masks() -> None:
    adapter = DreamerActionAdapter()
    decision = adapter.masks_for_vehicle(vehicle_type="ICV", grant_valid=True, safety_allowed=True)
    assert decision.actor_call_allowed is True
    assert decision.tactical_mask == (1, 1)
    assert decision.motion_mask == (1, 1, 1, 1)


def test_wait_does_not_update_motion_action() -> None:
    adapter = DreamerActionAdapter()
    decision = adapter.masks_for_vehicle(vehicle_type="ICV", grant_valid=True, safety_allowed=True)
    result = adapter.validate_requested_action(decision=decision, tactical_action="WAIT", motion_action="STOP")
    assert result["control_mode"] == "SUMO_WAIT"
    assert result["motion_action"] is None
    assert result["reason"] == "wait_has_no_motion_action"


def test_ungranted_icv_has_no_dreamer_action() -> None:
    decision = DreamerActionAdapter().masks_for_vehicle(vehicle_type="ICV", grant_valid=False)
    assert decision.actor_call_allowed is False
    assert decision.tactical_mask == (0, 0)
    assert decision.motion_mask == (0, 0, 0, 0)


def test_hdv_has_no_dreamer_action() -> None:
    decision = DreamerActionAdapter().masks_for_vehicle(vehicle_type="HDV", grant_valid=True)
    assert decision.actor_call_allowed is False
    assert decision.reason == "hdv_no_dreamer_actor"


def test_safety_gate_remains_external_hard_constraint() -> None:
    decision = DreamerActionAdapter().masks_for_vehicle(vehicle_type="ICV", grant_valid=True, safety_allowed=False)
    result = DreamerActionAdapter().validate_requested_action(decision=decision, tactical_action="ENTER", motion_action="ACCELERATE")
    assert result["accepted"] is False
    assert result["control_mode"] == "SUMO_WAIT"
    assert result["motion_action"] is None


def test_replay_adapter_preserves_segment_boundaries() -> None:
    adapter = DreamerReplayAdapter(sequence_length=4)
    sequences = adapter.sample_sequences(split="train", limit_rows=500)
    assert sequences
    for sequence in sequences[:20]:
        adapter.validate_sequence(sequence)


def test_heldout_seed_not_exposed_to_training() -> None:
    audit = _json("replay_adapter_audit.json")
    assert audit["train_seeds"] == [7, 13, 21]
    assert audit["validation_seeds"] == [42]
    assert audit["heldout_test_seeds"] == [100]
    assert audit["heldout_test_not_exposed_to_training"] is True


def test_sumo_vehicle_adapter_smoke_is_guarded_until_official_debug_passes() -> None:
    status = _json("official_debug_status.json")
    adapter = VehicleDreamerEnvAdapter(
        level1_passed=status.get("level1_status") == "passed",
        level2_passed=status.get("level2_status") == "passed",
    )
    result = adapter.smoke_step()
    if status.get("level2_status") == "passed":
        assert result["executed"] is True
    else:
        assert result["executed"] is False


def _first_transition() -> dict[str, str]:
    path = PROJECT_ROOT / "outputs" / "vehicle_rl_preparation_v2" / "replay" / "vehicle_transitions_v2.csv"
    with path.open("r", encoding="utf-8", newline="") as handle:
        return next(csv.DictReader(handle))


def _json(name: str) -> dict:
    path = INTEGRATION_DIR / name
    assert path.exists(), f"Missing integration audit: {path}"
    return json.loads(path.read_text(encoding="utf-8"))
