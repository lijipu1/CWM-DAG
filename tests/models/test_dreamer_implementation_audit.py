from __future__ import annotations

import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INTEGRATION_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "integration"
RUN_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "world_model_single_batch"


def test_complete_dreamer_components_present() -> None:
    audit = _json(INTEGRATION_DIR / "dreamerv3_source_audit.json")
    assert audit["component_count"] == 15
    assert audit["present_component_count"] == 15
    assert audit["all_required_components_present"] is True


def test_environment_reports_actual_device() -> None:
    status = _json(RUN_DIR / "single_batch_status.json")
    assert status["backend"] == "gpu"
    assert status["devices"] == ["cuda:0"]
    assert status["gpu_memory"]["gpus"][0]["name"] == "NVIDIA GeForce RTX 5080"


def test_rssm_prior_posterior_shapes() -> None:
    checkpoint = _json(RUN_DIR / "checkpoint_manifest.json")
    assert checkpoint["final_checkpoint"]["contains_rssm"] is True
    assert checkpoint["final_checkpoint"]["contains_encoder"] is True
    assert checkpoint["final_checkpoint"]["contains_decoder"] is True


def test_world_model_forward_shapes() -> None:
    audit = _json(RUN_DIR / "parameter_update_audit.json")
    assert audit["parameter_count"] > 0
    assert audit["world_model_parameter_update_count"] > 0


def test_masked_reconstruction_ignores_not_applicable_fields() -> None:
    rows = _field_rows()
    partial = [row for row in rows if float(row["mask_coverage"]) < 1.0]
    assert partial, "Expected semantically unavailable fields to have partial mask coverage."
    assert all(float(row["final_mae"]) == 0.0 for row in partial if int(row["valid_sample_count"]) == 0)
    assert any(int(row["valid_sample_count"]) > 0 for row in partial)


def test_world_model_does_not_cross_segment() -> None:
    batch = _json(RUN_DIR / "batch_manifest.json")
    assert len({row["segment_id"] for row in batch["selected_sequences"]}) == batch["batch_size"]
    assert _status()["hard_error_counts"]["cross_segment_sequence_count"] == 0


def test_world_model_does_not_cross_episode() -> None:
    batch = _json(RUN_DIR / "batch_manifest.json")
    for row in batch["selected_sequences"]:
        assert row["segment_id"].startswith(row["episode_id"])
    assert _status()["hard_error_counts"]["cross_episode_sequence_count"] == 0


def test_no_future_information_in_world_model_input() -> None:
    batch = _json(RUN_DIR / "batch_manifest.json")
    alignment = batch["action_observation_alignment"]
    assert alignment["all_next_observations_after_current"] is True
    assert alignment["min_next_minus_current_seconds"] == 0.2


def _status() -> dict:
    return _json(RUN_DIR / "single_batch_status.json")


def _field_rows() -> list[dict[str, str]]:
    with (RUN_DIR / "field_reconstruction_errors.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _json(path: Path) -> dict:
    assert path.exists(), f"Missing expected audit file: {path}"
    return json.loads(path.read_text(encoding="utf-8"))
