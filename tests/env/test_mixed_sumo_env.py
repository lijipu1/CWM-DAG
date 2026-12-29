import csv
import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from src.env.libsumo_diagnostic import LibsumoImportResult, import_libsumo_for_runtime
from src.env.sumo_env import BackendUnavailableError, SumoEnv
from src.traffic.config import TrafficConfig, load_traffic_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "experiments" / "debug_medium_50_seed7.yaml"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "mixed_traffic" / "debug_medium_50_seed7"
_TWO_EPISODE_RESULTS: dict | None = None


def test_libsumo_importable() -> None:
    result = import_libsumo_for_runtime()

    assert result.ok, result.error_message
    assert result.file_path is not None
    assert result.version == "1.27.1"


def test_required_backend_does_not_silently_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.env.sumo_env.import_libsumo_for_runtime", _failed_libsumo_import)
    config = _episode_config("required_backend_failure")
    env = SumoEnv(PROJECT_ROOT)

    try:
        with pytest.raises(BackendUnavailableError, match="allow_subprocess_fallback=false"):
            env.reset(config)
    finally:
        env.close()


def test_subprocess_fallback_only_when_explicitly_allowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("src.env.sumo_env.import_libsumo_for_runtime", _failed_libsumo_import)
    config = _episode_config("explicit_fallback")
    config.raw["sumo"]["allow_subprocess_fallback"] = True
    env = SumoEnv(PROJECT_ROOT)

    try:
        reset_info = env.reset(config)
    finally:
        env.close()

    assert reset_info["requested_backend"] == "libsumo"
    assert reset_info["actual_backend"] == "sumo_subprocess"
    assert reset_info["backend_fallback_used"] is True


def test_actual_backend_is_libsumo() -> None:
    summary = _episode_summary()

    assert summary["requested_backend"] == "libsumo"
    assert summary["actual_backend"] == "libsumo"
    assert summary["backend_fallback_used"] is False


def test_libsumo_start_step_close() -> None:
    summary = _run_env_to_completion(_episode_config("libsumo_reset_step_close"))

    assert summary["requested_backend"] == "libsumo"
    assert summary["actual_backend"] == "libsumo"
    assert summary["backend_fallback_used"] is False
    assert summary["arrived_count"] == summary["vehicle_count"]


def test_libsumo_two_consecutive_episodes() -> None:
    results = _two_consecutive_episode_results()

    assert results["first_summary"]["arrived_count"] == results["first_summary"]["vehicle_count"]
    assert results["second_summary"]["arrived_count"] == results["second_summary"]["vehicle_count"]


def test_second_episode_has_clean_state() -> None:
    results = _two_consecutive_episode_results()

    assert results["second_clean_state"] == {
        "departed": 0,
        "arrived": 0,
        "teleported": 0,
        "collided": 0,
        "trajectory_rows": 0,
        "global_rows": 0,
        "registry_vehicle_count": results["first_summary"]["vehicle_count"],
    }
    assert results["second_summary"]["departed_count"] == results["first_summary"]["departed_count"]
    assert results["second_summary"]["vehicle_count"] == results["first_summary"]["vehicle_count"]


def test_summary_records_backend() -> None:
    summary = _episode_summary()

    assert summary["backend"] == "libsumo"
    assert summary["requested_backend"] == "libsumo"
    assert summary["actual_backend"] == "libsumo"
    assert summary["backend_fallback_used"] is False
    assert summary["libsumo_version"] == "1.27.1"
    assert summary["sumo_version"]


def test_vehicle_type_readable() -> None:
    rows = _vehicle_summary_rows()
    types = {row["vehicle_type"] for row in rows}

    assert types == {"ICV", "HDV"}


def test_vehicle_movement_mapping() -> None:
    rows = _vehicle_summary_rows()

    assert all(row["movement_id"][0] == row["approach"] for row in rows)
    assert all(row["movement_id"][2] == row["turn"] for row in rows)
    assert {row["movement_id"] for row in rows} <= {
        "E_L", "E_S", "E_R", "S_L", "S_S", "S_R",
        "W_L", "W_S", "W_R", "N_L", "N_S", "N_R",
    }


def test_global_state_fields_complete() -> None:
    rows = _global_state_rows()
    required = {
        "simulation_time",
        "E_vehicle_count",
        "E_queue_length",
        "E_waiting_time",
        "S_vehicle_count",
        "S_queue_length",
        "S_waiting_time",
        "W_vehicle_count",
        "W_queue_length",
        "W_waiting_time",
        "N_vehicle_count",
        "N_queue_length",
        "N_waiting_time",
        "icv_count",
        "hdv_count",
        "network_vehicle_count",
        "inside_target_junction_count",
        "cumulative_departed",
        "cumulative_arrived",
        "cumulative_teleport",
        "cumulative_collision",
    }

    assert rows
    assert required <= set(rows[0])


def test_no_route_error() -> None:
    summary = _episode_summary()

    assert summary["route_error_count"] == 0


def test_no_teleport_in_debug_scenario() -> None:
    summary = _episode_summary()

    assert summary["teleport_count"] == 0


def test_episode_summary_matches_vehicle_logs() -> None:
    summary = _episode_summary()
    rows = _vehicle_summary_rows()

    assert summary["vehicle_count"] == len(rows)
    assert summary["departed_count"] == len(rows)
    assert summary["arrived_count"] == sum(row["completed"] == "True" for row in rows)
    assert summary["stuck_count"] == sum(row["stuck"] == "True" for row in rows)
    assert summary["collision_count"] == sum(row["collision"] == "True" for row in rows)


def _ensure_episode_outputs() -> None:
    summary_path = OUTPUT_DIR / "episode_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if (
            summary.get("vehicle_count", 0) > 0
            and summary.get("route_error_count") == 0
            and summary.get("requested_backend") == "libsumo"
            and summary.get("actual_backend") == "libsumo"
            and summary.get("backend_fallback_used") is False
        ):
            return
    subprocess.run(
        [
            sys.executable,
            "scripts/05_generate_traffic.py",
            "--config",
            str(CONFIG_PATH),
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "scripts/06_run_mixed_traffic.py",
            "--config",
            str(CONFIG_PATH),
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )


def _episode_summary() -> dict:
    _ensure_episode_outputs()
    return json.loads((OUTPUT_DIR / "episode_summary.json").read_text(encoding="utf-8"))


def _vehicle_summary_rows() -> list[dict[str, str]]:
    _ensure_episode_outputs()
    with (OUTPUT_DIR / "vehicle_summary.csv").open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _global_state_rows() -> list[dict[str, str]]:
    _ensure_episode_outputs()
    with (OUTPUT_DIR / "global_state.csv").open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _episode_config(name: str) -> TrafficConfig:
    base = load_traffic_config(CONFIG_PATH, PROJECT_ROOT)
    raw = copy.deepcopy(base.raw)
    raw["paths"]["output_dir"] = f"outputs/mixed_traffic/tests/{name}"
    return TrafficConfig(source_path=CONFIG_PATH, project_root=PROJECT_ROOT, raw=raw)


def _run_env_to_completion(config: TrafficConfig) -> dict:
    env = SumoEnv(PROJECT_ROOT)
    try:
        env.reset(config)
        while not env.done:
            env.step()
    finally:
        env.close()
    return json.loads((config.path("output_dir") / "episode_summary.json").read_text(encoding="utf-8"))


def _two_consecutive_episode_results() -> dict:
    global _TWO_EPISODE_RESULTS
    if _TWO_EPISODE_RESULTS is not None:
        return _TWO_EPISODE_RESULTS

    first_config = _episode_config("libsumo_two_first")
    second_config = _episode_config("libsumo_two_second")
    env = SumoEnv(PROJECT_ROOT)
    try:
        env.reset(first_config)
        while not env.done:
            env.step()
        first_summary = json.loads(
            (first_config.path("output_dir") / "episode_summary.json").read_text(
                encoding="utf-8"
            )
        )

        env.reset(second_config)
        assert env.collector is not None
        assert env.registry is not None
        second_clean_state = {
            "departed": len(env.collector.departed),
            "arrived": len(env.collector.arrived),
            "teleported": len(env.collector.teleported),
            "collided": len(env.collector.collided),
            "trajectory_rows": len(env.collector.trajectory_rows),
            "global_rows": len(env.collector.global_rows),
            "registry_vehicle_count": env.registry.vehicle_count(),
        }
        while not env.done:
            env.step()
        second_summary = json.loads(
            (second_config.path("output_dir") / "episode_summary.json").read_text(
                encoding="utf-8"
            )
        )
    finally:
        env.close()

    _TWO_EPISODE_RESULTS = {
        "first_summary": first_summary,
        "second_summary": second_summary,
        "second_clean_state": second_clean_state,
    }
    return _TWO_EPISODE_RESULTS


def _failed_libsumo_import() -> LibsumoImportResult:
    return LibsumoImportResult(
        ok=False,
        module=None,
        file_path=None,
        version=None,
        error_type="ImportError",
        error_message="simulated libsumo import failure",
        traceback_text="simulated traceback",
        warnings=[],
    )
