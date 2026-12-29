import copy
import csv
import json
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.traffic_calibration import (
    DEMAND_SWEEP_FIELDS,
    build_demand_config,
    estimate_capacity,
)
from src.traffic.config import load_traffic_config, validate_traffic_config
from src.traffic.route_generator import generate_routes


SWEEP_CONFIG = PROJECT_ROOT / "configs" / "experiments" / "demand_sweep.yaml"
CALIBRATION_DIR = PROJECT_ROOT / "outputs" / "traffic_calibration"
REPORT_PATH = CALIBRATION_DIR / "calibration_report.json"


def test_exact_penetration_count() -> None:
    config = _test_route_config(name="exact_count", penetration=0.3, mode="exact")
    summary = generate_routes(config)

    assert summary["penetration_assignment"] == "exact"
    assert summary["icv_count"] == round(summary["vehicle_count"] * 0.3)
    assert summary["hdv_count"] == summary["vehicle_count"] - summary["icv_count"]


def test_exact_penetration_reproducible() -> None:
    config_a = _test_route_config(name="exact_repro_a", penetration=0.8, mode="exact")
    config_b = _test_route_config(name="exact_repro_b", penetration=0.8, mode="exact")

    generate_routes(config_a)
    generate_routes(config_b)

    assert config_a.path("route_file").read_text(encoding="utf-8") == config_b.path(
        "route_file"
    ).read_text(encoding="utf-8")


def test_bernoulli_mode_still_supported() -> None:
    config = _test_route_config(name="bernoulli_supported", penetration=0.5, mode="bernoulli")
    summary = generate_routes(config)

    assert summary["penetration_assignment"] == "bernoulli"
    assert summary["icv_count"] + summary["hdv_count"] == summary["vehicle_count"]
    assert 0.0 <= summary["actual_icv_penetration"] <= 1.0


def test_demand_sweep_configs_valid() -> None:
    base = load_traffic_config(SWEEP_CONFIG, PROJECT_ROOT)
    for demand in base.raw["demand_sweep"]["demand_levels"]:
        config = build_demand_config(base, int(demand), CALIBRATION_DIR)
        validate_traffic_config(config)
        assert config.raw["traffic"]["penetration_assignment"] == "exact"
        assert config.raw["sumo"]["backend"] == "libsumo"


def test_every_sweep_uses_libsumo() -> None:
    report = _calibration_report()

    for demand in report["demand_levels"]:
        config_path = CALIBRATION_DIR / "episodes" / f"demand_{demand}" / "effective_config.yaml"
        config = _load_yaml_dict(config_path)
        assert config["sumo"]["backend"] == "libsumo"
        assert config["sumo"]["allow_subprocess_fallback"] is False
        assert config["runtime_environment"]["actual_backend"] == "libsumo"


def test_calibration_metrics_complete() -> None:
    _calibration_report()
    rows = _read_csv(CALIBRATION_DIR / "demand_sweep.csv")

    assert len(rows) == 9
    assert set(DEMAND_SWEEP_FIELDS) <= set(rows[0])
    assert {int(row["requested_demand_vph"]) for row in rows} == {
        400,
        600,
        800,
        1000,
        1200,
        1400,
        1600,
        1800,
        2000,
    }


def test_capacity_not_fabricated_when_unsaturated() -> None:
    synthetic = [
        {
            "requested_demand_vph": demand,
            "route_error_count": 0,
            "teleport_count": 0,
            "collision_count": 0,
            "stuck_vehicle_count": 0,
            "completion_ratio": 1.0,
            "queue_growth_slope": 0.0,
        }
        for demand in (400, 600, 800)
    ]

    capacity = estimate_capacity(
        synthetic,
        completion_ratio_threshold=0.99,
        queue_growth_slope_threshold=0.01,
    )

    assert capacity["capacity_estimated"] is False
    assert capacity["estimated_max_stable_demand_vph"] is None
    assert capacity["stable_capacity_lower_bound_vph"] == 800
    assert capacity["requires_expanded_scan"] is True


def test_nine_scenarios_generated() -> None:
    report = _calibration_report()

    assert len(report["scenario_configs"]) == 9
    for row in report["scenario_configs"]:
        assert Path(row["config_path"]).exists()


def test_nine_scenarios_have_unique_output_dirs() -> None:
    report = _calibration_report()
    output_dirs = [row["output_dir"] for row in report["scenario_configs"]]

    assert len(output_dirs) == 9
    assert len(set(output_dirs)) == 9


def _test_route_config(*, name: str, penetration: float, mode: str):
    base = load_traffic_config(SWEEP_CONFIG, PROJECT_ROOT)
    raw = copy.deepcopy(base.raw)
    raw["target_vehicles_per_hour"] = 720
    raw["warmup_seconds"] = 20
    raw["simulation_seconds"] = 180
    raw["cooldown_seconds"] = 80
    raw["icv_penetration"] = penetration
    raw["traffic"]["penetration_assignment"] = mode
    raw["paths"]["route_file"] = f"outputs/traffic_calibration/tests/{name}.rou.xml"
    raw["paths"]["generation_summary"] = (
        f"outputs/traffic_calibration/tests/{name}_summary.json"
    )
    raw["paths"]["output_dir"] = f"outputs/traffic_calibration/tests/{name}_episode"
    config = load_traffic_config(SWEEP_CONFIG, PROJECT_ROOT)
    return type(config)(source_path=SWEEP_CONFIG, project_root=PROJECT_ROOT, raw=raw)


def _calibration_report() -> dict:
    if not REPORT_PATH.exists():
        subprocess.run(
            [
                sys.executable,
                "scripts/07_calibrate_traffic_levels.py",
                "--config",
                str(SWEEP_CONFIG),
            ],
            cwd=PROJECT_ROOT,
            check=True,
        )
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    if len(report.get("metrics", [])) != 9 or len(report.get("scenario_configs", [])) != 9:
        subprocess.run(
            [
                sys.executable,
                "scripts/07_calibrate_traffic_levels.py",
                "--config",
                str(SWEEP_CONFIG),
            ],
            cwd=PROJECT_ROOT,
            check=True,
        )
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    return report


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _load_yaml_dict(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))
