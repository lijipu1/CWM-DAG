from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


MOVEMENT_IDS = (
    "E_L",
    "E_S",
    "E_R",
    "S_L",
    "S_S",
    "S_R",
    "W_L",
    "W_S",
    "W_R",
    "N_L",
    "N_S",
    "N_R",
)


@dataclass(frozen=True)
class TrafficConfig:
    source_path: Path
    project_root: Path
    raw: dict[str, Any]

    @property
    def junction_id(self) -> str:
        return str(self.raw["junction_id"])

    @property
    def simulation_step(self) -> float:
        return float(self.raw["simulation_step"])

    @property
    def warmup_seconds(self) -> float:
        return float(self.raw["warmup_seconds"])

    @property
    def simulation_seconds(self) -> float:
        return float(self.raw["simulation_seconds"])

    @property
    def cooldown_seconds(self) -> float:
        return float(self.raw["cooldown_seconds"])

    @property
    def demand_seconds(self) -> float:
        return self.warmup_seconds + self.simulation_seconds

    @property
    def end_seconds(self) -> float:
        return self.warmup_seconds + self.simulation_seconds + self.cooldown_seconds

    @property
    def traffic_level(self) -> str:
        return str(self.raw["traffic_level"])

    @property
    def target_vehicles_per_hour(self) -> float:
        return float(self.raw["target_vehicles_per_hour"])

    @property
    def weibull_shape(self) -> float:
        return float(self.raw["weibull_shape"])

    @property
    def icv_penetration(self) -> float:
        return float(self.raw["icv_penetration"])

    @property
    def seed(self) -> int:
        return int(self.raw["seed"])

    @property
    def route_generation_seed(self) -> int:
        generation = self.raw.get("route_generation", {})
        if not isinstance(generation, dict):
            return self.seed
        return int(generation.get("random_seed", self.seed))

    @property
    def movement_probabilities(self) -> dict[str, float]:
        return {
            movement: float(self.raw["movement_probabilities"][movement])
            for movement in MOVEMENT_IDS
        }

    @property
    def vehicle_types(self) -> dict[str, dict[str, Any]]:
        return self.raw["vehicle_types"]

    @property
    def penetration_assignment(self) -> str:
        traffic = self.raw.get("traffic", {})
        if not isinstance(traffic, dict):
            return "bernoulli"
        return str(traffic.get("penetration_assignment", "bernoulli"))

    @property
    def queue_speed_threshold_mps(self) -> float:
        metrics = self.raw.get("metrics", {})
        if not isinstance(metrics, dict):
            return 0.1
        return float(metrics.get("queue_speed_threshold_mps", 0.1))

    @property
    def stuck_speed_threshold_mps(self) -> float:
        metrics = self.raw.get("metrics", {})
        if not isinstance(metrics, dict):
            return 0.1
        return float(metrics.get("stuck_speed_threshold_mps", 0.1))

    @property
    def stuck_duration_threshold_seconds(self) -> float:
        metrics = self.raw.get("metrics", {})
        if not isinstance(metrics, dict):
            return 60.0
        return float(metrics.get("stuck_duration_threshold_seconds", 60.0))

    def path(self, key: str) -> Path:
        return (self.project_root / self.raw["paths"][key]).resolve()

    def to_effective_dict(self) -> dict[str, Any]:
        effective = dict(self.raw)
        effective["source_path"] = str(self.source_path)
        effective["project_root"] = str(self.project_root)
        effective["demand_seconds"] = self.demand_seconds
        effective["end_seconds"] = self.end_seconds
        return effective


def load_traffic_config(path: Path, project_root: Path | None = None) -> TrafficConfig:
    path = Path(path).resolve()
    if project_root is None:
        project_root = _infer_project_root(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Traffic config must be a mapping: {path}")
    config = TrafficConfig(source_path=path, project_root=project_root.resolve(), raw=raw)
    validate_traffic_config(config)
    return config


def validate_traffic_config(config: TrafficConfig) -> None:
    required = {
        "junction_id",
        "simulation_step",
        "warmup_seconds",
        "simulation_seconds",
        "cooldown_seconds",
        "traffic_level",
        "target_vehicles_per_hour",
        "weibull_shape",
        "icv_penetration",
        "seed",
        "paths",
        "movement_probabilities",
        "vehicle_types",
    }
    missing = required - set(config.raw)
    if missing:
        raise ValueError(f"Missing traffic config key(s): {sorted(missing)}")

    if config.junction_id != "82":
        raise ValueError("This stage is scoped to Junction 82.")
    if config.simulation_step <= 0:
        raise ValueError("simulation_step must be positive.")
    if config.warmup_seconds < 0 or config.simulation_seconds <= 0 or config.cooldown_seconds < 0:
        raise ValueError("Simulation durations are invalid.")
    if config.target_vehicles_per_hour <= 0:
        raise ValueError("target_vehicles_per_hour must be positive.")
    if config.weibull_shape <= 0:
        raise ValueError("weibull_shape must be positive.")
    if config.route_generation_seed < 0:
        raise ValueError("route_generation.random_seed must be non-negative.")
    if not 0 <= config.icv_penetration <= 1:
        raise ValueError("icv_penetration must be in [0, 1].")

    probabilities = config.raw["movement_probabilities"]
    missing_movements = set(MOVEMENT_IDS) - set(probabilities)
    extra_movements = set(probabilities) - set(MOVEMENT_IDS)
    if missing_movements or extra_movements:
        raise ValueError(
            "movement_probabilities must contain exactly the 12 movement ids: "
            f"missing={sorted(missing_movements)}, extra={sorted(extra_movements)}"
        )
    probability_sum = sum(float(probabilities[movement]) for movement in MOVEMENT_IDS)
    if abs(probability_sum - 1.0) > 1e-9:
        raise ValueError(f"Movement probabilities must sum to 1.0, got {probability_sum}.")
    if any(float(probabilities[movement]) < 0 for movement in MOVEMENT_IDS):
        raise ValueError("Movement probabilities must be non-negative.")

    vehicle_types = config.vehicle_types
    if set(vehicle_types) != {"ICV", "HDV"}:
        raise ValueError("vehicle_types must define exactly ICV and HDV.")
    for type_id, params in vehicle_types.items():
        if not isinstance(params, dict):
            raise ValueError(f"Vehicle type {type_id} parameters must be a mapping.")

    traffic = config.raw.get("traffic", {})
    if traffic and not isinstance(traffic, dict):
        raise ValueError("traffic must be a mapping when provided.")
    if config.penetration_assignment not in {"exact", "bernoulli"}:
        raise ValueError("traffic.penetration_assignment must be exact or bernoulli.")

    metrics = config.raw.get("metrics", {})
    if metrics and not isinstance(metrics, dict):
        raise ValueError("metrics must be a mapping when provided.")
    if config.queue_speed_threshold_mps < 0:
        raise ValueError("metrics.queue_speed_threshold_mps must be non-negative.")
    if config.stuck_speed_threshold_mps < 0:
        raise ValueError("metrics.stuck_speed_threshold_mps must be non-negative.")
    if config.stuck_duration_threshold_seconds < 0:
        raise ValueError("metrics.stuck_duration_threshold_seconds must be non-negative.")

    surrogate_safety = config.raw.get("surrogate_safety", {})
    if surrogate_safety and not isinstance(surrogate_safety, dict):
        raise ValueError("surrogate_safety must be a mapping when provided.")
    if isinstance(surrogate_safety, dict) and surrogate_safety.get("enabled"):
        measures = surrogate_safety.get("measures", ["TTC", "DRAC", "PET"])
        thresholds = surrogate_safety.get("thresholds", [3.0, 3.0, 2.0])
        if not isinstance(measures, list) or not isinstance(thresholds, list):
            raise ValueError("surrogate_safety measures and thresholds must be lists.")
        if not measures or len(measures) != len(thresholds):
            raise ValueError("surrogate_safety measures and thresholds must align.")

    for key in ("net_file", "movement_map", "route_file", "generation_summary", "output_dir"):
        if key not in config.raw["paths"]:
            raise ValueError(f"paths.{key} is required.")


def write_effective_config(
    path: Path,
    config: TrafficConfig,
    runtime_environment: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    effective = config.to_effective_dict()
    if runtime_environment is not None:
        effective["runtime_environment"] = runtime_environment
    path.write_text(
        yaml.safe_dump(
            effective,
            allow_unicode=True,
            sort_keys=False,
            default_flow_style=False,
        ),
        encoding="utf-8",
    )


def _infer_project_root(path: Path) -> Path:
    for parent in (path.parent, *path.parents):
        if (parent / "data").is_dir() and (parent / "src").is_dir():
            return parent
    return Path.cwd().resolve()
