from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class HDVRuleConfig:
    approach_detection_distance: float
    stop_line_buffer: float
    minimum_time_gap: float
    downstream_min_space: float
    stopped_speed_threshold: float
    leader_follow_gap: float
    leader_follow_time_gap: float
    priority_dimensions: tuple[str, ...]
    movement_priority: dict[str, int]
    approach_priority: dict[str, int]
    unconfirmed_assumptions: tuple[str, ...]


def load_hdv_rule_config(path: Path) -> HDVRuleConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("HDV rule config must be a mapping.")
    config = HDVRuleConfig(
        approach_detection_distance=float(raw["approach_detection_distance"]),
        stop_line_buffer=float(raw["stop_line_buffer"]),
        minimum_time_gap=float(raw["minimum_time_gap"]),
        downstream_min_space=float(raw["downstream_min_space"]),
        stopped_speed_threshold=float(raw["stopped_speed_threshold"]),
        leader_follow_gap=float(raw.get("leader_follow_gap", 8.0)),
        leader_follow_time_gap=float(raw.get("leader_follow_time_gap", 1.5)),
        priority_dimensions=tuple(raw["priority_dimensions"]),
        movement_priority={str(k): int(v) for k, v in raw["movement_priority"].items()},
        approach_priority={str(k): int(v) for k, v in raw["approach_priority"].items()},
        unconfirmed_assumptions=tuple(raw.get("unconfirmed_assumptions", [])),
    )
    validate_hdv_rule_config(config)
    return config


def validate_hdv_rule_config(config: HDVRuleConfig) -> None:
    for name in (
        "approach_detection_distance",
        "stop_line_buffer",
        "minimum_time_gap",
        "downstream_min_space",
        "stopped_speed_threshold",
        "leader_follow_gap",
        "leader_follow_time_gap",
    ):
        if getattr(config, name) < 0:
            raise ValueError(f"{name} must be non-negative.")
    if set(config.movement_priority) != {"L", "S", "R"}:
        raise ValueError("movement_priority must define L, S and R.")
    if set(config.approach_priority) != {"E", "S", "W", "N"}:
        raise ValueError("approach_priority must define E, S, W and N.")
    if not config.priority_dimensions:
        raise ValueError("priority_dimensions must not be empty.")


def config_to_dict(config: HDVRuleConfig) -> dict[str, Any]:
    return {
        "approach_detection_distance": config.approach_detection_distance,
        "stop_line_buffer": config.stop_line_buffer,
        "minimum_time_gap": config.minimum_time_gap,
        "downstream_min_space": config.downstream_min_space,
        "stopped_speed_threshold": config.stopped_speed_threshold,
        "leader_follow_gap": config.leader_follow_gap,
        "leader_follow_time_gap": config.leader_follow_time_gap,
        "priority_dimensions": list(config.priority_dimensions),
        "movement_priority": config.movement_priority,
        "approach_priority": config.approach_priority,
        "unconfirmed_assumptions": list(config.unconfirmed_assumptions),
    }
