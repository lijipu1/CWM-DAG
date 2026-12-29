from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping


DEFAULT_SSM_MEASURES = ("TTC", "DRAC", "PET")
DEFAULT_SSM_THRESHOLDS = (3.0, 3.0, 2.0)
_ALLOWED_SSM_MEASURES = {"TTC", "DRAC", "PET", "PPET", "MDRAC"}


def surrogate_safety_thresholds(
    raw_config: Mapping[str, Any],
) -> dict[str, float]:
    """Return the shared SSM evaluation contract for every experiment arm."""

    raw = raw_config.get("surrogate_safety", {})
    if not isinstance(raw, Mapping):
        raise ValueError("surrogate_safety must be a mapping")
    measures = tuple(
        str(value).upper()
        for value in raw.get("measures", DEFAULT_SSM_MEASURES)
    )
    thresholds = tuple(
        float(value) for value in raw.get("thresholds", DEFAULT_SSM_THRESHOLDS)
    )
    if not measures or len(measures) != len(thresholds):
        raise ValueError(
            "surrogate_safety measures and thresholds must be non-empty and aligned"
        )
    unsupported = sorted(set(measures) - _ALLOWED_SSM_MEASURES)
    if unsupported:
        raise ValueError(f"Unsupported SUMO SSM measures: {unsupported}")
    return dict(zip(measures, thresholds, strict=True))


def surrogate_safety_options(
    raw_config: Mapping[str, Any], output_dir: Path
) -> list[str]:
    """Build identical SUMO SSM options for controlled and native episodes."""

    raw = raw_config.get("surrogate_safety", {})
    if not isinstance(raw, Mapping) or not bool(raw.get("enabled", False)):
        return []
    threshold_by_measure = surrogate_safety_thresholds(raw_config)
    measures = tuple(threshold_by_measure)
    thresholds = tuple(threshold_by_measure.values())
    detection_range = float(raw.get("range_m", 50.0))
    extra_time = float(raw.get("extra_time_seconds", 5.0))
    if detection_range <= 0.0 or extra_time <= 0.0:
        raise ValueError("surrogate_safety range and extra time must be positive")
    return [
        "--device.ssm.probability",
        "1",
        "--device.ssm.deterministic",
        "true",
        "--device.ssm.measures",
        " ".join(measures),
        "--device.ssm.thresholds",
        " ".join(f"{value:g}" for value in thresholds),
        "--device.ssm.range",
        f"{detection_range:g}",
        "--device.ssm.extratime",
        f"{extra_time:g}",
        "--device.ssm.write-na",
        "false",
        "--device.ssm.file",
        str(Path(output_dir) / "ssm.xml"),
    ]
