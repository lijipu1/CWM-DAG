from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[4]
SPEC_PATH = PROJECT_ROOT / "outputs" / "vehicle_rl_preparation_v2" / "observation_spec_v2.json"


@dataclass(frozen=True)
class DreamerObservationAdapter:
    spec_path: Path = SPEC_PATH

    def __post_init__(self) -> None:
        spec = self.spec
        if spec["value_dimension"] != 30 or spec["array_dimension_with_mask"] != 60:
            raise ValueError("Vehicle Dreamer adapter requires the M8A.5 30+30 online observation spec.")
        if not spec.get("built_before_action") or not spec.get("no_future_information"):
            raise ValueError("Observation spec must be current-state and action-before safe.")

    @property
    def spec(self) -> dict[str, Any]:
        return json.loads(self.spec_path.read_text(encoding="utf-8"))

    @property
    def field_order(self) -> list[str]:
        return list(self.spec["field_order"])

    @property
    def observation_dim(self) -> int:
        return int(self.spec["array_dimension_with_mask"])

    def encode(self, observation_payload: dict[str, Any] | str) -> np.ndarray:
        payload = json.loads(observation_payload) if isinstance(observation_payload, str) else observation_payload
        metadata = payload.get("metadata", {})
        if not metadata.get("built_before_action", True):
            raise ValueError("Observation payload was not built before action selection.")
        values = payload.get("values", {})
        masks = payload.get("valid_mask", {})
        ordered_values = [float(values.get(field, 0.0)) for field in self.field_order]
        ordered_masks = [float(masks.get(field, 0.0)) for field in self.field_order]
        array = np.asarray(ordered_values + ordered_masks, dtype=np.float32)
        if array.shape != (self.observation_dim,):
            raise ValueError(f"Observation shape {array.shape} does not match {self.observation_dim}.")
        if not np.isfinite(array).all():
            raise ValueError("Observation contains NaN or Inf values.")
        return array

    def split(self, encoded: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        encoded = np.asarray(encoded, dtype=np.float32)
        if encoded.shape != (self.observation_dim,):
            raise ValueError(f"Observation shape {encoded.shape} does not match {self.observation_dim}.")
        half = self.spec["value_dimension"]
        return encoded[:half], encoded[half:]
